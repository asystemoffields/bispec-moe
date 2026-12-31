#pragma once

#include "cabp_format.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <sys/uio.h>
#include <vector>

struct io_uring;

namespace bispec {

struct BispecCacheStats {
    uint64_t hits_base          = 0; // satisfied from cache without I/O (req_depth <= 2)
    uint64_t hits_full          = 0; // satisfied from cache without I/O (req_depth >= 3)
    uint64_t hits_opportunistic = 0; // subset of hits where resident_depth > req_depth (free precision upgrade!)
    uint64_t suffix_upgrades    = 0; // Base hit, only P3 and/or P4 read from SSD
    uint64_t full_misses        = 0; // Base miss, Base (and optional P3/P4) read from SSD
    uint64_t ssd_bytes_read     = 0; // total exact bytes read via O_DIRECT io_uring
    uint64_t evicted_p4         = 0;
    uint64_t evicted_p3         = 0;
    uint64_t evicted_base       = 0;
    uint64_t prefetched_experts = 0;
    uint64_t readv_coalesced    = 0; // number of contiguous P3+P4 scatter-gather readv commands issued
    double   io_wait_ms         = 0.0; // time blocked waiting for CQEs after ready_now compute finished
    double   compute_ms         = 0.0; // total time executing compute callbacks
    double   overlap_ms         = 0.0; // wall time where compute ran concurrently with in-flight io_uring reads
    uint64_t rss_slab_bytes     = 0; // exact total Pool A + Pool B allocated bytes
    uint64_t pool_a_bytes       = 0;
    uint64_t pool_b_bytes       = 0;
    size_t   n_base_frames      = 0;
    size_t   n_suf_frames       = 0;
};

struct BispecExpertRequest {
    int32_t expert_id   = 0;
    uint8_t req_depth   = 4;     // 1..4
    float   gate_weight = 1.0f;  // aggregated routing weight for Gated-CRF
    size_t  user_idx    = 0;     // opaque index passed back to compute callback
};

// Callback invoked as soon as an expert's required bitplanes are resident in slab memory.
// Pointers remain pinned for the entire duration of the callback.
using BispecComputeCallback = std::function<void(
    int32_t expert_id,
    uint8_t exec_depth,
    const uint8_t* base_ptr,
    const uint8_t* p3_ptr,
    const uint8_t* p4_ptr,
    size_t user_idx
)>;

class BispecCache {
public:
    BispecCache();
    ~BispecCache();

    BispecCache(const BispecCache&) = delete;
    BispecCache& operator=(const BispecCache&) = delete;

    // Opens a CABP v1 file with O_RDONLY | O_DIRECT, initializes io_uring (queue depth 128),
    // loads header + clique permutation + error profile, and allocates Pool A (Base) + Pool B (Suffix) slabs.
    // Strictly enforces total slab bytes <= budget_bytes.
    bool open(
        const std::string& cabp_path,
        uint64_t budget_bytes,
        float base_pool_fraction = 0.63f,
        std::string* err_out = nullptr
    );

    void close();

    bool is_open() const { return fd_ >= 0; }

    const CabpHeader& header() const { return hdr_; }
    const CabpExpertLayout& layout() const { return layout_; }
    const int32_t* logical_to_disk_table() const { return logical_to_disk_.data(); }
    const float* error_profile(uint32_t il, uint32_t logical_e) const {
        return error_profile_.data() + (static_cast<size_t>(il) * hdr_.n_expert + logical_e) * 4u;
    }

    int32_t logical_to_disk(uint32_t il, uint32_t logical_e) const {
        return logical_to_disk_[static_cast<size_t>(il) * hdr_.n_expert + logical_e];
    }

    // Current resident depth (0, 2, 3, or 4) excluding any in-flight reads.
    uint8_t resident_depth(uint32_t il, uint32_t logical_e) const;

    // True if a Base frame is already allocated (either resident or currently in flight).
    bool has_base_frame(uint32_t il, uint32_t logical_e) const;

    // Predict exact SSD bytes needed for a layer request (zero side effects; deduplicates expert_ids).
    uint64_t predict_miss_bytes(
        uint32_t il,
        const int32_t* expert_ids,
        size_t n_ids,
        const uint8_t* target_depths
    ) const;

    // Pre-I/O marginal-gain greedy bitplane allocator using measured error_profile[il][e][b]
    // and survival-weighted importance = sum_j p_j * g_{j,e}^2.
    // Free precision upgrades (already resident in cache) incur 0 byte cost.
    void allocate_bitplanes_survival(
        uint32_t il,
        const int32_t* expert_ids,
        const float*   importance,
        size_t         n_ids,
        uint64_t       io_byte_budget,
        uint8_t*       out_depths,
        uint8_t        min_depth = 2,
        uint8_t        max_depth = 4,
        const uint8_t* per_item_min_depth = nullptr
    ) const;

    // Helper: compute unique expert IDs and survival-weighted importance sum_j p_j * g_{j,e}^2
    // from routed token-expert selections.
    static void compute_survival_importance(
        int32_t n_tokens,
        int32_t n_used,
        const int32_t* selected_experts, // [n_tokens * n_used]
        const float*   gate_weights,     // [n_tokens * n_used]
        const float*   survival_probs,   // optional [n_tokens] (nullptr => 1.0f)
        std::vector<int32_t>& out_unique_experts,
        std::vector<float>&   out_importance,
        std::vector<float>*   out_gate_sum = nullptr
    );

    // Non-blocking cross-layer advisory prefetch into Pool A / Pool B slabs.
    // Never stalls or evicts pinned experts; skips experts already resident/in-flight at >= target_depth.
    size_t prefetch_layer_async(
        uint32_t il,
        const int32_t* expert_ids,
        size_t n_ids,
        const uint8_t* target_depths
    );

    // Drain any completed (and optionally all pending) io_uring requests.
    void poll_completions(bool wait_all = false);

    // Core overlapped execution path:
    //   1. Deduplicates nothing (caller passes unique experts for layer il).
    //   2. Partitions into ready_now (resident >= req_depth) and need_io.
    //   3. Reserves frames (suffix-first Gated-CRF eviction), sorts I/O by file offset,
    //      and submits ALL need_io in one io_uring_submit() batch (prep_readv for P3+P4!).
    //   4. Immediately runs compute_cb on ALL ready_now experts while SSD I/O is in flight!
    //   5. Streams CQE completions and runs compute_cb on each expert the instant it lands.
    // Safely sub-batches if requests exceed available unpinned Pool A / Pool B frames.
    bool execute_layer_overlapped(
        uint32_t il,
        const BispecExpertRequest* requests,
        size_t n_requests,
        const BispecComputeCallback& compute_cb,
        bool allow_opportunistic_upgrade = true,
        uint64_t token_step_inc = 1,
        std::string* err_out = nullptr
    );

    // Manually advance Gated-CRF token clock (if execute_layer_overlapped is called with token_step_inc=0).
    void advance_tokens(uint64_t delta = 1) { step_counter_ += delta; }

    // Validate all slab/free-list/prefix/reverse-map invariants (for rigorous unit tests).
    bool check_invariants(std::string* err_out = nullptr) const;

    const BispecCacheStats& stats() const { return stats_; }
    void reset_stats() {
        const uint64_t rss = stats_.rss_slab_bytes;
        const uint64_t pa  = stats_.pool_a_bytes;
        const uint64_t pb  = stats_.pool_b_bytes;
        const size_t   nb  = stats_.n_base_frames;
        const size_t   ns  = stats_.n_suf_frames;
        stats_ = BispecCacheStats{};
        stats_.rss_slab_bytes = rss;
        stats_.pool_a_bytes   = pa;
        stats_.pool_b_bytes   = pb;
        stats_.n_base_frames  = nb;
        stats_.n_suf_frames   = ns;
    }

    // Raw frame pointers (useful for diagnostics/testing).
    const uint8_t* base_frame_ptr(int32_t frame) const {
        return base_pool_ + static_cast<size_t>(frame) * hdr_.base_bytes;
    }
    const uint8_t* suf_frame_ptr(int32_t frame) const {
        return suf_pool_ + static_cast<size_t>(frame) * hdr_.plane_bytes;
    }

private:
    static constexpr uint32_t RING_DEPTH  = 128u;
    static constexpr uint8_t  IO_BIT_BASE = 1u << 0;
    static constexpr uint8_t  IO_BIT_P3   = 1u << 1;
    static constexpr uint8_t  IO_BIT_P4   = 1u << 2;
    static constexpr float    CRF_HALF_LIFE = 128.0f;

    struct ExpertSlot {
        int32_t  base_frame     = -1;
        int32_t  p3_frame       = -1;
        int32_t  p4_frame       = -1;
        uint8_t  resident_depth = 0; // 0, 2, 3, or 4 (always excludes in-flight bits)
        uint8_t  io_inflight    = 0; // bitmask of IO_BIT_*
        uint16_t pinned         = 0; // refcount: batch pins + active IoReq pins
        float    crf            = 0.0f;
        uint64_t last_use       = 0;
    };

    struct SufFrameMeta {
        int32_t flat_idx = -1;
        uint8_t kind     = 0; // 0 = free, 3 = P3, 4 = P4
    };

    struct IoReq {
        uint32_t     flat_idx       = 0;
        uint8_t      io_mask        = 0;
        uint8_t      iov_cnt        = 0;
        bool         active         = false;
        uint64_t     file_offset    = 0;
        uint64_t     expected_bytes = 0;
        uint64_t     completed_bytes = 0;
        struct iovec iov[2]{};
    };

    uint32_t flat_index(uint32_t il, uint32_t logical_e) const {
        return il * hdr_.n_expert + logical_e;
    }

    static uint8_t compute_ready_depth(const ExpertSlot& s);
    float eviction_score(const ExpertSlot& s, uint64_t now) const;
    void touch_crf(ExpertSlot& s, float gate_weight);

    int32_t alloc_base_frame();
    int32_t alloc_suffix_frame();
    void release_suffix_frame(int32_t frame, uint8_t kind, bool count_eviction);
    void release_base_frame(int32_t frame, bool count_eviction);

    IoReq* alloc_ioreq();
    void   free_ioreq(IoReq* req);
    bool   prepare_expert_io(
        uint32_t il,
        uint32_t logical_e,
        uint8_t target_depth,
        std::vector<IoReq*>& out_reqs,
        bool& out_was_base_hit,
        std::string* err_out
    );
    bool submit_ioreqs(std::vector<IoReq*>& reqs, std::string* err_out);
    bool reap_cqes(bool wait_for_one, std::string* err_out);
    bool wait_until_sqes_avail(size_t needed, std::string* err_out);

    int fd_ = -1;
    io_uring* ring_ = nullptr;
    bool ring_initialized_ = false;

    CabpHeader hdr_{};
    CabpExpertLayout layout_{};
    std::vector<int32_t> logical_to_disk_;
    std::vector<float>   error_profile_;

    uint8_t* base_pool_ = nullptr;
    uint8_t* suf_pool_  = nullptr;
    size_t   n_base_frames_ = 0;
    size_t   n_suf_frames_  = 0;

    std::vector<ExpertSlot>   slots_;
    std::vector<int32_t>      base_owner_;
    std::vector<SufFrameMeta> suf_owner_;
    std::vector<int32_t>      free_base_;
    std::vector<int32_t>      free_suf_;

    std::vector<IoReq>    ioreq_pool_;
    std::vector<uint32_t> free_ioreqs_;
    size_t                inflight_sqes_ = 0;

    struct ExecItem {
        BispecExpertRequest req;
        uint32_t flat_idx;
        uint8_t  eff_req_depth;
        bool     classified;
        bool     done;
    };

    std::vector<ExecItem> exec_items_;
    std::vector<size_t>   exec_ready_;
    std::vector<size_t>   exec_need_io_;
    std::vector<size_t>   exec_admitted_;
    std::vector<IoReq*>   exec_to_submit_;

    uint64_t step_counter_ = 0;
    BispecCacheStats stats_{};
};

} // namespace bispec
