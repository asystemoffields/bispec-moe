#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bispec_engine bispec_engine_t;

typedef struct bispec_config {
    const char* cabp_path;
    uint64_t    cache_budget_bytes;       /* strict ceiling on Pool A + Pool B slab bytes */
    float       base_pool_fraction;       /* default 0.63f if <= 0 */
    int32_t     num_threads;              /* OpenMP threads (default 4 if <= 0) */
    int32_t     max_batch_tokens;         /* scratch preallocation (default 32 if <= 0) */
    int32_t     allow_opportunistic_upgrade; /* 1 = free upgrade if resident_depth > req_depth */
    int32_t     nta_hint_for_m1;          /* 1 = use NTA prefetch hint for M=1 */
} bispec_config_t;

typedef struct bispec_model_info {
    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t n_embd;
    uint32_t n_ff;
    uint64_t base_bytes;
    uint64_t plane_bytes;
    uint64_t layer_stride_bytes;
    uint64_t total_file_bytes;
    size_t   n_base_frames;
    size_t   n_suf_frames;
} bispec_model_info_t;

typedef struct bispec_stats_c {
    uint64_t hits_base;
    uint64_t hits_full;
    uint64_t hits_opportunistic;
    uint64_t suffix_upgrades;
    uint64_t full_misses;
    uint64_t ssd_bytes_read;
    uint64_t evicted_p4;
    uint64_t evicted_p3;
    uint64_t evicted_base;
    uint64_t prefetched_experts;
    uint64_t readv_coalesced;
    double   io_wait_ms;
    double   compute_ms;
    double   overlap_ms;
    uint64_t rss_slab_bytes;
    uint64_t pool_a_bytes;
    uint64_t pool_b_bytes;
    size_t   n_base_frames;
    size_t   n_suf_frames;
} bispec_stats_c_t;

bispec_engine_t* bispec_engine_create(const bispec_config_t* cfg, char* err_buf, size_t err_buf_len);
void bispec_engine_destroy(bispec_engine_t* eng);

int bispec_engine_get_info(const bispec_engine_t* eng, bispec_model_info_t* out_info);

/* Returns pointer to 4 floats (relative RMS error for b=1,2,3,4) for (il, logical_e). */
const float* bispec_engine_get_error_profile(const bispec_engine_t* eng, uint32_t il, uint32_t logical_e);

/* Predict exact SSD bytes needed for the layer routing decision (zero side effects; for MissStop). */
uint64_t bispec_engine_predict_miss_bytes(
    const bispec_engine_t* eng,
    uint32_t il,
    const int32_t* expert_ids,
    size_t n_ids,
    const uint8_t* target_depths
);

/* Non-blocking cross-layer advisory prefetch into the slab cache. */
size_t bispec_engine_prefetch_layer(
    bispec_engine_t* eng,
    uint32_t il,
    const int32_t* expert_ids,
    size_t n_ids,
    const uint8_t* target_depths
);

/* Wait for (or poll) all pending background prefetches. */
void bispec_engine_poll_io(bispec_engine_t* eng, int wait_all);

/* Full overlapped MoE layer execution:
 *   - Quantizes x[n_tokens, n_embd] ONCE per layer to symmetric INT8 G=32.
 *   - Deduplicates experts across tokens and batches tokens per expert.
 *   - Runs survival-weighted greedy bitplane allocator if layer_io_budget_bytes > 0
 *     and explicit_unique_depths == NULL.
 *   - Overlaps io_uring O_DIRECT reads (with readv scatter-gather for P3+P4)
 *     against AVX-512 SwiGLU GEMM on ready_now experts.
 *   - Accumulates (or overwrites if accumulate_out == 0) out[n_tokens, n_embd].
 * Returns 0 on success, -1 on error. */
int bispec_engine_forward_layer(
    bispec_engine_t* eng,
    uint32_t il,
    int32_t n_tokens,
    int32_t n_used,
    const float* x,                        /* [n_tokens, n_embd] */
    const int32_t* selected_experts,       /* [n_tokens, n_used] */
    const float* gate_weights,             /* [n_tokens, n_used] */
    const float* survival_probs,           /* optional [n_tokens], NULL => 1.0f */
    uint64_t layer_io_budget_bytes,        /* 0 => use default_depth */
    uint8_t default_depth,                 /* 1..4 */
    uint8_t min_depth,                     /* used when layer_io_budget_bytes > 0 */
    uint8_t max_depth,                     /* used when layer_io_budget_bytes > 0 */
    int32_t accumulate_out,                /* 0 => zero out first, 1 => add into out */
    float* out,                            /* [n_tokens, n_embd] */
    char* err_buf,
    size_t err_buf_len
);

/* Cooperative ggml-cpu threadpool MoE layer forward (ZERO OpenMP spawning inside!).
 * Must be called simultaneously by all nth threads (ith = 0..nth-1).
 * Thread 0 handles activation quantization, dedup, bitplane allocation, and io_uring DMA;
 * all nth threads cooperate via atomic generation barriers & work counters on AVX-512 SwiGLU.
 * Returns 0 on success, -1 on error (thread 0 fills err_buf). */
int bispec_engine_forward_layer_ggml(
    bispec_engine_t* eng,
    int32_t il,
    int32_t n_tokens,
    int32_t n_used,
    const float* cur,
    const int32_t* ids,
    const float* weights,
    float* out,
    int ith,
    int nth,
    const float* survival_probs,
    uint64_t layer_io_budget_bytes,
    uint8_t default_depth,
    uint8_t min_depth,
    uint8_t max_depth,
    const uint8_t* explicit_depths_per_token,
    float target_avg_bits,
    char* err_buf,
    size_t err_buf_len
);

/* Minimum bitplane depth executed across MoE layers for token_idx in the last batch (for BitAudit). */
uint8_t bispec_engine_get_token_min_depth(const bispec_engine_t* eng, int32_t token_idx);

/* Reset per-token min-depth tracker before a new decode/verify batch. */
void bispec_engine_begin_batch(bispec_engine_t* eng, int32_t n_tokens);

/* Force token 0 experts to exact b=4 when survival_probs is active and n_tokens >= 2 (for BitAudit + rs_replay). */
void bispec_engine_set_exact_tok0(bispec_engine_t* eng, int enable);

/* Fast AVX-512 FMA router top-K scoring helpers for advisory cross-layer prefetch. */
size_t bispec_router_topk_f32_c(
    const float* W,
    size_t row_stride_floats,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
);

size_t bispec_router_topk_f16_c(
    const uint16_t* W,
    size_t row_stride_elems,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
);

/* Smoothed EWMA cache miss rate in [0, 1] for online MissStop. */
float bispec_engine_get_miss_rate(const bispec_engine_t* eng);

void bispec_engine_get_stats(const bispec_engine_t* eng, bispec_stats_c_t* out_stats);
void bispec_engine_reset_stats(bispec_engine_t* eng);

#ifdef __cplusplus
} // extern "C"

#include "bispec_avx512.h"
#include "bispec_cache.h"
#include <atomic>
#include <string>
#include <vector>

namespace bispec {

class BispecEngine {
public:
    BispecEngine() = default;
    ~BispecEngine() = default;

    BispecEngine(const BispecEngine&) = delete;
    BispecEngine& operator=(const BispecEngine&) = delete;

    bool init(const bispec_config_t& cfg, std::string* err_out = nullptr);

    BispecCache& cache() { return cache_; }
    const BispecCache& cache() const { return cache_; }

    bool forward_layer(
        uint32_t il,
        int32_t n_tokens,
        int32_t n_used,
        const float* x,
        const int32_t* selected_experts,
        const float* gate_weights,
        const float* survival_probs,
        uint64_t layer_io_budget_bytes,
        uint8_t default_depth,
        uint8_t min_depth,
        uint8_t max_depth,
        bool accumulate_out,
        float* out,
        std::string* err_out = nullptr,
        const uint8_t* explicit_depths_per_route = nullptr
    );

    bool forward_layer_ggml(
        int32_t il,
        int32_t n_tokens,
        int32_t n_used,
        const float* cur,
        const int32_t* ids,
        const float* weights,
        float* out,
        int ith,
        int nth,
        const float* survival_probs = nullptr,
        uint64_t layer_io_budget_bytes = 0,
        uint8_t default_depth = 4,
        uint8_t min_depth = 2,
        uint8_t max_depth = 4,
        const uint8_t* explicit_depths_per_token = nullptr,
        float target_avg_bits = 0.0f,
        std::string* err_out = nullptr
    );

    void begin_batch(int32_t n_tokens);
    void set_exact_tok0(bool enable) { exact_tok0_ = enable; }
    uint8_t get_token_min_depth(int32_t token_idx) const;
    float get_miss_rate() const { return ewma_miss_rate_.load(std::memory_order_relaxed); }

    int32_t num_threads() const { return num_threads_; }
    bool allow_opportunistic_upgrade() const { return allow_opp_upgrade_; }
    bool nta_hint_for_m1() const { return nta_hint_m1_; }

private:
    struct alignas(64) GgmlBarrier {
        std::atomic<int>      arrived{0};
        std::atomic<uint64_t> gen{0};
        void wait(int nth);
    };

    struct ExpertGroup {
        int32_t expert_id          = 0;
        float   importance         = 0.0f;
        float   gate_sum           = 0.0f;
        uint8_t max_explicit_depth = 0;
        bool    used_by_tok0       = false;
        std::vector<int32_t> tok_indices;
        std::vector<float>   tok_weights;
        std::vector<float*>  out_ptrs;
    };

    struct GgmlJob {
        size_t         user_idx   = 0;
        uint8_t        exec_depth = 4;
        const uint8_t* base_ptr   = nullptr;
        const uint8_t* p3_ptr     = nullptr;
        const uint8_t* p4_ptr     = nullptr;
        uint32_t       chunk_g    = 1;
        uint32_t       chunk_hp   = 8;
        bool           use_nta    = false;
    };

    void run_ggml_worker_job(const GgmlJob& job, uint32_t n_embd, uint32_t n_ff, int nth);

    BispecCache cache_;
    BispecExpertScratch scratch_;
    int32_t num_threads_       = 4;
    bool    allow_opp_upgrade_ = true;
    bool    nta_hint_m1_       = true;
    bool    exact_tok0_        = false;

    // Per-batch precision audit & online MissStop telemetry (written only by ith==0).
    std::vector<uint8_t> last_batch_min_depth_;
    int32_t              first_layer_seen_ = -1;
    std::atomic<float>   ewma_miss_rate_{0.0f};

    // Reusable layer buffers & cooperative sync state for forward_layer_ggml.
    std::vector<ExpertGroup>         ggml_groups_;
    std::vector<int32_t>             ggml_expert_to_group_;
    std::vector<int32_t>             ggml_unique_ids_;
    std::vector<float>               ggml_unique_imp_;
    std::vector<uint8_t>             ggml_target_depths_;
    std::vector<uint8_t>             ggml_item_min_depths_;
    std::vector<BispecExpertRequest> ggml_reqs_;

    GgmlBarrier ggml_bar_start_;
    GgmlBarrier ggml_bar_mid_;
    GgmlBarrier ggml_bar_down_;
    GgmlBarrier ggml_bar_exit_;

    alignas(64) std::atomic<uint64_t> ggml_job_gen_{0};
    alignas(64) std::atomic<uint32_t> ggml_work_gate_{0};
    alignas(64) std::atomic<uint32_t> ggml_work_down_{0};
    alignas(64) GgmlJob  ggml_cur_job_{};
    bool     ggml_cur_job_done_ = false;
    bool     ggml_ok_           = true;
    uint32_t ggml_n_embd_       = 0;
    uint32_t ggml_n_ff_         = 0;
};

} // namespace bispec
#endif
