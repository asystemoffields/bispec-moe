#include "bispec_cache.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace bispec {

namespace {

using SteadyClock = std::chrono::steady_clock;

static double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static bool pread_all_direct(int fd, void* buf, size_t nbytes, uint64_t offset, std::string* err_out) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (err_out) *err_out = std::string("O_DIRECT pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            if (err_out) *err_out = "O_DIRECT pread hit unexpected EOF";
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

} // namespace

BispecCache::BispecCache() = default;

BispecCache::~BispecCache() {
    close();
}

void BispecCache::close() {
    // Drain all pending io_uring DMA transfers before freeing slab memory!
    if (ring_initialized_ && ring_) {
        while (inflight_sqes_ > 0) {
            std::string ignored;
            if (!reap_cqes(true, &ignored)) {
                break;
            }
        }
        io_uring_queue_exit(ring_);
        ring_initialized_ = false;
    }
    if (ring_) {
        delete ring_;
        ring_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (base_pool_) {
        std::free(base_pool_);
        base_pool_ = nullptr;
    }
    if (suf_pool_) {
        std::free(suf_pool_);
        suf_pool_ = nullptr;
    }
    n_base_frames_ = 0;
    n_suf_frames_  = 0;
    slots_.clear();
    base_owner_.clear();
    suf_owner_.clear();
    free_base_.clear();
    free_suf_.clear();
    logical_to_disk_.clear();
    error_profile_.clear();
    ioreq_pool_.clear();
    free_ioreqs_.clear();
    inflight_sqes_ = 0;
    stats_ = BispecCacheStats{};
}

bool BispecCache::open(
    const std::string& cabp_path,
    uint64_t budget_bytes,
    float base_pool_fraction,
    std::string* err_out
) {
    close();

    fd_ = ::open(cabp_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) {
        if (err_out) *err_out = "Failed to open CABP file with O_DIRECT (" + cabp_path + "): " + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        if (err_out) *err_out = std::string("fstat failed: ") + std::strerror(errno);
        close();
        return false;
    }
    if (static_cast<uint64_t>(st.st_size) < CABP_ALIGN) {
        if (err_out) *err_out = "CABP file smaller than 4 KiB header";
        close();
        return false;
    }

    // Read 4 KiB aligned header via O_DIRECT.
    void* hdr_buf = std::aligned_alloc(CABP_ALIGN, CABP_ALIGN);
    if (!hdr_buf) {
        if (err_out) *err_out = "aligned_alloc failed for header";
        close();
        return false;
    }
    const bool hdr_ok = pread_all_direct(fd_, hdr_buf, CABP_ALIGN, 0, err_out);
    if (hdr_ok) {
        std::memcpy(&hdr_, hdr_buf, sizeof(CabpHeader));
    }
    std::free(hdr_buf);
    if (!hdr_ok) {
        close();
        return false;
    }
    if (!hdr_.validate()) {
        if (err_out) *err_out = "Invalid CABP v1 header";
        close();
        return false;
    }
    if (static_cast<uint64_t>(st.st_size) < hdr_.total_file_bytes) {
        if (err_out) *err_out = "CABP file truncated compared to header.total_file_bytes";
        close();
        return false;
    }

    layout_ = CabpExpertLayout::compute(hdr_.n_embd, hdr_.n_ff);

    // Read 4 KiB aligned metadata table (logical_to_disk + error_profile) via O_DIRECT.
    const size_t meta_bytes = static_cast<size_t>(hdr_.base_section_offset - hdr_.meta_offset);
    void* meta_buf = std::aligned_alloc(CABP_ALIGN, meta_bytes);
    if (!meta_buf) {
        if (err_out) *err_out = "aligned_alloc failed for metadata";
        close();
        return false;
    }
    const bool meta_ok = pread_all_direct(fd_, meta_buf, meta_bytes, hdr_.meta_offset, err_out);
    if (!meta_ok) {
        std::free(meta_buf);
        close();
        return false;
    }

    const size_t total_experts = static_cast<size_t>(hdr_.n_layer) * hdr_.n_expert;
    logical_to_disk_.resize(total_experts);
    error_profile_.resize(total_experts * 4u);

    const uint8_t* mp = static_cast<const uint8_t*>(meta_buf);
    std::memcpy(logical_to_disk_.data(), mp, total_experts * sizeof(int32_t));
    std::memcpy(
        error_profile_.data(),
        mp + (hdr_.error_profile_offset - hdr_.meta_offset),
        total_experts * 4u * sizeof(float)
    );
    std::free(meta_buf);

    for (size_t il = 0; il < hdr_.n_layer; ++il) {
        for (size_t e = 0; e < hdr_.n_expert; ++e) {
            const int32_t d = logical_to_disk_[il * hdr_.n_expert + e];
            if (d < 0 || static_cast<uint32_t>(d) >= hdr_.n_expert) {
                if (err_out) *err_out = "Invalid logical_to_disk permutation entry";
                close();
                return false;
            }
        }
    }

    // Partition cache budget strictly between Pool A (Base) and Pool B (Suffix P3/P4).
    if (budget_bytes < hdr_.base_bytes) {
        if (err_out) *err_out = "Cache budget smaller than a single Base frame";
        close();
        return false;
    }
    if (base_pool_fraction < 0.05f) base_pool_fraction = 0.05f;
    if (base_pool_fraction > 1.0f)  base_pool_fraction = 1.0f;

    n_base_frames_ = static_cast<size_t>(static_cast<double>(budget_bytes) * static_cast<double>(base_pool_fraction)) / static_cast<size_t>(hdr_.base_bytes);
    if (n_base_frames_ == 0) n_base_frames_ = 1;
    uint64_t pool_a_bytes = static_cast<uint64_t>(n_base_frames_) * hdr_.base_bytes;
    uint64_t rem_bytes    = (budget_bytes > pool_a_bytes) ? (budget_bytes - pool_a_bytes) : 0u;
    n_suf_frames_ = static_cast<size_t>(rem_bytes / hdr_.plane_bytes);
    uint64_t pool_b_bytes = static_cast<uint64_t>(n_suf_frames_) * hdr_.plane_bytes;

    // Allocate 4 KiB-aligned slabs strictly within budget_bytes.
    base_pool_ = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, static_cast<size_t>(pool_a_bytes)));
    if (!base_pool_) {
        if (err_out) *err_out = "aligned_alloc failed for Pool A (base_pool)";
        close();
        return false;
    }
    if (pool_b_bytes > 0) {
        suf_pool_ = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, static_cast<size_t>(pool_b_bytes)));
        if (!suf_pool_) {
            if (err_out) *err_out = "aligned_alloc failed for Pool B (suffix_pool)";
            close();
            return false;
        }
    }

    // Initialize io_uring ring (queue depth 128).
    ring_ = new io_uring{};
    const int rc = io_uring_queue_init(RING_DEPTH, ring_, 0);
    if (rc < 0) {
        if (err_out) *err_out = std::string("io_uring_queue_init failed: ") + std::strerror(-rc);
        close();
        return false;
    }
    ring_initialized_ = true;

    // Initialize slab tables and free lists.
    slots_.assign(total_experts, ExpertSlot{});
    base_owner_.assign(n_base_frames_, -1);
    suf_owner_.assign(n_suf_frames_, SufFrameMeta{});

    free_base_.reserve(n_base_frames_);
    for (int32_t i = static_cast<int32_t>(n_base_frames_) - 1; i >= 0; --i) {
        free_base_.push_back(i);
    }
    free_suf_.reserve(n_suf_frames_);
    for (int32_t i = static_cast<int32_t>(n_suf_frames_) - 1; i >= 0; --i) {
        free_suf_.push_back(i);
    }

    ioreq_pool_.assign(RING_DEPTH, IoReq{});
    free_ioreqs_.reserve(RING_DEPTH);
    for (uint32_t i = RING_DEPTH; i > 0; --i) {
        free_ioreqs_.push_back(i - 1u);
    }
    inflight_sqes_ = 0;
    step_counter_  = 0;

    stats_ = BispecCacheStats{};
    stats_.pool_a_bytes   = pool_a_bytes;
    stats_.pool_b_bytes   = pool_b_bytes;
    stats_.rss_slab_bytes = pool_a_bytes + pool_b_bytes;
    stats_.n_base_frames  = n_base_frames_;
    stats_.n_suf_frames   = n_suf_frames_;
    return true;
}

uint8_t BispecCache::compute_ready_depth(const ExpertSlot& s) {
    if (s.base_frame < 0 || (s.io_inflight & IO_BIT_BASE)) return 0;
    if (s.p3_frame   < 0 || (s.io_inflight & IO_BIT_P3))   return 2;
    if (s.p4_frame   < 0 || (s.io_inflight & IO_BIT_P4))   return 3;
    return 4;
}

uint8_t BispecCache::resident_depth(uint32_t il, uint32_t logical_e) const {
    return slots_[flat_index(il, logical_e)].resident_depth;
}

bool BispecCache::has_base_frame(uint32_t il, uint32_t logical_e) const {
    return slots_[flat_index(il, logical_e)].base_frame >= 0;
}

float BispecCache::eviction_score(const ExpertSlot& s, uint64_t now) const {
    const double dt = (now >= s.last_use) ? static_cast<double>(now - s.last_use) : 0.0;
    const float decay = (dt > 8192.0) ? 0.0f : std::exp2(-static_cast<float>(dt) / CRF_HALF_LIFE);
    const float decayed_crf = s.crf * decay;
    const float age = static_cast<float>(dt) + 1.0f;
    return decayed_crf / age;
}

void BispecCache::touch_crf(ExpertSlot& s, float gate_weight) {
    const double dt = (step_counter_ >= s.last_use) ? static_cast<double>(step_counter_ - s.last_use) : 0.0;
    const float decay = (dt > 8192.0) ? 0.0f : std::exp2(-static_cast<float>(dt) / CRF_HALF_LIFE);
    s.crf = s.crf * decay + (0.5f + 2.0f * gate_weight);
    s.last_use = step_counter_;
}

void BispecCache::release_suffix_frame(int32_t frame, uint8_t kind, bool count_eviction) {
    SufFrameMeta& fm = suf_owner_[static_cast<size_t>(frame)];
    if (fm.flat_idx >= 0) {
        ExpertSlot& s = slots_[static_cast<size_t>(fm.flat_idx)];
        if (kind == 4) {
            s.p4_frame = -1;
            if (count_eviction) stats_.evicted_p4++;
        } else if (kind == 3) {
            s.p3_frame = -1;
            if (count_eviction) stats_.evicted_p3++;
        }
        s.resident_depth = compute_ready_depth(s);
    }
    fm.flat_idx = -1;
    fm.kind = 0;
    free_suf_.push_back(frame);
}

void BispecCache::release_base_frame(int32_t frame, bool count_eviction) {
    const int32_t fidx = base_owner_[static_cast<size_t>(frame)];
    if (fidx >= 0) {
        ExpertSlot& s = slots_[static_cast<size_t>(fidx)];
        // Cascade-release P4 then P3 to preserve prefix invariant (has_P4 => has_P3 => has_Base).
        if (s.p4_frame >= 0) {
            release_suffix_frame(s.p4_frame, 4, count_eviction);
        }
        if (s.p3_frame >= 0) {
            release_suffix_frame(s.p3_frame, 3, count_eviction);
        }
        s.base_frame = -1;
        s.resident_depth = 0;
        if (count_eviction) stats_.evicted_base++;
    }
    base_owner_[static_cast<size_t>(frame)] = -1;
    free_base_.push_back(frame);
}

int32_t BispecCache::alloc_suffix_frame() {
    if (!free_suf_.empty()) {
        const int32_t f = free_suf_.back();
        free_suf_.pop_back();
        return f;
    }

    // Suffix-First Gated-CRF eviction: ALWAYS evict lowest (crf/age) unpinned P4 before any P3!
    int32_t  best_p4 = -1;
    float    best_p4_score = 0.0f;
    uint64_t best_p4_lu = 0;

    int32_t  best_p3 = -1;
    float    best_p3_score = 0.0f;
    uint64_t best_p3_lu = 0;

    const uint64_t now = step_counter_;
    for (size_t i = 0; i < n_suf_frames_; ++i) {
        const SufFrameMeta& fm = suf_owner_[i];
        if (fm.kind == 0 || fm.flat_idx < 0) continue;
        const ExpertSlot& s = slots_[static_cast<size_t>(fm.flat_idx)];
        if (s.pinned > 0) continue;

        if (fm.kind == 4 && !(s.io_inflight & IO_BIT_P4)) {
            const float sc = eviction_score(s, now);
            if (best_p4 < 0 || sc < best_p4_score || (sc == best_p4_score && s.last_use < best_p4_lu)) {
                best_p4 = static_cast<int32_t>(i);
                best_p4_score = sc;
                best_p4_lu = s.last_use;
            }
        } else if (fm.kind == 3 && best_p4 < 0 && s.p4_frame < 0 && !(s.io_inflight & IO_BIT_P3)) {
            const float sc = eviction_score(s, now);
            if (best_p3 < 0 || sc < best_p3_score || (sc == best_p3_score && s.last_use < best_p3_lu)) {
                best_p3 = static_cast<int32_t>(i);
                best_p3_score = sc;
                best_p3_lu = s.last_use;
            }
        }
    }

    if (best_p4 >= 0) {
        release_suffix_frame(best_p4, 4, true);
        const int32_t f = free_suf_.back();
        free_suf_.pop_back();
        return f;
    }
    if (best_p3 >= 0) {
        release_suffix_frame(best_p3, 3, true);
        const int32_t f = free_suf_.back();
        free_suf_.pop_back();
        return f;
    }
    return -1;
}

int32_t BispecCache::alloc_base_frame() {
    if (!free_base_.empty()) {
        const int32_t f = free_base_.back();
        free_base_.pop_back();
        return f;
    }

    int32_t  best = -1;
    float    best_score = 0.0f;
    uint64_t best_lu = 0;

    const uint64_t now = step_counter_;
    for (size_t i = 0; i < n_base_frames_; ++i) {
        const int32_t fidx = base_owner_[i];
        if (fidx < 0) continue;
        const ExpertSlot& s = slots_[static_cast<size_t>(fidx)];
        if (s.pinned > 0 || s.io_inflight != 0) continue;
        const float sc = eviction_score(s, now);
        if (best < 0 || sc < best_score || (sc == best_score && s.last_use < best_lu)) {
            best = static_cast<int32_t>(i);
            best_score = sc;
            best_lu = s.last_use;
        }
    }

    if (best >= 0) {
        release_base_frame(best, true);
        const int32_t f = free_base_.back();
        free_base_.pop_back();
        return f;
    }
    return -1;
}

BispecCache::IoReq* BispecCache::alloc_ioreq() {
    if (free_ioreqs_.empty()) return nullptr;
    const uint32_t idx = free_ioreqs_.back();
    free_ioreqs_.pop_back();
    IoReq* r = &ioreq_pool_[idx];
    *r = IoReq{};
    r->active = true;
    return r;
}

void BispecCache::free_ioreq(IoReq* req) {
    const uint32_t idx = static_cast<uint32_t>(req - ioreq_pool_.data());
    req->active = false;
    free_ioreqs_.push_back(idx);
}

bool BispecCache::prepare_expert_io(
    uint32_t il,
    uint32_t logical_e,
    uint8_t target_depth,
    std::vector<IoReq*>& out_reqs,
    bool& out_was_base_hit,
    std::string* err_out
) {
    const uint32_t fidx = flat_index(il, logical_e);
    ExpertSlot& s = slots_[fidx];
    const uint32_t disk_e = static_cast<uint32_t>(logical_to_disk_[fidx]);

    // Clamp target_depth to what Pool B can physically hold.
    uint8_t eff_target = std::max<uint8_t>(2, std::min<uint8_t>(4, target_depth));
    if (n_suf_frames_ < 2 && eff_target == 4) eff_target = (n_suf_frames_ >= 1) ? 3 : 2;
    if (n_suf_frames_ < 1 && eff_target >= 3) eff_target = 2;

    out_was_base_hit = (s.base_frame >= 0 && !(s.io_inflight & IO_BIT_BASE));

    const bool need_base = (s.base_frame < 0);
    const bool need_p3   = (eff_target >= 3) && (s.p3_frame < 0);
    const bool need_p4   = (eff_target >= 4) && (s.p4_frame < 0);

    const size_t sqes_needed = (need_base ? 1u : 0u) + ((need_p3 || need_p4) ? 1u : 0u);
    if (sqes_needed == 0) return true;

    if (free_ioreqs_.size() < sqes_needed) {
        if (err_out) *err_out = "No free IoReq slots available";
        return false;
    }

    // Reserve Pool A frame if Base is absent.
    int32_t newly_alloc_base = -1;
    IoReq*  newly_alloc_base_req = nullptr;
    if (need_base) {
        const int32_t bf = alloc_base_frame();
        if (bf < 0) {
            if (err_out) *err_out = "No evictable Base frame available";
            return false;
        }
        s.base_frame = bf;
        base_owner_[static_cast<size_t>(bf)] = static_cast<int32_t>(fidx);
        s.io_inflight |= IO_BIT_BASE;
        newly_alloc_base = bf;

        IoReq* r = alloc_ioreq();
        r->flat_idx       = fidx;
        r->io_mask        = IO_BIT_BASE;
        r->iov_cnt        = 1;
        r->file_offset    = hdr_.base_file_offset(il, disk_e);
        r->expected_bytes = hdr_.base_bytes;
        r->iov[0].iov_base = base_pool_ + static_cast<size_t>(bf) * hdr_.base_bytes;
        r->iov[0].iov_len  = static_cast<size_t>(hdr_.base_bytes);
        s.pinned++;
        newly_alloc_base_req = r;
        out_reqs.push_back(r);
    }

    auto rollback_base = [&]() {
        if (newly_alloc_base >= 0) {
            out_reqs.pop_back();
            if (s.pinned > 0) s.pinned--;
            s.io_inflight &= ~IO_BIT_BASE;
            free_ioreq(newly_alloc_base_req);
            release_base_frame(newly_alloc_base, false);
        }
    };

    // Reserve Pool B frame(s) if P3 and/or P4 are absent.
    // Guard self P3 while allocating P4 (and guard Base while allocating P3).
    if (need_p3 || need_p4) {
        s.pinned++;
        int32_t f3 = -1;
        int32_t f4 = -1;
        if (need_p3) {
            f3 = alloc_suffix_frame();
            if (f3 < 0) {
                s.pinned--;
                rollback_base();
                if (err_out) *err_out = "No evictable Suffix frame available for P3";
                return false;
            }
            s.p3_frame = f3;
            suf_owner_[static_cast<size_t>(f3)] = {static_cast<int32_t>(fidx), 3};
            s.io_inflight |= IO_BIT_P3;
        }
        if (need_p4) {
            f4 = alloc_suffix_frame();
            if (f4 < 0) {
                if (need_p3 && f3 >= 0) {
                    s.io_inflight &= ~IO_BIT_P3;
                    release_suffix_frame(f3, 3, false);
                }
                s.pinned--;
                rollback_base();
                if (err_out) *err_out = "No evictable Suffix frame available for P4";
                return false;
            }
            s.p4_frame = f4;
            suf_owner_[static_cast<size_t>(f4)] = {static_cast<int32_t>(fidx), 4};
            s.io_inflight |= IO_BIT_P4;
        }
        s.pinned--;

        IoReq* r = alloc_ioreq();
        r->flat_idx = fidx;
        if (need_p3 && need_p4) {
            // ONE contiguous 768 KiB O_DIRECT scatter-gather io_uring_prep_readv directly into two Pool B frames!
            r->io_mask         = IO_BIT_P3 | IO_BIT_P4;
            r->iov_cnt         = 2;
            r->file_offset     = hdr_.p3_file_offset(il, disk_e);
            r->expected_bytes  = 2u * hdr_.plane_bytes;
            r->iov[0].iov_base = suf_pool_ + static_cast<size_t>(f3) * hdr_.plane_bytes;
            r->iov[0].iov_len  = static_cast<size_t>(hdr_.plane_bytes);
            r->iov[1].iov_base = suf_pool_ + static_cast<size_t>(f4) * hdr_.plane_bytes;
            r->iov[1].iov_len  = static_cast<size_t>(hdr_.plane_bytes);
            stats_.readv_coalesced++;
        } else if (need_p3) {
            r->io_mask         = IO_BIT_P3;
            r->iov_cnt         = 1;
            r->file_offset     = hdr_.p3_file_offset(il, disk_e);
            r->expected_bytes  = hdr_.plane_bytes;
            r->iov[0].iov_base = suf_pool_ + static_cast<size_t>(f3) * hdr_.plane_bytes;
            r->iov[0].iov_len  = static_cast<size_t>(hdr_.plane_bytes);
        } else {
            r->io_mask         = IO_BIT_P4;
            r->iov_cnt         = 1;
            r->file_offset     = hdr_.p4_file_offset(il, disk_e);
            r->expected_bytes  = hdr_.plane_bytes;
            r->iov[0].iov_base = suf_pool_ + static_cast<size_t>(f4) * hdr_.plane_bytes;
            r->iov[0].iov_len  = static_cast<size_t>(hdr_.plane_bytes);
        }
        s.pinned++;
        out_reqs.push_back(r);
    }

    s.resident_depth = compute_ready_depth(s);
    return true;
}

bool BispecCache::submit_ioreqs(std::vector<IoReq*>& reqs, std::string* err_out) {
    if (reqs.empty()) return true;

    // Sort by file offset ascending for NVMe elevator friendliness.
    std::sort(reqs.begin(), reqs.end(), [](const IoReq* a, const IoReq* b) {
        return a->file_offset < b->file_offset;
    });

    for (IoReq* r : reqs) {
        io_uring_sqe* sqe = io_uring_get_sqe(ring_);
        if (!sqe) {
            const int sr = io_uring_submit(ring_);
            if (sr < 0) {
                if (err_out) *err_out = std::string("io_uring_submit failed: ") + std::strerror(-sr);
                return false;
            }
            sqe = io_uring_get_sqe(ring_);
            if (!sqe) {
                if (err_out) *err_out = "io_uring_get_sqe returned null after submit";
                return false;
            }
        }
        if (r->iov_cnt == 2) {
            io_uring_prep_readv(sqe, fd_, r->iov, 2, r->file_offset);
        } else {
            io_uring_prep_read(sqe, fd_, r->iov[0].iov_base, r->iov[0].iov_len, r->file_offset);
        }
        io_uring_sqe_set_data(sqe, r);
        inflight_sqes_++;
    }

    const int rc = io_uring_submit(ring_);
    if (rc < 0) {
        if (err_out) *err_out = std::string("io_uring_submit failed: ") + std::strerror(-rc);
        return false;
    }
    return true;
}

bool BispecCache::reap_cqes(bool wait_for_one, std::string* err_out) {
    if (inflight_sqes_ == 0) return true;

    io_uring_cqe* cqes[64];
    unsigned count = 0;

    if (wait_for_one) {
        io_uring_cqe* first = nullptr;
        int rc = 0;
        do {
            rc = io_uring_wait_cqe(ring_, &first);
        } while (rc == -EINTR);
        if (rc < 0) {
            if (err_out) *err_out = std::string("io_uring_wait_cqe failed: ") + std::strerror(-rc);
            return false;
        }
        count = io_uring_peek_batch_cqe(ring_, cqes, 64);
        if (count == 0) {
            cqes[0] = first;
            count = 1;
        }
    } else {
        count = io_uring_peek_batch_cqe(ring_, cqes, 64);
    }

    std::vector<IoReq*> resubmit;
    bool ok = true;

    for (unsigned i = 0; i < count; ++i) {
        io_uring_cqe* cqe = cqes[i];
        IoReq* r = static_cast<IoReq*>(io_uring_cqe_get_data(cqe));
        const int32_t res = cqe->res;
        inflight_sqes_--;

        if (!r) continue;

        if (res == -EAGAIN || res == -EINTR) {
            resubmit.push_back(r);
            continue;
        }
        if (res < 0) {
            if (err_out) *err_out = std::string("io_uring O_DIRECT read error: ") + std::strerror(-res);
            ExpertSlot& s = slots_[r->flat_idx];
            s.io_inflight &= ~r->io_mask;
            if ((r->io_mask & IO_BIT_P4) && s.p4_frame >= 0 && !(s.io_inflight & IO_BIT_P4)) {
                release_suffix_frame(s.p4_frame, 4, false);
            }
            if ((r->io_mask & IO_BIT_P3) && s.p3_frame >= 0 && !(s.io_inflight & IO_BIT_P3) && s.p4_frame < 0) {
                release_suffix_frame(s.p3_frame, 3, false);
            }
            if ((r->io_mask & IO_BIT_BASE) && s.base_frame >= 0 && s.io_inflight == 0) {
                release_base_frame(s.base_frame, false);
            }
            s.resident_depth = compute_ready_depth(s);
            if (s.pinned > 0) s.pinned--;
            free_ioreq(r);
            ok = false;
            continue;
        }

        const uint64_t got = static_cast<uint64_t>(res);
        r->completed_bytes += got;
        stats_.ssd_bytes_read += got;

        if (r->completed_bytes < r->expected_bytes) {
            if (got == 0) {
                if (err_out) *err_out = "io_uring O_DIRECT read hit unexpected EOF";
                ExpertSlot& s = slots_[r->flat_idx];
                s.io_inflight &= ~r->io_mask;
                if ((r->io_mask & IO_BIT_P4) && s.p4_frame >= 0 && !(s.io_inflight & IO_BIT_P4)) {
                    release_suffix_frame(s.p4_frame, 4, false);
                }
                if ((r->io_mask & IO_BIT_P3) && s.p3_frame >= 0 && !(s.io_inflight & IO_BIT_P3) && s.p4_frame < 0) {
                    release_suffix_frame(s.p3_frame, 3, false);
                }
                if ((r->io_mask & IO_BIT_BASE) && s.base_frame >= 0 && s.io_inflight == 0) {
                    release_base_frame(s.base_frame, false);
                }
                s.resident_depth = compute_ready_depth(s);
                if (s.pinned > 0) s.pinned--;
                free_ioreq(r);
                ok = false;
                continue;
            }
            // Advance offset and iovec for partial read resubmission.
            r->file_offset += got;
            size_t rem = static_cast<size_t>(got);
            while (rem > 0 && r->iov_cnt > 0) {
                if (rem >= r->iov[0].iov_len) {
                    rem -= r->iov[0].iov_len;
                    r->iov[0] = r->iov[1];
                    r->iov_cnt--;
                } else {
                    r->iov[0].iov_base = static_cast<uint8_t*>(r->iov[0].iov_base) + rem;
                    r->iov[0].iov_len -= rem;
                    rem = 0;
                }
            }
            resubmit.push_back(r);
            continue;
        }

        // Complete! Clear in-flight bits, promote resident_depth, drop IoReq pin.
        ExpertSlot& s = slots_[r->flat_idx];
        s.io_inflight &= ~r->io_mask;
        s.resident_depth = compute_ready_depth(s);
        if (s.pinned > 0) s.pinned--;
        free_ioreq(r);
    }

    io_uring_cq_advance(ring_, count);

    if (!resubmit.empty() && ok) {
        if (!submit_ioreqs(resubmit, err_out)) ok = false;
    }
    return ok;
}

bool BispecCache::wait_until_sqes_avail(size_t needed, std::string* err_out) {
    while (free_ioreqs_.size() < needed) {
        if (inflight_sqes_ == 0) {
            if (err_out) *err_out = "IoReq pool exhausted with zero inflight SQEs";
            return false;
        }
        if (!reap_cqes(true, err_out)) return false;
    }
    return true;
}

void BispecCache::poll_completions(bool wait_all) {
    std::string ignored;
    if (wait_all) {
        while (inflight_sqes_ > 0) {
            if (!reap_cqes(true, &ignored)) break;
        }
    } else {
        reap_cqes(false, &ignored);
    }
}

uint64_t BispecCache::predict_miss_bytes(
    uint32_t il,
    const int32_t* expert_ids,
    size_t n_ids,
    const uint8_t* target_depths
) const {
    if (n_ids == 0) return 0;

    // Deduplicate expert_ids and take maximum target depth per expert.
    std::unordered_map<int32_t, uint8_t> max_depth;
    max_depth.reserve(n_ids * 2u);
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        const uint8_t d = std::max<uint8_t>(2, std::min<uint8_t>(4, target_depths[i]));
        auto it = max_depth.find(e);
        if (it == max_depth.end()) {
            max_depth.emplace(e, d);
        } else if (d > it->second) {
            it->second = d;
        }
    }

    uint64_t total = 0;
    for (const auto& [e, d] : max_depth) {
        const ExpertSlot& s = slots_[flat_index(il, static_cast<uint32_t>(e))];
        if (s.base_frame < 0) total += hdr_.base_bytes;
        if (d >= 3 && s.p3_frame < 0) total += hdr_.plane_bytes;
        if (d >= 4 && s.p4_frame < 0) total += hdr_.plane_bytes;
    }
    return total;
}

void BispecCache::compute_survival_importance(
    int32_t n_tokens,
    int32_t n_used,
    const int32_t* selected_experts,
    const float*   gate_weights,
    const float*   survival_probs,
    std::vector<int32_t>& out_unique_experts,
    std::vector<float>&   out_importance,
    std::vector<float>*   out_gate_sum
) {
    out_unique_experts.clear();
    out_importance.clear();
    if (out_gate_sum) out_gate_sum->clear();

    std::unordered_map<int32_t, size_t> pos;
    pos.reserve(static_cast<size_t>(n_tokens * n_used) * 2u);

    for (int32_t j = 0; j < n_tokens; ++j) {
        const float p_j = survival_probs ? survival_probs[j] : 1.0f;
        for (int32_t k = 0; k < n_used; ++k) {
            const size_t idx = static_cast<size_t>(j) * n_used + k;
            const int32_t e  = selected_experts[idx];
            const float   g  = gate_weights[idx];
            const float   imp = p_j * g * g;
            auto it = pos.find(e);
            if (it == pos.end()) {
                pos.emplace(e, out_unique_experts.size());
                out_unique_experts.push_back(e);
                out_importance.push_back(imp);
                if (out_gate_sum) out_gate_sum->push_back(g);
            } else {
                out_importance[it->second] += imp;
                if (out_gate_sum) (*out_gate_sum)[it->second] += g;
            }
        }
    }
}

void BispecCache::allocate_bitplanes_survival(
    uint32_t il,
    const int32_t* expert_ids,
    const float*   importance,
    size_t         n_ids,
    uint64_t       io_byte_budget,
    uint8_t*       out_depths,
    uint8_t        min_depth,
    uint8_t        max_depth,
    const uint8_t* per_item_min_depth
) const {
    if (n_ids == 0) return;
    if (min_depth < 1) min_depth = 1;
    if (max_depth > 4) max_depth = 4;
    if (min_depth > max_depth) min_depth = max_depth;

    uint64_t used_bytes = 0;

    for (size_t i = 0; i < n_ids; ++i) {
        const ExpertSlot& s = slots_[flat_index(il, static_cast<uint32_t>(expert_ids[i]))];
        const uint8_t r = s.resident_depth;
        uint8_t item_min = per_item_min_depth ? per_item_min_depth[i] : min_depth;
        if (item_min < 1) item_min = 1;
        if (item_min > max_depth) item_min = max_depth;

        // Base is required even for min_depth 1 or 2.
        if (s.base_frame < 0) {
            used_bytes += hdr_.base_bytes;
        }
        // Start at max(item_min, resident_depth) clamped to max_depth (free precision upgrade!).
        uint8_t d = std::max<uint8_t>(item_min, std::min<uint8_t>(max_depth, r));
        if (item_min >= 3 && s.p3_frame < 0) used_bytes += hdr_.plane_bytes;
        if (item_min >= 4 && s.p4_frame < 0) used_bytes += hdr_.plane_bytes;
        // Also ensure physical Pool B ceiling.
        if (n_suf_frames_ < 2 && d == 4 && r < 4) d = (n_suf_frames_ >= 1) ? 3 : 2;
        if (n_suf_frames_ < 1 && d >= 3 && r < 3) d = 2;
        out_depths[i] = d;
    }

    // Greedy marginal-gain upgrades: 1->2 is free once Base is loaded; 2->3 and 3->4 cost plane_bytes if non-resident.
    while (true) {
        size_t   best_i    = n_ids;
        float    best_gain = -1.0f;
        uint64_t best_cost = 0;

        for (size_t i = 0; i < n_ids; ++i) {
            const uint8_t cur = out_depths[i];
            if (cur >= max_depth) continue;
            const uint8_t nxt = static_cast<uint8_t>(cur + 1);

            const ExpertSlot& s = slots_[flat_index(il, static_cast<uint32_t>(expert_ids[i]))];
            uint64_t cost = 0;
            if (nxt >= 3) {
                const bool present = (nxt == 3) ? (s.p3_frame >= 0) : (s.p4_frame >= 0);
                if (!present) {
                    if (nxt == 4 && n_suf_frames_ < 2) continue;
                    if (nxt == 3 && n_suf_frames_ < 1) continue;
                    cost = hdr_.plane_bytes;
                }
            }

            if (cost > 0 && used_bytes + cost > io_byte_budget) continue;

            const float* ep = error_profile(il, static_cast<uint32_t>(expert_ids[i]));
            const float e_cur = ep[cur - 1];
            const float e_nxt = ep[nxt - 1];
            const float delta_mse = std::max(0.0f, e_cur * e_cur - e_nxt * e_nxt);
            // Always prioritize zero-cost upgrades (already resident in Pool A/B).
            const float gain = (cost == 0) ? (1e30f + delta_mse) : (importance[i] * delta_mse);

            if (best_i == n_ids || gain > best_gain) {
                best_i    = i;
                best_gain = gain;
                best_cost = cost;
            }
        }

        if (best_i == n_ids) break;
        out_depths[best_i]++;
        used_bytes += best_cost;
    }
}

size_t BispecCache::prefetch_layer_async(
    uint32_t il,
    const int32_t* expert_ids,
    size_t n_ids,
    const uint8_t* target_depths
) {
    if (n_ids == 0 || !ring_initialized_) return 0;

    std::string ignored;
    reap_cqes(false, &ignored);

    exec_to_submit_.clear();
    if (exec_to_submit_.capacity() < n_ids * 2u) {
        exec_to_submit_.reserve(n_ids * 2u);
    }
    size_t prefetched = 0;

    for (size_t i = 0; i < n_ids; ++i) {
        const uint32_t e = static_cast<uint32_t>(expert_ids[i]);
        const uint8_t td = std::max<uint8_t>(2, std::min<uint8_t>(4, target_depths[i]));
        const uint32_t fidx = flat_index(il, e);
        const ExpertSlot& s = slots_[fidx];

        // Skip experts already satisfying td (resident or already in flight).
        const bool has_base = (s.base_frame >= 0);
        const bool has_p3   = (td < 3) || (s.p3_frame >= 0);
        const bool has_p4   = (td < 4) || (s.p4_frame >= 0);
        if (has_base && has_p3 && has_p4) continue;

        const size_t need_sqes = (!has_base ? 1u : 0u) + ((!has_p3 || !has_p4) ? 1u : 0u);
        if (free_ioreqs_.size() < need_sqes) break;

        bool was_base_hit = false;
        const size_t prev_sz = exec_to_submit_.size();
        if (!prepare_expert_io(il, e, td, exec_to_submit_, was_base_hit, &ignored)) {
            break;
        }
        if (exec_to_submit_.size() > prev_sz) {
            prefetched++;
            stats_.prefetched_experts++;
        }
    }

    if (!exec_to_submit_.empty()) {
        if (!submit_ioreqs(exec_to_submit_, &ignored)) {
            // Roll back unsubmitted IoReqs and unpopulated frames so no slot remains pinned forever.
            for (IoReq* r : exec_to_submit_) {
                ExpertSlot& s = slots_[r->flat_idx];
                s.io_inflight &= ~r->io_mask;
                if ((r->io_mask & IO_BIT_P4) && s.p4_frame >= 0 && !(s.io_inflight & IO_BIT_P4)) {
                    release_suffix_frame(s.p4_frame, 4, false);
                }
                if ((r->io_mask & IO_BIT_P3) && s.p3_frame >= 0 && !(s.io_inflight & IO_BIT_P3) && s.p4_frame < 0) {
                    release_suffix_frame(s.p3_frame, 3, false);
                }
                if ((r->io_mask & IO_BIT_BASE) && s.base_frame >= 0 && s.io_inflight == 0) {
                    release_base_frame(s.base_frame, false);
                }
                s.resident_depth = compute_ready_depth(s);
                if (s.pinned > 0) s.pinned--;
                free_ioreq(r);
            }
            stats_.prefetched_experts -= prefetched;
            prefetched = 0;
        }
    }
    return prefetched;
}

bool BispecCache::execute_layer_overlapped(
    uint32_t il,
    const BispecExpertRequest* requests,
    size_t n_requests,
    const BispecComputeCallback& compute_cb,
    bool allow_opportunistic_upgrade,
    uint64_t token_step_inc,
    std::string* err_out
) {
    if (n_requests == 0) {
        if (token_step_inc > 0) step_counter_ += token_step_inc;
        return true;
    }

    // Reap any completed background prefetches non-blockingly first.
    if (!reap_cqes(false, err_out)) return false;

    step_counter_ += token_step_inc;

    // Update Gated-CRF scores for all requested experts immediately (reusing member buffers).
    exec_items_.resize(n_requests);
    for (size_t i = 0; i < n_requests; ++i) {
        ExecItem& it = exec_items_[i];
        it.req = requests[i];
        it.flat_idx = flat_index(il, static_cast<uint32_t>(it.req.expert_id));
        uint8_t d = std::max<uint8_t>(1, std::min<uint8_t>(4, it.req.req_depth));
        if (n_suf_frames_ < 2 && d == 4) d = (n_suf_frames_ >= 1) ? 3 : 2;
        if (n_suf_frames_ < 1 && d >= 3) d = 2;
        it.eff_req_depth = d;
        it.classified = false;
        it.done = false;
        touch_crf(slots_[it.flat_idx], it.req.gate_weight);
    }

    auto exec_and_unpin = [&](ExecItem& it) {
        ExpertSlot& s = slots_[it.flat_idx];
        const uint8_t rd = s.resident_depth;
        const uint8_t exec_d = allow_opportunistic_upgrade
            ? std::max<uint8_t>(it.eff_req_depth, rd)
            : it.eff_req_depth;

        const uint8_t* bp = base_pool_ + static_cast<size_t>(s.base_frame) * hdr_.base_bytes;
        const uint8_t* p3 = (exec_d >= 3 && s.p3_frame >= 0)
            ? (suf_pool_ + static_cast<size_t>(s.p3_frame) * hdr_.plane_bytes)
            : nullptr;
        const uint8_t* p4 = (exec_d >= 4 && s.p4_frame >= 0)
            ? (suf_pool_ + static_cast<size_t>(s.p4_frame) * hdr_.plane_bytes)
            : nullptr;

        const bool had_io_inflight = (inflight_sqes_ > 0);
        const auto t0 = SteadyClock::now();
        compute_cb(it.req.expert_id, exec_d, bp, p3, p4, it.req.user_idx);
        const auto t1 = SteadyClock::now();
        const double ms = elapsed_ms(t0, t1);
        stats_.compute_ms += ms;
        if (had_io_inflight) stats_.overlap_ms += ms;

        if (s.pinned > 0) s.pinned--;
        it.done = true;
    };

    size_t remaining = n_requests;
    while (remaining > 0) {
        exec_ready_.clear();
        exec_need_io_.clear();
        if (exec_ready_.capacity() < remaining) exec_ready_.reserve(remaining);
        if (exec_need_io_.capacity() < remaining) exec_need_io_.reserve(remaining);

        for (size_t i = 0; i < n_requests; ++i) {
            if (exec_items_[i].done) continue;
            ExpertSlot& s = slots_[exec_items_[i].flat_idx];
            if (s.resident_depth >= exec_items_[i].eff_req_depth) {
                if (!exec_items_[i].classified) {
                    if (exec_items_[i].eff_req_depth <= 2) stats_.hits_base++;
                    else stats_.hits_full++;
                    if (allow_opportunistic_upgrade && s.resident_depth > exec_items_[i].eff_req_depth) {
                        stats_.hits_opportunistic++;
                    }
                    exec_items_[i].classified = true;
                }
                s.pinned++; // protect from eviction during this sub-batch
                exec_ready_.push_back(i);
            } else {
                exec_need_io_.push_back(i);
            }
        }

        // Admit as many need_io experts as fit in unpinned frames and free IoReq slots.
        exec_admitted_.clear();
        exec_to_submit_.clear();
        if (exec_admitted_.capacity() < exec_need_io_.size()) exec_admitted_.reserve(exec_need_io_.size());
        if (exec_to_submit_.capacity() < exec_need_io_.size() * 2u) exec_to_submit_.reserve(exec_need_io_.size() * 2u);

        for (size_t idx : exec_need_io_) {
            ExecItem& it = exec_items_[idx];
            ExpertSlot& s = slots_[it.flat_idx];

            // Check if a background prefetch already covers everything we need (just wait for it).
            const bool need_base = (s.base_frame < 0);
            const bool need_p3   = (it.eff_req_depth >= 3) && (s.p3_frame < 0);
            const bool need_p4   = (it.eff_req_depth >= 4) && (s.p4_frame < 0);
            const size_t sqes_needed = (need_base ? 1u : 0u) + ((need_p3 || need_p4) ? 1u : 0u);

            if (sqes_needed > free_ioreqs_.size()) {
                // If nothing is admitted yet and ready_now is empty, wait for free IoReq slots.
                if (exec_admitted_.empty() && exec_ready_.empty()) {
                    if (!wait_until_sqes_avail(sqes_needed, err_out)) {
                        for (size_t ridx : exec_ready_) slots_[exec_items_[ridx].flat_idx].pinned--;
                        for (size_t aidx : exec_admitted_) slots_[exec_items_[aidx].flat_idx].pinned--;
                        return false;
                    }
                } else {
                    break;
                }
            }

            // Pin before reserving frames so earlier allocations in this batch are never evicted.
            s.pinned++;
            const bool base_already_resident = (s.base_frame >= 0 && !(s.io_inflight & IO_BIT_BASE));

            std::string alloc_err;
            bool was_base_hit = false;
            if (!prepare_expert_io(il, static_cast<uint32_t>(it.req.expert_id), it.eff_req_depth, exec_to_submit_, was_base_hit, &alloc_err)) {
                s.pinned--;
                // Sub-batch full (or frames pinned by ready_now / prefetches): execute current sub-batch first!
                if (exec_admitted_.empty() && exec_ready_.empty() && inflight_sqes_ == 0) {
                    if (err_out) *err_out = alloc_err;
                    return false;
                }
                break;
            }

            if (!it.classified) {
                if (base_already_resident) stats_.suffix_upgrades++;
                else stats_.full_misses++;
                it.classified = true;
            }
            exec_admitted_.push_back(idx);
        }

        // Submit ALL admitted I/O requests in ONE sorted io_uring_submit() batch!
        if (!exec_to_submit_.empty()) {
            if (!submit_ioreqs(exec_to_submit_, err_out)) {
                for (size_t ridx : exec_ready_) slots_[exec_items_[ridx].flat_idx].pinned--;
                for (size_t aidx : exec_admitted_) slots_[exec_items_[aidx].flat_idx].pinned--;
                return false;
            }
        }

        // OVERLAP: Execute ALL ready_now experts IMMEDIATELY while io_uring reads need_io!
        for (size_t ridx : exec_ready_) {
            exec_and_unpin(exec_items_[ridx]);
            remaining--;
        }

        // Stream CQEs and execute each admitted_io expert the instant its needed segments land!
        size_t pending_io = exec_admitted_.size();
        while (pending_io > 0) {
            // Execute any admitted expert that became ready during previous reap or compute!
            bool made_progress = false;
            for (size_t& aidx : exec_admitted_) {
                if (aidx == SIZE_MAX) continue;
                ExecItem& it = exec_items_[aidx];
                if (slots_[it.flat_idx].resident_depth >= it.eff_req_depth) {
                    exec_and_unpin(it);
                    aidx = SIZE_MAX;
                    pending_io--;
                    remaining--;
                    made_progress = true;
                }
            }
            if (pending_io == 0) break;

            // Non-blocking peek first if we made compute progress; otherwise wait for next CQE.
            if (made_progress) {
                if (!reap_cqes(false, err_out)) return false;
            } else {
                const auto tw0 = SteadyClock::now();
                const bool ok = reap_cqes(true, err_out);
                const auto tw1 = SteadyClock::now();
                stats_.io_wait_ms += elapsed_ms(tw0, tw1);
                if (!ok) return false;
            }
        }

        // If nothing ran (e.g. frames pinned by background prefetch), wait for a CQE and retry!
        if (exec_ready_.empty() && exec_admitted_.empty() && remaining > 0) {
            if (inflight_sqes_ == 0) {
                if (err_out) *err_out = "Stalled in execute_layer_overlapped with no inflight I/O";
                return false;
            }
            const auto tw0 = SteadyClock::now();
            const bool ok = reap_cqes(true, err_out);
            const auto tw1 = SteadyClock::now();
            stats_.io_wait_ms += elapsed_ms(tw0, tw1);
            if (!ok) return false;
        }
    }

    return true;
}

bool BispecCache::check_invariants(std::string* err_out) const {
    auto fail = [&](const std::string& msg) {
        if (err_out) *err_out = msg;
        return false;
    };

    // 1. Slab budget and free-list integrity for Pool A.
    std::vector<uint8_t> base_free_seen(n_base_frames_, 0);
    for (int32_t f : free_base_) {
        if (f < 0 || static_cast<size_t>(f) >= n_base_frames_) return fail("free_base_ index out of bounds");
        if (base_free_seen[static_cast<size_t>(f)]) return fail("duplicate frame in free_base_");
        if (base_owner_[static_cast<size_t>(f)] != -1) return fail("free_base_ frame still has owner");
        base_free_seen[static_cast<size_t>(f)] = 1;
    }

    size_t res_base_cnt = 0;
    for (size_t i = 0; i < n_base_frames_; ++i) {
        if (base_owner_[i] >= 0) {
            res_base_cnt++;
            if (base_free_seen[i]) return fail("owned base frame is also in free_base_");
            const ExpertSlot& s = slots_[static_cast<size_t>(base_owner_[i])];
            if (s.base_frame != static_cast<int32_t>(i)) return fail("base_owner_/slot.base_frame mismatch");
        } else if (!base_free_seen[i]) {
            return fail("leaked base frame (unowned and not in free_base_)");
        }
    }
    if (free_base_.size() + res_base_cnt != n_base_frames_) return fail("Pool A frame count mismatch");

    // 2. Free-list integrity for Pool B.
    std::vector<uint8_t> suf_free_seen(n_suf_frames_, 0);
    for (int32_t f : free_suf_) {
        if (f < 0 || static_cast<size_t>(f) >= n_suf_frames_) return fail("free_suf_ index out of bounds");
        if (suf_free_seen[static_cast<size_t>(f)]) return fail("duplicate frame in free_suf_");
        if (suf_owner_[static_cast<size_t>(f)].kind != 0 || suf_owner_[static_cast<size_t>(f)].flat_idx != -1) {
            return fail("free_suf_ frame still marked owned");
        }
        suf_free_seen[static_cast<size_t>(f)] = 1;
    }

    size_t res_suf_cnt = 0;
    for (size_t i = 0; i < n_suf_frames_; ++i) {
        const SufFrameMeta& fm = suf_owner_[i];
        if (fm.kind != 0) {
            res_suf_cnt++;
            if (suf_free_seen[i]) return fail("owned suffix frame is also in free_suf_");
            if (fm.flat_idx < 0) return fail("owned suffix frame has negative flat_idx");
            const ExpertSlot& s = slots_[static_cast<size_t>(fm.flat_idx)];
            if (fm.kind == 3 && s.p3_frame != static_cast<int32_t>(i)) return fail("suf_owner_(P3)/slot.p3_frame mismatch");
            if (fm.kind == 4 && s.p4_frame != static_cast<int32_t>(i)) return fail("suf_owner_(P4)/slot.p4_frame mismatch");
            if (fm.kind != 3 && fm.kind != 4) return fail("invalid suffix frame kind");
        } else if (!suf_free_seen[i]) {
            return fail("leaked suffix frame (unowned and not in free_suf_)");
        }
    }
    if (free_suf_.size() + res_suf_cnt != n_suf_frames_) return fail("Pool B frame count mismatch");

    // 3. Per-expert prefix invariant (has_P4 => has_P3 => has_Base) and depth consistency.
    size_t slot_base_cnt = 0, slot_p3_cnt = 0, slot_p4_cnt = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
        const ExpertSlot& s = slots_[i];
        if (s.p4_frame >= 0 && s.p3_frame < 0) return fail("prefix invariant violated: P4 without P3");
        if (s.p3_frame >= 0 && s.base_frame < 0) return fail("prefix invariant violated: P3 without Base");
        if (s.resident_depth != compute_ready_depth(s)) return fail("resident_depth mismatch");

        if (s.base_frame >= 0) {
            slot_base_cnt++;
            if (base_owner_[static_cast<size_t>(s.base_frame)] != static_cast<int32_t>(i)) {
                return fail("slot.base_frame/base_owner_ mismatch");
            }
        }
        if (s.p3_frame >= 0) {
            slot_p3_cnt++;
            if (suf_owner_[static_cast<size_t>(s.p3_frame)].flat_idx != static_cast<int32_t>(i) ||
                suf_owner_[static_cast<size_t>(s.p3_frame)].kind != 3) {
                return fail("slot.p3_frame/suf_owner_ mismatch");
            }
        }
        if (s.p4_frame >= 0) {
            slot_p4_cnt++;
            if (suf_owner_[static_cast<size_t>(s.p4_frame)].flat_idx != static_cast<int32_t>(i) ||
                suf_owner_[static_cast<size_t>(s.p4_frame)].kind != 4) {
                return fail("slot.p4_frame/suf_owner_ mismatch");
            }
        }
    }

    if (slot_base_cnt != res_base_cnt) return fail("slot_base_cnt != res_base_cnt");
    if (slot_p3_cnt + slot_p4_cnt != res_suf_cnt) return fail("slot_p3_cnt + slot_p4_cnt != res_suf_cnt");
    return true;
}

} // namespace bispec
