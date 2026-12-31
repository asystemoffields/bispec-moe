#include "bispec_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <unordered_map>
#include <vector>

struct bispec_engine {
    bispec::BispecEngine impl;
};

namespace bispec {

namespace {

static void copy_err(const std::string& msg, char* err_buf, size_t err_buf_len) {
    if (!err_buf || err_buf_len == 0) return;
    std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
}

} // namespace

bool BispecEngine::init(const bispec_config_t& cfg, std::string* err_out) {
    if (!cfg.cabp_path || cfg.cabp_path[0] == '\0') {
        if (err_out) *err_out = "cabp_path is null or empty";
        return false;
    }

    const float frac = (cfg.base_pool_fraction > 0.0f) ? cfg.base_pool_fraction : 0.63f;
    if (!cache_.open(cfg.cabp_path, cfg.cache_budget_bytes, frac, err_out)) {
        return false;
    }

    num_threads_       = (cfg.num_threads > 0) ? cfg.num_threads : 4;
    allow_opp_upgrade_ = (cfg.allow_opportunistic_upgrade != 0);
    nta_hint_m1_       = (cfg.nta_hint_for_m1 != 0);

    const size_t max_tok = (cfg.max_batch_tokens > 0) ? static_cast<size_t>(cfg.max_batch_tokens) : 32u;
    const CabpHeader& h = cache_.header();
    scratch_.ensure(max_tok, h.n_embd, h.n_ff);
    ggml_expert_to_group_.assign(h.n_expert, -1);
    exact_tok0_ = false;
    return true;
}

bool BispecEngine::forward_layer(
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
    std::string* err_out,
    const uint8_t* explicit_depths_per_route
) {
    if (!cache_.is_open()) {
        if (err_out) *err_out = "BispecEngine is not initialized";
        return false;
    }
    const CabpHeader& h = cache_.header();
    if (il >= h.n_layer) {
        if (err_out) *err_out = "Layer index out of range";
        return false;
    }
    if (n_tokens <= 0 || n_used <= 0) {
        return true;
    }

    if (!accumulate_out) {
        std::memset(out, 0, static_cast<size_t>(n_tokens) * h.n_embd * sizeof(float));
    }

    // 1. Quantize layer input activations ONCE for all experts in this layer!
    scratch_.ensure(static_cast<size_t>(n_tokens), h.n_embd, h.n_ff);
    quantize_act_i8_g32(
        x, n_tokens, h.n_embd,
        scratch_.x_q.data(),
        scratch_.x_scale.data(),
        scratch_.x_sum128.data()
    );

    // 2. Group (token_idx, gate_weight) by unique logical expert ID.
    struct Group {
        int32_t expert_id = 0;
        float   importance = 0.0f;
        float   gate_sum   = 0.0f;
        uint8_t max_explicit_depth = 0;
        std::vector<int32_t> tok_indices;
        std::vector<float>   tok_weights;
        std::vector<float*>  out_ptrs;
    };

    std::vector<Group> groups;
    std::unordered_map<int32_t, size_t> expert_to_group;
    expert_to_group.reserve(static_cast<size_t>(n_tokens * n_used) * 2u);
    groups.reserve(static_cast<size_t>(n_tokens * n_used));

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float p_t = survival_probs ? survival_probs[t] : 1.0f;
        for (int32_t k = 0; k < n_used; ++k) {
            const size_t idx = static_cast<size_t>(t) * n_used + k;
            const int32_t e = selected_experts[idx];
            if (e < 0 || static_cast<uint32_t>(e) >= h.n_expert) {
                if (err_out) *err_out = "Selected expert ID out of range";
                return false;
            }
            const float g = gate_weights[idx];
            const uint8_t ed = explicit_depths_per_route ? explicit_depths_per_route[idx] : 0;

            auto it = expert_to_group.find(e);
            size_t gi = 0;
            if (it == expert_to_group.end()) {
                gi = groups.size();
                expert_to_group.emplace(e, gi);
                groups.emplace_back();
                groups[gi].expert_id = e;
            } else {
                gi = it->second;
            }
            Group& grp = groups[gi];
            grp.importance += p_t * g * g;
            grp.gate_sum   += g;
            if (ed > grp.max_explicit_depth) grp.max_explicit_depth = ed;

            // Merge duplicate (expert, token) pairs so scatter-add has disjoint output pointers.
            bool merged = false;
            if (!grp.tok_indices.empty() && grp.tok_indices.back() == t) {
                grp.tok_weights.back() += g;
                merged = true;
            }
            if (!merged) {
                grp.tok_indices.push_back(t);
                grp.tok_weights.push_back(g);
                grp.out_ptrs.push_back(out + static_cast<size_t>(t) * h.n_embd);
            }
        }
    }

    const size_t n_unique = groups.size();
    std::vector<int32_t> unique_ids(n_unique);
    std::vector<float>   unique_imp(n_unique);
    std::vector<uint8_t> target_depths(n_unique, default_depth);

    for (size_t i = 0; i < n_unique; ++i) {
        unique_ids[i] = groups[i].expert_id;
        unique_imp[i] = groups[i].importance;
        if (explicit_depths_per_route && groups[i].max_explicit_depth > 0) {
            target_depths[i] = groups[i].max_explicit_depth;
        }
    }

    // 3. Survival-weighted marginal-gain bitplane allocation when byte budget is active.
    if (!explicit_depths_per_route && layer_io_budget_bytes > 0) {
        cache_.allocate_bitplanes_survival(
            il, unique_ids.data(), unique_imp.data(), n_unique,
            layer_io_budget_bytes, target_depths.data(),
            min_depth, max_depth
        );
    }

    // 4. Build overlapped cache requests.
    std::vector<BispecExpertRequest> reqs(n_unique);
    for (size_t i = 0; i < n_unique; ++i) {
        reqs[i].expert_id   = groups[i].expert_id;
        reqs[i].req_depth   = target_depths[i];
        reqs[i].gate_weight = groups[i].gate_sum;
        reqs[i].user_idx    = i;
    }

    // 5. Execute overlapped O_DIRECT io_uring + AVX-512 SwiGLU!
    const uint32_t n_embd = h.n_embd;
    const uint32_t n_ff   = h.n_ff;
    const bool ok = cache_.execute_layer_overlapped(
        il,
        reqs.data(),
        reqs.size(),
        [&](int32_t /*expert_id*/, uint8_t exec_depth,
            const uint8_t* base_ptr, const uint8_t* p3_ptr, const uint8_t* p4_ptr,
            size_t user_idx) {
            const Group& grp = groups[user_idx];
            const int32_t M_e = static_cast<int32_t>(grp.tok_indices.size());
            const bool use_nta = nta_hint_m1_ && (M_e == 1);
            bispec_expert_swiglu_prequant(
                n_embd, n_ff, exec_depth, M_e,
                scratch_.x_q.data(), scratch_.x_scale.data(), scratch_.x_sum128.data(),
                grp.tok_indices.data(), grp.tok_weights.data(),
                base_ptr, p3_ptr, p4_ptr,
                nullptr, 0, grp.out_ptrs.data(),
                true, use_nta, num_threads_, scratch_
            );
        },
        allow_opp_upgrade_,
        static_cast<uint64_t>(n_tokens),
        err_out
    );

    return ok;
}

void BispecEngine::GgmlBarrier::wait(int nth) {
    if (nth <= 1) return;
    const uint64_t g = gen.load(std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
        arrived.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
    } else {
        int spins = 0;
        while (gen.load(std::memory_order_acquire) == g) {
            if (++spins < 4096) {
                #if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
                #endif
            } else {
                std::this_thread::yield();
            }
        }
    }
}

void BispecEngine::begin_batch(int32_t n_tokens) {
    if (n_tokens <= 0) {
        last_batch_min_depth_.clear();
        return;
    }
    last_batch_min_depth_.assign(static_cast<size_t>(n_tokens), 4u);
}

uint8_t BispecEngine::get_token_min_depth(int32_t token_idx) const {
    if (token_idx < 0 || static_cast<size_t>(token_idx) >= last_batch_min_depth_.size()) {
        return 4u;
    }
    return last_batch_min_depth_[static_cast<size_t>(token_idx)];
}

void BispecEngine::run_ggml_worker_job(const GgmlJob& job, uint32_t n_embd, uint32_t n_ff, int nth) {
    const ExpertGroup& grp = ggml_groups_[job.user_idx];
    const int32_t M_e      = static_cast<int32_t>(grp.tok_indices.size());
    const uint32_t n_gf    = n_ff / CABP_GROUP_SIZE;
    const uint32_t h_pairs = n_embd / 2u;

    // Phase 1: gate + up + silu*up + INT8 group quantization (all L1-local per chunk!).
    while (true) {
        const uint32_t gb = ggml_work_gate_.fetch_add(job.chunk_g, std::memory_order_relaxed);
        if (gb >= n_gf) break;
        const uint32_t ge = std::min(gb + job.chunk_g, n_gf);
        bispec_expert_swiglu_gate_up_quant_chunk(
            n_embd, n_ff, job.exec_depth, M_e, gb, ge,
            scratch_.x_q.data(), scratch_.x_scale.data(), scratch_.x_sum128.data(),
            grp.tok_indices.data(), job.base_ptr, job.p3_ptr, job.p4_ptr,
            job.use_nta, scratch_
        );
    }

    ggml_bar_mid_.wait(nth);

    // Phase 2: down projection + weighted scatter-add into disjoint output row pairs.
    while (true) {
        const uint32_t hb = ggml_work_down_.fetch_add(job.chunk_hp, std::memory_order_relaxed);
        if (hb >= h_pairs) break;
        const uint32_t he = std::min(hb + job.chunk_hp, h_pairs);
        bispec_expert_swiglu_down_chunk(
            n_embd, n_ff, job.exec_depth, M_e, hb, he,
            grp.tok_weights.data(), job.base_ptr, job.p3_ptr, job.p4_ptr,
            nullptr, 0, grp.out_ptrs.data(),
            true, job.use_nta, scratch_
        );
    }

    ggml_bar_down_.wait(nth);
}

bool BispecEngine::forward_layer_ggml(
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
    std::string* err_out
) {
    if (nth <= 0) nth = 1;
    if (ith < 0 || ith >= nth) return true;

    // Workers capture current generation BEFORE start barrier so thread 0 cannot advance past it.
    uint64_t seen_gen = 0;
    if (ith != 0) {
        seen_gen = ggml_job_gen_.load(std::memory_order_relaxed);
        ggml_bar_start_.wait(nth);

        while (true) {
            int spins = 0;
            uint64_t g = 0;
            while ((g = ggml_job_gen_.load(std::memory_order_acquire)) == seen_gen) {
                if (++spins < 4096) {
                    #if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
                    #endif
                } else {
                    std::this_thread::yield();
                }
            }
            seen_gen = g;
            if (ggml_cur_job_done_) {
                break;
            }
            run_ggml_worker_job(ggml_cur_job_, ggml_n_embd_, ggml_n_ff_, nth);
        }

        const bool ok = ggml_ok_;
        ggml_bar_exit_.wait(nth);
        return ok;
    }

    // Thread 0: validate, quantize activations, deduplicate, allocate bitplanes, submit io_uring!
    auto finish_early = [&](bool ok, const std::string& msg) -> bool {
        if (!ok && err_out) *err_out = msg;
        if (nth > 1) {
            ggml_ok_ = ok;
            ggml_cur_job_done_ = true;
            ggml_bar_start_.wait(nth);
            ggml_job_gen_.fetch_add(1, std::memory_order_release);
            ggml_bar_exit_.wait(nth);
        }
        return ok;
    };

    if (!cache_.is_open()) {
        return finish_early(false, "BispecEngine is not initialized");
    }
    const CabpHeader& h = cache_.header();
    if (il < 0 || static_cast<uint32_t>(il) >= h.n_layer) {
        return finish_early(false, "Layer index out of range");
    }
    if (n_tokens <= 0 || n_used <= 0) {
        return finish_early(true, "");
    }

    if (first_layer_seen_ < 0 || il <= first_layer_seen_ ||
        static_cast<int32_t>(last_batch_min_depth_.size()) != n_tokens) {
        first_layer_seen_ = il;
        last_batch_min_depth_.assign(static_cast<size_t>(n_tokens), 4u);
    }

    std::memset(out, 0, static_cast<size_t>(n_tokens) * h.n_embd * sizeof(float));

    // 1. Quantize layer input activations ONCE for all experts in this layer.
    scratch_.ensure(static_cast<size_t>(n_tokens), h.n_embd, h.n_ff);
    quantize_act_i8_g32(
        cur, n_tokens, h.n_embd,
        scratch_.x_q.data(),
        scratch_.x_scale.data(),
        scratch_.x_sum128.data()
    );

    // 2. Group (token_idx, gate_weight) by unique logical expert ID using flat L1-resident table (zero heap alloc!).
    if (ggml_expert_to_group_.size() < h.n_expert) {
        ggml_expert_to_group_.assign(h.n_expert, -1);
    }
    size_t n_unique = 0;
    const size_t max_routes = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_used);
    if (ggml_groups_.capacity() < max_routes) {
        ggml_groups_.reserve(max_routes);
    }

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float p_t = survival_probs ? survival_probs[t] : 1.0f;
        const uint8_t ed = explicit_depths_per_token ? explicit_depths_per_token[t] : 0;
        for (int32_t k = 0; k < n_used; ++k) {
            const size_t idx = static_cast<size_t>(t) * n_used + k;
            const int32_t e = ids[idx];
            if (e < 0 || static_cast<uint32_t>(e) >= h.n_expert) {
                for (size_t ui = 0; ui < n_unique; ++ui) {
                    ggml_expert_to_group_[static_cast<size_t>(ggml_groups_[ui].expert_id)] = -1;
                }
                return finish_early(false, "Selected expert ID out of range");
            }
            const float g = weights[idx];

            int32_t& slot_idx = ggml_expert_to_group_[static_cast<size_t>(e)];
            size_t gi = 0;
            if (slot_idx < 0) {
                gi = n_unique++;
                slot_idx = static_cast<int32_t>(gi);
                if (gi == ggml_groups_.size()) {
                    ggml_groups_.emplace_back();
                }
                ExpertGroup& fresh = ggml_groups_[gi];
                fresh.expert_id          = e;
                fresh.importance         = 0.0f;
                fresh.gate_sum           = 0.0f;
                fresh.max_explicit_depth = 0;
                fresh.used_by_tok0       = false;
                fresh.tok_indices.clear();
                fresh.tok_weights.clear();
                fresh.out_ptrs.clear();
            } else {
                gi = static_cast<size_t>(slot_idx);
            }
            ExpertGroup& grp = ggml_groups_[gi];
            grp.importance += p_t * g * g;
            grp.gate_sum   += g;
            if (t == 0) grp.used_by_tok0 = true;
            if (ed > grp.max_explicit_depth) grp.max_explicit_depth = ed;

            if (!grp.tok_indices.empty() && grp.tok_indices.back() == t) {
                grp.tok_weights.back() += g;
            } else {
                grp.tok_indices.push_back(t);
                grp.tok_weights.push_back(g);
                grp.out_ptrs.push_back(out + static_cast<size_t>(t) * h.n_embd);
            }
        }
    }
    for (size_t ui = 0; ui < n_unique; ++ui) {
        ggml_expert_to_group_[static_cast<size_t>(ggml_groups_[ui].expert_id)] = -1;
    }

    ggml_unique_ids_.resize(n_unique);
    ggml_unique_imp_.resize(n_unique);
    ggml_target_depths_.assign(n_unique, default_depth);

    const bool protect_tok0 = exact_tok0_ && (survival_probs != nullptr) && (n_tokens >= 2) && !explicit_depths_per_token;
    const uint8_t* item_min_ptr = nullptr;
    if (protect_tok0) {
        ggml_item_min_depths_.resize(n_unique);
        item_min_ptr = ggml_item_min_depths_.data();
    }

    for (size_t i = 0; i < n_unique; ++i) {
        ggml_unique_ids_[i] = ggml_groups_[i].expert_id;
        ggml_unique_imp_[i] = ggml_groups_[i].importance;
        if (protect_tok0) {
            ggml_item_min_depths_[i] = ggml_groups_[i].used_by_tok0 ? 4u : min_depth;
        }
        if (explicit_depths_per_token && ggml_groups_[i].max_explicit_depth > 0) {
            ggml_target_depths_[i] = ggml_groups_[i].max_explicit_depth;
        }
    }

    // 3. Survival-weighted marginal-gain bitplane allocation.
    bool run_allocator = false;
    uint64_t eff_budget = layer_io_budget_bytes;
    if (!explicit_depths_per_token) {
        if (eff_budget > 0) {
            run_allocator = true;
        } else if (target_avg_bits > 0.0f && target_avg_bits < 3.999f) {
            uint64_t base_miss_bytes = 0;
            for (size_t i = 0; i < n_unique; ++i) {
                if (!cache_.has_base_frame(static_cast<uint32_t>(il), static_cast<uint32_t>(ggml_unique_ids_[i]))) {
                    base_miss_bytes += h.base_bytes;
                }
            }
            const double extra_planes = std::max(0.0, std::min(2.0, static_cast<double>(target_avg_bits) - 2.0));
            const uint64_t suffix_budget = static_cast<uint64_t>(
                std::llround(static_cast<double>(n_unique) * extra_planes * static_cast<double>(h.plane_bytes))
            );
            eff_budget = base_miss_bytes + suffix_budget;
            run_allocator = true;
        }
    }
    if (run_allocator) {
        cache_.allocate_bitplanes_survival(
            static_cast<uint32_t>(il), ggml_unique_ids_.data(), ggml_unique_imp_.data(), n_unique,
            eff_budget, ggml_target_depths_.data(),
            min_depth, max_depth, item_min_ptr
        );
    }

    // 4. Build overlapped cache requests.
    ggml_reqs_.resize(n_unique);
    for (size_t i = 0; i < n_unique; ++i) {
        ggml_reqs_[i].expert_id   = ggml_groups_[i].expert_id;
        ggml_reqs_[i].req_depth   = ggml_target_depths_[i];
        ggml_reqs_[i].gate_weight = ggml_groups_[i].gate_sum;
        ggml_reqs_[i].user_idx    = i;
    }

    const uint32_t n_embd = h.n_embd;
    const uint32_t n_ff   = h.n_ff;
    const uint32_t n_gf   = n_ff / CABP_GROUP_SIZE;
    const uint32_t h_pairs = n_embd / 2u;
    const uint32_t chunk_g = std::max<uint32_t>(1u, std::min<uint32_t>(4u, n_gf / static_cast<uint32_t>(std::max(1, nth * 2))));
    const uint32_t chunk_hp = std::max<uint32_t>(1u, std::min<uint32_t>(16u, h_pairs / static_cast<uint32_t>(std::max(1, nth * 4))));

    ggml_n_embd_       = n_embd;
    ggml_n_ff_         = n_ff;
    ggml_cur_job_done_ = false;
    ggml_ok_           = true;

    const BispecCacheStats stats_before = cache_.stats();

    if (nth > 1) {
        ggml_bar_start_.wait(nth);
    }

    // 5. Execute overlapped O_DIRECT io_uring + cooperative AVX-512 SwiGLU across all nth threads!
    std::string local_err;
    const bool ok = cache_.execute_layer_overlapped(
        static_cast<uint32_t>(il),
        ggml_reqs_.data(),
        ggml_reqs_.size(),
        [&](int32_t /*expert_id*/, uint8_t exec_depth,
            const uint8_t* base_ptr, const uint8_t* p3_ptr, const uint8_t* p4_ptr,
            size_t user_idx) {
            const ExpertGroup& grp = ggml_groups_[user_idx];
            const int32_t M_e = static_cast<int32_t>(grp.tok_indices.size());
            const bool use_nta = nta_hint_m1_ && (M_e == 1);

            if (nth == 1) {
                bispec_expert_swiglu_gate_up_quant_chunk(
                    n_embd, n_ff, exec_depth, M_e, 0u, n_gf,
                    scratch_.x_q.data(), scratch_.x_scale.data(), scratch_.x_sum128.data(),
                    grp.tok_indices.data(), base_ptr, p3_ptr, p4_ptr,
                    use_nta, scratch_
                );
                bispec_expert_swiglu_down_chunk(
                    n_embd, n_ff, exec_depth, M_e, 0u, h_pairs,
                    grp.tok_weights.data(), base_ptr, p3_ptr, p4_ptr,
                    nullptr, 0, grp.out_ptrs.data(),
                    true, use_nta, scratch_
                );
            } else {
                ggml_cur_job_.user_idx   = user_idx;
                ggml_cur_job_.exec_depth = exec_depth;
                ggml_cur_job_.base_ptr   = base_ptr;
                ggml_cur_job_.p3_ptr     = p3_ptr;
                ggml_cur_job_.p4_ptr     = p4_ptr;
                ggml_cur_job_.chunk_g    = chunk_g;
                ggml_cur_job_.chunk_hp   = chunk_hp;
                ggml_cur_job_.use_nta    = use_nta;

                ggml_work_gate_.store(0u, std::memory_order_relaxed);
                ggml_work_down_.store(0u, std::memory_order_relaxed);
                ggml_job_gen_.fetch_add(1, std::memory_order_release);

                run_ggml_worker_job(ggml_cur_job_, n_embd, n_ff, nth);
            }

            if (exec_depth < 4u) {
                for (int32_t t : grp.tok_indices) {
                    if (t >= 0 && static_cast<size_t>(t) < last_batch_min_depth_.size() &&
                        exec_depth < last_batch_min_depth_[static_cast<size_t>(t)]) {
                        last_batch_min_depth_[static_cast<size_t>(t)] = exec_depth;
                    }
                }
            }
        },
        allow_opp_upgrade_,
        static_cast<uint64_t>(n_tokens),
        &local_err
    );

    // Update EWMA miss rate for online MissStop.
    const BispecCacheStats& stats_after = cache_.stats();
    const uint64_t d_full = stats_after.full_misses - stats_before.full_misses;
    const uint64_t d_suf  = stats_after.suffix_upgrades - stats_before.suffix_upgrades;
    const uint64_t d_tot  = d_full + d_suf +
                            (stats_after.hits_base - stats_before.hits_base) +
                            (stats_after.hits_full - stats_before.hits_full);
    if (d_tot > 0) {
        const float inst = static_cast<float>(static_cast<double>(d_full) + 0.5 * static_cast<double>(d_suf)) /
                           static_cast<float>(d_tot);
        const float prev = ewma_miss_rate_.load(std::memory_order_relaxed);
        ewma_miss_rate_.store(0.85f * prev + 0.15f * inst, std::memory_order_relaxed);
    }

    if (!ok && err_out) *err_out = local_err;
    if (nth > 1) {
        ggml_ok_ = ok;
        ggml_cur_job_done_ = true;
        ggml_job_gen_.fetch_add(1, std::memory_order_release);
        ggml_bar_exit_.wait(nth);
    }
    return ok;
}

} // namespace bispec

extern "C" {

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
) {
    if (!eng) {
        if (ith == 0) bispec::copy_err("eng is null", err_buf, err_buf_len);
        return -1;
    }
    std::string err;
    const bool ok = eng->impl.forward_layer_ggml(
        il, n_tokens, n_used, cur, ids, weights, out, ith, nth,
        survival_probs, layer_io_budget_bytes, default_depth, min_depth, max_depth,
        explicit_depths_per_token, target_avg_bits, (ith == 0) ? &err : nullptr
    );
    if (!ok && ith == 0) {
        bispec::copy_err(err, err_buf, err_buf_len);
        return -1;
    }
    return ok ? 0 : -1;
}

uint8_t bispec_engine_get_token_min_depth(const bispec_engine_t* eng, int32_t token_idx) {
    if (!eng) return 4u;
    return eng->impl.get_token_min_depth(token_idx);
}

void bispec_engine_begin_batch(bispec_engine_t* eng, int32_t n_tokens) {
    if (!eng) return;
    eng->impl.begin_batch(n_tokens);
}

void bispec_engine_set_exact_tok0(bispec_engine_t* eng, int enable) {
    if (!eng) return;
    eng->impl.set_exact_tok0(enable != 0);
}

size_t bispec_router_topk_f32_c(
    const float* W,
    size_t row_stride_floats,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
) {
    return bispec::bispec_router_topk_f32(W, row_stride_floats, x, n_exp, n_embd, k, out_ids);
}

size_t bispec_router_topk_f16_c(
    const uint16_t* W,
    size_t row_stride_elems,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
) {
    return bispec::bispec_router_topk_f16(W, row_stride_elems, x, n_exp, n_embd, k, out_ids);
}

float bispec_engine_get_miss_rate(const bispec_engine_t* eng) {
    if (!eng) return 0.0f;
    return eng->impl.get_miss_rate();
}

bispec_engine_t* bispec_engine_create(const bispec_config_t* cfg, char* err_buf, size_t err_buf_len) {
    if (!cfg) {
        bispec::copy_err("cfg is null", err_buf, err_buf_len);
        return nullptr;
    }
    bispec_engine_t* eng = new bispec_engine_t();
    std::string err;
    if (!eng->impl.init(*cfg, &err)) {
        bispec::copy_err(err, err_buf, err_buf_len);
        delete eng;
        return nullptr;
    }
    return eng;
}

void bispec_engine_destroy(bispec_engine_t* eng) {
    delete eng;
}

int bispec_engine_get_info(const bispec_engine_t* eng, bispec_model_info_t* out_info) {
    if (!eng || !out_info) return -1;
    const bispec::CabpHeader& h = eng->impl.cache().header();
    const bispec::BispecCacheStats& s = eng->impl.cache().stats();
    out_info->n_layer            = h.n_layer;
    out_info->n_expert           = h.n_expert;
    out_info->n_embd             = h.n_embd;
    out_info->n_ff               = h.n_ff;
    out_info->base_bytes         = h.base_bytes;
    out_info->plane_bytes        = h.plane_bytes;
    out_info->layer_stride_bytes = h.layer_stride_bytes;
    out_info->total_file_bytes   = h.total_file_bytes;
    out_info->n_base_frames      = s.n_base_frames;
    out_info->n_suf_frames       = s.n_suf_frames;
    return 0;
}

const float* bispec_engine_get_error_profile(const bispec_engine_t* eng, uint32_t il, uint32_t logical_e) {
    if (!eng) return nullptr;
    const bispec::CabpHeader& h = eng->impl.cache().header();
    if (il >= h.n_layer || logical_e >= h.n_expert) return nullptr;
    return eng->impl.cache().error_profile(il, logical_e);
}

uint64_t bispec_engine_predict_miss_bytes(
    const bispec_engine_t* eng,
    uint32_t il,
    const int32_t* expert_ids,
    size_t n_ids,
    const uint8_t* target_depths
) {
    if (!eng) return 0;
    return eng->impl.cache().predict_miss_bytes(il, expert_ids, n_ids, target_depths);
}

size_t bispec_engine_prefetch_layer(
    bispec_engine_t* eng,
    uint32_t il,
    const int32_t* expert_ids,
    size_t n_ids,
    const uint8_t* target_depths
) {
    if (!eng) return 0;
    return eng->impl.cache().prefetch_layer_async(il, expert_ids, n_ids, target_depths);
}

void bispec_engine_poll_io(bispec_engine_t* eng, int wait_all) {
    if (!eng) return;
    eng->impl.cache().poll_completions(wait_all != 0);
}

int bispec_engine_forward_layer(
    bispec_engine_t* eng,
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
    int32_t accumulate_out,
    float* out,
    char* err_buf,
    size_t err_buf_len
) {
    if (!eng) {
        bispec::copy_err("eng is null", err_buf, err_buf_len);
        return -1;
    }
    std::string err;
    if (!eng->impl.forward_layer(
            il, n_tokens, n_used, x, selected_experts, gate_weights,
            survival_probs, layer_io_budget_bytes, default_depth,
            min_depth, max_depth, accumulate_out != 0, out, &err)) {
        bispec::copy_err(err, err_buf, err_buf_len);
        return -1;
    }
    return 0;
}

void bispec_engine_get_stats(const bispec_engine_t* eng, bispec_stats_c_t* out_stats) {
    if (!eng || !out_stats) return;
    const bispec::BispecCacheStats& s = eng->impl.cache().stats();
    out_stats->hits_base          = s.hits_base;
    out_stats->hits_full          = s.hits_full;
    out_stats->hits_opportunistic = s.hits_opportunistic;
    out_stats->suffix_upgrades    = s.suffix_upgrades;
    out_stats->full_misses        = s.full_misses;
    out_stats->ssd_bytes_read     = s.ssd_bytes_read;
    out_stats->evicted_p4         = s.evicted_p4;
    out_stats->evicted_p3         = s.evicted_p3;
    out_stats->evicted_base       = s.evicted_base;
    out_stats->prefetched_experts = s.prefetched_experts;
    out_stats->readv_coalesced    = s.readv_coalesced;
    out_stats->io_wait_ms         = s.io_wait_ms;
    out_stats->compute_ms         = s.compute_ms;
    out_stats->overlap_ms         = s.overlap_ms;
    out_stats->rss_slab_bytes     = s.rss_slab_bytes;
    out_stats->pool_a_bytes       = s.pool_a_bytes;
    out_stats->pool_b_bytes       = s.pool_b_bytes;
    out_stats->n_base_frames      = s.n_base_frames;
    out_stats->n_suf_frames       = s.n_suf_frames;
}

void bispec_engine_reset_stats(bispec_engine_t* eng) {
    if (!eng) return;
    eng->impl.cache().reset_stats();
}

} // extern "C"
