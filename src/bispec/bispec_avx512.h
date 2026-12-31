#pragma once

#include "cabp_format.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bispec {

// Pre-allocated aligned workspace to avoid any heap allocations on the hot path.
struct BispecExpertScratch {
    std::vector<int8_t>  h_q;       // [max_M * n_ff]
    std::vector<float>   h_scale;   // [max_M * (n_ff / 32)]
    std::vector<int32_t> h_sum128;  // [max_M * (n_ff / 32)]
    std::vector<float>   gate_buf;  // [max_M * n_ff]
    std::vector<float>   up_buf;    // [max_M * n_ff]

    // Layer-level input activation quantization cache (quantize x once per layer!)
    std::vector<int8_t>  x_q;       // [max_M * n_embd]
    std::vector<float>   x_scale;   // [max_M * (n_embd / 32)]
    std::vector<int32_t> x_sum128;  // [max_M * (n_embd / 32)]

    void ensure(size_t max_M, uint32_t n_embd, uint32_t n_ff) {
        const size_t n_gf = n_ff / CABP_GROUP_SIZE;
        const size_t n_gh = n_embd / CABP_GROUP_SIZE;
        if (h_q.size()      < max_M * n_ff)   h_q.resize(max_M * n_ff);
        if (h_scale.size()  < max_M * n_gf)   h_scale.resize(max_M * n_gf);
        if (h_sum128.size() < max_M * n_gf)   h_sum128.resize(max_M * n_gf);
        if (gate_buf.size() < max_M * n_ff)   gate_buf.resize(max_M * n_ff);
        if (up_buf.size()   < max_M * n_ff)   up_buf.resize(max_M * n_ff);
        if (x_q.size()      < max_M * n_embd) x_q.resize(max_M * n_embd);
        if (x_scale.size()  < max_M * n_gh)   x_scale.resize(max_M * n_gh);
        if (x_sum128.size() < max_M * n_gh)   x_sum128.resize(max_M * n_gh);
    }
};

// Symmetric INT8 activation quantizer with group size G = 32 (AVX-512 vectorized).
//   x_i ≈ x_scale[g] * x_q[i], where x_scale[g] = absmax(g) / 127.0f
//   x_sum128[g] = 128 * sum_{i=0..31} int32_t(x_q[g*32 + i])
// Precomputing x_sum128 once per token enables zero-weight-metadata _mm512_dpbusd_epi32:
//   dot(w_i8, x_i8) = dpbusd(w_u8, x_i8) - x_sum128
void quantize_act_i8_g32(
    const float* x,       // [M, K] row-major
    int32_t M,
    uint32_t K,           // must be divisible by 32
    int8_t* x_q,          // [M, K]
    float* x_scale,       // [M, K/32]
    int32_t* x_sum128     // [M, K/32]
);

// Exact integer dot product kernel (for unit verification: 0 error vs scalar int32 ref).
// Computes dot(w_i8[row], x_i8[m]) across all groups g (no scaling), writing [M, n_out].
void bispec_dot_exact_i32(
    int32_t M,
    uint32_t K,
    uint32_t n_out,
    uint8_t depth,
    const int8_t*  x_q,
    const int32_t* x_sum128,
    const uint64_t* p1,
    const uint64_t* p2,   // may be nullptr if depth < 2
    const uint64_t* p3,   // may be nullptr if depth < 3
    const uint64_t* p4,   // may be nullptr if depth < 4
    int32_t* out          // [M, n_out] row-major
);

// Fused AVX-512 VNNI bitplane MatMul for depth b in {1, 2, 3, 4} and arbitrary M >= 1.
// Specialized register-tiled fast paths for M_tile in {8, 4, 2, 1}.
// If token_indices != nullptr, token m reads x_q[token_indices[m]*K], etc.
// If out_ptrs != nullptr, writes/accumulates into out_ptrs[m][row].
// Otherwise writes/accumulates into out[m * out_stride + row].
// If gate_weights != nullptr, multiplies each token's output by gate_weights[m].
// Executes row pairs [pair_begin, pair_end) (single-threaded; caller may parallelize).
void bispec_gemm_bitplane_range(
    int32_t M,
    uint32_t K,
    uint32_t pair_begin,
    uint32_t pair_end,
    uint8_t depth,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,  // optional [M]
    const uint16_t* scales,        // interleaved [d_{2p,g}, d_{2p+1,g}]
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    float* out,                    // used if out_ptrs == nullptr
    size_t out_stride,             // stride in floats if out_ptrs == nullptr
    float* const* out_ptrs,        // optional [M]
    const float* gate_weights,     // optional [M]
    bool accumulate,
    bool nta_hint
);

// Convenience wrapper executing all rows [0, n_out) (parallelized with OpenMP when num_threads > 1).
void bispec_gemm_bitplane(
    int32_t M,
    uint32_t K,
    uint32_t n_out,
    uint8_t depth,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const uint16_t* scales,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    float* out,
    size_t out_stride,
    bool nta_hint = false,
    int num_threads = 1
);

// Full fused SwiGLU Expert FFN using pre-quantized layer activations:
//   h = silu(gate(x)) * up(x) -> quantize h -> out_ptrs[m] += gate_weights[m] * down(h)
// Single OpenMP parallel region across gate+up, silu+quantize, and down!
// Zero atomics and zero race conditions (each thread owns disjoint row pairs).
void bispec_expert_swiglu_prequant(
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t depth,
    int32_t M,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,  // optional [M]
    const float*   gate_weights,   // optional [M] (nullptr => 1.0f)
    const uint8_t* base_seg,       // required (Scales | P1 | P2)
    const uint8_t* p3_seg,         // required if depth >= 3
    const uint8_t* p4_seg,         // required if depth >= 4
    float* out,                    // contiguous [M, n_embd] if out_ptrs == nullptr
    size_t out_stride,
    float* const* out_ptrs,        // optional [M] scatter-add targets
    bool accumulate,
    bool nta_hint,
    int num_threads,
    BispecExpertScratch& scratch
);

// Standalone FP32 SwiGLU Expert FFN convenience entry point (quantizes x internally).
void bispec_expert_swiglu(
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t depth,
    int32_t M,
    const float*   x,              // [M, n_embd]
    const float*   gate_weights,   // optional [M] (nullptr => 1.0f)
    const uint8_t* base_seg,
    const uint8_t* p3_seg,
    const uint8_t* p4_seg,
    float* out,                    // [M, n_embd]
    bool accumulate = true,
    bool nta_hint = false,
    int num_threads = 4,
    BispecExpertScratch* scratch_opt = nullptr
);

// Cooperative non-OpenMP SwiGLU helpers for ggml-cpu threadpool execution.
// Each thread executes disjoint 32-element group chunks [gb, ge) for gate+up+silu+quant
// (zero false sharing, L1-resident quantization without an extra barrier), followed by a
// caller-supplied barrier, then disjoint row-pair chunks [hp_b, hp_e) for down projection.
void bispec_expert_swiglu_gate_up_quant_chunk(
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t depth,
    int32_t M,
    uint32_t gb,
    uint32_t ge,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,
    const uint8_t* base_seg,
    const uint8_t* p3_seg,
    const uint8_t* p4_seg,
    bool nta_hint,
    BispecExpertScratch& scratch
);

void bispec_expert_swiglu_down_chunk(
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t depth,
    int32_t M,
    uint32_t hp_b,
    uint32_t hp_e,
    const float*   gate_weights,
    const uint8_t* base_seg,
    const uint8_t* p3_seg,
    const uint8_t* p4_seg,
    float* out,
    size_t out_stride,
    float* const* out_ptrs,
    bool accumulate,
    bool nta_hint,
    const BispecExpertScratch& scratch
);

// Fast AVX-512 FMA top-K router scoring for cross-layer advisory prefetch.
// Scores W[n_exp, n_embd] . x[n_embd] using 4-row register blocking and writes top-K expert IDs (descending).
size_t bispec_router_topk_f32(
    const float* W,
    size_t row_stride_floats,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
);

size_t bispec_router_topk_f16(
    const uint16_t* W,
    size_t row_stride_elems,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
);

} // namespace bispec
