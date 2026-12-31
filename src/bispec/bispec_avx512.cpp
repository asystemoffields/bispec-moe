#include "bispec_avx512.h"

#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

namespace bispec {

namespace {

static inline void hsum_pair_ps(__m512 v, float& r0, float& r1) {
    const __m256 lo = _mm512_castps512_ps256(v);
    const __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    r0 = _mm_cvtss_f32(_mm_add_ss(l, _mm_shuffle_ps(l, l, 1)));
    r1 = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
}

static inline void hsum_pair_epi32(__m512i v, int32_t& r0, int32_t& r1) {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti32x8_epi32(v, 1);
    __m128i l = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    l = _mm_add_epi32(l, _mm_unpackhi_epi64(l, l));
    h = _mm_add_epi32(h, _mm_unpackhi_epi64(h, h));
    l = _mm_add_epi32(l, _mm_shuffle_epi32(l, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 1));
    r0 = _mm_cvtsi128_si32(l);
    r1 = _mm_cvtsi128_si32(h);
}

static inline float fast_silu(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) return x;
    return x / (1.0f + std::exp(-x));
}

template <int DEPTH>
static inline __m512i load_lut_u8() {
    if constexpr (DEPTH == 1) {
        return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(CABP_LUT1_U8)));
    } else if constexpr (DEPTH == 2) {
        return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(CABP_LUT2_U8)));
    } else if constexpr (DEPTH == 3) {
        return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(CABP_LUT3_U8)));
    } else {
        return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(CABP_LUT4_U8)));
    }
}

template <int DEPTH>
static inline __m512i decode_weights_u8(
    size_t idx,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    __m512i v_lut,
    __m512i v_1,
    __m512i v_2,
    __m512i v_4,
    __m512i v_lut1_lo,
    __m512i v_lut1_hi
) {
    (void)v_lut; (void)v_1; (void)v_2; (void)v_4;
    (void)v_lut1_lo; (void)v_lut1_hi;
    (void)p2; (void)p3; (void)p4;

    if constexpr (DEPTH == 1) {
        const __mmask64 m1 = static_cast<__mmask64>(p1[idx]);
        return _mm512_mask_blend_epi8(m1, v_lut1_lo, v_lut1_hi);
    } else if constexpr (DEPTH == 2) {
        const __mmask64 m1 = static_cast<__mmask64>(p1[idx]);
        const __mmask64 m2 = static_cast<__mmask64>(p2[idx]);
        __m512i q = _mm512_maskz_set1_epi8(m1, 2);
        q = _mm512_mask_add_epi8(q, m2, q, v_1);
        return _mm512_shuffle_epi8(v_lut, q);
    } else if constexpr (DEPTH == 3) {
        const __mmask64 m1 = static_cast<__mmask64>(p1[idx]);
        const __mmask64 m2 = static_cast<__mmask64>(p2[idx]);
        const __mmask64 m3 = static_cast<__mmask64>(p3[idx]);
        __m512i q = _mm512_maskz_set1_epi8(m1, 4);
        q = _mm512_mask_add_epi8(q, m2, q, v_2);
        q = _mm512_mask_add_epi8(q, m3, q, v_1);
        return _mm512_shuffle_epi8(v_lut, q);
    } else {
        const __mmask64 m1 = static_cast<__mmask64>(p1[idx]);
        const __mmask64 m2 = static_cast<__mmask64>(p2[idx]);
        const __mmask64 m3 = static_cast<__mmask64>(p3[idx]);
        const __mmask64 m4 = static_cast<__mmask64>(p4[idx]);
        __m512i q = _mm512_maskz_set1_epi8(m1, 8);
        q = _mm512_mask_add_epi8(q, m2, q, v_4);
        q = _mm512_mask_add_epi8(q, m3, q, v_2);
        q = _mm512_mask_add_epi8(q, m4, q, v_1);
        return _mm512_shuffle_epi8(v_lut, q);
    }
}

template <int DEPTH, int MTILE, bool NTA>
static void gemm_tile_kernel(
    uint32_t K,
    uint32_t pair_begin,
    uint32_t pair_end,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,
    int32_t m_offset,
    const uint16_t* scales,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    float* out,
    size_t out_stride,
    float* const* out_ptrs,
    const float* gate_weights,
    bool accumulate
) {
    const uint32_t n_groups_k = K / CABP_GROUP_SIZE;

    const __m512i v_lut     = load_lut_u8<DEPTH>();
    const __m512i v_1       = _mm512_set1_epi8(1);
    const __m512i v_2       = _mm512_set1_epi8(2);
    const __m512i v_4       = _mm512_set1_epi8(4);
    const __m512i v_lut1_lo = _mm512_set1_epi8(static_cast<char>(CABP_LUT1_U8[0]));
    const __m512i v_lut1_hi = _mm512_set1_epi8(static_cast<char>(CABP_LUT1_U8[1]));

    const int8_t*  xq_ptr[MTILE];
    const float*   xs_ptr[MTILE];
    const int32_t* xb_ptr[MTILE];
    float*         dst_ptr[MTILE];
    float          gw[MTILE];

    for (int t = 0; t < MTILE; ++t) {
        const int32_t m = m_offset + t;
        const int32_t src_tok = token_indices ? token_indices[m] : m;
        xq_ptr[t]  = x_q + static_cast<size_t>(src_tok) * K;
        xs_ptr[t]  = x_scale + static_cast<size_t>(src_tok) * n_groups_k;
        xb_ptr[t]  = x_sum128 + static_cast<size_t>(src_tok) * n_groups_k;
        dst_ptr[t] = out_ptrs ? out_ptrs[m] : (out + static_cast<size_t>(m) * out_stride);
        gw[t]      = gate_weights ? gate_weights[m] : 1.0f;
    }

    const uint32_t* scales_u32 = reinterpret_cast<const uint32_t*>(scales);
    constexpr size_t PF_GROUPS = 8u;

    for (uint32_t p = pair_begin; p < pair_end; ++p) {
        const size_t base_idx = static_cast<size_t>(p) * n_groups_k;

        __m512 acc_f[MTILE];
        for (int t = 0; t < MTILE; ++t) {
            acc_f[t] = _mm512_setzero_ps();
        }

        for (uint32_t g = 0; g < n_groups_k; ++g) {
            const size_t idx = base_idx + g;

            if constexpr (NTA && MTILE == 1) {
                if ((g & 7u) == 0u && g + PF_GROUPS < n_groups_k) {
                    const size_t pf_idx = idx + PF_GROUPS;
                    _mm_prefetch(reinterpret_cast<const char*>(scales_u32 + pf_idx), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(p1 + pf_idx), _MM_HINT_NTA);
                    if constexpr (DEPTH >= 2) _mm_prefetch(reinterpret_cast<const char*>(p2 + pf_idx), _MM_HINT_NTA);
                    if constexpr (DEPTH >= 3) _mm_prefetch(reinterpret_cast<const char*>(p3 + pf_idx), _MM_HINT_NTA);
                    if constexpr (DEPTH >= 4) _mm_prefetch(reinterpret_cast<const char*>(p4 + pf_idx), _MM_HINT_NTA);
                }
            } else {
                if ((g & 7u) == 0u && g + PF_GROUPS < n_groups_k) {
                    const size_t pf_idx = idx + PF_GROUPS;
                    _mm_prefetch(reinterpret_cast<const char*>(scales_u32 + pf_idx), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(p1 + pf_idx), _MM_HINT_T0);
                    if constexpr (DEPTH >= 2) _mm_prefetch(reinterpret_cast<const char*>(p2 + pf_idx), _MM_HINT_T0);
                    if constexpr (DEPTH >= 3) _mm_prefetch(reinterpret_cast<const char*>(p3 + pf_idx), _MM_HINT_T0);
                    if constexpr (DEPTH >= 4) _mm_prefetch(reinterpret_cast<const char*>(p4 + pf_idx), _MM_HINT_T0);
                }
            }

            // Reconstruct 64 unsigned weights (row 2p in bytes 0..31, row 2p+1 in bytes 32..63).
            const __m512i w_u8 = decode_weights_u8<DEPTH>(
                idx, p1, p2, p3, p4, v_lut, v_1, v_2, v_4, v_lut1_lo, v_lut1_hi
            );

            // Load FP16 scale pair (d_{2p,g}, d_{2p+1,g}) -> broadcast d0 to lanes 0..7, d1 to lanes 8..15.
            const __m128 d01 = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int32_t>(scales_u32[idx])));
            __m512 d_vec = _mm512_broadcastss_ps(d01);
            d_vec = _mm512_mask_broadcastss_ps(d_vec, 0xFF00u, _mm_shuffle_ps(d01, d01, 0x55));

            const size_t g_off = static_cast<size_t>(g) * CABP_GROUP_SIZE;

            for (int t = 0; t < MTILE; ++t) {
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_ptr[t] + g_off));
                const __m512i x_i8 = _mm512_broadcast_i64x4(x256);

                // Subtract 128 * sum(x_i8) in lane 0 (row 2p) and lane 8 (row 2p+1) directly in INT32 init.
                const __m512i init = _mm512_maskz_set1_epi32(0x0101u, -xb_ptr[t][g]);
                const __m512i dot  = _mm512_dpbusd_epi32(init, w_u8, x_i8);

                const __m512 s_vec = _mm512_mul_ps(d_vec, _mm512_set1_ps(xs_ptr[t][g]));
                acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), s_vec, acc_f[t]);
            }
        }

        const uint32_t r0_idx = 2u * p;
        const uint32_t r1_idx = r0_idx + 1u;
        for (int t = 0; t < MTILE; ++t) {
            float r0 = 0.0f, r1 = 0.0f;
            hsum_pair_ps(acc_f[t], r0, r1);
            r0 *= gw[t];
            r1 *= gw[t];
            if (accumulate) {
                dst_ptr[t][r0_idx] += r0;
                dst_ptr[t][r1_idx] += r1;
            } else {
                dst_ptr[t][r0_idx] = r0;
                dst_ptr[t][r1_idx] = r1;
            }
        }
    }
}

template <int DEPTH, bool NTA>
static void dispatch_mtiles(
    int32_t M,
    uint32_t K,
    uint32_t pair_begin,
    uint32_t pair_end,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,
    const uint16_t* scales,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    float* out,
    size_t out_stride,
    float* const* out_ptrs,
    const float* gate_weights,
    bool accumulate
) {
    int32_t m = 0;
    while (M - m >= 8) {
        gemm_tile_kernel<DEPTH, 8, false>(
            K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, m,
            scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate
        );
        m += 8;
    }
    if (M - m >= 4) {
        gemm_tile_kernel<DEPTH, 4, false>(
            K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, m,
            scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate
        );
        m += 4;
    }
    if (M - m >= 2) {
        gemm_tile_kernel<DEPTH, 2, false>(
            K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, m,
            scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate
        );
        m += 2;
    }
    if (M - m == 1) {
        gemm_tile_kernel<DEPTH, 1, NTA>(
            K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, m,
            scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate
        );
    }
}

template <int DEPTH>
static void dot_exact_i32_impl(
    int32_t M,
    uint32_t K,
    uint32_t n_out,
    const int8_t*  x_q,
    const int32_t* x_sum128,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    int32_t* out
) {
    const uint32_t n_pairs    = n_out / 2u;
    const uint32_t n_groups_k = K / CABP_GROUP_SIZE;

    const __m512i v_lut     = load_lut_u8<DEPTH>();
    const __m512i v_1       = _mm512_set1_epi8(1);
    const __m512i v_2       = _mm512_set1_epi8(2);
    const __m512i v_4       = _mm512_set1_epi8(4);
    const __m512i v_lut1_lo = _mm512_set1_epi8(static_cast<char>(CABP_LUT1_U8[0]));
    const __m512i v_lut1_hi = _mm512_set1_epi8(static_cast<char>(CABP_LUT1_U8[1]));

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const size_t base_idx = static_cast<size_t>(p) * n_groups_k;
        for (int32_t m = 0; m < M; ++m) {
            const int8_t*  xm = x_q + static_cast<size_t>(m) * K;
            const int32_t* bm = x_sum128 + static_cast<size_t>(m) * n_groups_k;
            __m512i acc = _mm512_setzero_si512();
            for (uint32_t g = 0; g < n_groups_k; ++g) {
                const __m512i w_u8 = decode_weights_u8<DEPTH>(
                    base_idx + g, p1, p2, p3, p4, v_lut, v_1, v_2, v_4, v_lut1_lo, v_lut1_hi
                );
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm + static_cast<size_t>(g) * CABP_GROUP_SIZE));
                const __m512i x_i8 = _mm512_broadcast_i64x4(x256);
                const __m512i init = _mm512_maskz_set1_epi32(0x0101u, -bm[g]);
                const __m512i dot  = _mm512_dpbusd_epi32(init, w_u8, x_i8);
                acc = _mm512_add_epi32(acc, dot);
            }
            int32_t r0 = 0, r1 = 0;
            hsum_pair_epi32(acc, r0, r1);
            out[static_cast<size_t>(m) * n_out + 2u * p]      = r0;
            out[static_cast<size_t>(m) * n_out + 2u * p + 1u] = r1;
        }
    }
}

} // namespace

void quantize_act_i8_g32(
    const float* x,
    int32_t M,
    uint32_t K,
    int8_t* x_q,
    float* x_scale,
    int32_t* x_sum128
) {
    const uint32_t n_groups_k = K / CABP_GROUP_SIZE;
    const __m512i v_127  = _mm512_set1_epi32(127);
    const __m512i v_n127 = _mm512_set1_epi32(-127);

    for (int32_t m = 0; m < M; ++m) {
        const float*  xm  = x + static_cast<size_t>(m) * K;
        int8_t*       qm  = x_q + static_cast<size_t>(m) * K;
        float*        sm  = x_scale + static_cast<size_t>(m) * n_groups_k;
        int32_t*      bm  = x_sum128 + static_cast<size_t>(m) * n_groups_k;

        for (uint32_t g = 0; g < n_groups_k; ++g) {
            const size_t off = static_cast<size_t>(g) * CABP_GROUP_SIZE;
            const __m512 v0 = _mm512_loadu_ps(xm + off);
            const __m512 v1 = _mm512_loadu_ps(xm + off + 16u);

            const __m512 abs_max_v = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
            const float amax = _mm512_reduce_max_ps(abs_max_v);

            if (amax <= 1e-30f) {
                sm[g] = 0.0f;
                bm[g] = 0;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qm + off), _mm256_setzero_si256());
                continue;
            }

            const float scale = amax * (1.0f / 127.0f);
            const __m512 v_inv = _mm512_set1_ps(127.0f / amax);

            __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, v_inv));
            __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, v_inv));
            i0 = _mm512_max_epi32(_mm512_min_epi32(i0, v_127), v_n127);
            i1 = _mm512_max_epi32(_mm512_min_epi32(i1, v_127), v_n127);

            const __m128i b0 = _mm512_cvtsepi32_epi8(i0);
            const __m128i b1 = _mm512_cvtsepi32_epi8(i1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qm + off), _mm256_set_m128i(b1, b0));

            const int32_t sum32 = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
            sm[g] = scale;
            bm[g] = sum32 * 128;
        }
    }
}

void bispec_dot_exact_i32(
    int32_t M,
    uint32_t K,
    uint32_t n_out,
    uint8_t depth,
    const int8_t*  x_q,
    const int32_t* x_sum128,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    int32_t* out
) {
    switch (depth) {
        case 1:  dot_exact_i32_impl<1>(M, K, n_out, x_q, x_sum128, p1, p2, p3, p4, out); break;
        case 2:  dot_exact_i32_impl<2>(M, K, n_out, x_q, x_sum128, p1, p2, p3, p4, out); break;
        case 3:  dot_exact_i32_impl<3>(M, K, n_out, x_q, x_sum128, p1, p2, p3, p4, out); break;
        default: dot_exact_i32_impl<4>(M, K, n_out, x_q, x_sum128, p1, p2, p3, p4, out); break;
    }
}

void bispec_gemm_bitplane_range(
    int32_t M,
    uint32_t K,
    uint32_t pair_begin,
    uint32_t pair_end,
    uint8_t depth,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,
    const uint16_t* scales,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    float* out,
    size_t out_stride,
    float* const* out_ptrs,
    const float* gate_weights,
    bool accumulate,
    bool nta_hint
) {
    if (M <= 0 || pair_begin >= pair_end) return;
    if (nta_hint) {
        switch (depth) {
            case 1:  dispatch_mtiles<1, true>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
            case 2:  dispatch_mtiles<2, true>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
            case 3:  dispatch_mtiles<3, true>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
            default: dispatch_mtiles<4, true>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
        }
    } else {
        switch (depth) {
            case 1:  dispatch_mtiles<1, false>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
            case 2:  dispatch_mtiles<2, false>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
            case 3:  dispatch_mtiles<3, false>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
            default: dispatch_mtiles<4, false>(M, K, pair_begin, pair_end, x_q, x_scale, x_sum128, token_indices, scales, p1, p2, p3, p4, out, out_stride, out_ptrs, gate_weights, accumulate); break;
        }
    }
}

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
    bool nta_hint,
    int num_threads
) {
    const uint32_t n_pairs = n_out / 2u;
    if (num_threads <= 1 || n_pairs < 8u) {
        bispec_gemm_bitplane_range(
            M, K, 0u, n_pairs, depth, x_q, x_scale, x_sum128, nullptr,
            scales, p1, p2, p3, p4, out, out_stride, nullptr, nullptr, false, nta_hint
        );
        return;
    }

    #pragma omp parallel num_threads(num_threads)
    {
        const int tid = omp_get_thread_num();
        const int nt  = omp_get_num_threads();
        const uint32_t pb = static_cast<uint32_t>((static_cast<uint64_t>(n_pairs) * tid) / nt);
        const uint32_t pe = static_cast<uint32_t>((static_cast<uint64_t>(n_pairs) * (tid + 1)) / nt);
        bispec_gemm_bitplane_range(
            M, K, pb, pe, depth, x_q, x_scale, x_sum128, nullptr,
            scales, p1, p2, p3, p4, out, out_stride, nullptr, nullptr, false, nta_hint
        );
    }
}

void bispec_expert_swiglu_prequant(
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t depth,
    int32_t M,
    const int8_t*  x_q,
    const float*   x_scale,
    const int32_t* x_sum128,
    const int32_t* token_indices,
    const float*   gate_weights,
    const uint8_t* base_seg,
    const uint8_t* p3_seg,
    const uint8_t* p4_seg,
    float* out,
    size_t out_stride,
    float* const* out_ptrs,
    bool accumulate,
    bool nta_hint,
    int num_threads,
    BispecExpertScratch& scratch
) {
    if (M <= 0) return;

    const CabpExpertLayout l = CabpExpertLayout::compute(n_embd, n_ff);
    scratch.ensure(static_cast<size_t>(M), n_embd, n_ff);

    const uint8_t* scales_base = base_seg;
    const uint8_t* p1_base     = base_seg + l.p1_offset;
    const uint8_t* p2_base     = base_seg + l.p2_offset;

    const auto* gate_scales = reinterpret_cast<const uint16_t*>(scales_base + l.gate_scale_off());
    const auto* up_scales   = reinterpret_cast<const uint16_t*>(scales_base + l.up_scale_off());
    const auto* down_scales = reinterpret_cast<const uint16_t*>(scales_base + l.down_scale_off());

    const auto* gate_p1 = reinterpret_cast<const uint64_t*>(p1_base + l.gate_plane_off());
    const auto* up_p1   = reinterpret_cast<const uint64_t*>(p1_base + l.up_plane_off());
    const auto* down_p1 = reinterpret_cast<const uint64_t*>(p1_base + l.down_plane_off());

    const auto* gate_p2 = (depth >= 2) ? reinterpret_cast<const uint64_t*>(p2_base + l.gate_plane_off()) : nullptr;
    const auto* up_p2   = (depth >= 2) ? reinterpret_cast<const uint64_t*>(p2_base + l.up_plane_off())   : nullptr;
    const auto* down_p2 = (depth >= 2) ? reinterpret_cast<const uint64_t*>(p2_base + l.down_plane_off()) : nullptr;

    const auto* gate_p3 = (depth >= 3 && p3_seg) ? reinterpret_cast<const uint64_t*>(p3_seg + l.gate_plane_off()) : nullptr;
    const auto* up_p3   = (depth >= 3 && p3_seg) ? reinterpret_cast<const uint64_t*>(p3_seg + l.up_plane_off())   : nullptr;
    const auto* down_p3 = (depth >= 3 && p3_seg) ? reinterpret_cast<const uint64_t*>(p3_seg + l.down_plane_off()) : nullptr;

    const auto* gate_p4 = (depth >= 4 && p4_seg) ? reinterpret_cast<const uint64_t*>(p4_seg + l.gate_plane_off()) : nullptr;
    const auto* up_p4   = (depth >= 4 && p4_seg) ? reinterpret_cast<const uint64_t*>(p4_seg + l.up_plane_off())   : nullptr;
    const auto* down_p4 = (depth >= 4 && p4_seg) ? reinterpret_cast<const uint64_t*>(p4_seg + l.down_plane_off()) : nullptr;

    float*   gate_buf = scratch.gate_buf.data();
    float*   up_buf   = scratch.up_buf.data();
    int8_t*  h_q      = scratch.h_q.data();
    float*   h_scale  = scratch.h_scale.data();
    int32_t* h_sum128 = scratch.h_sum128.data();

    const uint32_t f_pairs = n_ff / 2u;
    const uint32_t h_pairs = n_embd / 2u;
    const uint32_t n_gf    = n_ff / CABP_GROUP_SIZE;

    const int n_thr = (num_threads <= 1) ? 1 : num_threads;

    #pragma omp parallel num_threads(n_thr) if(n_thr > 1)
    {
        const int tid = (n_thr > 1) ? omp_get_thread_num() : 0;
        const int nt  = (n_thr > 1) ? omp_get_num_threads() : 1;

        // 1. Compute gate(x) and up(x) over disjoint row pairs [fp_b, fp_e).
        const uint32_t fp_b = static_cast<uint32_t>((static_cast<uint64_t>(f_pairs) * tid) / nt);
        const uint32_t fp_e = static_cast<uint32_t>((static_cast<uint64_t>(f_pairs) * (tid + 1)) / nt);

        if (fp_b < fp_e) {
            bispec_gemm_bitplane_range(
                M, n_embd, fp_b, fp_e, depth, x_q, x_scale, x_sum128, token_indices,
                gate_scales, gate_p1, gate_p2, gate_p3, gate_p4,
                gate_buf, n_ff, nullptr, nullptr, false, nta_hint
            );
            bispec_gemm_bitplane_range(
                M, n_embd, fp_b, fp_e, depth, x_q, x_scale, x_sum128, token_indices,
                up_scales, up_p1, up_p2, up_p3, up_p4,
                up_buf, n_ff, nullptr, nullptr, false, nta_hint
            );

            // 2. Immediately fuse h = silu(gate) * up and quantize owned [2*fp_b, 2*fp_e) groups!
            // Note: since fp_b/fp_e may not align to 16 row pairs (=32 elements),
            // handle silu*up here and quantize after a barrier on aligned 32-elem groups.
            for (int32_t m = 0; m < M; ++m) {
                float* gm = gate_buf + static_cast<size_t>(m) * n_ff;
                const float* um = up_buf + static_cast<size_t>(m) * n_ff;
                for (uint32_t i = 2u * fp_b; i < 2u * fp_e; ++i) {
                    gm[i] = fast_silu(gm[i]) * um[i];
                }
            }
        }

        #pragma omp barrier

        // 3. Quantize h[0..M-1] across tokens (or groups if M == 1).
        if (M == 1) {
            const uint32_t gb = static_cast<uint32_t>((static_cast<uint64_t>(n_gf) * tid) / nt);
            const uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(n_gf) * (tid + 1)) / nt);
            if (gb < ge) {
                quantize_act_i8_g32(
                    gate_buf + static_cast<size_t>(gb) * CABP_GROUP_SIZE,
                    1,
                    (ge - gb) * CABP_GROUP_SIZE,
                    h_q + static_cast<size_t>(gb) * CABP_GROUP_SIZE,
                    h_scale + gb,
                    h_sum128 + gb
                );
            }
        } else {
            for (int32_t m = tid; m < M; m += nt) {
                quantize_act_i8_g32(
                    gate_buf + static_cast<size_t>(m) * n_ff,
                    1,
                    n_ff,
                    h_q + static_cast<size_t>(m) * n_ff,
                    h_scale + static_cast<size_t>(m) * n_gf,
                    h_sum128 + static_cast<size_t>(m) * n_gf
                );
            }
        }

        #pragma omp barrier

        // 4. Compute down(h) and scale-accumulate by gate_weights directly into output!
        const uint32_t hp_b = static_cast<uint32_t>((static_cast<uint64_t>(h_pairs) * tid) / nt);
        const uint32_t hp_e = static_cast<uint32_t>((static_cast<uint64_t>(h_pairs) * (tid + 1)) / nt);
        if (hp_b < hp_e) {
            bispec_gemm_bitplane_range(
                M, n_ff, hp_b, hp_e, depth, h_q, h_scale, h_sum128, nullptr,
                down_scales, down_p1, down_p2, down_p3, down_p4,
                out, out_stride, out_ptrs, gate_weights, accumulate, nta_hint
            );
        }
    }
}

void bispec_expert_swiglu(
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t depth,
    int32_t M,
    const float*   x,
    const float*   gate_weights,
    const uint8_t* base_seg,
    const uint8_t* p3_seg,
    const uint8_t* p4_seg,
    float* out,
    bool accumulate,
    bool nta_hint,
    int num_threads,
    BispecExpertScratch* scratch_opt
) {
    if (M <= 0) return;
    static thread_local BispecExpertScratch tls_scratch;
    BispecExpertScratch& scratch = scratch_opt ? *scratch_opt : tls_scratch;
    scratch.ensure(static_cast<size_t>(M), n_embd, n_ff);

    quantize_act_i8_g32(x, M, n_embd, scratch.x_q.data(), scratch.x_scale.data(), scratch.x_sum128.data());

    bispec_expert_swiglu_prequant(
        n_embd, n_ff, depth, M,
        scratch.x_q.data(), scratch.x_scale.data(), scratch.x_sum128.data(),
        nullptr, gate_weights, base_seg, p3_seg, p4_seg,
        out, n_embd, nullptr, accumulate, nta_hint, num_threads, scratch
    );
}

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
) {
    if (M <= 0 || gb >= ge) return;

    const CabpExpertLayout l = CabpExpertLayout::compute(n_embd, n_ff);
    const uint8_t* scales_base = base_seg;
    const uint8_t* p1_base     = base_seg + l.p1_offset;
    const uint8_t* p2_base     = base_seg + l.p2_offset;

    const auto* gate_scales = reinterpret_cast<const uint16_t*>(scales_base + l.gate_scale_off());
    const auto* up_scales   = reinterpret_cast<const uint16_t*>(scales_base + l.up_scale_off());

    const auto* gate_p1 = reinterpret_cast<const uint64_t*>(p1_base + l.gate_plane_off());
    const auto* up_p1   = reinterpret_cast<const uint64_t*>(p1_base + l.up_plane_off());

    const auto* gate_p2 = (depth >= 2) ? reinterpret_cast<const uint64_t*>(p2_base + l.gate_plane_off()) : nullptr;
    const auto* up_p2   = (depth >= 2) ? reinterpret_cast<const uint64_t*>(p2_base + l.up_plane_off())   : nullptr;

    const auto* gate_p3 = (depth >= 3 && p3_seg) ? reinterpret_cast<const uint64_t*>(p3_seg + l.gate_plane_off()) : nullptr;
    const auto* up_p3   = (depth >= 3 && p3_seg) ? reinterpret_cast<const uint64_t*>(p3_seg + l.up_plane_off())   : nullptr;

    const auto* gate_p4 = (depth >= 4 && p4_seg) ? reinterpret_cast<const uint64_t*>(p4_seg + l.gate_plane_off()) : nullptr;
    const auto* up_p4   = (depth >= 4 && p4_seg) ? reinterpret_cast<const uint64_t*>(p4_seg + l.up_plane_off())   : nullptr;

    float*   gate_buf = scratch.gate_buf.data();
    float*   up_buf   = scratch.up_buf.data();
    int8_t*  h_q      = scratch.h_q.data();
    float*   h_scale  = scratch.h_scale.data();
    int32_t* h_sum128 = scratch.h_sum128.data();

    const uint32_t n_gf = n_ff / CABP_GROUP_SIZE;
    const uint32_t fp_b = gb * (CABP_GROUP_SIZE / 2u);
    const uint32_t fp_e = ge * (CABP_GROUP_SIZE / 2u);

    bispec_gemm_bitplane_range(
        M, n_embd, fp_b, fp_e, depth, x_q, x_scale, x_sum128, token_indices,
        gate_scales, gate_p1, gate_p2, gate_p3, gate_p4,
        gate_buf, n_ff, nullptr, nullptr, false, nta_hint
    );
    bispec_gemm_bitplane_range(
        M, n_embd, fp_b, fp_e, depth, x_q, x_scale, x_sum128, token_indices,
        up_scales, up_p1, up_p2, up_p3, up_p4,
        up_buf, n_ff, nullptr, nullptr, false, nta_hint
    );

    const uint32_t col_b = gb * CABP_GROUP_SIZE;
    const uint32_t col_n = (ge - gb) * CABP_GROUP_SIZE;
    for (int32_t m = 0; m < M; ++m) {
        float* gm       = gate_buf + static_cast<size_t>(m) * n_ff + col_b;
        const float* um = up_buf   + static_cast<size_t>(m) * n_ff + col_b;
        for (uint32_t i = 0; i < col_n; ++i) {
            gm[i] = fast_silu(gm[i]) * um[i];
        }
        quantize_act_i8_g32(
            gm, 1, col_n,
            h_q      + static_cast<size_t>(m) * n_ff + col_b,
            h_scale  + static_cast<size_t>(m) * n_gf + gb,
            h_sum128 + static_cast<size_t>(m) * n_gf + gb
        );
    }
}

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
) {
    if (M <= 0 || hp_b >= hp_e) return;

    const CabpExpertLayout l = CabpExpertLayout::compute(n_embd, n_ff);
    const uint8_t* scales_base = base_seg;
    const uint8_t* p1_base     = base_seg + l.p1_offset;
    const uint8_t* p2_base     = base_seg + l.p2_offset;

    const auto* down_scales = reinterpret_cast<const uint16_t*>(scales_base + l.down_scale_off());
    const auto* down_p1 = reinterpret_cast<const uint64_t*>(p1_base + l.down_plane_off());
    const auto* down_p2 = (depth >= 2) ? reinterpret_cast<const uint64_t*>(p2_base + l.down_plane_off()) : nullptr;
    const auto* down_p3 = (depth >= 3 && p3_seg) ? reinterpret_cast<const uint64_t*>(p3_seg + l.down_plane_off()) : nullptr;
    const auto* down_p4 = (depth >= 4 && p4_seg) ? reinterpret_cast<const uint64_t*>(p4_seg + l.down_plane_off()) : nullptr;

    bispec_gemm_bitplane_range(
        M, n_ff, hp_b, hp_e, depth,
        scratch.h_q.data(), scratch.h_scale.data(), scratch.h_sum128.data(), nullptr,
        down_scales, down_p1, down_p2, down_p3, down_p4,
        out, out_stride, out_ptrs, gate_weights, accumulate, nta_hint
    );
}

static inline void insert_topk_desc(float score, int32_t id, int32_t k, float* top_scores, int32_t* top_ids) {
    if (score > top_scores[k - 1]) {
        int32_t pos = k - 1;
        while (pos > 0 && score > top_scores[pos - 1]) {
            top_scores[pos] = top_scores[pos - 1];
            top_ids[pos]    = top_ids[pos - 1];
            --pos;
        }
        top_scores[pos] = score;
        top_ids[pos]    = id;
    }
}

size_t bispec_router_topk_f32(
    const float* W,
    size_t row_stride_floats,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
) {
    if (!W || !x || !out_ids || n_exp <= 0 || n_embd <= 0 || k <= 0) return 0;
    const int32_t kk = (k < n_exp) ? k : n_exp;
    constexpr int32_t MAX_K = 16;
    const int32_t cap = (kk <= MAX_K) ? kk : MAX_K;
    float   top_scores[MAX_K];
    int32_t top_ids[MAX_K];
    for (int32_t i = 0; i < cap; ++i) {
        top_scores[i] = -1e30f;
        top_ids[i]    = -1;
    }

    int32_t e = 0;
    for (; e + 4 <= n_exp; e += 4) {
        const float* r0 = W + static_cast<size_t>(e + 0) * row_stride_floats;
        const float* r1 = W + static_cast<size_t>(e + 1) * row_stride_floats;
        const float* r2 = W + static_cast<size_t>(e + 2) * row_stride_floats;
        const float* r3 = W + static_cast<size_t>(e + 3) * row_stride_floats;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        int32_t d = 0;
        for (; d + 16 <= n_embd; d += 16) {
            const __m512 vx = _mm512_loadu_ps(x + d);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + d), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + d), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + d), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + d), vx, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        for (; d < n_embd; ++d) {
            const float xv = x[d];
            s0 += r0[d] * xv;
            s1 += r1[d] * xv;
            s2 += r2[d] * xv;
            s3 += r3[d] * xv;
        }
        insert_topk_desc(s0, e + 0, cap, top_scores, top_ids);
        insert_topk_desc(s1, e + 1, cap, top_scores, top_ids);
        insert_topk_desc(s2, e + 2, cap, top_scores, top_ids);
        insert_topk_desc(s3, e + 3, cap, top_scores, top_ids);
    }

    for (; e < n_exp; ++e) {
        const float* r = W + static_cast<size_t>(e) * row_stride_floats;
        __m512 a = _mm512_setzero_ps();
        int32_t d = 0;
        for (; d + 16 <= n_embd; d += 16) {
            a = _mm512_fmadd_ps(_mm512_loadu_ps(r + d), _mm512_loadu_ps(x + d), a);
        }
        float s = _mm512_reduce_add_ps(a);
        for (; d < n_embd; ++d) s += r[d] * x[d];
        insert_topk_desc(s, e, cap, top_scores, top_ids);
    }

    size_t n_valid = 0;
    for (int32_t i = 0; i < cap; ++i) {
        if (top_ids[i] >= 0) out_ids[n_valid++] = top_ids[i];
    }
    return n_valid;
}

size_t bispec_router_topk_f16(
    const uint16_t* W,
    size_t row_stride_elems,
    const float* x,
    int32_t n_exp,
    int32_t n_embd,
    int32_t k,
    int32_t* out_ids
) {
    if (!W || !x || !out_ids || n_exp <= 0 || n_embd <= 0 || k <= 0) return 0;
    const int32_t kk = (k < n_exp) ? k : n_exp;
    constexpr int32_t MAX_K = 16;
    const int32_t cap = (kk <= MAX_K) ? kk : MAX_K;
    float   top_scores[MAX_K];
    int32_t top_ids[MAX_K];
    for (int32_t i = 0; i < cap; ++i) {
        top_scores[i] = -1e30f;
        top_ids[i]    = -1;
    }

    int32_t e = 0;
    for (; e + 4 <= n_exp; e += 4) {
        const uint16_t* r0 = W + static_cast<size_t>(e + 0) * row_stride_elems;
        const uint16_t* r1 = W + static_cast<size_t>(e + 1) * row_stride_elems;
        const uint16_t* r2 = W + static_cast<size_t>(e + 2) * row_stride_elems;
        const uint16_t* r3 = W + static_cast<size_t>(e + 3) * row_stride_elems;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        int32_t d = 0;
        for (; d + 16 <= n_embd; d += 16) {
            const __m512 vx = _mm512_loadu_ps(x + d);
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + d))), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + d))), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + d))), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + d))), vx, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        for (; d < n_embd; ++d) {
            const float xv = x[d];
            s0 += cabp_fp16_to_fp32(r0[d]) * xv;
            s1 += cabp_fp16_to_fp32(r1[d]) * xv;
            s2 += cabp_fp16_to_fp32(r2[d]) * xv;
            s3 += cabp_fp16_to_fp32(r3[d]) * xv;
        }
        insert_topk_desc(s0, e + 0, cap, top_scores, top_ids);
        insert_topk_desc(s1, e + 1, cap, top_scores, top_ids);
        insert_topk_desc(s2, e + 2, cap, top_scores, top_ids);
        insert_topk_desc(s3, e + 3, cap, top_scores, top_ids);
    }

    for (; e < n_exp; ++e) {
        const uint16_t* r = W + static_cast<size_t>(e) * row_stride_elems;
        __m512 a = _mm512_setzero_ps();
        int32_t d = 0;
        for (; d + 16 <= n_embd; d += 16) {
            a = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + d))), _mm512_loadu_ps(x + d), a);
        }
        float s = _mm512_reduce_add_ps(a);
        for (; d < n_embd; ++d) s += cabp_fp16_to_fp32(r[d]) * x[d];
        insert_topk_desc(s, e, cap, top_scores, top_ids);
    }

    size_t n_valid = 0;
    for (int32_t i = 0; i < cap; ++i) {
        if (top_ids[i] >= 0) out_ids[n_valid++] = top_ids[i];
    }
    return n_valid;
}

} // namespace bispec
