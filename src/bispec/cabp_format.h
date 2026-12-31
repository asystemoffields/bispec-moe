#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <immintrin.h>

namespace bispec {

inline constexpr char     CABP_MAGIC[8]   = {'C', 'A', 'B', 'P', '0', '0', '0', '1'};
inline constexpr uint32_t CABP_VERSION    = 1u;
inline constexpr size_t   CABP_ALIGN      = 4096u;
inline constexpr uint32_t CABP_GROUP_SIZE = 32u;

// Exact Gaussian Lloyd-Max sorted binary-tree codebook constants (verified optimal
// on Gaussian + heavy-tailed Student-t distributions).
inline constexpr float CABP_S_I8 = 45.892823f;

// Signed INT8 LUTs (exact symmetric).
alignas(16) inline constexpr int8_t CABP_LUT4_I8[16] = {
    -127, -96, -75, -58, -44, -30, -18, -6,
       6,  18,  30,  44,  58,  75,  96, 127
};
alignas(16) inline constexpr int8_t CABP_LUT3_I8[16] = {
    -104, -65, -37, -12, 12, 37, 65, 104,
       0,   0,   0,   0,  0,  0,  0,   0
};
alignas(16) inline constexpr int8_t CABP_LUT2_I8[16] = {
    -74, -23, 23, 74,
      0,   0,  0,  0, 0, 0, 0, 0, 0, 0, 0, 0
};
alignas(16) inline constexpr int8_t CABP_LUT1_I8[16] = {
    -37, 37, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

// Unsigned UINT8 LUTs = LUT_I8 + 128 for zero-metadata _mm512_dpbusd_epi32:
//   dot(w_i8, x_i8) = dpbusd(w_u8, x_i8) - 128 * sum(x_i8)
// All active entries sit in [1..255].
alignas(16) inline constexpr uint8_t CABP_LUT4_U8[16] = {
      1,  32,  53,  70,  84,  98, 110, 122,
    134, 146, 158, 172, 186, 203, 224, 255
};
alignas(16) inline constexpr uint8_t CABP_LUT3_U8[16] = {
     24,  63,  91, 116, 140, 165, 193, 232,
      0,   0,   0,   0,   0,   0,   0,   0
};
alignas(16) inline constexpr uint8_t CABP_LUT2_U8[16] = {
     54, 105, 151, 202,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0
};
alignas(16) inline constexpr uint8_t CABP_LUT1_U8[16] = {
     91, 165,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0
};

inline constexpr const int8_t* cabp_lut_i8(uint8_t depth) {
    switch (depth) {
        case 1:  return CABP_LUT1_I8;
        case 2:  return CABP_LUT2_I8;
        case 3:  return CABP_LUT3_I8;
        default: return CABP_LUT4_I8;
    }
}

inline constexpr const uint8_t* cabp_lut_u8(uint8_t depth) {
    switch (depth) {
        case 1:  return CABP_LUT1_U8;
        case 2:  return CABP_LUT2_U8;
        case 3:  return CABP_LUT3_U8;
        default: return CABP_LUT4_U8;
    }
}

inline constexpr size_t cabp_align_up(size_t n, size_t align = CABP_ALIGN) {
    return (n + align - 1u) & ~(align - 1u);
}

inline constexpr uint64_t cabp_align_up_u64(uint64_t n, uint64_t align = CABP_ALIGN) {
    return (n + align - 1u) & ~(align - 1u);
}

inline uint16_t cabp_fp32_to_fp16(float v) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        return static_cast<uint16_t>(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

inline float cabp_fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

// Per-expert tensor geometry inside Base / P3 / P4 segments.
// Order inside Scales, P1, P2, P3, P4: [gate | up | down]
struct CabpExpertLayout {
    size_t gate_scale_bytes;
    size_t up_scale_bytes;
    size_t down_scale_bytes;
    size_t scales_raw_bytes;
    size_t scales_seg_bytes; // padded to 4 KiB

    size_t gate_plane_bytes;
    size_t up_plane_bytes;
    size_t down_plane_bytes;
    size_t plane_raw_bytes;
    size_t plane_bytes;      // padded to 4 KiB (size of P3 or P4 segment)

    size_t p1_offset;        // inside Base segment (= scales_seg_bytes)
    size_t p2_offset;        // inside Base segment (= scales_seg_bytes + plane_bytes)
    size_t base_bytes;       // scales_seg_bytes + 2 * plane_bytes (always 4 KiB aligned)

    size_t gate_scale_off() const { return 0; }
    size_t up_scale_off()   const { return gate_scale_bytes; }
    size_t down_scale_off() const { return gate_scale_bytes + up_scale_bytes; }

    size_t gate_plane_off() const { return 0; }
    size_t up_plane_off()   const { return gate_plane_bytes; }
    size_t down_plane_off() const { return gate_plane_bytes + up_plane_bytes; }

    static constexpr CabpExpertLayout compute(uint32_t n_embd, uint32_t n_ff) {
        CabpExpertLayout l{};
        const size_t H = n_embd;
        const size_t F = n_ff;
        // Scales: FP16 per 32-weight group = 2 bytes per 32 weights
        l.gate_scale_bytes = (F * H / CABP_GROUP_SIZE) * sizeof(uint16_t);
        l.up_scale_bytes   = (F * H / CABP_GROUP_SIZE) * sizeof(uint16_t);
        l.down_scale_bytes = (H * F / CABP_GROUP_SIZE) * sizeof(uint16_t);
        l.scales_raw_bytes = l.gate_scale_bytes + l.up_scale_bytes + l.down_scale_bytes;
        l.scales_seg_bytes = cabp_align_up(l.scales_raw_bytes);

        // Bitplane: 1 bit per weight = 1 byte per 8 weights
        l.gate_plane_bytes = (F * H) / 8u;
        l.up_plane_bytes   = (F * H) / 8u;
        l.down_plane_bytes = (H * F) / 8u;
        l.plane_raw_bytes  = l.gate_plane_bytes + l.up_plane_bytes + l.down_plane_bytes;
        l.plane_bytes      = cabp_align_up(l.plane_raw_bytes);

        l.p1_offset  = l.scales_seg_bytes;
        l.p2_offset  = l.scales_seg_bytes + l.plane_bytes;
        l.base_bytes = l.scales_seg_bytes + 2u * l.plane_bytes;
        return l;
    }
};

// On-disk 4 KiB-aligned CABP v1 header.
//
// File layout (every section 4 KiB aligned for O_DIRECT):
//   [0, 4096)                                 : CabpHeader
//   [4096, base_section_offset)               : Metadata table
//       - logical_to_disk[n_layer][n_expert]  : int32_t at meta_offset
//       - error_profile[n_layer][n_expert][4] : float at error_profile_offset
//   [base_section_offset, suffix_section_offset) : Section A (Bases, per layer in clique disk order)
//   [suffix_section_offset, total_file_bytes)    : Section B (Suffix (P3,P4) pairs, per layer in clique disk order)
struct alignas(CABP_ALIGN) CabpHeader {
    char     magic[8];              // "CABP0001"
    uint32_t version;               // 1
    uint32_t flags;                 // bit 0..31 reserved (0)
    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t n_embd;                // H (must be even and divisible by 32)
    uint32_t n_ff;                  // F (must be even and divisible by 32)
    uint32_t group_size;            // 32
    uint32_t reserved0;
    uint64_t base_bytes;            // 4 KiB-aligned Base segment size per expert
    uint64_t plane_bytes;           // 4 KiB-aligned single plane segment size (P3 or P4)
    uint64_t scales_seg_bytes;      // 4 KiB-aligned scales segment size inside Base
    uint64_t layer_base_stride;     // n_expert * base_bytes
    uint64_t layer_suffix_stride;   // n_expert * 2 * plane_bytes
    uint64_t layer_stride_bytes;    // layer_base_stride + layer_suffix_stride
    uint64_t meta_offset;           // 4096
    uint64_t error_profile_offset;  // 64-byte aligned inside metadata table
    uint64_t base_section_offset;   // 4 KiB-aligned start of Section A
    uint64_t suffix_section_offset; // 4 KiB-aligned start of Section B
    uint64_t total_file_bytes;      // 4 KiB-aligned total file size
    uint8_t  padding[CABP_ALIGN - 128];

    static CabpHeader make(uint32_t n_layer_, uint32_t n_expert_,
                           uint32_t n_embd_, uint32_t n_ff_,
                           uint32_t flags_ = 0) {
        CabpHeader h{};
        std::memcpy(h.magic, CABP_MAGIC, 8);
        h.version    = CABP_VERSION;
        h.flags      = flags_;
        h.n_layer    = n_layer_;
        h.n_expert   = n_expert_;
        h.n_embd     = n_embd_;
        h.n_ff       = n_ff_;
        h.group_size = CABP_GROUP_SIZE;

        const CabpExpertLayout el = CabpExpertLayout::compute(n_embd_, n_ff_);
        h.base_bytes          = el.base_bytes;
        h.plane_bytes         = el.plane_bytes;
        h.scales_seg_bytes    = el.scales_seg_bytes;
        h.layer_base_stride   = static_cast<uint64_t>(n_expert_) * h.base_bytes;
        h.layer_suffix_stride = static_cast<uint64_t>(n_expert_) * 2u * h.plane_bytes;
        h.layer_stride_bytes  = h.layer_base_stride + h.layer_suffix_stride;

        const uint64_t l2d_bytes = static_cast<uint64_t>(n_layer_) * n_expert_ * sizeof(int32_t);
        const uint64_t err_bytes = static_cast<uint64_t>(n_layer_) * n_expert_ * 4u * sizeof(float);
        h.meta_offset           = CABP_ALIGN;
        h.error_profile_offset  = h.meta_offset + cabp_align_up_u64(l2d_bytes, 64u);
        h.base_section_offset   = cabp_align_up_u64(h.error_profile_offset + err_bytes, CABP_ALIGN);
        h.suffix_section_offset = h.base_section_offset + static_cast<uint64_t>(n_layer_) * h.layer_base_stride;
        h.total_file_bytes      = h.suffix_section_offset + static_cast<uint64_t>(n_layer_) * h.layer_suffix_stride;
        return h;
    }

    bool validate() const {
        if (std::memcmp(magic, CABP_MAGIC, 8) != 0) return false;
        if (version != CABP_VERSION) return false;
        if (group_size != CABP_GROUP_SIZE) return false;
        if (n_layer == 0 || n_expert == 0) return false;
        if (n_embd == 0 || n_ff == 0) return false;
        if ((n_embd % 32u) != 0 || (n_ff % 32u) != 0) return false;
        if ((n_embd % 2u) != 0 || (n_ff % 2u) != 0) return false;
        if ((base_bytes % CABP_ALIGN) != 0 || (plane_bytes % CABP_ALIGN) != 0) return false;
        if ((scales_seg_bytes % CABP_ALIGN) != 0) return false;
        if ((base_section_offset % CABP_ALIGN) != 0 || (suffix_section_offset % CABP_ALIGN) != 0) return false;
        if ((total_file_bytes % CABP_ALIGN) != 0) return false;
        const CabpExpertLayout el = CabpExpertLayout::compute(n_embd, n_ff);
        if (base_bytes != el.base_bytes || plane_bytes != el.plane_bytes || scales_seg_bytes != el.scales_seg_bytes) {
            return false;
        }
        return true;
    }

    uint64_t base_file_offset(uint32_t il, uint32_t disk_e) const {
        return base_section_offset +
               static_cast<uint64_t>(il) * layer_base_stride +
               static_cast<uint64_t>(disk_e) * base_bytes;
    }

    uint64_t p3_file_offset(uint32_t il, uint32_t disk_e) const {
        return suffix_section_offset +
               static_cast<uint64_t>(il) * layer_suffix_stride +
               static_cast<uint64_t>(disk_e) * (2u * plane_bytes);
    }

    uint64_t p4_file_offset(uint32_t il, uint32_t disk_e) const {
        return p3_file_offset(il, disk_e) + plane_bytes;
    }
};

static_assert(sizeof(CabpHeader) == CABP_ALIGN, "CabpHeader must be exactly 4096 bytes");

// Quantize a row-major FP32 matrix W[n_out, n_in] into paired-row SIMD CABP layout.
//   n_out must be even; n_in must be divisible by 32.
//   Outputs:
//     scales_out: uint16_t[(n_out/2) * (n_in/32) * 2]  (interleaved [d_{2p,g}, d_{2p+1,g}])
//     p1_out..p4_out: uint64_t[(n_out/2) * (n_in/32)]
//         bits  0..31: row 2*p   group g
//         bits 32..63: row 2*p+1 group g
//   Optional:
//     sum_sq_w_out: accumulated sum(w^2)
//     sum_sq_err_out[4]: accumulated sum((w - w_deq_b)^2) for b=1,2,3,4
inline void cabp_quantize_matrix(
    const float* W,
    uint32_t n_out,
    uint32_t n_in,
    uint16_t* scales_out,
    uint64_t* p1_out,
    uint64_t* p2_out,
    uint64_t* p3_out,
    uint64_t* p4_out,
    double* sum_sq_w_out = nullptr,
    double* sum_sq_err_out = nullptr
) {
    float c4[16];
    for (int k = 0; k < 16; ++k) {
        c4[k] = static_cast<float>(CABP_LUT4_I8[k]) / CABP_S_I8;
    }

    const uint32_t n_pairs    = n_out / 2u;
    const uint32_t n_groups_k = n_in / CABP_GROUP_SIZE;

    double sum_sq_w = 0.0;
    double sum_sq_err[4] = {0.0, 0.0, 0.0, 0.0};

    auto quant_group = [&](const float* w, uint16_t& d_stored_out,
                           uint32_t& m1, uint32_t& m2, uint32_t& m3, uint32_t& m4) {
        double ss = 0.0;
        for (uint32_t i = 0; i < CABP_GROUP_SIZE; ++i) {
            ss += static_cast<double>(w[i]) * static_cast<double>(w[i]);
        }
        sum_sq_w += ss;

        float s = static_cast<float>(std::sqrt(ss / static_cast<double>(CABP_GROUP_SIZE)));
        m1 = m2 = m3 = m4 = 0u;
        if (s < 1e-12f) {
            d_stored_out = 0u;
            return;
        }

        uint8_t q[CABP_GROUP_SIZE]{};
        for (int iter = 0; iter < 3; ++iter) {
            const float inv_s = (s > 1e-30f) ? (1.0f / s) : 0.0f;
            double num = 0.0;
            double den = 0.0;
            for (uint32_t i = 0; i < CABP_GROUP_SIZE; ++i) {
                const float wn = w[i] * inv_s;
                int best_k = 0;
                float best_d = std::fabs(wn - c4[0]);
                for (int k = 1; k < 16; ++k) {
                    const float d = std::fabs(wn - c4[k]);
                    if (d < best_d) {
                        best_d = d;
                        best_k = k;
                    }
                }
                q[i] = static_cast<uint8_t>(best_k);
                num += static_cast<double>(w[i]) * static_cast<double>(c4[best_k]);
                den += static_cast<double>(c4[best_k]) * static_cast<double>(c4[best_k]);
            }
            if (den > 1e-30) {
                const float s_new = static_cast<float>(num / den);
                if (s_new > 1e-12f) s = s_new;
            }
        }

        // Final nearest-leaf assignment under converged s (consistent with stored FP16 scale).
        const uint16_t d_h = cabp_fp32_to_fp16(s / CABP_S_I8);
        d_stored_out = d_h;
        const float d_f = cabp_fp16_to_fp32(d_h);

        for (uint32_t i = 0; i < CABP_GROUP_SIZE; ++i) {
            const uint8_t code = q[i];
            const uint32_t bit = 1u << i;
            if (code & 0x8u) m1 |= bit;
            if (code & 0x4u) m2 |= bit;
            if (code & 0x2u) m3 |= bit;
            if (code & 0x1u) m4 |= bit;
        }

        if (sum_sq_err_out) {
            for (uint32_t i = 0; i < CABP_GROUP_SIZE; ++i) {
                const double wf = static_cast<double>(w[i]);
                const uint8_t c = q[i];
                for (int b = 1; b <= 4; ++b) {
                    const uint8_t cb = static_cast<uint8_t>(c >> (4 - b));
                    const double wd = static_cast<double>(d_f) * static_cast<double>(cabp_lut_i8(static_cast<uint8_t>(b))[cb]);
                    const double diff = wf - wd;
                    sum_sq_err[b - 1] += diff * diff;
                }
            }
        }
    };

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const float* row0 = W + static_cast<size_t>(2u * p) * n_in;
        const float* row1 = W + static_cast<size_t>(2u * p + 1u) * n_in;
        for (uint32_t g = 0; g < n_groups_k; ++g) {
            const size_t idx = static_cast<size_t>(p) * n_groups_k + g;
            uint16_t d0 = 0, d1 = 0;
            uint32_t lo1 = 0, lo2 = 0, lo3 = 0, lo4 = 0;
            uint32_t hi1 = 0, hi2 = 0, hi3 = 0, hi4 = 0;
            quant_group(row0 + g * CABP_GROUP_SIZE, d0, lo1, lo2, lo3, lo4);
            quant_group(row1 + g * CABP_GROUP_SIZE, d1, hi1, hi2, hi3, hi4);
            scales_out[idx * 2u]      = d0;
            scales_out[idx * 2u + 1u] = d1;
            p1_out[idx] = static_cast<uint64_t>(lo1) | (static_cast<uint64_t>(hi1) << 32);
            p2_out[idx] = static_cast<uint64_t>(lo2) | (static_cast<uint64_t>(hi2) << 32);
            p3_out[idx] = static_cast<uint64_t>(lo3) | (static_cast<uint64_t>(hi3) << 32);
            p4_out[idx] = static_cast<uint64_t>(lo4) | (static_cast<uint64_t>(hi4) << 32);
        }
    }

    if (sum_sq_w_out) *sum_sq_w_out += sum_sq_w;
    if (sum_sq_err_out) {
        for (int b = 0; b < 4; ++b) sum_sq_err_out[b] += sum_sq_err[b];
    }
}

// Quantize a full expert (gate[F,H], up[F,H], down[H,F]) directly into pre-allocated
// 4 KiB-aligned Base, P3, and P4 segments. Also outputs relative RMS error profile[4].
inline void cabp_quantize_expert(
    const float* gate_w,   // [n_ff, n_embd]
    const float* up_w,     // [n_ff, n_embd]
    const float* down_w,   // [n_embd, n_ff]
    uint32_t n_embd,
    uint32_t n_ff,
    uint8_t* base_seg,     // size >= layout.base_bytes
    uint8_t* p3_seg,       // size >= layout.plane_bytes
    uint8_t* p4_seg,       // size >= layout.plane_bytes
    float    error_profile[4]
) {
    const CabpExpertLayout l = CabpExpertLayout::compute(n_embd, n_ff);
    std::memset(base_seg, 0, l.base_bytes);
    std::memset(p3_seg,   0, l.plane_bytes);
    std::memset(p4_seg,   0, l.plane_bytes);

    uint8_t* scales_ptr = base_seg;
    uint8_t* p1_ptr     = base_seg + l.p1_offset;
    uint8_t* p2_ptr     = base_seg + l.p2_offset;

    double sum_sq_w = 0.0;
    double sum_sq_err[4] = {0.0, 0.0, 0.0, 0.0};

    cabp_quantize_matrix(
        gate_w, n_ff, n_embd,
        reinterpret_cast<uint16_t*>(scales_ptr + l.gate_scale_off()),
        reinterpret_cast<uint64_t*>(p1_ptr + l.gate_plane_off()),
        reinterpret_cast<uint64_t*>(p2_ptr + l.gate_plane_off()),
        reinterpret_cast<uint64_t*>(p3_seg + l.gate_plane_off()),
        reinterpret_cast<uint64_t*>(p4_seg + l.gate_plane_off()),
        &sum_sq_w, sum_sq_err
    );
    cabp_quantize_matrix(
        up_w, n_ff, n_embd,
        reinterpret_cast<uint16_t*>(scales_ptr + l.up_scale_off()),
        reinterpret_cast<uint64_t*>(p1_ptr + l.up_plane_off()),
        reinterpret_cast<uint64_t*>(p2_ptr + l.up_plane_off()),
        reinterpret_cast<uint64_t*>(p3_seg + l.up_plane_off()),
        reinterpret_cast<uint64_t*>(p4_seg + l.up_plane_off()),
        &sum_sq_w, sum_sq_err
    );
    cabp_quantize_matrix(
        down_w, n_embd, n_ff,
        reinterpret_cast<uint16_t*>(scales_ptr + l.down_scale_off()),
        reinterpret_cast<uint64_t*>(p1_ptr + l.down_plane_off()),
        reinterpret_cast<uint64_t*>(p2_ptr + l.down_plane_off()),
        reinterpret_cast<uint64_t*>(p3_seg + l.down_plane_off()),
        reinterpret_cast<uint64_t*>(p4_seg + l.down_plane_off()),
        &sum_sq_w, sum_sq_err
    );

    if (error_profile) {
        for (int b = 0; b < 4; ++b) {
            error_profile[b] = (sum_sq_w > 1e-30)
                ? static_cast<float>(std::sqrt(sum_sq_err[b] / sum_sq_w))
                : 0.0f;
        }
    }
}

// Reference FP32 dequantizer for unit testing and verification.
inline void cabp_dequantize_matrix(
    uint32_t n_out,
    uint32_t n_in,
    uint8_t depth,
    const uint16_t* scales,
    const uint64_t* p1,
    const uint64_t* p2,
    const uint64_t* p3,
    const uint64_t* p4,
    float* W_out
) {
    const int8_t* lut = cabp_lut_i8(depth);
    const uint32_t n_pairs    = n_out / 2u;
    const uint32_t n_groups_k = n_in / CABP_GROUP_SIZE;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        float* row0 = W_out + static_cast<size_t>(2u * p) * n_in;
        float* row1 = W_out + static_cast<size_t>(2u * p + 1u) * n_in;
        for (uint32_t g = 0; g < n_groups_k; ++g) {
            const size_t idx = static_cast<size_t>(p) * n_groups_k + g;
            const float d0 = cabp_fp16_to_fp32(scales[idx * 2u]);
            const float d1 = cabp_fp16_to_fp32(scales[idx * 2u + 1u]);
            const uint64_t m1 = p1[idx];
            const uint64_t m2 = (depth >= 2 && p2) ? p2[idx] : 0ull;
            const uint64_t m3 = (depth >= 3 && p3) ? p3[idx] : 0ull;
            const uint64_t m4 = (depth >= 4 && p4) ? p4[idx] : 0ull;

            for (uint32_t i = 0; i < CABP_GROUP_SIZE; ++i) {
                uint8_t c0 = static_cast<uint8_t>(((m1 >> i) & 1ull) << (depth - 1));
                uint8_t c1 = static_cast<uint8_t>(((m1 >> (32u + i)) & 1ull) << (depth - 1));
                if (depth >= 2) {
                    c0 |= static_cast<uint8_t>(((m2 >> i) & 1ull) << (depth - 2));
                    c1 |= static_cast<uint8_t>(((m2 >> (32u + i)) & 1ull) << (depth - 2));
                }
                if (depth >= 3) {
                    c0 |= static_cast<uint8_t>(((m3 >> i) & 1ull) << (depth - 3));
                    c1 |= static_cast<uint8_t>(((m3 >> (32u + i)) & 1ull) << (depth - 3));
                }
                if (depth >= 4) {
                    c0 |= static_cast<uint8_t>((m4 >> i) & 1ull);
                    c1 |= static_cast<uint8_t>((m4 >> (32u + i)) & 1ull);
                }
                row0[g * CABP_GROUP_SIZE + i] = d0 * static_cast<float>(lut[c0]);
                row1[g * CABP_GROUP_SIZE + i] = d1 * static_cast<float>(lut[c1]);
            }
        }
    }
}

} // namespace bispec
