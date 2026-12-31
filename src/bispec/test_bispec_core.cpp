#include "cabp_format.h"
#include "bispec_avx512.h"
#include "bispec_cache.h"
#include "bispec_engine.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace bispec;
using SteadyClock = std::chrono::steady_clock;

static double elapsed_ms(SteadyClock::time_point a, SteadyClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static size_t count_file_cached_pages(const std::string& path, size_t size_bytes) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return SIZE_MAX;
    void* addr = ::mmap(nullptr, size_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        return SIZE_MAX;
    }
    const size_t n_pages = (size_bytes + 4095u) / 4096u;
    std::vector<unsigned char> vec(n_pages, 0);
    size_t resident = SIZE_MAX;
    if (::mincore(addr, size_bytes, vec.data()) == 0) {
        resident = 0;
        for (unsigned char b : vec) {
            if (b & 1u) resident++;
        }
    }
    ::munmap(addr, size_bytes);
    ::close(fd);
    return resident;
}

static long long read_proc_meminfo_cached_kb() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Cached:", 0) == 0) {
            std::istringstream iss(line.substr(7));
            long long kb = 0;
            iss >> kb;
            return kb;
        }
    }
    return -1;
}

static float rel_l2_error(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (den < 1e-30) return static_cast<float>(std::sqrt(num));
    return static_cast<float>(std::sqrt(num / den));
}

static void ref_gemm_fp32(
    const float* X, int32_t M, uint32_t K,
    const float* W, uint32_t N_out,
    float* Y
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N_out;
        for (uint32_t r = 0; r < N_out; ++r) {
            const float* wr = W + static_cast<size_t>(r) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(xm[k]) * static_cast<double>(wr[k]);
            }
            ym[r] = static_cast<float>(acc);
        }
    }
}

static float ref_silu(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) return x;
    return x / (1.0f + std::exp(-x));
}

static void ref_expert_swiglu_deq(
    uint32_t H, uint32_t F, uint8_t depth, int32_t M,
    const float* X, const float* gate_weights,
    const uint8_t* base_seg, const uint8_t* p3_seg, const uint8_t* p4_seg,
    float* out
) {
    const CabpExpertLayout l = CabpExpertLayout::compute(H, F);
    const uint8_t* sc = base_seg;
    const uint8_t* p1 = base_seg + l.p1_offset;
    const uint8_t* p2 = base_seg + l.p2_offset;

    std::vector<float> Wg(static_cast<size_t>(F) * H);
    std::vector<float> Wu(static_cast<size_t>(F) * H);
    std::vector<float> Wd(static_cast<size_t>(H) * F);

    cabp_dequantize_matrix(F, H, depth,
        reinterpret_cast<const uint16_t*>(sc + l.gate_scale_off()),
        reinterpret_cast<const uint64_t*>(p1 + l.gate_plane_off()),
        reinterpret_cast<const uint64_t*>(p2 + l.gate_plane_off()),
        p3_seg ? reinterpret_cast<const uint64_t*>(p3_seg + l.gate_plane_off()) : nullptr,
        p4_seg ? reinterpret_cast<const uint64_t*>(p4_seg + l.gate_plane_off()) : nullptr,
        Wg.data());
    cabp_dequantize_matrix(F, H, depth,
        reinterpret_cast<const uint16_t*>(sc + l.up_scale_off()),
        reinterpret_cast<const uint64_t*>(p1 + l.up_plane_off()),
        reinterpret_cast<const uint64_t*>(p2 + l.up_plane_off()),
        p3_seg ? reinterpret_cast<const uint64_t*>(p3_seg + l.up_plane_off()) : nullptr,
        p4_seg ? reinterpret_cast<const uint64_t*>(p4_seg + l.up_plane_off()) : nullptr,
        Wu.data());
    cabp_dequantize_matrix(H, F, depth,
        reinterpret_cast<const uint16_t*>(sc + l.down_scale_off()),
        reinterpret_cast<const uint64_t*>(p1 + l.down_plane_off()),
        reinterpret_cast<const uint64_t*>(p2 + l.down_plane_off()),
        p3_seg ? reinterpret_cast<const uint64_t*>(p3_seg + l.down_plane_off()) : nullptr,
        p4_seg ? reinterpret_cast<const uint64_t*>(p4_seg + l.down_plane_off()) : nullptr,
        Wd.data());

    std::vector<float> G(static_cast<size_t>(M) * F);
    std::vector<float> U(static_cast<size_t>(M) * F);
    ref_gemm_fp32(X, M, H, Wg.data(), F, G.data());
    ref_gemm_fp32(X, M, H, Wu.data(), F, U.data());
    for (size_t i = 0; i < G.size(); ++i) G[i] = ref_silu(G[i]) * U[i];
    ref_gemm_fp32(G.data(), M, F, Wd.data(), H, out);
    if (gate_weights) {
        for (int32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < H; ++i) {
                out[static_cast<size_t>(m) * H + i] *= gate_weights[m];
            }
        }
    }
}

static void fill_gaussian(std::vector<float>& v, std::mt19937& rng, float stddev = 0.04f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    for (float& x : v) x = dist(rng);
}

static std::string g_cleanup_path;

static void check(bool cond, const char* msg) {
    if (!cond) {
        if (!g_cleanup_path.empty()) ::unlink(g_cleanup_path.c_str());
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static void test_format_and_codebook(std::mt19937& rng) {
    std::printf("=== Test 1: CABP v1 Format & Lloyd-Max Codebook ===\n");
    const CabpExpertLayout l = CabpExpertLayout::compute(2048, 512);
    check(sizeof(CabpHeader) == 4096, "Header size != 4096");
    check(l.scales_seg_bytes == 192u * 1024u, "scales != 192 KiB");
    check(l.scales_raw_bytes == l.scales_seg_bytes, "scales has unexpected padding");
    check(l.plane_bytes == 384u * 1024u, "plane != 384 KiB");
    check(l.plane_raw_bytes == l.plane_bytes, "plane has unexpected padding");
    check(l.base_bytes == 960u * 1024u, "base != 960 KiB");

    // Verify exact u8 = i8 + 128 and symmetry.
    for (int b = 1; b <= 4; ++b) {
        const int n = 1 << b;
        const int8_t* li = cabp_lut_i8(static_cast<uint8_t>(b));
        const uint8_t* lu = cabp_lut_u8(static_cast<uint8_t>(b));
        for (int k = 0; k < n; ++k) {
            check(static_cast<int>(lu[k]) == static_cast<int>(li[k]) + 128, "LUT u8 != i8 + 128");
            check(li[k] == -li[n - 1 - k], "LUT not symmetric");
        }
    }

    // Measure Gaussian SQNR/dB across b=1,2,3,4.
    const uint32_t H = 2048, F = 512;
    std::vector<float> wg(static_cast<size_t>(F) * H);
    std::vector<float> wu(static_cast<size_t>(F) * H);
    std::vector<float> wd(static_cast<size_t>(H) * F);
    fill_gaussian(wg, rng, 0.04f);
    fill_gaussian(wu, rng, 0.04f);
    fill_gaussian(wd, rng, 0.04f);

    std::vector<uint8_t> base(l.base_bytes), p3(l.plane_bytes), p4(l.plane_bytes);
    float ep[4] = {};
    cabp_quantize_expert(wg.data(), wu.data(), wd.data(), H, F, base.data(), p3.data(), p4.data(), ep);

    std::printf("  Qwen3-Next-80B layout: scales=%zu KiB, P1=P2=P3=P4=%zu KiB, Base=%zu KiB, Suffix=%zu KiB (0 B pad)\n",
                l.scales_seg_bytes / 1024, l.plane_bytes / 1024, l.base_bytes / 1024, (2 * l.plane_bytes) / 1024);
    std::printf("  Gaussian RMS error profile (dB): ");
    for (int b = 0; b < 4; ++b) {
        const double db = -20.0 * std::log10(static_cast<double>(ep[b]));
        std::printf("b=%d: %.4f (%.2f dB)%s", b + 1, ep[b], db, (b < 3 ? " | " : "\n"));
    }
    check(ep[0] > ep[1] && ep[1] > ep[2] && ep[2] > ep[3], "error_profile must strictly decrease with b");
    check(ep[3] < 0.12f, "b=4 Gaussian RMS error too high");
    std::printf("  [PASS]\n\n");
}

static void test_exact_int32_dot(std::mt19937& rng) {
    std::printf("=== Test 2: Exact INT32 Dot Product (0 error) ===\n");
    const uint32_t K = 512, N_out = 64;
    const int32_t ms[] = {1, 2, 4, 8, 16};

    std::vector<float> W(static_cast<size_t>(N_out) * K);
    fill_gaussian(W, rng, 0.05f);
    const size_t n_pairs = (N_out / 2) * (K / 32);
    std::vector<uint16_t> scales(n_pairs * 2);
    std::vector<uint64_t> p1(n_pairs), p2(n_pairs), p3(n_pairs), p4(n_pairs);
    cabp_quantize_matrix(W.data(), N_out, K, scales.data(), p1.data(), p2.data(), p3.data(), p4.data());

    std::uniform_int_distribution<int> idist(-127, 127);

    for (int b = 1; b <= 4; ++b) {
        const int8_t* lut = cabp_lut_i8(static_cast<uint8_t>(b));
        for (int32_t M : ms) {
            std::vector<int8_t> x_q(static_cast<size_t>(M) * K);
            std::vector<int32_t> x_sum128(static_cast<size_t>(M) * (K / 32));
            for (int32_t m = 0; m < M; ++m) {
                for (uint32_t g = 0; g < K / 32; ++g) {
                    int32_t s = 0;
                    for (uint32_t i = 0; i < 32; ++i) {
                        const int8_t v = static_cast<int8_t>(idist(rng));
                        x_q[static_cast<size_t>(m) * K + g * 32 + i] = v;
                        s += v;
                    }
                    x_sum128[static_cast<size_t>(m) * (K / 32) + g] = s * 128;
                }
            }

            std::vector<int32_t> got(static_cast<size_t>(M) * N_out, 0);
            bispec_dot_exact_i32(
                M, K, N_out, static_cast<uint8_t>(b),
                x_q.data(), x_sum128.data(),
                p1.data(),
                (b >= 2 ? p2.data() : nullptr),
                (b >= 3 ? p3.data() : nullptr),
                (b >= 4 ? p4.data() : nullptr),
                got.data()
            );

            // Scalar exact reference.
            for (uint32_t p = 0; p < N_out / 2; ++p) {
                for (int32_t m = 0; m < M; ++m) {
                    int32_t ref0 = 0, ref1 = 0;
                    for (uint32_t g = 0; g < K / 32; ++g) {
                        const size_t idx = static_cast<size_t>(p) * (K / 32) + g;
                        for (uint32_t i = 0; i < 32; ++i) {
                            uint8_t c0 = static_cast<uint8_t>(((p1[idx] >> i) & 1ull) << (b - 1));
                            uint8_t c1 = static_cast<uint8_t>(((p1[idx] >> (32 + i)) & 1ull) << (b - 1));
                            if (b >= 2) {
                                c0 |= static_cast<uint8_t>(((p2[idx] >> i) & 1ull) << (b - 2));
                                c1 |= static_cast<uint8_t>(((p2[idx] >> (32 + i)) & 1ull) << (b - 2));
                            }
                            if (b >= 3) {
                                c0 |= static_cast<uint8_t>(((p3[idx] >> i) & 1ull) << (b - 3));
                                c1 |= static_cast<uint8_t>(((p3[idx] >> (32 + i)) & 1ull) << (b - 3));
                            }
                            if (b >= 4) {
                                c0 |= static_cast<uint8_t>((p4[idx] >> i) & 1ull);
                                c1 |= static_cast<uint8_t>((p4[idx] >> (32 + i)) & 1ull);
                            }
                            const int32_t xv = x_q[static_cast<size_t>(m) * K + g * 32 + i];
                            ref0 += static_cast<int32_t>(lut[c0]) * xv;
                            ref1 += static_cast<int32_t>(lut[c1]) * xv;
                        }
                    }
                    check(got[static_cast<size_t>(m) * N_out + 2 * p] == ref0, "exact int32 dot mismatch row 2p");
                    check(got[static_cast<size_t>(m) * N_out + 2 * p + 1] == ref1, "exact int32 dot mismatch row 2p+1");
                }
            }
        }
    }
    std::printf("  All b in {1,2,3,4} x M in {1,2,4,8,16}: exact diff = 0\n");
    std::printf("  [PASS]\n\n");
}

static void test_gemm_and_swiglu_accuracy(std::mt19937& rng) {
    std::printf("=== Test 3: AVX-512 GEMM & SwiGLU Accuracy vs FP32 Dequant Ref ===\n");
    const uint32_t H = 512, F = 128;
    const CabpExpertLayout l = CabpExpertLayout::compute(H, F);

    std::vector<float> wg(static_cast<size_t>(F) * H);
    std::vector<float> wu(static_cast<size_t>(F) * H);
    std::vector<float> wd(static_cast<size_t>(H) * F);
    fill_gaussian(wg, rng, 0.04f);
    fill_gaussian(wu, rng, 0.04f);
    fill_gaussian(wd, rng, 0.04f);

    std::vector<uint8_t> base(l.base_bytes), p3(l.plane_bytes), p4(l.plane_bytes);
    float ep[4] = {};
    cabp_quantize_expert(wg.data(), wu.data(), wd.data(), H, F, base.data(), p3.data(), p4.data(), ep);

    const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(base.data() + l.gate_scale_off());
    const uint64_t* g_p1 = reinterpret_cast<const uint64_t*>(base.data() + l.p1_offset + l.gate_plane_off());
    const uint64_t* g_p2 = reinterpret_cast<const uint64_t*>(base.data() + l.p2_offset + l.gate_plane_off());
    const uint64_t* g_p3 = reinterpret_cast<const uint64_t*>(p3.data() + l.gate_plane_off());
    const uint64_t* g_p4 = reinterpret_cast<const uint64_t*>(p4.data() + l.gate_plane_off());

    const int32_t gemm_ms[] = {1, 2, 3, 4, 7, 8, 13, 16};
    for (int b = 1; b <= 4; ++b) {
        std::vector<float> Wdeq(static_cast<size_t>(F) * H);
        cabp_dequantize_matrix(F, H, static_cast<uint8_t>(b), g_sc, g_p1, g_p2,
                               b >= 3 ? g_p3 : nullptr, b >= 4 ? g_p4 : nullptr, Wdeq.data());
        float worst_rel = 0.0f;
        for (int32_t M : gemm_ms) {
            std::vector<float> X(static_cast<size_t>(M) * H);
            fill_gaussian(X, rng, 1.0f);
            std::vector<int8_t>  xq(static_cast<size_t>(M) * H);
            std::vector<float>   xs(static_cast<size_t>(M) * (H / 32));
            std::vector<int32_t> xb(static_cast<size_t>(M) * (H / 32));
            quantize_act_i8_g32(X.data(), M, H, xq.data(), xs.data(), xb.data());

            std::vector<float> got(static_cast<size_t>(M) * F, 0.0f);
            std::vector<float> ref(static_cast<size_t>(M) * F, 0.0f);
            bispec_gemm_bitplane(M, H, F, static_cast<uint8_t>(b), xq.data(), xs.data(), xb.data(),
                                 g_sc, g_p1, b >= 2 ? g_p2 : nullptr, b >= 3 ? g_p3 : nullptr, b >= 4 ? g_p4 : nullptr,
                                 got.data(), F, (M == 1), 4);
            ref_gemm_fp32(X.data(), M, H, Wdeq.data(), F, ref.data());
            const float err = rel_l2_error(got.data(), ref.data(), got.size());
            worst_rel = std::max(worst_rel, err);
            check(err < 0.015f, "GEMM relative L2 error >= 1.5%");
        }
        std::printf("  GEMM b=%d across M={1,2,3,4,7,8,13,16}: worst rel L2 = %.4f%%\n", b, worst_rel * 100.0f);
    }

    const int32_t sw_ms[] = {1, 2, 4, 8, 16};
    for (int b = 1; b <= 4; ++b) {
        float worst_rel = 0.0f;
        for (int32_t M : sw_ms) {
            std::vector<float> X(static_cast<size_t>(M) * H);
            std::vector<float> gw(static_cast<size_t>(M), 0.73f);
            for (int32_t m = 0; m < M; ++m) gw[m] = 0.2f + 0.15f * static_cast<float>(m % 5);
            fill_gaussian(X, rng, 1.0f);

            std::vector<float> got(static_cast<size_t>(M) * H, 0.0f);
            std::vector<float> ref(static_cast<size_t>(M) * H, 0.0f);
            bispec_expert_swiglu(H, F, static_cast<uint8_t>(b), M, X.data(), gw.data(),
                                 base.data(), b >= 3 ? p3.data() : nullptr, b >= 4 ? p4.data() : nullptr,
                                 got.data(), false, (M == 1), 4);
            ref_expert_swiglu_deq(H, F, static_cast<uint8_t>(b), M, X.data(), gw.data(),
                                  base.data(), b >= 3 ? p3.data() : nullptr, b >= 4 ? p4.data() : nullptr,
                                  ref.data());
            const float err = rel_l2_error(got.data(), ref.data(), got.size());
            worst_rel = std::max(worst_rel, err);
            check(err < 0.015f, "SwiGLU relative L2 error >= 1.5%");
        }
        std::printf("  SwiGLU b=%d across M={1,2,4,8,16}: worst rel L2 = %.4f%%\n", b, worst_rel * 100.0f);
    }
    std::printf("  [PASS]\n\n");
}

static void benchmark_kernel_4t(std::mt19937& rng) {
    std::printf("=== Test 4: 4-Thread Microbenchmark (Qwen3-Next-80B H=2048, F=512) ===\n");
    const uint32_t H = 2048, F = 512;
    const CabpExpertLayout l = CabpExpertLayout::compute(H, F);

    std::vector<float> wg(static_cast<size_t>(F) * H);
    std::vector<float> wu(static_cast<size_t>(F) * H);
    std::vector<float> wd(static_cast<size_t>(H) * F);
    fill_gaussian(wg, rng, 0.04f);
    fill_gaussian(wu, rng, 0.04f);
    fill_gaussian(wd, rng, 0.04f);

    std::vector<uint8_t> base(l.base_bytes), p3(l.plane_bytes), p4(l.plane_bytes);
    float ep[4] = {};
    cabp_quantize_expert(wg.data(), wu.data(), wd.data(), H, F, base.data(), p3.data(), p4.data(), ep);

    // Build an 8-expert ring buffer (~13.8 MiB) so inner loop exercises > L2 (2 MiB/core).
    constexpr size_t N_RING = 8;
    std::vector<std::vector<uint8_t>> bases(N_RING, base), p3s(N_RING, p3), p4s(N_RING, p4);

    BispecExpertScratch scratch;
    scratch.ensure(16, H, F);

    std::printf("  %4s %4s | %9s | %10s | %10s\n", "b", "M", "ms/expert", "eff W-GB/s", "GOP/s");
    std::printf("  ----------+-----------+------------+-----------\n");

    const int32_t ms[] = {1, 2, 4, 8};
    for (int b = 1; b <= 4; ++b) {
        // Active weight bytes read per expert at depth b: scales + b * plane_bytes.
        const double w_bytes = static_cast<double>(l.scales_seg_bytes + static_cast<size_t>(b) * l.plane_bytes);
        for (int32_t M : ms) {
            std::vector<float> X(static_cast<size_t>(M) * H);
            std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
            std::vector<float> gw(static_cast<size_t>(M), 1.0f);
            fill_gaussian(X, rng, 1.0f);
            quantize_act_i8_g32(X.data(), M, H, scratch.x_q.data(), scratch.x_scale.data(), scratch.x_sum128.data());

            // Warmup.
            for (int w = 0; w < 8; ++w) {
                bispec_expert_swiglu_prequant(
                    H, F, static_cast<uint8_t>(b), M,
                    scratch.x_q.data(), scratch.x_scale.data(), scratch.x_sum128.data(),
                    nullptr, gw.data(),
                    bases[w % N_RING].data(),
                    b >= 3 ? p3s[w % N_RING].data() : nullptr,
                    b >= 4 ? p4s[w % N_RING].data() : nullptr,
                    out.data(), H, nullptr, false, (M == 1), 4, scratch
                );
            }

            const int iters = (M == 1) ? 200 : (M == 2 ? 160 : 120);
            const auto t0 = SteadyClock::now();
            for (int i = 0; i < iters; ++i) {
                const size_t r = static_cast<size_t>(i) % N_RING;
                bispec_expert_swiglu_prequant(
                    H, F, static_cast<uint8_t>(b), M,
                    scratch.x_q.data(), scratch.x_scale.data(), scratch.x_sum128.data(),
                    nullptr, gw.data(),
                    bases[r].data(),
                    b >= 3 ? p3s[r].data() : nullptr,
                    b >= 4 ? p4s[r].data() : nullptr,
                    out.data(), H, nullptr, false, (M == 1), 4, scratch
                );
            }
            const auto t1 = SteadyClock::now();
            const double ms_per_exp = elapsed_ms(t0, t1) / iters;
            const double gb_s = (w_bytes / 1e9) / (ms_per_exp / 1e3);
            const double ops  = 2.0 * static_cast<double>(M) * 3.0 * H * F;
            const double gops = (ops / 1e9) / (ms_per_exp / 1e3);
            std::printf("  b=%-2d M=%-2d | %9.4f | %10.2f | %10.2f\n", b, M, ms_per_exp, gb_s, gops);
        }
    }
    std::printf("  [PASS]\n\n");
}

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(std::string p) : path(std::move(p)) { g_cleanup_path = path; }
    ~TempFileGuard() {
        if (!path.empty()) ::unlink(path.c_str());
        g_cleanup_path.clear();
    }
};

static bool pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            std::perror("pwrite");
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

static void test_odirect_iouring_4gib(std::mt19937& rng) {
    std::printf("=== Test 5: End-to-End 4.22 GiB O_DIRECT + io_uring + Suffix-First Cache ===\n");

    // Exact Qwen3-Next-80B expert dimensions: 5 layers x 512 experts = 2560 experts (~4.22 GiB).
    const uint32_t n_layer  = 5;
    const uint32_t n_expert = 512;
    const uint32_t H        = 2048;
    const uint32_t F        = 512;
    const CabpHeader hdr = CabpHeader::make(n_layer, n_expert, H, F);
    const CabpExpertLayout l = CabpExpertLayout::compute(H, F);

    std::printf("  Creating synthetic CABP file: %.2f GiB (%u layers x %u experts, H=%u, F=%u)\n",
                static_cast<double>(hdr.total_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                n_layer, n_expert, H, F);

    TempFileGuard guard{"/tmp/bispec_test_4gib.cabp"};
    int fd = ::open(guard.path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
    check(fd >= 0, "Failed to create /tmp/bispec_test_4gib.cabp with O_DIRECT");

    // Build non-trivial clique permutation: reverse-rotate within each layer.
    const size_t total_exp = static_cast<size_t>(n_layer) * n_expert;
    std::vector<int32_t> l2d(total_exp);
    std::vector<float>   err_prof(total_exp * 4u);
    for (uint32_t il = 0; il < n_layer; ++il) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            l2d[static_cast<size_t>(il) * n_expert + e] = static_cast<int32_t>((e * 73u + il * 17u + 13u) % n_expert);
        }
    }

    // Generate 8 genuinely quantized experts for ground-truth accuracy verification (il=0, e=0..7).
    constexpr uint32_t N_GT = 8;
    std::vector<uint8_t*> gt_base(N_GT), gt_p3(N_GT), gt_p4(N_GT);
    std::vector<float> wg(static_cast<size_t>(F) * H);
    std::vector<float> wu(static_cast<size_t>(F) * H);
    std::vector<float> wd(static_cast<size_t>(H) * F);

    for (uint32_t e = 0; e < N_GT; ++e) {
        gt_base[e] = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, l.base_bytes));
        gt_p3[e]   = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, l.plane_bytes));
        gt_p4[e]   = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, l.plane_bytes));
        fill_gaussian(wg, rng, 0.04f);
        fill_gaussian(wu, rng, 0.04f);
        fill_gaussian(wd, rng, 0.04f);
        float ep[4] = {};
        cabp_quantize_expert(wg.data(), wu.data(), wd.data(), H, F, gt_base[e], gt_p3[e], gt_p4[e], ep);
        for (int b = 0; b < 4; ++b) err_prof[e * 4u + b] = ep[b];
    }

    // Fill remaining error profiles realistically (varying slightly across experts for survival allocator test).
    for (size_t idx = N_GT; idx < total_exp; ++idx) {
        const float mult = 0.8f + 0.4f * static_cast<float>(idx % 11) / 10.0f;
        for (int b = 0; b < 4; ++b) {
            err_prof[idx * 4u + b] = err_prof[b] * mult;
        }
    }

    // Pre-allocate aligned write buffers for fast O_DIRECT file generation (zero page cache pollution!).
    void* hdr_buf = std::aligned_alloc(CABP_ALIGN, CABP_ALIGN);
    std::memset(hdr_buf, 0, CABP_ALIGN);
    std::memcpy(hdr_buf, &hdr, sizeof(CabpHeader));
    check(pwrite_all(fd, hdr_buf, CABP_ALIGN, 0), "Write header failed");
    std::free(hdr_buf);

    const size_t meta_bytes = static_cast<size_t>(hdr.base_section_offset - hdr.meta_offset);
    uint8_t* meta_buf = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, meta_bytes));
    std::memset(meta_buf, 0, meta_bytes);
    std::memcpy(meta_buf, l2d.data(), total_exp * sizeof(int32_t));
    std::memcpy(meta_buf + (hdr.error_profile_offset - hdr.meta_offset), err_prof.data(), total_exp * 4u * sizeof(float));
    check(pwrite_all(fd, meta_buf, meta_bytes, hdr.meta_offset), "Write metadata failed");
    std::free(meta_buf);

    // Build reusable 16-expert chunks for fast sequential O_DIRECT writes.
    const auto tw0 = SteadyClock::now();
    constexpr uint32_t CHUNK_EXP = 16;
    uint8_t* base_chunk = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, CHUNK_EXP * l.base_bytes));
    uint8_t* suf_chunk  = static_cast<uint8_t*>(std::aligned_alloc(CABP_ALIGN, CHUNK_EXP * 2u * l.plane_bytes));
    for (uint32_t c = 0; c < CHUNK_EXP; ++c) {
        const uint32_t src = c % N_GT;
        std::memcpy(base_chunk + c * l.base_bytes, gt_base[src], l.base_bytes);
        std::memcpy(suf_chunk + c * 2u * l.plane_bytes, gt_p3[src], l.plane_bytes);
        std::memcpy(suf_chunk + c * 2u * l.plane_bytes + l.plane_bytes, gt_p4[src], l.plane_bytes);
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        for (uint32_t d = 0; d < n_expert; d += CHUNK_EXP) {
            check(pwrite_all(fd, base_chunk, CHUNK_EXP * l.base_bytes, hdr.base_file_offset(il, d)), "Write base chunk failed");
            check(pwrite_all(fd, suf_chunk, CHUNK_EXP * 2u * l.plane_bytes, hdr.p3_file_offset(il, d)), "Write suffix chunk failed");
        }
    }
    std::free(base_chunk);
    std::free(suf_chunk);

    // Overwrite exact ground-truth experts il=0, e=0..7 at their permuted disk slots!
    for (uint32_t e = 0; e < N_GT; ++e) {
        const uint32_t d = static_cast<uint32_t>(l2d[e]);
        check(pwrite_all(fd, gt_base[e], l.base_bytes, hdr.base_file_offset(0, d)), "Write GT base failed");
        check(pwrite_all(fd, gt_p3[e], l.plane_bytes, hdr.p3_file_offset(0, d)), "Write GT p3 failed");
        check(pwrite_all(fd, gt_p4[e], l.plane_bytes, hdr.p4_file_offset(0, d)), "Write GT p4 failed");
    }
    ::fdatasync(fd);
    ::close(fd);
    const auto tw1 = SteadyClock::now();
    std::printf("  File created via O_DIRECT in %.2f s\n", elapsed_ms(tw0, tw1) / 1000.0);

    // 5a. End-to-end accuracy via BispecEngine C API across b=1,2,3,4 and M=1,4,8 (exact depth, no opp upgrade).
    {
        bispec_config_t cfg{};
        cfg.cabp_path = guard.path.c_str();
        cfg.cache_budget_bytes = 64ull * 1024ull * 1024ull; // 64 MiB strict slab budget
        cfg.base_pool_fraction = 0.63f;
        cfg.num_threads = 4;
        cfg.max_batch_tokens = 16;
        cfg.allow_opportunistic_upgrade = 0; // test exact requested depth b=1,2,3,4!
        cfg.nta_hint_for_m1 = 1;

        char err[256] = {};
        bispec_engine_t* eng = bispec_engine_create(&cfg, err, sizeof(err));
        check(eng != nullptr, err);

        bispec_model_info_t info{};
        check(bispec_engine_get_info(eng, &info) == 0, "get_info failed");
        check(info.n_layer == n_layer && info.n_expert == n_expert, "model info mismatch");

        const int32_t ms[] = {1, 4, 8};
        for (int b = 1; b <= 4; ++b) {
            for (int32_t M : ms) {
                std::vector<float> X(static_cast<size_t>(M) * H);
                fill_gaussian(X, rng, 1.0f);
                // Route every token to 2 GT experts so we test deduplication + batching + scatter-add!
                const int32_t n_used = 2;
                std::vector<int32_t> sel(static_cast<size_t>(M) * n_used);
                std::vector<float>   gw(static_cast<size_t>(M) * n_used);
                for (int32_t m = 0; m < M; ++m) {
                    sel[m * 2]     = (b + m) % 4;
                    sel[m * 2 + 1] = 4 + ((b + m) % 4);
                    gw[m * 2]      = 0.6f;
                    gw[m * 2 + 1]  = 0.4f;
                }

                std::vector<float> got(static_cast<size_t>(M) * H, 0.0f);
                check(bispec_engine_forward_layer(
                          eng, 0, M, n_used, X.data(), sel.data(), gw.data(), nullptr,
                          0, static_cast<uint8_t>(b), 2, 4, 0, got.data(), err, sizeof(err)) == 0,
                      err);

                // Compute exact FP32 dequantized reference per token.
                std::vector<float> ref(static_cast<size_t>(M) * H, 0.0f);
                for (int32_t m = 0; m < M; ++m) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = sel[m * n_used + k];
                        std::vector<float> tmp(H, 0.0f);
                        ref_expert_swiglu_deq(
                            H, F, static_cast<uint8_t>(b), 1,
                            X.data() + static_cast<size_t>(m) * H,
                            &gw[m * n_used + k],
                            gt_base[e],
                            b >= 3 ? gt_p3[e] : nullptr,
                            b >= 4 ? gt_p4[e] : nullptr,
                            tmp.data()
                        );
                        for (uint32_t i = 0; i < H; ++i) {
                            ref[static_cast<size_t>(m) * H + i] += tmp[i];
                        }
                    }
                }
                const float rerr = rel_l2_error(got.data(), ref.data(), got.size());
                check(rerr < 0.015f, "End-to-end engine SwiGLU error >= 1.5%");
            }
        }
        bispec_stats_c_t st{};
        bispec_engine_get_stats(eng, &st);
        check(st.rss_slab_bytes <= cfg.cache_budget_bytes, "Slab exceeded budget");
        check(st.full_misses == 8, "Expected 8 full misses across GT experts 0..7");
        check(st.suffix_upgrades == 16, "Expected 16 single-plane suffix upgrades (8 for P3 + 8 for P4)");
        check(st.readv_coalesced == 0, "Incremental 2->3->4 step-up should issue single-plane reads, not readv");
        std::printf("  End-to-end O_DIRECT+io_uring accuracy (b=1..4, M=1,4,8): ALL < 1.5%% (full_miss=%llu, suf_upg=%llu)\n",
                    static_cast<unsigned long long>(st.full_misses),
                    static_cast<unsigned long long>(st.suffix_upgrades));
        bispec_engine_destroy(eng);
    }

    for (uint32_t e = 0; e < N_GT; ++e) {
        std::free(gt_base[e]);
        std::free(gt_p3[e]);
        std::free(gt_p4[e]);
    }

    // 5b. Zero OS Page Cache Growth + Overlapped Streaming Throughput + predict_miss_bytes + Opportunistic Upgrade + Survival Allocator.
    {
        BispecCache cache;
        std::string err;
        const uint64_t budget = 128ull * 1024ull * 1024ull; // 128 MiB strict slab budget
        check(cache.open(guard.path, budget, 0.63f, &err), err.c_str());
        check(cache.stats().rss_slab_bytes <= budget, "rss_slab_bytes > budget");

        // Verify predict_miss_bytes exactness on cold load (e=0..7 at depth 4 -> readv P3+P4 + Base!).
        std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<uint8_t> d4(8, 4), d2(8, 2), d3(8, 3);
        const uint64_t pred_cold = cache.predict_miss_bytes(1, ids.data(), ids.size(), d4.data());
        check(pred_cold == 8ull * (l.base_bytes + 2u * l.plane_bytes), "cold predict_miss_bytes mismatch");

        std::vector<BispecExpertRequest> reqs(8);
        for (size_t i = 0; i < 8; ++i) reqs[i] = {ids[i], 4, 1.0f, i};
        check(cache.execute_layer_overlapped(1, reqs.data(), reqs.size(),
              [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {}, true, 1, &err), err.c_str());
        check(cache.stats().ssd_bytes_read == pred_cold, "actual ssd_bytes_read != predict_miss_bytes");
        check(cache.stats().readv_coalesced == 8, "Expected 8 coalesced P3+P4 readv commands on 0->4");

        // Verify 2->4 upgrade also uses ONE contiguous 768 KiB scatter-gather io_uring_prep_readv (zero memcpy!).
        std::vector<BispecExpertRequest> upg_reqs(4);
        for (size_t i = 0; i < 4; ++i) upg_reqs[i] = {static_cast<int32_t>(8 + i), 2, 1.0f, i};
        check(cache.execute_layer_overlapped(1, upg_reqs.data(), 4,
              [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {}, true, 1, &err), err.c_str());
        const uint64_t readv_before_24 = cache.stats().readv_coalesced;
        const uint64_t bytes_before_24 = cache.stats().ssd_bytes_read;
        const std::vector<int32_t> upg_ids = {8, 9, 10, 11};
        const uint64_t pred_24 = cache.predict_miss_bytes(1, upg_ids.data(), 4, d4.data());
        check(pred_24 == 4ull * 2u * l.plane_bytes, "2->4 predict_miss_bytes mismatch");
        for (size_t i = 0; i < 4; ++i) upg_reqs[i].req_depth = 4;
        check(cache.execute_layer_overlapped(1, upg_reqs.data(), 4,
              [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {}, true, 1, &err), err.c_str());
        check(cache.stats().ssd_bytes_read - bytes_before_24 == pred_24, "2->4 ssd_bytes_read != predicted");
        check(cache.stats().readv_coalesced - readv_before_24 == 4, "Expected 4 coalesced P3+P4 readv commands on 2->4");

        // Verify opportunistic free precision upgrade (request d=2 when d=4 is resident -> 0 bytes I/O, exec_depth=4!).
        uint64_t bytes_before = cache.stats().ssd_bytes_read;
        uint8_t seen_exec_d = 0;
        reqs[0] = {0, 2, 1.0f, 0};
        check(cache.execute_layer_overlapped(1, reqs.data(), 1,
              [&](int32_t, uint8_t ed, const uint8_t*, const uint8_t*, const uint8_t*, size_t) { seen_exec_d = ed; },
              true, 1, &err), err.c_str());
        check(seen_exec_d == 4, "Opportunistic free precision upgrade did not execute at depth 4");
        check(cache.stats().ssd_bytes_read == bytes_before, "Opportunistic upgrade issued unexpected SSD I/O");
        check(cache.stats().hits_opportunistic == 1, "hits_opportunistic not incremented");

        // Verify survival-weighted greedy bitplane allocator on layer 2 (cold).
        std::vector<int32_t> sids = {0, 1, 2, 3};
        std::vector<float>   simp = {10.0f, 0.01f, 5.0f, 0.001f};
        std::vector<uint8_t> out_d(4, 0);
        // Budget covers 4 bases + exactly 3 suffix planes -> high-importance experts 0 and 2 get upgrades first!
        const uint64_t io_bud = 4ull * l.base_bytes + 3ull * l.plane_bytes;
        cache.allocate_bitplanes_survival(2, sids.data(), simp.data(), 4, io_bud, out_d.data(), 2, 4);
        check(out_d[0] >= 3 && out_d[2] >= 3 && out_d[3] == 2, "Survival allocator did not prioritize high-importance experts");
        check(cache.predict_miss_bytes(2, sids.data(), 4, out_d.data()) <= io_bud, "Survival allocator exceeded budget");

        // Verify cross-layer async prefetch.
        const size_t pf = cache.prefetch_layer_async(2, sids.data(), 4, out_d.data());
        check(pf == 4, "Expected 4 prefetched experts");
        cache.poll_completions(true);
        check(cache.predict_miss_bytes(2, sids.data(), 4, out_d.data()) == 0, "Prefetched experts still report miss bytes");

        // Verify ZERO OS page cache growth across > 2 GiB of cold O_DIRECT + io_uring reads!
        // Use per-file mincore() for exact 0-page proof (immune to concurrent VM background writes),
        // and also report global /proc/meminfo Cached delta.
        cache.reset_stats();
        const size_t mc_before = count_file_cached_pages(guard.path, static_cast<size_t>(hdr.total_file_bytes));
        const long long cached_before_kb = read_proc_meminfo_cached_kb();
        const auto t_stream0 = SteadyClock::now();
        std::vector<BispecExpertRequest> batch(16);
        // Sweep across 3 layers x 512 experts = 1536 experts (~2.53 GiB cold streaming!).
        for (uint32_t il = 2; il < 5; ++il) {
            for (uint32_t e0 = 0; e0 < n_expert; e0 += 16) {
                for (uint32_t k = 0; k < 16; ++k) {
                    batch[k] = {static_cast<int32_t>(e0 + k), 4, 1.0f, k};
                }
                check(cache.execute_layer_overlapped(il, batch.data(), 16,
                      [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {},
                      true, 1, &err), err.c_str());
            }
        }
        const auto t_stream1 = SteadyClock::now();
        const long long cached_after_kb = read_proc_meminfo_cached_kb();
        const long long cached_delta_kb = cached_after_kb - cached_before_kb;
        const size_t mc_after = count_file_cached_pages(guard.path, static_cast<size_t>(hdr.total_file_bytes));
        const double stream_gb = static_cast<double>(cache.stats().ssd_bytes_read) / (1024.0 * 1024.0 * 1024.0);
        const double stream_s  = elapsed_ms(t_stream0, t_stream1) / 1000.0;
        std::printf("  O_DIRECT + io_uring cold stream: %.2f GiB in %.3f s (%.2f GiB/s), readv=%llu\n",
                    stream_gb, stream_s, stream_gb / stream_s,
                    static_cast<unsigned long long>(cache.stats().readv_coalesced));
        std::printf("  mincore() CABP cached pages: before=%zu, after=%zu (of %zu total 4 KiB pages)\n",
                    mc_before, mc_after, static_cast<size_t>(hdr.total_file_bytes / 4096u));
        std::printf("  /proc/meminfo Cached delta (system-wide): %lld kB (before=%lld kB, after=%lld kB)\n",
                    cached_delta_kb, cached_before_kb, cached_after_kb);
        check(mc_after == 0, "CABP file pages entered OS page cache during O_DIRECT streaming!");

        // Verify io_uring + AVX-512 REAL OVERLAP throughput (50% hits ready_now, 50% misses need_io).
        cache.reset_stats();
        std::vector<float> X8(8 * H), out8(8 * H, 0.0f), gw8(8, 0.5f);
        fill_gaussian(X8, rng, 1.0f);
        BispecExpertScratch sc;
        sc.ensure(8, H, F);
        quantize_act_i8_g32(X8.data(), 8, H, sc.x_q.data(), sc.x_scale.data(), sc.x_sum128.data());

        // Pre-warm layer 0 experts 0..7.
        for (uint32_t k = 0; k < 8; ++k) batch[k] = {static_cast<int32_t>(k), 4, 1.0f, k};
        check(cache.execute_layer_overlapped(0, batch.data(), 8,
              [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {}, true, 1, &err), err.c_str());

        cache.reset_stats();
        const auto t_ov0 = SteadyClock::now();
        const int ov_iters = 20;
        for (int it = 0; it < ov_iters; ++it) {
            // 8 warm hits (0..7) + 8 cold misses from rolling window in layer 3.
            // Use layer 0: 0..7 warm hits, (8 + it*8 .. 15 + it*8) cold misses.
            for (uint32_t k = 0; k < 8; ++k) {
                batch[k] = {static_cast<int32_t>(k), 4, 2.0f, k};
                batch[8 + k] = {static_cast<int32_t>(16 + ((it * 8 + k) % 400)), 4, 0.5f, 8 + k};
            }
            check(cache.execute_layer_overlapped(0, batch.data(), 16,
                  [&](int32_t, uint8_t ed, const uint8_t* bp, const uint8_t* p3, const uint8_t* p4, size_t) {
                      bispec_expert_swiglu_prequant(
                          H, F, ed, 4,
                          sc.x_q.data(), sc.x_scale.data(), sc.x_sum128.data(),
                          nullptr, gw8.data(), bp, p3, p4,
                          out8.data(), H, nullptr, false, false, 4, sc
                      );
                  }, true, 1, &err), err.c_str());
        }
        const auto t_ov1 = SteadyClock::now();
        const double ov_wall_ms = elapsed_ms(t_ov0, t_ov1);
        const auto& ost = cache.stats();
        std::printf("  Overlapped 16-expert layer (8 hit + 8 miss, M=4, b=4, 4T, %d iters):\n"
                    "    wall=%.2f ms/layer | compute=%.2f ms/layer | io_wait=%.2f ms/layer | overlap=%.2f ms/layer\n"
                    "    hits_full=%llu full_misses=%llu ssd_read=%.2f GiB\n",
                    ov_iters, ov_wall_ms / ov_iters, ost.compute_ms / ov_iters,
                    ost.io_wait_ms / ov_iters, ost.overlap_ms / ov_iters,
                    static_cast<unsigned long long>(ost.hits_full),
                    static_cast<unsigned long long>(ost.full_misses),
                    static_cast<double>(ost.ssd_bytes_read) / (1024.0 * 1024.0 * 1024.0));
        check(ost.overlap_ms > 0.0, "Expected nonzero I/O-compute overlap");
        check(cache.check_invariants(&err), err.c_str());
        cache.close();
    }

    // 5c. Deterministic Suffix-First Gated-CRF Proof (P4 evicted before older/lower-CRF P3!).
    {
        BispecCache cache;
        std::string err;
        // Exact budget for 4 Base frames + 5 Suffix frames (4*960 KiB + 5*384 KiB = 5760 KiB).
        const uint64_t exact_bud = 4ull * l.base_bytes + 5ull * l.plane_bytes;
        check(cache.open(guard.path, exact_bud, 0.667f, &err), err.c_str());
        check(cache.stats().n_base_frames == 4 && cache.stats().n_suf_frames == 5, "Unexpected frame count in suffix-first test");

        auto noop = [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {};
        BispecExpertRequest r0{0, 3, 0.01f, 0}; // oldest + lowest CRF, holds P3 only
        BispecExpertRequest r1{1, 4, 1.0f,  0}; // newer + higher CRF, holds P3+P4
        BispecExpertRequest r2{2, 4, 10.0f, 0}; // newest + highest CRF, holds P3+P4
        check(cache.execute_layer_overlapped(0, &r0, 1, noop, true, 10, &err), err.c_str());
        check(cache.execute_layer_overlapped(0, &r1, 1, noop, true, 10, &err), err.c_str());
        check(cache.execute_layer_overlapped(0, &r2, 1, noop, true, 1,  &err), err.c_str());
        check(cache.resident_depth(0, 0) == 3 && cache.resident_depth(0, 1) == 4 && cache.resident_depth(0, 2) == 4,
              "Initial resident depths incorrect in suffix-first test");

        // Pool A has 1 free Base; Pool B is 5/5 full. Loading e=3 at d=3 MUST evict e=1's P4 (NOT e=0's P3!).
        BispecExpertRequest r3{3, 3, 1.0f, 0};
        check(cache.execute_layer_overlapped(0, &r3, 1, noop, true, 1, &err), err.c_str());
        check(cache.resident_depth(0, 0) == 3, "Suffix-first violated: evicted P3 of e=0 while unpinned P4 existed!");
        check(cache.resident_depth(0, 1) == 3, "Suffix-first violated: did not evict lower-CRF P4 of e=1!");
        check(cache.resident_depth(0, 2) == 4, "Gated-CRF violated: evicted high-CRF P4 of e=2 instead of e=1!");
        check(cache.resident_depth(0, 3) == 3, "New expert e=3 not resident at depth 3");
        check(cache.stats().evicted_p4 == 1 && cache.stats().evicted_p3 == 0, "Expected exactly 1 P4 eviction and 0 P3 evictions");
        check(cache.check_invariants(&err), err.c_str());
        std::printf("  Deterministic Suffix-First Gated-CRF proof: P4(e=1) evicted before older/lower-CRF P3(e=0) & hot P4(e=2) [OK]\n");
        cache.close();
    }

    // 5d. Suffix-First Gated-CRF Eviction Invariant Stress Test (10,000 Zipf/random accesses, small budget!).
    {
        BispecCache cache;
        std::string err;
        // Small budget: 36 MiB => ~24 Base frames (22.5 MiB) + ~36 Suffix frames (13.5 MiB)!
        const uint64_t small_budget = 36ull * 1024ull * 1024ull;
        check(cache.open(guard.path, small_budget, 0.63f, &err), err.c_str());
        check(cache.stats().rss_slab_bytes <= small_budget, "Small slab exceeded budget");

        // Build Zipf-like CDF over 200 experts (heavy skew to hot experts 0..15).
        constexpr int N_POP = 200;
        std::vector<double> cdf(N_POP);
        double sum = 0.0;
        for (int i = 0; i < N_POP; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), 1.05);
            cdf[i] = sum;
        }
        for (double& v : cdf) v /= sum;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_int_distribution<int> depth_dist(2, 4);

        const int total_accesses = 10000;
        int idx = 0;
        while (idx < total_accesses) {
            const int bsz = std::min(4, total_accesses - idx);
            std::vector<BispecExpertRequest> reqs;
            reqs.reserve(bsz);
            while (static_cast<int>(reqs.size()) < bsz) {
                const double u = u01(rng);
                int e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= N_POP) e = N_POP - 1;
                bool dup = false;
                for (const auto& r : reqs) if (r.expert_id == e) { dup = true; break; }
                if (dup) continue;
                const uint8_t d = static_cast<uint8_t>(depth_dist(rng));
                const float gw = (e < 8) ? 2.5f : 0.3f;
                reqs.push_back({e, d, gw, reqs.size()});
            }
            check(cache.execute_layer_overlapped(0, reqs.data(), reqs.size(),
                  [](int32_t, uint8_t, const uint8_t*, const uint8_t*, const uint8_t*, size_t) {},
                  true, 1, &err), err.c_str());
            idx += static_cast<int>(reqs.size());
            if ((idx % 500) < 4) {
                check(cache.check_invariants(&err), err.c_str());
            }
        }
        check(cache.check_invariants(&err), err.c_str());
        const auto& st = cache.stats();
        std::printf("  10,000-access Zipf thrash (Pool A=%zu frames, Pool B=%zu frames, %.1f MiB):\n"
                    "    hits_base=%llu hits_full=%llu hits_opp=%llu suffix_upg=%llu full_miss=%llu\n"
                    "    evicted_p4=%llu evicted_p3=%llu evicted_base=%llu (incl. Base-eviction cascades) | ALL INVARIANTS OK\n",
                    st.n_base_frames, st.n_suf_frames,
                    static_cast<double>(st.rss_slab_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(st.hits_base),
                    static_cast<unsigned long long>(st.hits_full),
                    static_cast<unsigned long long>(st.hits_opportunistic),
                    static_cast<unsigned long long>(st.suffix_upgrades),
                    static_cast<unsigned long long>(st.full_misses),
                    static_cast<unsigned long long>(st.evicted_p4),
                    static_cast<unsigned long long>(st.evicted_p3),
                    static_cast<unsigned long long>(st.evicted_base));
        check(st.evicted_p4 > 0 && st.evicted_p3 > 0 && st.evicted_base > 0, "Expected evictions during heavy thrashing");
        check(st.hits_base + st.hits_full + st.suffix_upgrades + st.full_misses == static_cast<uint64_t>(total_accesses),
              "Hit/miss accounting does not sum to total accesses");
        check(st.hits_opportunistic > 0, "Expected opportunistic free precision upgrades during Zipf thrash");
    }

    std::printf("  [PASS]\n\n");
}

static void test_ggml_cooperative_4t(std::mt19937& rng) {
    std::printf("[TEST 6] Cooperative ggml Threadpool forward_layer_ggml (nth=4 std::thread)\n");

    const uint32_t n_layer  = 4;
    const uint32_t n_expert = 16;
    const uint32_t n_embd   = 256;
    const uint32_t n_ff     = 512;
    const CabpHeader hdr = CabpHeader::make(n_layer, n_expert, n_embd, n_ff);
    const CabpExpertLayout l = CabpExpertLayout::compute(n_embd, n_ff);

    const std::string path = "/tmp/bispec_test_ggml_coop.cabp";
    {
        int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        check(fd >= 0, "Failed to create temp CABP for ggml coop test");
        std::vector<uint8_t> hdr_buf(CABP_ALIGN, 0);
        std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
        check(::write(fd, hdr_buf.data(), CABP_ALIGN) == static_cast<ssize_t>(CABP_ALIGN), "hdr write failed");

        const size_t meta_bytes = static_cast<size_t>(hdr.base_section_offset - hdr.meta_offset);
        std::vector<uint8_t> meta_buf(meta_bytes, 0);
        std::vector<int32_t> l2d(n_layer * n_expert);
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (uint32_t e = 0; e < n_expert; ++e) {
                l2d[il * n_expert + e] = static_cast<int32_t>(e);
            }
        }
        std::memcpy(meta_buf.data(), l2d.data(), l2d.size() * sizeof(int32_t));
        std::vector<float> err_prof(n_layer * n_expert * 4u);
        for (size_t i = 0; i < n_layer * n_expert; ++i) {
            err_prof[i * 4u + 0] = 0.50f;
            err_prof[i * 4u + 1] = 0.25f;
            err_prof[i * 4u + 2] = 0.12f;
            err_prof[i * 4u + 3] = 0.06f;
        }
        std::memcpy(meta_buf.data() + (hdr.error_profile_offset - hdr.meta_offset),
                    err_prof.data(), err_prof.size() * sizeof(float));
        check(::write(fd, meta_buf.data(), meta_bytes) == static_cast<ssize_t>(meta_bytes), "meta write failed");

        check(::ftruncate(fd, static_cast<off_t>(hdr.total_file_bytes)) == 0, "ftruncate failed");

        std::normal_distribution<float> norm(0.0f, 0.04f);
        std::vector<float> gate_w(static_cast<size_t>(n_ff) * n_embd);
        std::vector<float> up_w(static_cast<size_t>(n_ff) * n_embd);
        std::vector<float> down_w(static_cast<size_t>(n_embd) * n_ff);
        std::vector<uint8_t> base_seg(l.base_bytes);
        std::vector<uint8_t> p3_seg(l.plane_bytes);
        std::vector<uint8_t> p4_seg(l.plane_bytes);

        for (uint32_t il = 0; il < n_layer; ++il) {
            for (uint32_t e = 0; e < n_expert; ++e) {
                for (auto& v : gate_w) v = norm(rng);
                for (auto& v : up_w)   v = norm(rng);
                for (auto& v : down_w) v = norm(rng);
                float ep[4]{};
                cabp_quantize_expert(gate_w.data(), up_w.data(), down_w.data(),
                                     n_embd, n_ff, base_seg.data(), p3_seg.data(), p4_seg.data(), ep);
                check(::pwrite(fd, base_seg.data(), l.base_bytes, static_cast<off_t>(hdr.base_file_offset(il, e))) == static_cast<ssize_t>(l.base_bytes), "base pwrite");
                check(::pwrite(fd, p3_seg.data(), l.plane_bytes, static_cast<off_t>(hdr.p3_file_offset(il, e))) == static_cast<ssize_t>(l.plane_bytes), "p3 pwrite");
                check(::pwrite(fd, p4_seg.data(), l.plane_bytes, static_cast<off_t>(hdr.p4_file_offset(il, e))) == static_cast<ssize_t>(l.plane_bytes), "p4 pwrite");
            }
        }
        ::close(fd);
    }

    struct UnlinkGuard {
        std::string p;
        ~UnlinkGuard() { ::unlink(p.c_str()); }
    } guard{path};

    // Use a tight cache budget so O_DIRECT io_uring misses & evictions happen concurrently with compute!
    const uint64_t tight_budget = 12ull * l.base_bytes + 16ull * l.plane_bytes;
    bispec_config_t cfg_ref{path.c_str(), tight_budget, 0.63f, 1, 16, 1, 1};
    bispec_config_t cfg_coop{path.c_str(), tight_budget, 0.63f, 1, 16, 1, 1};
    bispec_config_t cfg_exact{path.c_str(), tight_budget, 0.63f, 1, 16, 0, 1};

    BispecEngine eng_ref, eng_coop, eng_exact;
    std::string err;
    check(eng_ref.init(cfg_ref, &err), err.c_str());
    check(eng_coop.init(cfg_coop, &err), err.c_str());
    check(eng_exact.init(cfg_exact, &err), err.c_str());

    std::normal_distribution<float> act_dist(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> exp_dist(0, static_cast<int32_t>(n_expert - 1));
    std::uniform_real_distribution<float> w_dist(0.05f, 0.5f);

    double max_abs_diff = 0.0;
    double max_rel_err  = 0.0;

    // Test M in {1, 2, 4, 8} and depths in {2, 3, 4} over 20 stress iterations across all 4 layers.
    const int32_t batch_sizes[] = {1, 2, 4, 8};
    const uint8_t depths[]      = {2, 3, 4};

    for (int iter = 0; iter < 20; ++iter) {
        const int32_t M      = batch_sizes[iter % 4];
        const uint8_t depth  = depths[iter % 3];
        const int32_t n_used = 4;
        const int32_t il     = iter % static_cast<int32_t>(n_layer);

        std::vector<float> x(static_cast<size_t>(M) * n_embd);
        for (auto& v : x) v = act_dist(rng);

        std::vector<int32_t> ids(static_cast<size_t>(M) * n_used);
        std::vector<float>   wts(static_cast<size_t>(M) * n_used);
        for (int32_t t = 0; t < M; ++t) {
            float ws = 0.0f;
            for (int32_t k = 0; k < n_used; ++k) {
                ids[static_cast<size_t>(t) * n_used + k] = exp_dist(rng);
                const float w = w_dist(rng);
                wts[static_cast<size_t>(t) * n_used + k] = w;
                ws += w;
            }
            for (int32_t k = 0; k < n_used; ++k) {
                wts[static_cast<size_t>(t) * n_used + k] /= ws;
            }
        }

        std::vector<float> out_ref(static_cast<size_t>(M) * n_embd, 0.0f);
        std::vector<float> out_coop(static_cast<size_t>(M) * n_embd, 0.0f);

        check(eng_ref.forward_layer(
            static_cast<uint32_t>(il), M, n_used, x.data(), ids.data(), wts.data(),
            nullptr, 0, depth, 2, 4, false, out_ref.data(), &err), err.c_str());

        constexpr int NTH = 4;
        std::vector<std::thread> threads;
        bool thread_ok[NTH]{};
        std::string thread_err[NTH];
        for (int ith = 0; ith < NTH; ++ith) {
            threads.emplace_back([&, ith]() {
                thread_ok[ith] = eng_coop.forward_layer_ggml(
                    il, M, n_used, x.data(), ids.data(), wts.data(),
                    out_coop.data(), ith, NTH,
                    nullptr, 0, depth, 2, 4, nullptr, 0.0f,
                    (ith == 0) ? &thread_err[0] : nullptr
                );
            });
        }
        for (auto& th : threads) th.join();
        for (int ith = 0; ith < NTH; ++ith) {
            check(thread_ok[ith], ith == 0 ? thread_err[0].c_str() : "worker failed");
        }

        double l2_diff = 0.0, l2_ref = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(out_ref[i]) - static_cast<double>(out_coop[i]));
            if (d > max_abs_diff) max_abs_diff = d;
            l2_diff += d * d;
            l2_ref  += static_cast<double>(out_ref[i]) * static_cast<double>(out_ref[i]);
        }
        const double rel = (l2_ref > 1e-20) ? std::sqrt(l2_diff / l2_ref) : std::sqrt(l2_diff);
        if (rel > max_rel_err) max_rel_err = rel;
        check(rel < 1e-5, "forward_layer_ggml parity mismatch vs forward_layer");
    }

    // Verify per-token explicit depths [4, 2, 2, 2] + min_depth audit tracking + adaptive avg_bits=2.5.
    {
        const int32_t M = 4, n_used = 2;
        std::vector<float> x(static_cast<size_t>(M) * n_embd);
        for (auto& v : x) v = act_dist(rng);
        // Disjoint experts per token so token 0 stays depth 4 while tokens 1..3 run at depth 2!
        std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float>   wts(static_cast<size_t>(M) * n_used, 0.5f);
        std::vector<uint8_t> exp_d = {4, 2, 2, 2};
        std::vector<float>   out(static_cast<size_t>(M) * n_embd, 0.0f);

        eng_exact.begin_batch(M);
        constexpr int NTH = 4;
        std::vector<std::thread> threads;
        bool ok[NTH]{};
        for (int ith = 0; ith < NTH; ++ith) {
            threads.emplace_back([&, ith]() {
                ok[ith] = eng_exact.forward_layer_ggml(
                    0, M, n_used, x.data(), ids.data(), wts.data(),
                    out.data(), ith, NTH,
                    nullptr, 0, 4, 2, 4, exp_d.data(), 0.0f, nullptr
                );
            });
        }
        for (auto& th : threads) th.join();
        for (int ith = 0; ith < NTH; ++ith) check(ok[ith], "explicit depth ggml failed");
        check(eng_exact.get_token_min_depth(0) == 4, "token 0 expected min_depth 4");
        check(eng_exact.get_token_min_depth(1) == 2 && eng_exact.get_token_min_depth(2) == 2 && eng_exact.get_token_min_depth(3) == 2,
              "tokens 1..3 expected min_depth 2");

        // Adaptive avg_bits=2.5 with survival decay.
        std::vector<float> surv = {1.0f, 0.7f, 0.4f, 0.1f};
        eng_exact.begin_batch(M);
        threads.clear();
        for (int ith = 0; ith < NTH; ++ith) {
            threads.emplace_back([&, ith]() {
                ok[ith] = eng_exact.forward_layer_ggml(
                    1, M, n_used, x.data(), ids.data(), wts.data(),
                    out.data(), ith, NTH,
                    surv.data(), 0, 2, 2, 4, nullptr, 2.5f, nullptr
                );
            });
        }
        for (auto& th : threads) th.join();
        for (int ith = 0; ith < NTH; ++ith) check(ok[ith], "adaptive ggml failed");
    }

    check(eng_coop.cache().check_invariants(&err), err.c_str());
    check(eng_exact.cache().check_invariants(&err), err.c_str());
    std::printf("  20 stress iters (M=1,2,4,8; d=2,3,4; O_DIRECT+io_uring misses; nth=4 std::thread):\n");
    std::printf("    max_abs_diff = %.3e | max_rel_err = %.3e | explicit [4,2,2,2] & adaptive 2.5b [OK]\n",
                max_abs_diff, max_rel_err);
    std::printf("  [PASS]\n\n");
}

int main() {
    std::mt19937 rng(20261230u);
    test_format_and_codebook(rng);
    test_exact_int32_dot(rng);
    test_gemm_and_swiglu_accuracy(rng);
    benchmark_kernel_4t(rng);
    test_odirect_iouring_4gib(rng);
    test_ggml_cooperative_4t(rng);
    std::printf("ALL BISPEC CORE TESTS PASSED!\n");
    return 0;
}
