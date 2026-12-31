# Hardware-Calibrated < 9 GB Laptop Decode Projections

> **Disclosure:** All consumer laptop numbers below are **hardware-calibrated roofline projections** anchored on real VM telemetry (`1.71 GiB/s` `O_DIRECT` virtual disk, `54 GB/s` DRAM, 4-core Xeon AVX-512), not directly measured on external physical laptops.

## 1. Measured VM Anchor Telemetry

| Config | Mode | Miss Read (MB/tok) | Dense (ms/tok) | MoE Compute (ms/tok) | I/O Wait (ms/tok) | Overlap Ratio | Spec Accept | Avg Draft Len | VM Anchor TPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock_mmap | `stock_mmap` | 33876.341 | 21784.65 | 0.00 | 18450.18 | 0.0% | N/A | 0.00 | **0.02** |
| m1_exact4_opt (4-dom) | `exact4` | 319.892 | 21.75 | 71.85 | 170.81 | 76.2% | N/A | 0.00 | **3.78** |
| exact4_mtp_missstop (4-dom) | `exact4` | 363.496 | 0.00 | 68.25 | 159.41 | 89.8% | 66.7% | 2.62 | **4.39** |
| exact4_mtp_missstop (session) | `exact4` | 373.164 | 35.14 | 62.18 | 173.15 | 91.3% | 65.6% | 3.82 | **3.70** |
| exact4_mtp_missstop (chat-tps) | `exact4` | 373.164 | 0.00 | 62.18 | 173.15 | 91.3% | 65.6% | 3.82 | **4.25** |
| bitaudit25_mtp_missstop (4-dom) | `bitaudit` | 297.564 | 45.29 | 76.57 | 99.48 | 85.5% | 58.0% | 2.87 | **4.52** |
| bitaudit25_mtp_missstop (session) | `bitaudit` | 295.676 | 47.80 | 64.75 | 110.61 | 88.6% | 62.9% | 3.88 | **4.48** |
| bitaudit25_mtp_missstop (chat-tps) | `bitaudit` | 295.676 | 32.11 | 64.75 | 110.61 | 88.6% | 62.9% | 3.88 | **4.82** |
| bitaudit25_mtp_missstop (humaneval) | `bitaudit` | 349.832 | 0.00 | 75.05 | 125.89 | 89.4% | 0.0% | 4.55 | **4.98** |
| adaptive25_mtp_missstop (4-dom) | `adaptive` | 258.296 | 5.14 | 64.08 | 118.75 | 87.4% | 66.9% | 2.78 | **5.32** |
| adaptive25_mtp_missstop (session) | `adaptive` | 263.473 | 39.95 | 59.58 | 91.91 | 86.6% | 67.4% | 3.86 | **5.22** |
| adaptive25_mtp_missstop (chat-tps) | `adaptive` | 263.473 | 0.95 | 59.58 | 91.91 | 86.6% | 67.4% | 3.86 | **6.56** |

## 2. Projected Steady-State Decode TPS Across < 9 GB Hardware Profiles

| Hardware Profile | SSD / DRAM BW | stock_mmap (TPS) | m1_exact4_opt (4-dom) (TPS) | exact4_mtp_missstop (4-dom) (TPS) | exact4_mtp_missstop (session) (TPS) | exact4_mtp_missstop (chat-tps) (TPS) | bitaudit25_mtp_missstop (4-dom) (TPS) | bitaudit25_mtp_missstop (session) (TPS) | bitaudit25_mtp_missstop (chat-tps) (TPS) | bitaudit25_mtp_missstop (humaneval) (TPS) | adaptive25_mtp_missstop (4-dom) (TPS) | adaptive25_mtp_missstop (session) (TPS) | adaptive25_mtp_missstop (chat-tps) (TPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VM Measured (Anchor) (4-core Xeon AVX-512) | 1.84 GB/s / 54 GB/s (Measured) | **0.02** (1.00x) | **3.78** (1.00x) | **4.39** (1.00x) | **3.70** (1.00x) | **4.25** (1.00x) | **4.52** (1.00x) | **4.48** (1.00x) | **4.82** (1.00x) | **4.98** (1.00x) | **5.32** (1.00x) | **5.22** (1.00x) | **6.56** (1.00x) |
| Budget Laptop PCIe Gen3 NVMe (x86-64 AVX2 / DDR4) | 2.8 GB/s / 40 GB/s (Projected) | **0.02** (0.97x) | **4.99** (1.32x) | **6.49** (1.48x) | **4.87** (1.32x) | **6.33** (1.49x) | **5.43** (1.20x) | **5.42** (1.21x) | **6.12** (1.27x) | **7.28** (1.46x) | **7.55** (1.42x) | **6.30** (1.21x) | **9.42** (1.44x) |
| Modern Ultrabook PCIe Gen4 NVMe (x86-64 AVX2/VNNI / LPDDR5) | 5.0 GB/s / 75 GB/s (Projected) | **0.04** (1.79x) | **9.03** (2.39x) | **11.62** (2.65x) | **8.80** (2.38x) | **11.32** (2.66x) | **9.88** (2.19x) | **9.86** (2.20x) | **11.10** (2.30x) | **13.06** (2.62x) | **13.57** (2.55x) | **11.47** (2.20x) | **16.91** (2.58x) |
| Apple MacBook Air 8 GB Unified (Apple Silicon Metal/NEON) | 3.0 GB/s / 100 GB/s (Projected) | **0.04** (1.75x) | **6.29** (1.66x) | **7.20** (1.64x) | **6.15** (1.66x) | **6.96** (1.64x) | **7.61** (1.68x) | **7.54** (1.68x) | **8.06** (1.67x) | **8.17** (1.64x) | **8.76** (1.65x) | **8.79** (1.68x) | **10.79** (1.65x) |
| 2025/2026 PCIe Gen5 Laptop (Next-Gen x86/ARM + LPDDR5x) | 7.0 GB/s / 100 GB/s (Projected) | **0.06** (2.42x) | **12.48** (3.30x) | **16.22** (3.69x) | **12.16** (3.29x) | **15.82** (3.72x) | **13.56** (3.00x) | **13.54** (3.02x) | **15.30** (3.17x) | **18.21** (3.66x) | **18.88** (3.55x) | **15.74** (3.01x) | **23.55** (3.59x) |

## 3. Per-Profile Latency Breakdown (ms/token)

### `stock_mmap` (`mode=stock_mmap`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 21784.65 | 0.00 | 18450.18 | 40234.82 | **0.02** | Mixed I/O + DRAM |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 29409.28 | 0.00 | 12098.69 | 41507.97 | **0.02** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 15684.95 | 0.00 | 6775.27 | 22460.22 | **0.04** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 11763.71 | 0.00 | 11292.11 | 23055.82 | **0.04** | Mixed I/O + DRAM |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 11763.71 | 0.00 | 4839.48 | 16603.19 | **0.06** | Mixed I/O + DRAM |

### `m1_exact4_opt (4-dom)` (`mode=exact4`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 21.75 | 71.85 | 170.81 | 264.41 | **3.78** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 29.37 | 96.99 | 73.99 | 200.35 | **4.99** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 15.66 | 51.73 | 43.41 | 110.80 | **9.03** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 11.75 | 38.80 | 108.49 | 159.03 | **6.29** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 11.75 | 38.80 | 29.60 | 80.14 | **12.48** | Mixed I/O + DRAM |

### `exact4_mtp_missstop (4-dom)` (`mode=exact4`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 0.00 | 68.25 | 159.41 | 227.66 | **4.39** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 0.00 | 92.14 | 61.99 | 154.13 | **6.49** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 0.00 | 49.14 | 36.92 | 86.06 | **11.62** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 0.00 | 36.86 | 101.98 | 138.83 | **7.20** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 0.00 | 36.86 | 24.80 | 61.65 | **16.22** | Mixed I/O + DRAM |

### `exact4_mtp_missstop (session)` (`mode=exact4`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 35.14 | 62.18 | 173.15 | 270.47 | **3.70** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 47.44 | 83.94 | 74.14 | 205.51 | **4.87** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 25.30 | 44.77 | 43.56 | 113.63 | **8.80** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 18.98 | 33.58 | 110.06 | 162.61 | **6.15** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 18.98 | 33.58 | 29.66 | 82.20 | **12.16** | Mixed I/O + DRAM |

### `exact4_mtp_missstop (chat-tps)` (`mode=exact4`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 0.00 | 62.18 | 173.15 | 235.33 | **4.25** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 0.00 | 83.94 | 74.14 | 158.08 | **6.33** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 0.00 | 44.77 | 43.56 | 88.33 | **11.32** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 0.00 | 33.58 | 110.06 | 143.64 | **6.96** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 0.00 | 33.58 | 29.66 | 63.23 | **15.82** | Mixed I/O + DRAM |

### `bitaudit25_mtp_missstop (4-dom)` (`mode=bitaudit`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 45.29 | 76.57 | 99.48 | 221.34 | **4.52** | Mixed I/O + DRAM |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 61.14 | 103.36 | 19.80 | 184.31 | **5.43** | DRAM/Compute-bound |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 32.61 | 55.13 | 13.44 | 101.18 | **9.88** | DRAM/Compute-bound |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 24.46 | 41.35 | 65.60 | 131.40 | **7.61** | Mixed I/O + DRAM |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 24.46 | 41.35 | 7.92 | 73.72 | **13.56** | DRAM/Compute-bound |

### `bitaudit25_mtp_missstop (session)` (`mode=bitaudit`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 47.80 | 64.75 | 110.61 | 223.16 | **4.48** | Mixed I/O + DRAM |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 64.53 | 87.42 | 32.68 | 184.63 | **5.42** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 34.42 | 46.62 | 20.37 | 101.41 | **9.86** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 25.81 | 34.97 | 71.83 | 132.61 | **7.54** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 25.81 | 34.97 | 13.07 | 73.85 | **13.54** | Mixed I/O + DRAM |

### `bitaudit25_mtp_missstop (chat-tps)` (`mode=bitaudit`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 32.11 | 64.75 | 110.61 | 207.47 | **4.82** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 43.35 | 87.42 | 32.68 | 163.45 | **6.12** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 23.12 | 46.62 | 20.37 | 90.11 | **11.10** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 17.34 | 34.97 | 71.83 | 124.14 | **8.06** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 17.34 | 34.97 | 13.07 | 65.38 | **15.30** | Mixed I/O + DRAM |

### `bitaudit25_mtp_missstop (humaneval)` (`mode=bitaudit`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 0.00 | 75.05 | 125.89 | 200.94 | **4.98** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 0.00 | 101.32 | 35.97 | 137.29 | **7.28** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 0.00 | 54.04 | 22.56 | 76.59 | **13.06** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 0.00 | 40.53 | 81.88 | 122.41 | **8.17** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 0.00 | 40.53 | 14.39 | 54.91 | **18.21** | Mixed I/O + DRAM |

### `adaptive25_mtp_missstop (4-dom)` (`mode=adaptive`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 5.14 | 64.08 | 118.75 | 187.97 | **5.32** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 6.94 | 86.51 | 38.97 | 132.42 | **7.55** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 3.70 | 46.14 | 23.84 | 73.68 | **13.57** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 2.77 | 34.60 | 76.72 | 114.09 | **8.76** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 2.77 | 34.60 | 15.59 | 52.97 | **18.88** | Mixed I/O + DRAM |

### `adaptive25_mtp_missstop (session)` (`mode=adaptive`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 39.95 | 59.58 | 91.91 | 191.44 | **5.22** | Mixed I/O + DRAM |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 53.94 | 80.43 | 24.45 | 158.81 | **6.30** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 28.77 | 42.90 | 15.55 | 87.21 | **11.47** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 21.57 | 32.17 | 59.97 | 113.71 | **8.79** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 21.57 | 32.17 | 9.78 | 63.53 | **15.74** | Mixed I/O + DRAM |

### `adaptive25_mtp_missstop (chat-tps)` (`mode=adaptive`)

| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | Total (ms/tok) | Projected TPS | Bottleneck |
|---|---|---:|---:|---:|---:|---:|---|
| VM Measured (Anchor) | VM Measured | 0.95 | 59.58 | 91.91 | 152.44 | **6.56** | SSD I/O-bound |
| Budget Laptop PCIe Gen3 NVMe | Calibrated Proj. | 1.28 | 80.43 | 24.45 | 106.17 | **9.42** | Mixed I/O + DRAM |
| Modern Ultrabook PCIe Gen4 NVMe | Calibrated Proj. | 0.69 | 42.90 | 15.55 | 59.13 | **16.91** | Mixed I/O + DRAM |
| Apple MacBook Air 8 GB Unified | Calibrated Proj. | 0.51 | 32.17 | 59.97 | 92.65 | **10.79** | SSD I/O-bound |
| 2025/2026 PCIe Gen5 Laptop | Calibrated Proj. | 0.51 | 32.17 | 9.78 | 42.47 | **23.55** | Mixed I/O + DRAM |


## 4. Reconciliation & Calibration Audit Notes

- **Session gen_tokens denominator for *_gsm8k_tps_bispec_stats.json:** Each *_gsm8k_tps_bispec_stats.json spans the entire server lifetime (14-15 HTTP requests: 10-11 GSM8K problems + 4 Chat TPS prompts), NOT just the 4 Chat TPS requests (512 tokens). Exact summed gen_tokens are 3,649 (exact4: 1176+1471+490+512), 3,171 (bitaudit25: 1193+1466+512), and 3,164 (adaptive25: 1231+1421+512).
- **Prefill inclusion in BISPEC_STATS_JSON vs decode-only steady TPS:** BISPEC_STATS_JSON accumulates ssd_bytes_read, io_wait_ms, and compute_ms across BOTH prompt prefill and token decode. When prompt_tokens is large relative to gen_tokens (e.g. mtp_q2k_exact4_d5_c5300 with 345 prompt vs 512 gen tokens; bitaudit25_humaneval_n12 with 1,857 prompt vs 1,068 gen tokens) or when chat-tps steady TPS (exact4_tps_chat 4.78 tok/s) exceeds the GSM8K+TPS session average (3.70 tok/s), (io_wait_ms + compute_ms)/gen_tokens exceeds 1000/decode_tps. laptop_model.py clamps dense_ms=0.00, yielding conservative VM anchors (4.39, 4.98, 4.25 tok/s). Conversely, pairing adaptive25_tps_chat (6.56 tok/s) with session-averaged io_wait+compute (151.49 ms/tok) shrinks dense_ms to 0.95 ms/tok (23.55 tok/s on Gen5), whereas self-consistent session-weighted (5.22 tok/s -> 15.74 tok/s Gen5) and 4-domain (5.32 tok/s -> 18.88 tok/s Gen5) rows reflect full trunk+MTP dense cost.
- **stock_mmap tg4 precision:** stock_bench_mmap_tg4.json generated 4 tokens in 160.9393s (0.02485 tok/s, ~0.02-0.03 tok/s) while reading 135.505 GB (33.876 GB/tok = 33.9 GB/tok) with 18,466 major page faults under 8500 MiB cap.
- **mtp_ablations token count differences:** Nine of twelve mtp_ablations runs generated 512 tokens (4 domains x 128); three runs (m1_bitaudit25_opt, mtp_q3k_exact4_d5_c5150, mtp_q4k_exact4_d5_c4800) generated 256 tokens (4 domains x 64).
- **exact4 GSM8K problem 2 max_tokens truncation:** In exact4_gsm8k_p0_5.json (max_tokens=450), problem 2 hit the 450-token limit mid-derivation (9/10=90%). Re-running problem 2 alone with max_tokens=550 (exact4_gsm8k_p2_550.json, 490 gen_tokens) produced the exact answer #### 70000 (10/10=100%, matching bitaudit25 and adaptive25 which ran at max_tokens=550).
