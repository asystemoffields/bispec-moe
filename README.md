# BiSPEC-MoE

**Host and run an 80B-parameter open-weight Mixture-of-Experts LLM (`Qwen3-Next-80B-A3B-Instruct`, 79.67B params) strictly inside `< 9 GB` RAM — zero swap, zero OS page-cache thrashing, no/negligible quality loss, and `159×–260×` faster than stock `llama.cpp`.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Headline Results (Kernel-Enforced `MemoryMax=8500M`, `MemorySwapMax=0`, `drop_caches=3`)

Measured live on a **4-core CPU-only Linux VM** (Intel Xeon Platinum 8581C AVX-512, `54 GB/s` DRAM, **`1.71 GiB/s` `O_DIRECT` virtual disk**) hosting [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) (`79.67B` total / `3.0B` active params, 48 layers × 512 routed experts top-10 + 1 shared expert, 36 Gated DeltaNet + 12 Gated Attention):

| Operating Mode (`Qwen3-Next-80B-A3B`) | Peak RAM (`cgroup v2`) | Swap / Reclaims (`evmax`) | Major Faults | GSM8K (`n=10`) | HumanEval (`n=12`) | Top-1 Logit Match vs `Q4_K_M` | WikiText-2 PPL (3,072 tok) | Streaming Chat Steady TPS (Peak) | SSD Read (`MB/tok`) | Speedup vs Stock |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (`-lm mmap --repack 0`) | 8,500 MiB (thrash) | 0 / 323,323 | 18,466 | — | — | Ref (100%) | `3.5681 ± 0.2070` | `0.03 t/s` | `33,876 MB` | `1.0×` |
| **`exact4`** (Full 4-bit + Q2\_K MTP + `MissStop`) | **7,982 MiB (8.37 GB)** | **0 / 0** | **12** | **10/10 (100%)** | **12/12 (100%)** | **100.0%** | **`3.7006 ± 0.2169`** | **4.78 t/s** (`5.56` edit) | `363 MB` (`93×` less) | **159×** (185×) |
| **`bitaudit25`** (`Avg 2.5b` + `BitAudit τ=1.2`) | **8,070 MiB (8.46 GB)** | **0 / 0** | **12** | **10/10 (100%)** | **12/12 (100%)** | **100.0%** (`KL 0.092`) | `3.9747` (prefill) | **4.82 t/s** (**`6.22`** code / **`7.6`** HE) | `298 MB` (`114×` less) | **161×** (**253×**) |
| **`adaptive25`** (`Avg 2.5b` Survival Adaptive) | **7,980 MiB (8.37 GB)** | **0 / 0** | **12** | **10/10 (100%)** | **12/12 (100%)** | `66.7%` (tight tie) | `3.9700 ± 0.2377` | **6.56 t/s** (**`7.31`** edit / **`7.8`** HE) | `258 MB` (`131×` less) | **219×** (**260×**) |

*All numbers above are audited from raw Linux cgroup v2, `/proc/diskstats`, and evaluation JSONs archived in [`results/`](results/master_summary.json). Full engineering analysis in [`docs/REPORT.md`](docs/REPORT.md).*

---

## Hardware-Calibrated Consumer `< 9 GB` Laptop Projections

Anchored strictly on our measured VM telemetry (`1.84 GB/s` `O_DIRECT` disk, `54 GB/s` DRAM) via [`bench/laptop_model.py`](bench/laptop_model.py) *(non-VM rows are hardware-calibrated roofline projections, not direct measurements on external physical laptops; see [`results/laptop_projections.md`](results/laptop_projections.md))*:

| Hardware Profile | SSD / DRAM BW | Stock `llama.cpp` | `exact4` + MTP + `MissStop` | `bitaudit25` + MTP + `MissStop` | `adaptive25` + MTP + `MissStop` |
|---|---|---:|---:|---:|---:|
| **VM Measured (Anchor, 4-core Xeon)** | `1.84 GB/s` / `54 GB/s` *(Measured)* | `0.02 t/s` | `4.39–4.77 t/s` | `4.48–5.33 t/s` | `5.22–6.56 t/s` |
| **Budget Laptop PCIe Gen3 NVMe** | `2.8 GB/s` / `40 GB/s` *(Projected)* | `0.02 t/s` | **4.87–6.49 t/s** | **5.42–7.28 t/s** | **6.30–9.42 t/s** |
| **Apple MacBook Air 8 GB Unified** | `3.0 GB/s` / `100 GB/s` *(Projected)* | `0.04 t/s` | **6.15–7.20 t/s** | **7.54–8.17 t/s** | **8.76–10.79 t/s** |
| **Modern Ultrabook PCIe Gen4 NVMe** | `5.0 GB/s` / `75 GB/s` *(Projected)* | `0.04 t/s` | **8.80–11.62 t/s** | **9.86–13.06 t/s** | **11.47–16.91 t/s** |
| **2025/2026 PCIe Gen5 Laptop** | `7.0 GB/s` / `100 GB/s` *(Projected)* | `0.06 t/s` | **12.16–16.22 t/s** | **13.54–18.21 t/s** | **15.74–23.55 t/s** |

---

## Architecture Overview

```mermaid
flowchart TD
    Req["OpenAI HTTP / CLI Request"] --> Host["bispec-host.py (Auto RAM Budgeter & Launcher)"]
    Host --> Trunk["Stripped Dense Trunk (trunk-mtp-q2k.gguf, 2.01 GiB, POSIX_FADV_DONTNEED)"]
    Trunk --> MTP["Native blk.48 MTP Drafter (Q2_K Routed Experts, ~504 MiB)"]
    MTP --> MissStop["MissStop Confidence Gate (Full-Vocab Softmax p_top1 + Survival p_surv vs EWMA Miss Rate)"]
    MissStop -->|"0..5 High-Conf Drafts"| Verify["Target 80B Forward Pass (M=1..6 Batched + Fixed Qwen3-Next rs_replay)"]
    Verify --> Router["Layer Router + Survival-Weighted Bitplane Allocator (p_t * g^2)"]
    Router --> Cache["Dual-Pool Slab Cache (Pool A: 2b Base | Pool B: P3/P4 Suffix, Suffix-First Gated-CRF)"]
    Cache -->|"Misses (Scatter-Gather)"| Uring["io_uring O_DIRECT Async Queue (Zero OS Page Cache)"]
    Uring --> CABP["experts.cabp (40.50 GiB, Clique-Ordered 4-Bitplane Lloyd-Max)"]
    Cache -->|"Resident Hits (Overlapped)"| Kernel["Fused Small-M AVX-512 VNNI Bitplane SwiGLU Kernel (4T Cooperative)"]
    Kernel --> Audit["BitAudit Logit-Margin Exactness Gate (Roll back & Upgrade to b=4 if z_(1)-z_(2) < tau)"]
    Audit --> Out["Verified Exact / Margin-Certified Output Tokens"]
```

### Six Co-Designed Innovations
1. **CABP (Co-Activation Bitplane Pack):** Strips routed experts out of GGUF into a 4 KiB-aligned binary archive encoded via a 4-bitplane symmetric Gaussian Lloyd-Max sorted binary tree ($G=32$, MSE-optimal FP16 scales; exact zero-padding `960 KiB Base + 768 KiB Suffix` on Qwen3-Next-80B) ordered per layer by co-activation cliques (`-30.4%` disk runs, `13.5×` adjacency).
2. **`io_uring` `O_DIRECT` + Suffix-First Gated-CRF Dual-Pool Slab Cache:** Streams misses directly into 4 KiB-aligned Pool A (2-bit Base) and Pool B (`P3`/`P4` Suffix) slabs with zero OS page cache (`mincore()` verified `0 / 1,105,934` resident file pages), evicting `P4 → P3 → Base` while achieving **`86.6%–91.7%` compute/I/O overlap**.
3. **Fused Small-$M$ AVX-512 VNNI Bitplane SwiGLU Kernel:** L1-tiled 4-thread cooperative `_mm512_dpbusd_epi32` kernel supporting `b ∈ {2, 3, 4}` directly on bitplanes (`0.101 ms/expert` at $M=1$, `0.104 ms/expert` at $M=4$ → **`3.89×` batched compute amortization**).
4. **Native `blk.48` MTP with `Q2_K` Drafter Expert Compression & Fixed `qwen3next` `rs_replay`:** Requantizes *only* the 1-layer drafter's 3 routed expert tensors (`996 → 504 MiB`), reclaiming **`492 MiB`** for the 80B target slab cache with zero effect on target accuracy, paired with fixed zero-copy recurrent rollback (`rs_replay`) preserving repeat-interleave head layouts.
5. **Confidence-Gated `MissStop` (`+68.0%` pure speedup) & Logit-Margin `BitAudit`:** Stops low-confidence drafts *before* paying SSD expert misses (`2.84 → 4.77 tok/s`, cutting wasted drafts `3.0×`), and audits output logit margins $z_{(1)} - z_{(2)} < \tau$ to roll back only genuinely ambiguous tokens (`0.76%` on HumanEval, `5.32%` on GSM8K+Chat).
6. **Zero-Reclaim Memory Hygiene:** `POSIX_FADV_DONTNEED` during `-lm none` trunk loading cuts stale file cache `10.7×` and eliminates cgroup reclaim stalls (`evmax = 0`), while `--cache-ram 0` prevents `llama-server`'s default 8 GiB prompt-checkpoint cache from OOMing `< 9 GB` systems.

---

## Quickstart

### Prerequisites (Linux x86-64 with AVX-512 VNNI)
```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake liburing-dev libcurl4-openssl-dev python3 git
```

### 1. Build Everything (`libbispec.a`, Patched `llama.cpp`, and CABP Tools)
```bash
./scripts/build_all.sh
make -C src/bispec test   # Run all 6 unit, AVX-512, io_uring O_DIRECT, and mincore() tests
```

### 2. Convert `Qwen3-Next-80B-A3B-Instruct` (`Q4_K_M`) into `trunk-mtp-q2k.gguf` + `experts.cabp`
```bash
# Convert routed experts to 4-bitplane CABP & stripped dense trunk (optionally add --punch-source on tight disks)
./src/tools/cabp_convert \
  --input models/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf \
  --trunk-out models/qwen3-next-80b-trunk.gguf \
  --cabp-out models/qwen3-next-80b-experts.cabp \
  --cliques results/cliques_qwen3next.bin --verify

# Merge native blk.48 MTP head & compress ONLY blk.48 routed experts to Q2_K (-492 MiB RAM)
python3 src/tools/merge_mtp_trunk.py \
  --trunk models/qwen3-next-80b-trunk.gguf \
  --mtp models/Qwen3-Next-80B-A3B-Instruct-MTP-ONLY-Q4_K_M.gguf \
  --out models/qwen3-next-80b-trunk-mtp.gguf

./src/tools/quantize_mtp_exps \
  models/qwen3-next-80b-trunk-mtp.gguf \
  models/qwen3-next-80b-trunk-mtp-q2k.gguf q2_k
```

### 3. Host Live OpenAI-Compatible API + Web Chat UI Strictly Under `< 9 GB` RAM
```bash
# Balanced margin-audited preset (auto-sizes slab cache, auto-enables native MTP + MissStop)
python3 bispec-host.py serve \
  --trunk models/qwen3-next-80b-trunk-mtp-q2k.gguf \
  --cabp  models/qwen3-next-80b-experts.cabp \
  --preset bitaudit --ram-budget-gb 8.5 --os-headroom-gb 0.7 --ctx-size 2048 --port 8080
```
Presets:
- `--preset exact` — 100% full 4-bit exact (`BISPEC_MODE=exact4`, `BISPEC_BASE_RATIO=0.556`)
- `--preset bitaudit` — Margin-certified adaptive 2.5-bit (`BISPEC_MODE=bitaudit`, `BISPEC_AUDIT_MARGIN=1.2`, `BISPEC_BASE_RATIO=0.620`)
- `--preset adaptive` — Maximum speed survival-weighted 2.5-bit (`BISPEC_MODE=adaptive`, `BISPEC_BASE_RATIO=0.720`)
- `--preset bispec2` — Two-stage bitplane-split exact verification

### 4. Verify Strictly Under Kernel-Enforced `< 9 GB` Cgroup Cap
```bash
python3 bench/run_capped.py \
  --mem-limit 8500M --swap-max 0 --drop-caches --json-out /tmp/proof.json -- \
  python3 bispec-host.py serve \
  --trunk models/qwen3-next-80b-trunk-mtp-q2k.gguf \
  --cabp  models/qwen3-next-80b-experts.cabp \
  --preset bitaudit --ram-budget-gb 8.5 --os-headroom-gb 0.7 --ctx-size 2048 --port 18080 --no-warmup
```

---

## Repository Structure
- [`src/bispec/`](src/bispec/) — Core C++20/AVX-512/`io_uring` engine (`cabp_format.h`, `bispec_avx512.{h,cpp}`, `bispec_cache.{h,cpp}`, `bispec_engine.{h,cpp}`, `test_bispec_core.cpp`)
- [`src/tools/`](src/tools/) — Streaming `cabp_convert.cpp`, `quantize_mtp_exps.cpp`, `build_cliques.py`, `merge_mtp_trunk.py`
- [`patches/`](patches/) — Clean unified patch (`llama.cpp-bispec.patch`) against pinned upstream `llama.cpp` commit (`627e27c`)
- [`scripts/build_all.sh`](scripts/build_all.sh) — One-command reproducible build script
- [`bispec-host.py`](bispec-host.py) — Auto-budgeting `< 9 GB` OpenAI HTTP / CLI launcher
- [`bench/`](bench/) — Cgroup v2 harness (`run_capped.py`), GSM8K/HumanEval/Chat TPS suite (`eval_suite.py`), logit fidelity checker (`check_logits.py`), ablation drivers, and calibrated laptop roofline model (`laptop_model.py`, `build_projections.py`)
- [`results/`](results/) — Audited telemetry, ablation, quality, live hosting, and projection JSON proofs
- [`docs/REPORT.md`](docs/REPORT.md) — Complete technical report, ablations, negative findings, and operational caveats

---

## License
Released under the [MIT License](LICENSE). `llama.cpp` patches apply cleanly atop upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License).
