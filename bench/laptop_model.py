#!/usr/bin/env python3
"""
laptop_model.py - Hardware-Calibrated Laptop Roofline Extrapolator for BiSPEC-MoE.

Reads measured VM telemetry JSONs (from `run_capped.py` + `BISPEC_STATS_JSON` +
`eval_suite.py`, or a pre-summarized telemetry JSON) and projects calibrated
steady-state decode TPS across real-world < 9 GB / 8 GB consumer laptop profiles.

NOTE: All non-VM rows are hardware-calibrated roofline projections anchored on
real VM measurements (1.71 GiB/s O_DIRECT disk, 54 GB/s DRAM, 4-core Xeon AVX-512),
not direct measurements on external consumer hardware.

Pure Python 3.12 stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


GIB_TO_GB = 1.073741824
DEFAULT_VM_SSD_GIBPS = 1.71
DEFAULT_VM_SSD_GBPS = DEFAULT_VM_SSD_GIBPS * GIB_TO_GB  # 1.8361 GB/s
DEFAULT_VM_DRAM_GBPS = 54.0


@dataclass(frozen=True)
class HardwareProfile:
    id: str
    name: str
    ssd_gbps: float
    dram_gbps: float
    compute_arch: str
    ssd_note: str
    dram_note: str
    is_vm_anchor: bool = False


HARDWARE_PROFILES: List[HardwareProfile] = [
    HardwareProfile(
        id="vm_measured",
        name="VM Measured (Anchor)",
        ssd_gbps=DEFAULT_VM_SSD_GBPS,
        dram_gbps=DEFAULT_VM_DRAM_GBPS,
        compute_arch="4-core Xeon AVX-512",
        ssd_note="1.71 GiB/s (1.84 GB/s) O_DIRECT virtual disk",
        dram_note="54 GB/s DRAM",
        is_vm_anchor=True,
    ),
    HardwareProfile(
        id="budget_gen3",
        name="Budget Laptop PCIe Gen3 NVMe",
        ssd_gbps=2.8,
        dram_gbps=40.0,
        compute_arch="x86-64 AVX2 / DDR4",
        ssd_note="2.8 GB/s NVMe",
        dram_note="40 GB/s DDR4",
    ),
    HardwareProfile(
        id="ultrabook_gen4",
        name="Modern Ultrabook PCIe Gen4 NVMe",
        ssd_gbps=5.0,
        dram_gbps=75.0,
        compute_arch="x86-64 AVX2/VNNI / LPDDR5",
        ssd_note="5.0 GB/s NVMe",
        dram_note="75 GB/s LPDDR5",
    ),
    HardwareProfile(
        id="macbook_air_8gb",
        name="Apple MacBook Air 8 GB Unified",
        ssd_gbps=3.0,
        dram_gbps=100.0,
        compute_arch="Apple Silicon Metal/NEON",
        ssd_note="3.0 GB/s SSD",
        dram_note="100 GB/s unified RAM",
    ),
    HardwareProfile(
        id="gen5_laptop",
        name="2025/2026 PCIe Gen5 Laptop",
        ssd_gbps=7.0,
        dram_gbps=100.0,
        compute_arch="Next-Gen x86/ARM + LPDDR5x",
        ssd_note="7.0 GB/s NVMe",
        dram_note="100 GB/s LPDDR5x",
    ),
]


@dataclass
class MeasuredTelemetry:
    label: str
    mode: str
    miss_bytes_per_tok: float
    compute_ms_per_tok: float
    dense_ms_per_tok: float
    io_wait_ms_per_tok: float
    overlap_ratio: float
    acceptance_rate: float
    avg_draft_len: float
    vm_ssd_gbps: float = DEFAULT_VM_SSD_GBPS
    vm_dram_gbps: float = DEFAULT_VM_DRAM_GBPS
    measured_vm_tps: Optional[float] = None
    gen_tokens: Optional[int] = None
    peak_ram_gb: Optional[float] = None


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_from_raw_files(
    label: Optional[str],
    eval_path: Optional[Path],
    bispec_stats_path: Optional[Path],
    capped_path: Optional[Path],
    dense_ms_override: Optional[float],
    vm_ssd_gbps: float,
    vm_dram_gbps: float,
) -> MeasuredTelemetry:
    """Derive normalized per-token VM telemetry from eval_suite + BISPEC_STATS_JSON + run_capped."""
    eval_data = _load_json(eval_path) if eval_path else None
    bstats = _load_json(bispec_stats_path) if bispec_stats_path else None
    capped = _load_json(capped_path) if capped_path else None

    mode = str(bstats.get("mode", "unknown")) if bstats else "stock_mmap"
    run_label = label or mode

    # 1. Generated tokens & measured steady TPS from eval_suite.py
    gen_tokens = 0
    measured_tps: Optional[float] = None
    draft_n_total = 0
    draft_acc_total = 0
    draft_steps = 0

    if eval_data:
        results = eval_data.get("results", {})
        tps_res = results.get("tps")
        if tps_res:
            summary = tps_res.get("summary", {})
            measured_tps = summary.get("avg_steady_tps") or summary.get("avg_overall_tps")
            for dom in tps_res.get("domains", []):
                for r in dom.get("runs", []):
                    gt = r.get("gen_tokens") or 0
                    gen_tokens += int(gt)
                    dn = r.get("draft_n")
                    da = r.get("draft_n_accepted")
                    if dn is not None and da is not None:
                        draft_n_total += int(dn)
                        draft_acc_total += int(da)
                        draft_steps += 1
        for task_key in ("gsm8k", "humaneval"):
            task_res = results.get(task_key)
            if task_res:
                if measured_tps is None:
                    measured_tps = task_res.get("summary", {}).get("avg_tps")
                for p in task_res.get("problems", []):
                    gen_tokens += int(p.get("gen_tokens") or 0)

    if gen_tokens <= 0 and bstats:
        # Fallback if only bispec_stats + capped are provided without eval_suite
        gen_tokens = int(bstats.get("gen_tokens") or 1)
    gen_tokens = max(1, gen_tokens)

    # 2. Capped RAM & elapsed fallback
    peak_ram_gb: Optional[float] = None
    capped_disk_bytes = 0
    capped_elapsed_s: Optional[float] = None
    if capped:
        csum = capped.get("summary", {})
        peak_ram_gb = csum.get("cgroup_memory_peak_gb")
        if peak_ram_gb is None and csum.get("cgroup_memory_peak_bytes") is not None:
            peak_ram_gb = round(csum["cgroup_memory_peak_bytes"] / 1e9, 4)
        capped_elapsed_s = csum.get("elapsed_sec")
        capped_disk_bytes = int(capped.get("diskstats", {}).get("read_bytes_delta") or 0)

    if measured_tps is None and capped_elapsed_s and capped_elapsed_s > 0 and gen_tokens > 1:
        measured_tps = gen_tokens / capped_elapsed_s

    total_ms_per_tok = (1000.0 / measured_tps) if (measured_tps and measured_tps > 0) else 0.0

    # 3. Miss bytes & I/O wait & compute breakdown
    if bstats:
        ssd_bytes_read = float(bstats.get("ssd_bytes_read", 0.0))
        miss_bytes_per_tok = ssd_bytes_read / gen_tokens
        compute_ms_per_tok = float(bstats.get("compute_ms", 0.0)) / gen_tokens
        io_wait_ms_per_tok = float(bstats.get("io_wait_ms", 0.0)) / gen_tokens
        overlap_ms = float(bstats.get("overlap_ms", 0.0))
        total_compute_ms = float(bstats.get("compute_ms", 0.0))
        overlap_ratio = min(1.0, max(0.0, overlap_ms / total_compute_ms)) if total_compute_ms > 0 else 0.0
    else:
        # Stock mmap baseline without BISPEC_STATS_JSON
        miss_bytes_per_tok = capped_disk_bytes / gen_tokens
        compute_ms_per_tok = 0.0
        est_io_ms = (miss_bytes_per_tok / (vm_ssd_gbps * 1e9)) * 1000.0
        io_wait_ms_per_tok = min(total_ms_per_tok, est_io_ms) if total_ms_per_tok > 0 else est_io_ms
        overlap_ratio = 0.0

    if dense_ms_override is not None:
        dense_ms_per_tok = max(0.0, dense_ms_override)
    elif total_ms_per_tok > 0:
        dense_ms_per_tok = max(0.0, total_ms_per_tok - compute_ms_per_tok - io_wait_ms_per_tok)
    else:
        dense_ms_per_tok = 0.0

    # 4. Speculative decoding acceptance rate & avg draft length
    if draft_n_total > 0:
        acceptance_rate = min(1.0, max(0.0, draft_acc_total / draft_n_total))
        avg_draft_len = draft_n_total / max(1, draft_steps)
    elif bstats and int(bstats.get("missstop_calls", 0)) > 0:
        calls = int(bstats["missstop_calls"])
        drafted = int(bstats.get("missstop_drafted_tokens", 0))
        avg_draft_len = drafted / calls if calls > 0 else 0.0
        acceptance_rate = float(bstats.get("last_accept_rate", 0.0))
    else:
        acceptance_rate = 0.0
        avg_draft_len = 0.0

    return MeasuredTelemetry(
        label=run_label,
        mode=mode,
        miss_bytes_per_tok=miss_bytes_per_tok,
        compute_ms_per_tok=compute_ms_per_tok,
        dense_ms_per_tok=dense_ms_per_tok,
        io_wait_ms_per_tok=io_wait_ms_per_tok,
        overlap_ratio=overlap_ratio,
        acceptance_rate=acceptance_rate,
        avg_draft_len=avg_draft_len,
        vm_ssd_gbps=vm_ssd_gbps,
        vm_dram_gbps=vm_dram_gbps,
        measured_vm_tps=measured_tps,
        gen_tokens=gen_tokens if gen_tokens > 1 else None,
        peak_ram_gb=peak_ram_gb,
    )


def parse_telemetry_dict(d: Dict[str, Any], default_ssd_gbps: float, default_dram_gbps: float) -> MeasuredTelemetry:
    """Parse a pre-summarized telemetry dictionary containing measured VM fields."""
    vm_ssd_gbps = float(d.get("vm_ssd_gbps", default_ssd_gbps))
    if d.get("vm_ssd_gibps") is not None:
        vm_ssd_gbps = float(d["vm_ssd_gibps"]) * GIB_TO_GB
    elif str(d.get("vm_ssd_unit", "")).lower() in ("gib/s", "gibps"):
        vm_ssd_gbps = vm_ssd_gbps * GIB_TO_GB

    vm_dram_gbps = float(d.get("vm_dram_gbps", default_dram_gbps))
    mode = str(d.get("mode", d.get("label", "bispec")))
    label = str(d.get("label", d.get("name", mode)))

    return MeasuredTelemetry(
        label=label,
        mode=mode,
        miss_bytes_per_tok=float(d["miss_bytes_per_tok"]),
        compute_ms_per_tok=float(d["compute_ms_per_tok"]),
        dense_ms_per_tok=float(d["dense_ms_per_tok"]),
        io_wait_ms_per_tok=float(d["io_wait_ms_per_tok"]),
        overlap_ratio=min(1.0, max(0.0, float(d.get("overlap_ratio", 0.0)))),
        acceptance_rate=min(1.0, max(0.0, float(d.get("acceptance_rate", 0.0)))),
        avg_draft_len=max(0.0, float(d.get("avg_draft_len", 0.0))),
        vm_ssd_gbps=vm_ssd_gbps,
        vm_dram_gbps=vm_dram_gbps,
        measured_vm_tps=float(d["measured_vm_tps"]) if d.get("measured_vm_tps") is not None else None,
        gen_tokens=int(d["gen_tokens"]) if d.get("gen_tokens") is not None else None,
        peak_ram_gb=float(d["peak_ram_gb"]) if d.get("peak_ram_gb") is not None else None,
    )


def project_profile(t: MeasuredTelemetry, prof: HardwareProfile) -> Dict[str, Any]:
    """
    Calibrated hardware roofline projection anchored on VM measurements.

    1. Dense trunk/attention/drafter + MoE cached compute scale inversely with DRAM bandwidth
       (decode & small-batch verify are memory-bandwidth bound).
    2. Total effective SSD I/O time (unoverlapped io_wait + overlapped compute window) scales
       inversely with SSD bandwidth, and async io_uring / pread overlap hides up to
       `overlap_ratio * projected_compute_ms` behind compute.
    3. At the VM anchor point (ssd=vm_ssd_gbps, dram=vm_dram_gbps), the model reproduces
       the exact measured VM breakdown to 0.00 ms error.
    """
    target_ssd_gbps = t.vm_ssd_gbps if prof.is_vm_anchor else prof.ssd_gbps
    target_dram_gbps = t.vm_dram_gbps if prof.is_vm_anchor else prof.dram_gbps

    dram_scale = t.vm_dram_gbps / target_dram_gbps
    ssd_scale = t.vm_ssd_gbps / target_ssd_gbps

    proj_dense_ms = t.dense_ms_per_tok * dram_scale
    proj_compute_ms = t.compute_ms_per_tok * dram_scale

    raw_io_ms_vm = (t.miss_bytes_per_tok / (t.vm_ssd_gbps * 1e9)) * 1000.0 if t.vm_ssd_gbps > 0 else 0.0
    vm_hidden_window = t.overlap_ratio * t.compute_ms_per_tok

    if t.io_wait_ms_per_tok > 0.0:
        vm_effective_io_ms = t.io_wait_ms_per_tok + vm_hidden_window
    elif t.miss_bytes_per_tok > 0.0:
        vm_effective_io_ms = min(raw_io_ms_vm, vm_hidden_window) if vm_hidden_window > 0 else raw_io_ms_vm
    else:
        vm_effective_io_ms = 0.0

    proj_total_io_ms = vm_effective_io_ms * ssd_scale
    proj_hidden_window = t.overlap_ratio * proj_compute_ms
    proj_io_wait_ms = max(0.0, proj_total_io_ms - proj_hidden_window)

    proj_total_ms = proj_dense_ms + proj_compute_ms + proj_io_wait_ms
    proj_tps = (1000.0 / proj_total_ms) if proj_total_ms > 0 else 0.0

    vm_total_ms = t.dense_ms_per_tok + t.compute_ms_per_tok + t.io_wait_ms_per_tok
    vm_anchor_tps = (1000.0 / vm_total_ms) if vm_total_ms > 0 else 0.0
    speedup_vs_vm = (proj_tps / vm_anchor_tps) if vm_anchor_tps > 0 else 0.0

    raw_io_ms_target = (t.miss_bytes_per_tok / (target_ssd_gbps * 1e9)) * 1000.0 if target_ssd_gbps > 0 else 0.0

    if proj_total_ms <= 0:
        regime = "N/A"
    elif proj_io_wait_ms / proj_total_ms >= 0.50:
        regime = "SSD I/O-bound"
    elif proj_io_wait_ms / proj_total_ms >= 0.15:
        regime = "Mixed I/O + DRAM"
    else:
        regime = "DRAM/Compute-bound"

    return {
        "profile_id": prof.id,
        "profile_name": prof.name,
        "is_vm_measured": prof.is_vm_anchor,
        "projection_type": "measured_vm_anchor" if prof.is_vm_anchor else "hardware_calibrated_roofline_projection",
        "ssd_gbps": round(target_ssd_gbps, 3),
        "dram_gbps": round(target_dram_gbps, 1),
        "compute_arch": prof.compute_arch,
        "projected_dense_ms_per_tok": round(proj_dense_ms, 3),
        "projected_compute_ms_per_tok": round(proj_compute_ms, 3),
        "projected_io_wait_ms_per_tok": round(proj_io_wait_ms, 3),
        "raw_ssd_io_ms_per_tok": round(raw_io_ms_target, 3),
        "projected_total_ms_per_tok": round(proj_total_ms, 3),
        "projected_tps": round(proj_tps, 2),
        "speedup_vs_vm": round(speedup_vs_vm, 2),
        "regime": regime,
    }


def render_markdown(runs_output: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("# Hardware-Calibrated < 9 GB Laptop Decode Projections")
    lines.append("")
    lines.append(
        "> **Disclosure:** All consumer laptop numbers below are **hardware-calibrated roofline projections** "
        "anchored on real VM telemetry (`1.71 GiB/s` `O_DIRECT` virtual disk, `54 GB/s` DRAM, 4-core Xeon AVX-512), "
        "not directly measured on external physical laptops."
    )
    lines.append("")

    # 1. Measured VM Anchor Summary
    lines.append("## 1. Measured VM Anchor Telemetry")
    lines.append("")
    lines.append(
        "| Config | Mode | Miss Read (MB/tok) | Dense (ms/tok) | MoE Compute (ms/tok) | "
        "I/O Wait (ms/tok) | Overlap Ratio | Spec Accept | Avg Draft Len | VM Anchor TPS |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs_output:
        t = r["telemetry"]
        vm_row = next(p for p in r["projections"] if p["is_vm_measured"])
        acc_str = f"{t['acceptance_rate'] * 100:.1f}%" if t["avg_draft_len"] > 0 else "N/A"
        dlen_str = f"{t['avg_draft_len']:.2f}" if t["avg_draft_len"] > 0 else "0.00"
        lines.append(
            f"| {t['label']} | `{t['mode']}` | {t['miss_bytes_per_tok'] / 1e6:.3f} | "
            f"{t['dense_ms_per_tok']:.2f} | {t['compute_ms_per_tok']:.2f} | {t['io_wait_ms_per_tok']:.2f} | "
            f"{t['overlap_ratio'] * 100:.1f}% | {acc_str} | {dlen_str} | **{vm_row['projected_tps']:.2f}** |"
        )
    lines.append("")

    # 2. Cross-Profile Projected TPS Matrix (if multiple configs, show concise comparison first)
    lines.append("## 2. Projected Steady-State Decode TPS Across < 9 GB Hardware Profiles")
    lines.append("")
    header = "| Hardware Profile | SSD / DRAM BW | " + " | ".join(f"{r['telemetry']['label']} (TPS)" for r in runs_output) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in runs_output) + "|"
    lines.append(header)
    lines.append(sep)
    for idx, prof in enumerate(HARDWARE_PROFILES):
        tag = "Measured" if prof.is_vm_anchor else "Projected"
        bw_desc = (
            f"{runs_output[0]['projections'][idx]['ssd_gbps']:.2f} GB/s / {prof.dram_gbps:.0f} GB/s ({tag})"
            if prof.is_vm_anchor
            else f"{prof.ssd_gbps:.1f} GB/s / {prof.dram_gbps:.0f} GB/s ({tag})"
        )
        cells = []
        for r in runs_output:
            p = r["projections"][idx]
            cells.append(f"**{p['projected_tps']:.2f}** ({p['speedup_vs_vm']:.2f}x)")
        lines.append(f"| {prof.name} ({prof.compute_arch}) | {bw_desc} | " + " | ".join(cells) + " |")
    lines.append("")

    # 3. Detailed per-config ms/tok breakdown
    lines.append("## 3. Per-Profile Latency Breakdown (ms/token)")
    lines.append("")
    for r in runs_output:
        t = r["telemetry"]
        lines.append(f"### `{t['label']}` (`mode={t['mode']}`)")
        lines.append("")
        lines.append(
            "| Hardware Profile | Status | Dense (ms) | MoE Compute (ms) | I/O Wait (ms) | "
            "Total (ms/tok) | Projected TPS | Bottleneck |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for p in r["projections"]:
            status = "VM Measured" if p["is_vm_measured"] else "Calibrated Proj."
            lines.append(
                f"| {p['profile_name']} | {status} | {p['projected_dense_ms_per_tok']:.2f} | "
                f"{p['projected_compute_ms_per_tok']:.2f} | {p['projected_io_wait_ms_per_tok']:.2f} | "
                f"{p['projected_total_ms_per_tok']:.2f} | **{p['projected_tps']:.2f}** | {p['regime']} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_kv_run_spec(spec: str) -> Dict[str, str]:
    """Parse `label=...,eval=...,stats=...,capped=...,dense_ms=...` specs."""
    out: Dict[str, str] = {}
    for part in spec.split(","):
        if "=" not in part:
            raise ValueError(f"Invalid --run item '{part}', expected key=value")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="laptop_model.py",
        description="Hardware-calibrated < 9 GB laptop roofline extrapolator anchored on VM telemetry.",
    )
    parser.add_argument(
        "--telemetry-json",
        type=Path,
        default=None,
        help="Path to unified telemetry JSON (single object, list of runs, or {'runs': [...]})",
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Multi-config spec: label=NAME,eval=PATH,stats=PATH,capped=PATH,dense_ms=FLOAT",
    )
    parser.add_argument("--label", default=None, help="Config label for single-run flags")
    parser.add_argument("--eval-json", type=Path, default=None, help="eval_suite.py JSON report path")
    parser.add_argument("--bispec-stats", type=Path, default=None, help="BISPEC_STATS_JSON output path")
    parser.add_argument("--capped-json", type=Path, default=None, help="run_capped.py telemetry JSON path")
    parser.add_argument("--dense-ms-per-tok", type=float, default=None, help="Override dense trunk+attn ms/tok")

    parser.add_argument(
        "--vm-ssd-gbps",
        type=float,
        default=DEFAULT_VM_SSD_GBPS,
        help=f"VM SSD bandwidth in decimal GB/s (default: {DEFAULT_VM_SSD_GBPS:.4f} = 1.71 GiB/s)",
    )
    parser.add_argument(
        "--vm-ssd-gibps",
        type=float,
        default=None,
        help="VM SSD bandwidth in GiB/s (converted to decimal GB/s; e.g. 1.71)",
    )
    parser.add_argument(
        "--vm-dram-gbps",
        type=float,
        default=DEFAULT_VM_DRAM_GBPS,
        help=f"VM DRAM bandwidth in GB/s (default: {DEFAULT_VM_DRAM_GBPS})",
    )
    parser.add_argument(
        "--format",
        choices=["both", "markdown", "json"],
        default="both",
        help="Stdout format (default: both)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown report")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    vm_ssd_gbps = args.vm_ssd_gibps * GIB_TO_GB if args.vm_ssd_gibps is not None else args.vm_ssd_gbps
    vm_dram_gbps = args.vm_dram_gbps

    telemetries: List[MeasuredTelemetry] = []

    if args.telemetry_json is not None:
        if not args.telemetry_json.is_file():
            print(f"[laptop_model] ERROR: telemetry JSON not found: {args.telemetry_json}", file=sys.stderr)
            return 2
        raw = _load_json(args.telemetry_json)
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict) and isinstance(raw.get("runs"), list):
            items = raw["runs"]
        elif isinstance(raw, dict) and isinstance(raw.get("configs"), list):
            items = raw["configs"]
        elif isinstance(raw, dict):
            items = [raw]
        else:
            print("[laptop_model] ERROR: unrecognized telemetry JSON structure", file=sys.stderr)
            return 2
        for item in items:
            telemetries.append(parse_telemetry_dict(item, vm_ssd_gbps, vm_dram_gbps))

    for spec_str in args.run:
        kv = parse_kv_run_spec(spec_str)
        telemetries.append(
            extract_from_raw_files(
                label=kv.get("label"),
                eval_path=Path(kv["eval"]) if "eval" in kv else None,
                bispec_stats_path=Path(kv["stats"]) if "stats" in kv else None,
                capped_path=Path(kv["capped"]) if "capped" in kv else None,
                dense_ms_override=float(kv["dense_ms"]) if "dense_ms" in kv else None,
                vm_ssd_gbps=vm_ssd_gbps,
                vm_dram_gbps=vm_dram_gbps,
            )
        )

    if args.eval_json or args.bispec_stats or args.capped_json:
        telemetries.append(
            extract_from_raw_files(
                label=args.label,
                eval_path=args.eval_json,
                bispec_stats_path=args.bispec_stats,
                capped_path=args.capped_json,
                dense_ms_override=args.dense_ms_per_tok,
                vm_ssd_gbps=vm_ssd_gbps,
                vm_dram_gbps=vm_dram_gbps,
            )
        )

    if not telemetries:
        print(
            "[laptop_model] ERROR: provide --telemetry-json, --run ..., or --eval-json/--bispec-stats/--capped-json.",
            file=sys.stderr,
        )
        return 2

    runs_output: List[Dict[str, Any]] = []
    for t in telemetries:
        projs = [project_profile(t, prof) for prof in HARDWARE_PROFILES]
        runs_output.append({
            "telemetry": asdict(t),
            "projections": projs,
        })

    report = {
        "schema_version": 1,
        "methodology": "hardware_calibrated_roofline_projection",
        "disclaimer": (
            "Consumer laptop rows are hardware-calibrated roofline projections anchored on real VM "
            "measurements (1.71 GiB/s O_DIRECT disk, 54 GB/s DRAM, 4-core Xeon AVX-512), not direct "
            "measurements on external hardware."
        ),
        "profiles": [asdict(p) for p in HARDWARE_PROFILES],
        "runs": runs_output,
    }

    md_text = render_markdown(runs_output)
    json_text = json.dumps(report, indent=2)

    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text + "\n", encoding="utf-8")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text + "\n", encoding="utf-8")

    if args.format == "markdown":
        print(md_text)
    elif args.format == "json":
        print(json_text)
    else:
        print(md_text)
        if not args.json_out:
            print("\n```json")
            print(json_text)
            print("```")

    return 0


if __name__ == "__main__":
    sys.exit(main())
