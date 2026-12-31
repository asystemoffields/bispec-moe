#!/usr/bin/env python3
"""
build_projections.py - Verified JSON aggregation & hardware-calibrated laptop roofline modeling.

Strictly read-only over /home/antigravity/bispec-moe/results/{baseline_q4km,ablations,mtp_ablations,quality_evals,trace_qwen3next_stats.json}.
Uses bench/laptop_model.py's exact calibrated physics equations without modifying them, and writes:
  - /home/antigravity/bispec-moe/results/laptop_projections.json
  - /home/antigravity/bispec-moe/results/laptop_projections.md
  - /home/antigravity/bispec-moe/results/master_summary.json
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"

sys.path.insert(0, str(BENCH_DIR))
import laptop_model as lm  # noqa: E402


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def make_telemetry(
    *,
    label: str,
    mode: str,
    miss_bytes_per_tok: float,
    compute_ms_per_tok: float,
    io_wait_ms_per_tok: float,
    overlap_ratio: float,
    measured_vm_tps: float,
    acceptance_rate: float,
    avg_draft_len: float,
    gen_tokens: int,
    peak_ram_gb: Optional[float],
    dense_ms_override: Optional[float] = None,
) -> lm.MeasuredTelemetry:
    total_ms_per_tok = (1000.0 / measured_vm_tps) if measured_vm_tps > 0 else 0.0
    if dense_ms_override is not None:
        dense_ms = max(0.0, dense_ms_override)
    else:
        dense_ms = max(0.0, total_ms_per_tok - compute_ms_per_tok - io_wait_ms_per_tok)
    return lm.MeasuredTelemetry(
        label=label,
        mode=mode,
        miss_bytes_per_tok=miss_bytes_per_tok,
        compute_ms_per_tok=compute_ms_per_tok,
        dense_ms_per_tok=dense_ms,
        io_wait_ms_per_tok=io_wait_ms_per_tok,
        overlap_ratio=min(1.0, max(0.0, overlap_ratio)),
        acceptance_rate=min(1.0, max(0.0, acceptance_rate)),
        avg_draft_len=max(0.0, avg_draft_len),
        vm_ssd_gbps=lm.DEFAULT_VM_SSD_GBPS,
        vm_dram_gbps=lm.DEFAULT_VM_DRAM_GBPS,
        measured_vm_tps=measured_vm_tps,
        gen_tokens=gen_tokens,
        peak_ram_gb=peak_ram_gb,
    )


def build_stock_mmap_telemetry() -> lm.MeasuredTelemetry:
    tg4 = load_json(RESULTS_DIR / "baseline_q4km" / "stock_bench_mmap_tg4.json")
    gen_tokens = 4
    elapsed_s = float(tg4["summary"]["elapsed_sec"])
    disk_bytes = int(tg4["diskstats"]["read_bytes_delta"])
    measured_tps = gen_tokens / elapsed_s
    total_ms_per_tok = 1000.0 / measured_tps
    miss_bytes_per_tok = disk_bytes / gen_tokens
    est_io_ms = (miss_bytes_per_tok / (lm.DEFAULT_VM_SSD_GBPS * 1e9)) * 1000.0
    io_wait_ms_per_tok = min(total_ms_per_tok, est_io_ms)
    return make_telemetry(
        label="stock_mmap",
        mode="stock_mmap",
        miss_bytes_per_tok=miss_bytes_per_tok,
        compute_ms_per_tok=0.0,
        io_wait_ms_per_tok=io_wait_ms_per_tok,
        overlap_ratio=0.0,
        measured_vm_tps=measured_tps,
        acceptance_rate=0.0,
        avg_draft_len=0.0,
        gen_tokens=gen_tokens,
        peak_ram_gb=float(tg4["summary"]["cgroup_memory_peak_gb"]),
    )


def build_mtp_ablation_telemetry(config_name: str, label: str) -> lm.MeasuredTelemetry:
    d = load_json(RESULTS_DIR / "mtp_ablations" / f"{config_name}_results.json")
    cap = load_json(RESULTS_DIR / "mtp_ablations" / f"{config_name}_capped.json")
    bs = d["bispec_stats"]
    doms = d["domains"]
    gen_tokens = sum(int(v["tokens_predicted"]) for v in doms.values())
    draft_n = sum(int(v.get("draft_n") or 0) for v in doms.values())
    draft_acc = sum(int(v.get("draft_n_accepted") or 0) for v in doms.values())
    ms_calls = int(bs.get("missstop_calls") or 0)
    ms_drafted = int(bs.get("missstop_drafted_tokens") or 0)
    avg_dlen = (ms_drafted / ms_calls) if ms_calls > 0 else 0.0
    acc_rate = (draft_acc / draft_n) if draft_n > 0 else 0.0
    compute_ms = float(bs["compute_ms"])
    overlap_ratio = (float(bs["overlap_ms"]) / compute_ms) if compute_ms > 0 else 0.0
    return make_telemetry(
        label=label,
        mode=str(bs["mode"]),
        miss_bytes_per_tok=float(bs["ssd_bytes_read"]) / gen_tokens,
        compute_ms_per_tok=compute_ms / gen_tokens,
        io_wait_ms_per_tok=float(bs["io_wait_ms"]) / gen_tokens,
        overlap_ratio=overlap_ratio,
        measured_vm_tps=float(d["avg_tg_tps"]),
        acceptance_rate=acc_rate,
        avg_draft_len=avg_dlen,
        gen_tokens=gen_tokens,
        peak_ram_gb=float(cap["summary"]["cgroup_memory_peak_gb"]),
    )


def summarize_quality_session(
    eval_files: List[str],
    stats_file: str,
    capped_file: str,
) -> Dict[str, Any]:
    qe = RESULTS_DIR / "quality_evals"
    bs = load_json(qe / stats_file)
    cap = load_json(qe / capped_file)

    gen_tokens = 0
    prompt_tokens = 0
    weighted_decode_ms = 0.0
    total_ttft_ms = 0.0
    total_req_elapsed_ms = 0.0
    chat_steady_tps: Optional[float] = None
    humaneval_avg_tps: Optional[float] = None
    draft_n = 0
    draft_acc = 0
    requests_count = 0

    for fn in eval_files:
        res = load_json(qe / fn)["results"]
        if "tps" in res:
            chat_steady_tps = float(res["tps"]["summary"]["avg_steady_tps"])
            for dm in res["tps"]["domains"]:
                for r in dm["runs"]:
                    requests_count += 1
                    gt = int(r["gen_tokens"])
                    pt = int(r.get("prompt_tokens") or 0)
                    stps = float(r["steady_tps"])
                    gen_tokens += gt
                    prompt_tokens += pt
                    weighted_decode_ms += (1000.0 / stps) * gt
                    total_ttft_ms += float(r.get("ttft_ms") or 0.0)
                    total_req_elapsed_ms += float(r.get("elapsed_ms") or 0.0)
                    draft_n += int(r.get("draft_n") or 0)
                    draft_acc += int(r.get("draft_n_accepted") or 0)
        if "gsm8k" in res:
            for p in res["gsm8k"]["problems"]:
                requests_count += 1
                gt = int(p["gen_tokens"])
                pt = int(p.get("prompt_tokens") or 0)
                stps = float(p.get("steady_tps") or p.get("overall_tps"))
                gen_tokens += gt
                prompt_tokens += pt
                weighted_decode_ms += (1000.0 / stps) * gt
                total_ttft_ms += float(p.get("ttft_ms") or 0.0)
                total_req_elapsed_ms += float(p.get("elapsed_ms") or 0.0)
        if "humaneval" in res:
            humaneval_avg_tps = float(res["humaneval"]["summary"]["avg_tps"])
            for p in res["humaneval"]["problems"]:
                requests_count += 1
                gt = int(p["gen_tokens"])
                pt = int(p.get("prompt_tokens") or 0)
                stps = float(p.get("steady_tps") or p.get("overall_tps"))
                gen_tokens += gt
                prompt_tokens += pt
                weighted_decode_ms += (1000.0 / stps) * gt
                total_ttft_ms += float(p.get("ttft_ms") or 0.0)
                total_req_elapsed_ms += float(p.get("elapsed_ms") or 0.0)

    session_weighted_tps = 1000.0 / (weighted_decode_ms / gen_tokens)
    ms_calls = int(bs.get("missstop_calls") or 0)
    ms_drafted = int(bs.get("missstop_drafted_tokens") or 0)
    avg_dlen = (ms_drafted / ms_calls) if ms_calls > 0 else 0.0
    acc_rate = (draft_acc / draft_n) if draft_n > 0 else 0.0
    compute_ms = float(bs["compute_ms"])
    overlap_ratio = (float(bs["overlap_ms"]) / compute_ms) if compute_ms > 0 else 0.0

    return {
        "eval_files": eval_files,
        "stats_file": stats_file,
        "capped_file": capped_file,
        "requests_count": requests_count,
        "gen_tokens": gen_tokens,
        "prompt_tokens": prompt_tokens,
        "total_tokens_processed": gen_tokens + prompt_tokens,
        "session_weighted_decode_tps": round(session_weighted_tps, 4),
        "chat_steady_tps": chat_steady_tps,
        "humaneval_avg_tps": humaneval_avg_tps,
        "total_req_elapsed_s": round(total_req_elapsed_ms / 1000.0, 2),
        "total_ttft_s": round(total_ttft_ms / 1000.0, 2),
        "cgroup_elapsed_s": cap["summary"]["elapsed_sec"],
        "peak_ram_gb": cap["summary"]["cgroup_memory_peak_gb"],
        "peak_ram_mib": cap["summary"]["cgroup_memory_peak_mib"],
        "disk_read_gb": round(cap["diskstats"]["read_bytes_delta"] / 1e9, 3),
        "ssd_bytes_read": bs["ssd_bytes_read"],
        "miss_mb_per_gen_tok": round((bs["ssd_bytes_read"] / 1e6) / gen_tokens, 2),
        "io_wait_ms_per_gen_tok": round(bs["io_wait_ms"] / gen_tokens, 2),
        "compute_ms_per_gen_tok": round(compute_ms / gen_tokens, 2),
        "overlap_ratio": round(overlap_ratio, 4),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "acceptance_rate": round(acc_rate, 4),
        "avg_draft_len": round(avg_dlen, 4),
        "missstop_calls": ms_calls,
        "missstop_early_stops": int(bs.get("missstop_early_stops") or 0),
        "missstop_drafted_tokens": ms_drafted,
        "audit_checks": int(bs.get("audit_checks") or 0),
        "audit_rollbacks": int(bs.get("audit_rollbacks") or 0),
        "bispec_stats": bs,
    }


def build_session_telemetry(label: str, sess: Dict[str, Any], use_tps: str) -> lm.MeasuredTelemetry:
    bs = sess["bispec_stats"]
    gen_tokens = sess["gen_tokens"]
    if use_tps == "session":
        vm_tps = float(sess["session_weighted_decode_tps"])
    elif use_tps == "chat":
        vm_tps = float(sess["chat_steady_tps"])
    elif use_tps == "humaneval":
        vm_tps = float(sess["humaneval_avg_tps"])
    else:
        raise ValueError(f"Unknown use_tps={use_tps}")

    return make_telemetry(
        label=label,
        mode=str(bs["mode"]),
        miss_bytes_per_tok=float(bs["ssd_bytes_read"]) / gen_tokens,
        compute_ms_per_tok=float(bs["compute_ms"]) / gen_tokens,
        io_wait_ms_per_tok=float(bs["io_wait_ms"]) / gen_tokens,
        overlap_ratio=float(sess["overlap_ratio"]),
        measured_vm_tps=float(vm_tps),
        acceptance_rate=float(sess["acceptance_rate"]),
        avg_draft_len=float(sess["avg_draft_len"]),
        gen_tokens=gen_tokens,
        peak_ram_gb=float(sess["peak_ram_gb"]),
    )


def build_master_summary(sessions: Dict[str, Dict[str, Any]], proj_report: Dict[str, Any]) -> Dict[str, Any]:
    # 1. Baseline Q4_K_M
    baseline_runs = {}
    for p in sorted((RESULTS_DIR / "baseline_q4km").glob("stock_bench*.json")):
        d = load_json(p)
        s = d.get("summary", {})
        ds = d.get("diskstats", {})
        baseline_runs[p.stem] = {
            "command": d.get("command"),
            "exit_code": d.get("exit_code"),
            "elapsed_sec": s.get("elapsed_sec"),
            "cgroup_memory_peak_mib": s.get("cgroup_memory_peak_mib"),
            "cgroup_memory_peak_gb": s.get("cgroup_memory_peak_gb"),
            "peak_child_rss_bytes": s.get("peak_child_rss_bytes"),
            "disk_read_bytes": ds.get("read_bytes_delta"),
            "disk_read_gb": round((ds.get("read_bytes_delta") or 0) / 1e9, 3),
            "avg_read_mb_s": ds.get("avg_read_mb_s"),
            "delta_pgmajfault": s.get("delta_pgmajfault"),
            "memory_events_max": s.get("memory_events", {}).get("max"),
        }
    tg4 = baseline_runs["stock_bench_mmap_tg4"]
    tg4["tokens_generated"] = 4
    tg4["tok_per_sec_exact"] = round(4.0 / tg4["elapsed_sec"], 5)
    tg4["read_amp_gb_per_tok"] = round(tg4["disk_read_gb"] / 4.0, 3)

    wt2_log = (RESULTS_DIR / "baseline_q4km" / "stock_wikitext2_ppl.log").read_text(encoding="utf-8")
    m_ppl = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", wt2_log)
    m_chunks = re.findall(r"\[(\d+)\]([\d.]+)", wt2_log)

    ref_logits = load_json(RESULTS_DIR / "baseline_q4km" / "ref_logits.json")

    # 2. Trace & CABP
    trace_full = load_json(RESULTS_DIR / "trace_qwen3next_stats.json")
    layers = trace_full.get("layers", [])
    zipfs = [l["zipf_alpha"] for l in layers]
    rhos = [l["markov_persistence_rho"] for l in layers]
    reds = [l["run_reduction_pct"] for l in layers]
    cabp_log = (RESULTS_DIR / "cabp_convert.log").read_text(encoding="utf-8")
    m_cabp_done = re.search(r"Done in ([\d.]+)s", cabp_log)
    m_punch = re.search(r"requested=([\d.]+) MiB, disk blocks ([\d.]+) -> ([\d.]+) MiB", cabp_log)

    # 3. Ablations
    bench_sum = load_json(RESULTS_DIR / "ablations" / "bench_summary.json")
    ppl_sum = load_json(RESULTS_DIR / "ablations" / "ppl_summary.json")
    logits_sum = load_json(RESULTS_DIR / "ablations" / "logits_summary.json")
    spec_sum = load_json(RESULTS_DIR / "ablations" / "spec_summary.json")

    # 4. MTP Ablations (all 12)
    mtp_ablations = {}
    for p in sorted((RESULTS_DIR / "mtp_ablations").glob("*_results.json")):
        d = load_json(p)
        cfg = d["config"]
        cap = load_json(RESULTS_DIR / "mtp_ablations" / f"{cfg}_capped.json")
        bs = d["bispec_stats"]
        doms = d["domains"]
        gt = sum(int(v["tokens_predicted"]) for v in doms.values())
        pt = sum(int(v["tokens_evaluated"]) for v in doms.values())
        dn = sum(int(v.get("draft_n") or 0) for v in doms.values())
        da = sum(int(v.get("draft_n_accepted") or 0) for v in doms.values())
        tot_dec_s = sum(v["tokens_predicted"] / v["predicted_per_second"] for v in doms.values())
        mtp_ablations[cfg] = {
            "env": d.get("env"),
            "extra_args": d.get("extra_args"),
            "boot_s": d.get("boot_s"),
            "n_domains": len(doms),
            "gen_tokens": gt,
            "prompt_tokens": pt,
            "avg_tg_tps": d.get("avg_tg_tps"),
            "harmonic_tg_tps": round(gt / tot_dec_s, 3),
            "avg_pp_tps": d.get("avg_pp_tps"),
            "draft_n_accepted": da,
            "draft_n": dn,
            "overall_accept_pct": round(100.0 * da / dn, 2) if dn > 0 else None,
            "cgroup_peak_mib": d.get("cgroup_peak_mib"),
            "cgroup_peak_gb": cap["summary"]["cgroup_memory_peak_gb"],
            "peak_rss_mib": d.get("peak_rss_mib"),
            "peak_anon_mib": d.get("peak_anon_mib"),
            "peak_file_mib": d.get("peak_file_mib"),
            "memory_events_max": d.get("memory_events_max"),
            "pgmajfault": d.get("pgmajfault"),
            "disk_read_gb": d.get("disk_read_gb"),
            "ssd_read_gb": round(bs["ssd_bytes_read"] / 1e9, 3),
            "mb_per_gen_tok": round((bs["ssd_bytes_read"] / 1e6) / gt, 2),
            "io_wait_ms": bs["io_wait_ms"],
            "compute_ms": bs["compute_ms"],
            "overlap_ms": bs["overlap_ms"],
            "overlap_ratio": round(bs["overlap_ms"] / bs["compute_ms"], 4) if bs["compute_ms"] > 0 else 0.0,
            "missstop_calls": bs.get("missstop_calls"),
            "missstop_early_stops": bs.get("missstop_early_stops"),
            "missstop_drafted_tokens": bs.get("missstop_drafted_tokens"),
            "audit_checks": bs.get("audit_checks"),
            "audit_rollbacks": bs.get("audit_rollbacks"),
            "domains": {
                k: {
                    "prompt_tokens": v["tokens_evaluated"],
                    "gen_tokens": v["tokens_predicted"],
                    "pp_tps": v["prompt_per_second"],
                    "tg_tps": v["predicted_per_second"],
                    "draft_n_accepted": v["draft_n_accepted"],
                    "draft_n": v["draft_n"],
                    "accept_pct": v["accept_pct"],
                }
                for k, v in doms.items()
            },
        }

    # 5. Quality evals
    qe_dir = RESULTS_DIR / "quality_evals"
    humaneval = {}
    for mode in ("exact4", "bitaudit25", "adaptive25"):
        ev = load_json(qe_dir / f"{mode}_humaneval_n12_eval.json")["results"]["humaneval"]
        cap = load_json(qe_dir / f"{mode}_humaneval_n12_capped.json")
        bs = load_json(qe_dir / f"{mode}_humaneval_n12_bispec_stats.json")
        gt = sum(int(p["gen_tokens"]) for p in ev["problems"])
        pt = sum(int(p["prompt_tokens"]) for p in ev["problems"])
        humaneval[mode] = {
            **ev["summary"],
            "gen_tokens": gt,
            "prompt_tokens": pt,
            "cgroup_peak_mib": cap["summary"]["cgroup_memory_peak_mib"],
            "cgroup_peak_gb": cap["summary"]["cgroup_memory_peak_gb"],
            "elapsed_sec": cap["summary"]["elapsed_sec"],
            "pgmajfault": cap["summary"]["delta_pgmajfault"],
            "memory_events_max": cap["summary"]["memory_events"]["max"],
            "ssd_read_gb": round(bs["ssd_bytes_read"] / 1e9, 3),
            "mb_per_gen_tok": round((bs["ssd_bytes_read"] / 1e6) / gt, 2),
            "audit_checks": bs["audit_checks"],
            "audit_rollbacks": bs["audit_rollbacks"],
            "missstop_calls": bs["missstop_calls"],
            "missstop_early_stops": bs["missstop_early_stops"],
        }

    gsm8k = {}
    for mode in ("exact4", "bitaudit25", "adaptive25"):
        p05 = load_json(qe_dir / f"{mode}_gsm8k_p0_5.json")["results"]["gsm8k"]
        p510 = load_json(qe_dir / f"{mode}_gsm8k_p5_10.json")["results"]["gsm8k"]
        probs = p05["problems"] + p510["problems"]
        correct_raw = sum(1 for p in probs if p["correct"])
        tps_vals = [p["steady_tps"] for p in probs]
        ttft_vals = [p["ttft_ms"] for p in probs]
        entry: Dict[str, Any] = {
            "n": len(probs),
            "correct_initial": correct_raw,
            "accuracy_pct_initial": round(100.0 * correct_raw / len(probs), 2),
            "avg_tps": round(sum(tps_vals) / len(tps_vals), 2),
            "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 2),
            "gen_tokens_initial": sum(int(p["gen_tokens"]) for p in probs),
            "prompt_tokens_initial": sum(int(p["prompt_tokens"]) for p in probs),
            "p0_5_summary": p05["summary"],
            "p5_10_summary": p510["summary"],
        }
        if mode == "exact4":
            p2 = load_json(qe_dir / "exact4_gsm8k_p2_550.json")["results"]["gsm8k"]
            probs_re = [p2["problems"][0] if i == 2 else p for i, p in enumerate(probs)]
            correct_550 = sum(1 for p in probs_re if p["correct"])
            entry["p2_rerun_max_tokens_550"] = {
                "summary": p2["summary"],
                "gen_tokens": p2["problems"][0]["gen_tokens"],
                "note": "Problem 2 truncated at 450 tokens in p0_5 (pred=200000, gt=70000); re-run with max_tokens=550 solved correctly (490 tokens).",
            }
            entry["correct_with_p2_550"] = correct_550
            entry["accuracy_pct_with_p2_550"] = round(100.0 * correct_550 / len(probs_re), 2)
        gsm8k[mode] = entry

    tps_chat = {}
    for mode in ("exact4", "bitaudit25", "adaptive25"):
        t = load_json(qe_dir / f"{mode}_tps_chat.json")["results"]["tps"]
        doms = {}
        dn_tot, da_tot = 0, 0
        for dm in t["domains"]:
            r = dm["runs"][0]
            dn_tot += int(r.get("draft_n") or 0)
            da_tot += int(r.get("draft_n_accepted") or 0)
            doms[dm["domain"]] = r
        tps_chat[mode] = {
            **t["summary"],
            "gen_tokens": sum(v["gen_tokens"] for v in doms.values()),
            "prompt_tokens": sum(v["prompt_tokens"] for v in doms.values()),
            "draft_n_accepted": da_tot,
            "draft_n": dn_tot,
            "overall_accept_pct": round(100.0 * da_tot / dn_tot, 2) if dn_tot > 0 else None,
            "domains": doms,
        }

    # Interrupted/partial runs noted for completeness
    interrupted_runs = {}
    for stem in ("exact4_humaneval_n15", "exact4_gsm8k_n10"):
        cap = load_json(qe_dir / f"{stem}_capped.json")
        interrupted_runs[stem] = {
            "exit_code": cap["exit_code"],
            "elapsed_sec": cap["summary"]["elapsed_sec"],
            "cgroup_peak_mib": cap["summary"]["cgroup_memory_peak_mib"],
            "disk_read_gb": round(cap["diskstats"]["read_bytes_delta"] / 1e9, 2),
            "note": "Killed/split into smaller batches (n=12 HumanEval, p0_5 + p5_10 GSM8K).",
        }

    return {
        "schema_version": 1,
        "project": "BiSPEC-MoE (Qwen3-Next-80B-A3B-Instruct under strict <9 GB RAM)",
        "vm_hardware_anchor": {
            "cpu": "4-core Xeon AVX-512",
            "dram_gbps": lm.DEFAULT_VM_DRAM_GBPS,
            "ssd_o_direct_gibps": lm.DEFAULT_VM_SSD_GIBPS,
            "ssd_o_direct_gbps": round(lm.DEFAULT_VM_SSD_GBPS, 4),
            "cgroup_mem_limit": "8500M (8.9129 GB / 8.301 GiB)",
            "swap_max": 0,
        },
        "phase0_baseline_q4km": {
            "stock_bench_runs": baseline_runs,
            "wikitext2_ppl": {
                "ppl": float(m_ppl.group(1)) if m_ppl else None,
                "stderr": float(m_ppl.group(2)) if m_ppl else None,
                "chunks": [{"chunk": int(c), "ppl": float(v)} for c, v in m_chunks],
            },
            "ref_logits": {
                "source_server": ref_logits.get("source_server"),
                "n_probs": ref_logits.get("n_probs"),
                "n_predict": ref_logits.get("n_predict"),
                "domains": [it.get("domain") for it in ref_logits.get("items", [])],
            },
        },
        "phase1_trace_and_cabp": {
            "trace_stats": {
                "n_layer": trace_full["n_layer"],
                "n_expert": trace_full["n_expert"],
                "window": trace_full["window"],
                "total_records": trace_full["total_records"],
                "valid_layers": trace_full["valid_layers"],
                "global": trace_full["global"],
                "layer_ranges": {
                    "zipf_alpha_min": round(min(zipfs), 4),
                    "zipf_alpha_max": round(max(zipfs), 4),
                    "markov_rho_min": round(min(rhos), 4),
                    "markov_rho_max": round(max(rhos), 4),
                    "run_reduction_pct_min": round(min(reds), 2),
                    "run_reduction_pct_max": round(max(reds), 2),
                },
            },
            "cabp_conversion": {
                "trunk_mib": 1528.31,
                "cabp_total_mib": 41472.47,
                "base_kb_per_expert": 960,
                "plane_kb_per_expert": 384,
                "conversion_sec": float(m_cabp_done.group(1)) if m_cabp_done else None,
                "source_hole_punched_mib": float(m_punch.group(1)) if m_punch else None,
                "source_blocks_after_punch_mib": float(m_punch.group(3)) if m_punch else None,
            },
        },
        "phase2_ablations": {
            "llama_bench": bench_sum["runs"],
            "wikitext2_ppl": ppl_sum,
            "logit_fidelity": logits_sum,
            "qwen3_06b_speculative": spec_sum,
        },
        "phase3_mtp_ablations": mtp_ablations,
        "phase4_quality_evals": {
            "humaneval_n12": humaneval,
            "gsm8k_n10": gsm8k,
            "tps_chat": tps_chat,
            "sessions": {k: {sk: sv for sk, sv in v.items() if sk != "bispec_stats"} for k, v in sessions.items()},
            "interrupted_split_runs": interrupted_runs,
        },
        "phase5_laptop_projections": proj_report,
    }


def main() -> int:
    sessions = {
        "exact4_gsm8k_tps": summarize_quality_session(
            ["exact4_gsm8k_p0_5.json", "exact4_gsm8k_p5_10.json", "exact4_gsm8k_p2_550.json", "exact4_tps_chat.json"],
            "exact4_gsm8k_tps_bispec_stats.json",
            "exact4_gsm8k_tps_capped.json",
        ),
        "bitaudit25_gsm8k_tps": summarize_quality_session(
            ["bitaudit25_gsm8k_p0_5.json", "bitaudit25_gsm8k_p5_10.json", "bitaudit25_tps_chat.json"],
            "bitaudit25_gsm8k_tps_bispec_stats.json",
            "bitaudit25_gsm8k_tps_capped.json",
        ),
        "adaptive25_gsm8k_tps": summarize_quality_session(
            ["adaptive25_gsm8k_p0_5.json", "adaptive25_gsm8k_p5_10.json", "adaptive25_tps_chat.json"],
            "adaptive25_gsm8k_tps_bispec_stats.json",
            "adaptive25_gsm8k_tps_capped.json",
        ),
        "exact4_humaneval_n12": summarize_quality_session(
            ["exact4_humaneval_n12_eval.json"],
            "exact4_humaneval_n12_bispec_stats.json",
            "exact4_humaneval_n12_capped.json",
        ),
        "bitaudit25_humaneval_n12": summarize_quality_session(
            ["bitaudit25_humaneval_n12_eval.json"],
            "bitaudit25_humaneval_n12_bispec_stats.json",
            "bitaudit25_humaneval_n12_capped.json",
        ),
        "adaptive25_humaneval_n12": summarize_quality_session(
            ["adaptive25_humaneval_n12_eval.json"],
            "adaptive25_humaneval_n12_bispec_stats.json",
            "adaptive25_humaneval_n12_capped.json",
        ),
    }

    telemetries: List[lm.MeasuredTelemetry] = [
        build_stock_mmap_telemetry(),
        build_mtp_ablation_telemetry("m1_exact4_opt", "m1_exact4_opt (4-dom)"),
        build_mtp_ablation_telemetry("mtp_q2k_exact4_d5_c5300", "exact4_mtp_missstop (4-dom)"),
        build_session_telemetry("exact4_mtp_missstop (session)", sessions["exact4_gsm8k_tps"], "session"),
        build_session_telemetry("exact4_mtp_missstop (chat-tps)", sessions["exact4_gsm8k_tps"], "chat"),
        build_mtp_ablation_telemetry("mtp_q2k_bitaudit25_t12", "bitaudit25_mtp_missstop (4-dom)"),
        build_session_telemetry("bitaudit25_mtp_missstop (session)", sessions["bitaudit25_gsm8k_tps"], "session"),
        build_session_telemetry("bitaudit25_mtp_missstop (chat-tps)", sessions["bitaudit25_gsm8k_tps"], "chat"),
        build_session_telemetry("bitaudit25_mtp_missstop (humaneval)", sessions["bitaudit25_humaneval_n12"], "humaneval"),
        build_mtp_ablation_telemetry("mtp_q2k_adaptive25_d5", "adaptive25_mtp_missstop (4-dom)"),
        build_session_telemetry("adaptive25_mtp_missstop (session)", sessions["adaptive25_gsm8k_tps"], "session"),
        build_session_telemetry("adaptive25_mtp_missstop (chat-tps)", sessions["adaptive25_gsm8k_tps"], "chat"),
    ]

    runs_output: List[Dict[str, Any]] = []
    for t in telemetries:
        projs = [lm.project_profile(t, prof) for prof in lm.HARDWARE_PROFILES]
        runs_output.append({
            "telemetry": asdict(t),
            "projections": projs,
        })

    reconciliation_notes = [
        {
            "topic": "Session gen_tokens denominator for *_gsm8k_tps_bispec_stats.json",
            "detail": (
                "Each *_gsm8k_tps_bispec_stats.json spans the entire server lifetime (14-15 HTTP requests: "
                "10-11 GSM8K problems + 4 Chat TPS prompts), NOT just the 4 Chat TPS requests (512 tokens). "
                "Exact summed gen_tokens are 3,649 (exact4: 1176+1471+490+512), 3,171 (bitaudit25: 1193+1466+512), "
                "and 3,164 (adaptive25: 1231+1421+512)."
            ),
        },
        {
            "topic": "Prefill inclusion in BISPEC_STATS_JSON vs decode-only steady TPS",
            "detail": (
                "BISPEC_STATS_JSON accumulates ssd_bytes_read, io_wait_ms, and compute_ms across BOTH prompt prefill "
                "and token decode. When prompt_tokens is large relative to gen_tokens (e.g. mtp_q2k_exact4_d5_c5300 "
                "with 345 prompt vs 512 gen tokens; bitaudit25_humaneval_n12 with 1,857 prompt vs 1,068 gen tokens) or "
                "when chat-tps steady TPS (exact4_tps_chat 4.78 tok/s) exceeds the GSM8K+TPS session average (3.70 tok/s), "
                "(io_wait_ms + compute_ms)/gen_tokens exceeds 1000/decode_tps. laptop_model.py clamps dense_ms=0.00, "
                "yielding conservative VM anchors (4.39, 4.98, 4.25 tok/s). Conversely, pairing adaptive25_tps_chat "
                "(6.56 tok/s) with session-averaged io_wait+compute (151.49 ms/tok) shrinks dense_ms to 0.95 ms/tok "
                "(23.55 tok/s on Gen5), whereas self-consistent session-weighted (5.22 tok/s -> 15.74 tok/s Gen5) and "
                "4-domain (5.32 tok/s -> 18.88 tok/s Gen5) rows reflect full trunk+MTP dense cost."
            ),
        },
        {
            "topic": "stock_mmap tg4 precision",
            "detail": (
                "stock_bench_mmap_tg4.json generated 4 tokens in 160.9393s (0.02485 tok/s, ~0.02-0.03 tok/s) while "
                "reading 135.505 GB (33.876 GB/tok = 33.9 GB/tok) with 18,466 major page faults under 8500 MiB cap."
            ),
        },
        {
            "topic": "mtp_ablations token count differences",
            "detail": (
                "Nine of twelve mtp_ablations runs generated 512 tokens (4 domains x 128); three runs "
                "(m1_bitaudit25_opt, mtp_q3k_exact4_d5_c5150, mtp_q4k_exact4_d5_c4800) generated 256 tokens (4 domains x 64)."
            ),
        },
        {
            "topic": "exact4 GSM8K problem 2 max_tokens truncation",
            "detail": (
                "In exact4_gsm8k_p0_5.json (max_tokens=450), problem 2 hit the 450-token limit mid-derivation "
                "(9/10=90%). Re-running problem 2 alone with max_tokens=550 (exact4_gsm8k_p2_550.json, 490 gen_tokens) "
                "produced the exact answer #### 70000 (10/10=100%, matching bitaudit25 and adaptive25 which ran at max_tokens=550)."
            ),
        },
    ]

    proj_report = {
        "schema_version": 1,
        "methodology": "hardware_calibrated_roofline_projection",
        "disclaimer": (
            "Consumer laptop rows are hardware-calibrated roofline projections anchored on real VM "
            "measurements (1.71 GiB/s O_DIRECT disk, 54 GB/s DRAM, 4-core Xeon AVX-512), not direct "
            "measurements on external hardware."
        ),
        "profiles": [asdict(p) for p in lm.HARDWARE_PROFILES],
        "runs": runs_output,
        "reconciliation_notes": reconciliation_notes,
    }

    md_text = lm.render_markdown(runs_output)
    md_extra = [
        "",
        "## 4. Reconciliation & Calibration Audit Notes",
        "",
    ]
    for note in reconciliation_notes:
        md_extra.append(f"- **{note['topic']}:** {note['detail']}")
    md_full = md_text + "\n" + "\n".join(md_extra) + "\n"

    (RESULTS_DIR / "laptop_projections.json").write_text(json.dumps(proj_report, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "laptop_projections.md").write_text(md_full, encoding="utf-8")

    master = build_master_summary(sessions, proj_report)
    (RESULTS_DIR / "master_summary.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    print("[build_projections] Wrote:")
    print(f"  - {RESULTS_DIR / 'laptop_projections.json'}")
    print(f"  - {RESULTS_DIR / 'laptop_projections.md'}")
    print(f"  - {RESULTS_DIR / 'master_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
