#!/usr/bin/env python3
"""
run_all_ablations.py - Comprehensive BiSPEC-MoE Ablation Orchestrator (< 9 GB RAM).

Systematically evaluates BiSPEC-MoE on Qwen3-Next-80B-A3B-Instruct under strict
cgroup v2 memory caps (MemoryMax=8500M, MemorySwapMax=0, drop_caches=3) via
`run_capped.py`, saving every raw JSON + telemetry report + unified summary
under `/home/antigravity/bispec-moe/results/ablations/`.

Stages (run individually via `--stage <name>`):
  1. bench     : llama-bench (pp64, tg32) across exact4, exact4+prefetch, adaptive25, bitaudit25
  2. spec      : llama-speculative (plus exact4_m1 baseline) across 3 prompts + rs_replay parity check
  3. ppl       : llama-perplexity (6 WikiText-2 chunks) across exact4, adaptive25, adaptive275, bitaudit25
  4. logits    : llama-server + check_logits.py top-20 logprobs vs baseline Q4_K_M ref_logits.json
  5. quality   : bispec-host.py serve + eval_suite.py (tps, gsm8k --n 20, humaneval --n 20)
  6. summarize : aggregate all saved JSONs into summary.json + Markdown tables

Pure Python 3.12 stdlib only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
BIN_DIR = REPO_DIR / "llama.cpp" / "build" / "bin"
MODELS_DIR = REPO_DIR / "models"
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"
OUT_DIR = RESULTS_DIR / "ablations"

TRUNK_MODEL = MODELS_DIR / "qwen3-next-80b-trunk.gguf"
CABP_ARCHIVE = MODELS_DIR / "qwen3-next-80b-experts.cabp"
DRAFT_MODEL = MODELS_DIR / "Qwen3-0.6B-Q4_K_M.gguf"

WIKITEXT_PATH = DATA_DIR / "wikitext-2-raw" / "wiki.test.raw"
GSM8K_PATH = DATA_DIR / "gsm8k_test.jsonl"
HUMANEVAL_PATH = DATA_DIR / "HumanEval.jsonl"

REF_LOGITS_PATH = RESULTS_DIR / "baseline_q4km" / "ref_logits.json"
STOCK_PPL_LOG_PATH = RESULTS_DIR / "baseline_q4km" / "stock_wikitext2_ppl.log"
STOCK_PPL_BASELINE = 3.5681
STOCK_PPL_STDERR = 0.20699

RUN_CAPPED = BENCH_DIR / "run_capped.py"
EVAL_SUITE = BENCH_DIR / "eval_suite.py"
CHECK_LOGITS = BENCH_DIR / "check_logits.py"
BISPEC_HOST = REPO_DIR / "bispec-host.py"

LLAMA_BENCH = BIN_DIR / "llama-bench"
LLAMA_SPECULATIVE = BIN_DIR / "llama-speculative"
LLAMA_PERPLEXITY = BIN_DIR / "llama-perplexity"
LLAMA_SERVER = BIN_DIR / "llama-server"

DEFAULT_MEM_LIMIT = "8500M"
DEFAULT_SWAP_MAX = "0"
DEFAULT_THREADS = 4
DEFAULT_CACHE_MIB = 5800
DEFAULT_SPEC_CACHE_MIB = 5300


# ---------------------------------------------------------------------------
# Generic Utilities
# ---------------------------------------------------------------------------

def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_json_opt(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def make_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    bin_str = str(BIN_DIR)
    env["LD_LIBRARY_PATH"] = f"{bin_str}:{prev_ld}" if prev_ld else bin_str
    # Clear stale BISPEC_* vars before applying run-specific settings
    for k in list(env.keys()):
        if k.startswith("BISPEC_"):
            del env[k]
    if extra_env:
        env.update(extra_env)
    return env


def build_run_capped_cmd(
    inner_cmd: List[str],
    capped_json_out: Path,
    mem_limit: str = DEFAULT_MEM_LIMIT,
    swap_max: str = DEFAULT_SWAP_MAX,
    drop_caches: bool = True,
    quiet: bool = True,
) -> List[str]:
    cmd = [
        sys.executable,
        str(RUN_CAPPED),
        "--mem-limit", mem_limit,
        "--swap-max", swap_max,
    ]
    if drop_caches:
        cmd.append("--drop-caches")
    if quiet:
        cmd.append("--quiet")
    cmd.extend(["--json-out", str(capped_json_out), "--"])
    cmd.extend(inner_cmd)
    return cmd


def run_capped_sync(
    inner_cmd: List[str],
    capped_json_out: Path,
    log_path: Path,
    extra_env: Optional[Dict[str, str]] = None,
    mem_limit: str = DEFAULT_MEM_LIMIT,
    swap_max: str = DEFAULT_SWAP_MAX,
    drop_caches: bool = True,
    timeout: float = 580.0,
) -> Tuple[int, str, str]:
    cmd = build_run_capped_cmd(
        inner_cmd=inner_cmd,
        capped_json_out=capped_json_out,
        mem_limit=mem_limit,
        swap_max=swap_max,
        drop_caches=drop_caches,
        quiet=True,
    )
    env = make_env(extra_env)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    combined = ""
    if proc.stdout:
        combined += proc.stdout
    if proc.stderr:
        if combined and not combined.endswith("\n"):
            combined += "\n"
        combined += proc.stderr
    log_path.write_text(combined, encoding="utf-8")
    return proc.returncode, proc.stdout, proc.stderr


def find_free_port(start_port: int = 18085) -> int:
    for p in range(start_port, start_port + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_server_ready(
    base_url: str,
    proc: subprocess.Popen[bytes],
    timeout_sec: float = 180.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    health_url = f"{base_url.rstrip('/')}/health"
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
        except Exception as e:
            last_err = str(e)
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {health_url} ({last_err})")


def find_server_pids_by_port(port: int) -> List[int]:
    """Locate llama-server PIDs listening with `--port <port>` via /proc."""
    pids: List[int] = []
    port_str = str(port)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        if not parts:
            continue
        exe_name = os.path.basename(parts[0])
        if "llama-server" not in exe_name:
            continue
        for idx, tok in enumerate(parts):
            if tok == "--port" and idx + 1 < len(parts) and parts[idx + 1] == port_str:
                pids.append(int(entry.name))
                break
            if tok == f"--port={port_str}":
                pids.append(int(entry.name))
                break
    return pids


def stop_capped_server(proc: subprocess.Popen[bytes], port: int, wait_sec: float = 30.0) -> int:
    """
    Send SIGTERM directly to the llama-server child inside the cgroup scope so
    llama-server runs clean_up() -> dump_stats() and run_capped.py flushes JSON.
    """
    pids = find_server_pids_by_port(port)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    if not pids and proc.poll() is None:
        proc.terminate()

    try:
        return proc.wait(timeout=wait_sec)
    except subprocess.TimeoutExpired:
        for pid in find_server_pids_by_port(port):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
        return proc.wait(timeout=10.0)


def extract_capped_metrics(capped_json: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not capped_json:
        return {}
    s = capped_json.get("summary") or {}
    d = capped_json.get("diskstats") or {}
    cg = capped_json.get("cgroup") or {}
    peak_rss = s.get("peak_child_rss_bytes")
    read_bytes = d.get("read_bytes_delta")
    return {
        "exit_code": capped_json.get("exit_code"),
        "oom_killed": s.get("oom_killed"),
        "strictly_under_9gb": cg.get("strictly_under_9gb"),
        "elapsed_sec": s.get("elapsed_sec"),
        "cgroup_peak_mib": s.get("cgroup_memory_peak_mib"),
        "cgroup_peak_gb": s.get("cgroup_memory_peak_gb"),
        "peak_rss_mib": round(peak_rss / (1024**2), 2) if peak_rss is not None else None,
        "disk_read_gb": round(read_bytes / 1e9, 3) if read_bytes is not None else None,
        "disk_avg_mb_s": d.get("avg_read_mb_s"),
        "delta_pgmajfault": s.get("delta_pgmajfault"),
    }


def extract_bispec_metrics(stats_json: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not stats_json:
        return {}
    hb = int(stats_json.get("hits_base", 0) or 0)
    hf = int(stats_json.get("hits_full", 0) or 0)
    ho = int(stats_json.get("hits_opportunistic", 0) or 0)
    fm = int(stats_json.get("full_misses", 0) or 0)
    total_req = hb + hf + ho + fm
    hit_pct = round(100.0 * (hb + hf + ho) / total_req, 2) if total_req > 0 else None
    full_hit_pct = round(100.0 * hf / total_req, 2) if total_req > 0 else None
    return {
        "mode": stats_json.get("mode"),
        "cache_mib": stats_json.get("cache_mib"),
        "avg_bits": stats_json.get("avg_bits"),
        "audit_margin": stats_json.get("audit_margin"),
        "prefetch": stats_json.get("prefetch"),
        "missstop": stats_json.get("missstop"),
        "hit_rate_pct": hit_pct,
        "full_hit_rate_pct": full_hit_pct,
        "hits_base": hb,
        "hits_full": hf,
        "hits_opportunistic": ho,
        "suffix_upgrades": stats_json.get("suffix_upgrades"),
        "full_misses": fm,
        "ssd_read_gb": round((stats_json.get("ssd_bytes_read", 0) or 0) / 1e9, 3),
        "io_wait_ms": stats_json.get("io_wait_ms"),
        "compute_ms": stats_json.get("compute_ms"),
        "overlap_ms": stats_json.get("overlap_ms"),
        "audit_checks": stats_json.get("audit_checks"),
        "audit_rollbacks": stats_json.get("audit_rollbacks"),
        "bispec2_stage1_calls": stats_json.get("bispec2_stage1_calls"),
        "bispec2_stage2_calls": stats_json.get("bispec2_stage2_calls"),
        "bispec2_saved_tokens": stats_json.get("bispec2_saved_tokens"),
        "missstop_calls": stats_json.get("missstop_calls"),
        "missstop_early_stops": stats_json.get("missstop_early_stops"),
    }


def validate_required_files(need_draft: bool = False) -> None:
    missing: List[Path] = []
    for p in (TRUNK_MODEL, CABP_ARCHIVE, RUN_CAPPED):
        if not p.is_file():
            missing.append(p)
    if need_draft and not DRAFT_MODEL.is_file():
        missing.append(DRAFT_MODEL)
    if missing:
        raise FileNotFoundError(
            "Missing required file(s): " + ", ".join(str(x) for x in missing)
        )


# ---------------------------------------------------------------------------
# Stage 1: llama-bench
# ---------------------------------------------------------------------------

BENCH_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "cabp_exact4",
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
            "BISPEC_PREFETCH": "0",
        },
    },
    {
        "name": "cabp_exact4_prefetch",
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
            "BISPEC_PREFETCH": "1",
        },
    },
    {
        "name": "cabp_adaptive25",
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
    {
        "name": "cabp_bitaudit25",
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
]


def parse_llama_bench_json(stdout_text: str) -> List[Dict[str, Any]]:
    # llama-bench -o json prints a JSON array to stdout (possibly preceded by log lines)
    idx = stdout_text.find("[")
    ridx = stdout_text.rfind("]")
    if idx == -1 or ridx == -1 or ridx <= idx:
        return []
    try:
        arr = json.loads(stdout_text[idx : ridx + 1])
        return arr if isinstance(arr, list) else []
    except json.JSONDecodeError:
        return []


def run_stage_bench(args: argparse.Namespace) -> int:
    validate_required_files(need_draft=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected = BENCH_CONFIGS
    if args.mode:
        selected = [c for c in BENCH_CONFIGS if c["name"] == args.mode]
        if not selected:
            raise ValueError(f"Unknown --mode '{args.mode}' for bench. Valid: {[c['name'] for c in BENCH_CONFIGS]}")

    results: List[Dict[str, Any]] = []
    for cfg in selected:
        name = cfg["name"]
        capped_out = OUT_DIR / f"bench_{name}_capped.json"
        stats_out = OUT_DIR / f"bench_{name}_bispec_stats.json"
        raw_out = OUT_DIR / f"bench_{name}_raw.json"
        log_out = OUT_DIR / f"bench_{name}.log"

        env_vars = {
            "BISPEC_CABP": str(CABP_ARCHIVE),
            "BISPEC_STATS_JSON": str(stats_out),
            **cfg["env"],
        }
        if args.cache_mib is not None:
            env_vars["BISPEC_CACHE_MIB"] = str(args.cache_mib)

        # Enable CPU weight repacking on the 1.5 GiB trunk (no 45 GB routed experts) for faster dense layers.
        inner_cmd = [
            str(LLAMA_BENCH),
            "-m", str(TRUNK_MODEL),
            "-t", str(args.threads),
            "-p", "64",
            "-n", "32",
            "-r", "2",
            "--no-warmup",
            "-lm", "none",
            "--repack", "1",
            "-ngl", "0",
            "-o", "json",
        ]

        print(f"[stage:bench] Running {name} ({env_vars}) ...")
        rc, stdout, _stderr = run_capped_sync(
            inner_cmd=inner_cmd,
            capped_json_out=capped_out,
            log_path=log_out,
            extra_env=env_vars,
            mem_limit=args.mem_limit,
            swap_max=args.swap_max,
            drop_caches=not args.no_drop_caches,
            timeout=580.0,
        )

        rows = parse_llama_bench_json(stdout)
        write_json(raw_out, {"exit_code": rc, "env": env_vars, "rows": rows})

        pp_row = next((r for r in rows if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0), {})
        tg_row = next((r for r in rows if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0), {})

        capped_data = read_json_opt(capped_out)
        bispec_data = read_json_opt(stats_out)
        rec = {
            "name": name,
            "exit_code": rc,
            "env": env_vars,
            "pp64_tps": round(pp_row["avg_ts"], 3) if "avg_ts" in pp_row else None,
            "pp64_std": round(pp_row["stddev_ts"], 3) if "stddev_ts" in pp_row else None,
            "tg32_tps": round(tg_row["avg_ts"], 3) if "avg_ts" in tg_row else None,
            "tg32_std": round(tg_row["stddev_ts"], 3) if "stddev_ts" in tg_row else None,
            "capped": extract_capped_metrics(capped_data),
            "bispec": extract_bispec_metrics(bispec_data),
        }
        results.append(rec)
        print(
            f"  -> {name}: rc={rc} pp64={rec['pp64_tps']} t/s | tg32={rec['tg32_tps']} t/s | "
            f"peak={rec['capped'].get('cgroup_peak_mib')} MiB | hit={rec['bispec'].get('hit_rate_pct')}%"
        )

    existing = read_json_opt(OUT_DIR / "bench_summary.json") or {}
    by_name = {r["name"]: r for r in existing.get("runs", []) if isinstance(r, dict) and "name" in r}
    for r in results:
        by_name[r["name"]] = r
    ordered = [by_name[c["name"]] for c in BENCH_CONFIGS if c["name"] in by_name]
    write_json(OUT_DIR / "bench_summary.json", {"stage": "bench", "runs": ordered})
    return 0 if all(r["exit_code"] == 0 for r in results) else 1


# ---------------------------------------------------------------------------
# Stage 2: llama-speculative (+ exact4_m1 baseline + rs_replay parity)
# ---------------------------------------------------------------------------

def build_spec_prompts() -> List[Dict[str, str]]:
    """Build 3 representative prompts: prose, Python coding, GSM8K math."""
    # 1. Prose (from eval_suite.py TPS_DOMAINS[0])
    prose_prompt = (
        "Write a detailed, well-structured historical and technical essay explaining how "
        "memory hierarchy—from CPU registers and L1/L2/L3 caches to DRAM and NVMe SSDs—shaped "
        "the evolution of database storage engines and modern machine learning inference systems. "
        "Cover B-trees, LSM-trees, page caches, and memory-mapped I/O with concrete architectural trade-offs."
    )
    # 2. Python Coding (from eval_suite.py TPS_DOMAINS[1])
    coding_prompt = (
        "Implement a thread-safe, bounded LRU+TTL cache in pure Python 3.12 with O(1) get/put "
        "operations, background-free lazy expiration, hit/miss/eviction statistics, and a decorator "
        "wrapper supporting customizable key functions. Include type annotations and edge-case handling."
    )
    # 3. GSM8K Math (first test question if available, else fallback)
    math_prompt = (
        "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
        "and bakes muffins for her friends every day with four. She sells the remainder at the "
        "farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every "
        "day at the farmers' market?\nAnswer: Let's solve this step by step."
    )
    if GSM8K_PATH.is_file():
        with GSM8K_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    math_prompt = f"Question: {obj['question']}\nAnswer: Let's solve this step by step."
                    break

    return [
        {"id": "prose", "prompt": prose_prompt},
        {"id": "coding", "prompt": coding_prompt},
        {"id": "math", "prompt": math_prompt},
    ]


SPEC_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "exact4_m1",
        "use_draft": False,
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "0",
        },
    },
    {
        "name": "exact4_spec",
        "use_draft": True,
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "0",
        },
    },
    {
        "name": "exact4_spec_missstop",
        "use_draft": True,
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    {
        "name": "bispec2_spec_missstop",
        "use_draft": True,
        "env": {
            "BISPEC_MODE": "bispec2",
            "BISPEC_MISSSTOP": "1",
        },
    },
    {
        "name": "adaptive25_spec_missstop",
        "use_draft": True,
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_MISSSTOP": "1",
        },
    },
    {
        "name": "bitaudit25_spec_missstop",
        "use_draft": True,
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_MISSSTOP": "1",
        },
    },
]


def parse_speculative_output(log_text: str, prompt: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {
        "encoded_tokens": None,
        "encoded_sec": None,
        "encoded_tps": None,
        "decoded_tokens": None,
        "decoded_sec": None,
        "decoded_tps": None,
        "n_draft": None,
        "n_predict": None,
        "n_drafted": None,
        "draft_n_accepted": None,
        "accept_pct": None,
        "generated_text": "",
    }

    m_enc = re.search(
        r"encoded\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+seconds,\s+speed:\s+([\d.]+)\s+t/s",
        log_text,
    )
    if m_enc:
        parsed["encoded_tokens"] = int(m_enc.group(1))
        parsed["encoded_sec"] = float(m_enc.group(2))
        parsed["encoded_tps"] = float(m_enc.group(3))

    m_dec = re.search(
        r"decoded\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+seconds,\s+speed:\s+([\d.]+)\s+t/s",
        log_text,
    )
    if m_dec:
        parsed["decoded_tokens"] = int(m_dec.group(1))
        parsed["decoded_sec"] = float(m_dec.group(2))
        parsed["decoded_tps"] = float(m_dec.group(3))

    for key, pat in (
        ("n_draft", r"n_draft\s*=\s*(\d+)"),
        ("n_predict", r"n_predict\s*=\s*(\d+)"),
        ("n_drafted", r"n_drafted\s*=\s*(\d+)"),
        ("draft_n_accepted", r"n_accept\s*=\s*(\d+)"),
    ):
        m = re.search(pat, log_text)
        if m:
            parsed[key] = int(m.group(1))

    m_acc = re.search(r"accept\s*=\s*([\d.nanNANinfINF+-]+)%", log_text)
    if m_acc:
        try:
            parsed["accept_pct"] = float(m_acc.group(1))
        except ValueError:
            parsed["accept_pct"] = None

    # Extract generated text between echoed prompt and "\n\nencoded ... tokens"
    end_idx = m_enc.start() if m_enc else len(log_text)
    body = log_text[:end_idx]
    p_idx = body.rfind(prompt)
    if p_idx != -1:
        gen = body[p_idx + len(prompt) :]
        if gen.endswith("\n\n"):
            gen = gen[:-2]
        parsed["generated_text"] = gen
    return parsed


def run_exact4_m1_server(
    prompts: List[Dict[str, str]],
    env_vars: Dict[str, str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """
    Run M=1 exact4 baseline (no draft model) via llama-server /completion with
    identical tokenization (add_special=true, parse_special=true) and greedy
    sampling (temp=0, seed=42), since llama-speculative requires --model-draft.
    """
    port = find_free_port(18085)
    base_url = f"http://127.0.0.1:{port}"
    capped_out = OUT_DIR / "spec_exact4_m1_capped.json"
    stats_out = OUT_DIR / "spec_exact4_m1_bispec_stats.json"
    srv_log = OUT_DIR / "spec_exact4_m1_server.log"

    srv_env = {**env_vars, "BISPEC_STATS_JSON": str(stats_out)}
    inner_cmd = [
        str(LLAMA_SERVER),
        "-m", str(TRUNK_MODEL),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(args.threads),
        "-c", "2048",
        "-np", "1",
        "-ngl", "0",
        "-lm", "none",
        "--fit", "off",
        "--no-warmup",
    ]
    capped_cmd = build_run_capped_cmd(
        inner_cmd=inner_cmd,
        capped_json_out=capped_out,
        mem_limit=args.mem_limit,
        swap_max=args.swap_max,
        drop_caches=not args.no_drop_caches,
        quiet=True,
    )

    prompt_records: List[Dict[str, Any]] = []
    with srv_log.open("wb") as lf:
        proc = subprocess.Popen(
            capped_cmd,
            cwd=str(REPO_DIR),
            env=make_env(srv_env),
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server_ready(base_url, proc, timeout_sec=180.0)
            for item in prompts:
                payload = {
                    "prompt": item["prompt"],
                    "n_predict": 128,
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": False,
                }
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300.0)
                try:
                    conn.request(
                        "POST",
                        "/completion",
                        body=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8", errors="replace")
                    if resp.status >= 400:
                        raise RuntimeError(f"HTTP {resp.status} on /completion: {raw[:400]}")
                    data = json.loads(raw)
                finally:
                    conn.close()

                timings = data.get("timings") or {}
                gen_text = data.get("content") or ""
                enc_toks = timings.get("prompt_n") or data.get("tokens_evaluated")
                dec_toks = timings.get("predicted_n") or data.get("tokens_predicted")
                enc_tps = timings.get("prompt_per_second")
                dec_tps = timings.get("predicted_per_second")
                rec = {
                    "prompt_id": item["id"],
                    "exit_code": 0,
                    "encoded_tokens": enc_toks,
                    "encoded_tps": round(float(enc_tps), 3) if enc_tps is not None else None,
                    "decoded_tokens": dec_toks,
                    "decoded_tps": round(float(dec_tps), 3) if dec_tps is not None else None,
                    "draft_n_accepted": 0,
                    "n_drafted": 0,
                    "accept_pct": None,
                    "generated_text": gen_text,
                }
                write_json(OUT_DIR / f"spec_exact4_m1_{item['id']}.json", rec)
                prompt_records.append(rec)
                print(
                    f"  [exact4_m1/{item['id']}] enc={rec['encoded_tps']} t/s | "
                    f"dec={rec['decoded_tps']} t/s | tokens={dec_toks}"
                )
        finally:
            rc = stop_capped_server(proc, port, wait_sec=30.0)

    capped_data = read_json_opt(capped_out)
    bispec_data = read_json_opt(stats_out)
    dec_vals = [r["decoded_tps"] for r in prompt_records if r["decoded_tps"] is not None]
    enc_vals = [r["encoded_tps"] for r in prompt_records if r["encoded_tps"] is not None]
    return {
        "name": "exact4_m1",
        "exit_code": rc,
        "use_draft": False,
        "env": srv_env,
        "mean_encoded_tps": round(sum(enc_vals) / len(enc_vals), 3) if enc_vals else None,
        "mean_decoded_tps": round(sum(dec_vals) / len(dec_vals), 3) if dec_vals else None,
        "total_draft_n_accepted": 0,
        "total_n_drafted": 0,
        "overall_accept_pct": None,
        "capped": extract_capped_metrics(capped_data),
        "bispec": extract_bispec_metrics(bispec_data),
        "prompts": prompt_records,
    }


def verify_rs_replay_parity(
    m1_prompts: List[Dict[str, Any]],
    spec_prompts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Verify greedy generated text parity between exact4_m1 and exact4_spec_missstop."""
    m1_map = {p["prompt_id"]: p for p in m1_prompts}
    spec_map = {p["prompt_id"]: p for p in spec_prompts}
    checks: List[Dict[str, Any]] = []
    for pid, r_m1 in m1_map.items():
        r_sp = spec_map.get(pid)
        if not r_sp:
            checks.append({"prompt_id": pid, "status": "missing_spec"})
            continue
        t1 = r_m1.get("generated_text", "")
        t2 = r_sp.get("generated_text", "")
        min_len = min(len(t1), len(t2))
        lcp = 0
        while lcp < min_len and t1[lcp] == t2[lcp]:
            lcp += 1
        # Note: llama-speculative stops when n_predict > 128 (so 129 tokens vs 128 in M=1).
        prefix_exact = (min_len > 0 and lcp == min_len)
        full_exact = (t1 == t2 and len(t1) > 0)
        checks.append({
            "prompt_id": pid,
            "m1_chars": len(t1),
            "spec_chars": len(t2),
            "common_prefix_chars": lcp,
            "exact_prefix_parity": prefix_exact,
            "exact_full_parity": full_exact,
            "mismatch_context": None if prefix_exact else {
                "m1_at_diff": t1[max(0, lcp - 20) : lcp + 40],
                "spec_at_diff": t2[max(0, lcp - 20) : lcp + 40],
            },
        })
    return checks


def run_stage_spec(args: argparse.Namespace) -> int:
    validate_required_files(need_draft=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompts = build_spec_prompts()

    selected = SPEC_CONFIGS
    if args.mode:
        selected = [c for c in SPEC_CONFIGS if c["name"] == args.mode]
        if not selected:
            raise ValueError(f"Unknown --mode '{args.mode}' for spec. Valid: {[c['name'] for c in SPEC_CONFIGS]}")

    runs: List[Dict[str, Any]] = []
    all_ok = True

    for cfg in selected:
        name = cfg["name"]
        cache_mib = args.cache_mib if args.cache_mib is not None else (
            DEFAULT_SPEC_CACHE_MIB if cfg["use_draft"] else DEFAULT_CACHE_MIB
        )
        env_vars = {
            "BISPEC_CABP": str(CABP_ARCHIVE),
            "BISPEC_CACHE_MIB": str(cache_mib),
            **cfg["env"],
        }

        print(f"[stage:spec] Running {name} (cache={cache_mib} MiB) ...")
        if not cfg["use_draft"]:
            rec = run_exact4_m1_server(prompts, env_vars, args)
            runs.append(rec)
            if rec["exit_code"] != 0:
                all_ok = False
            continue

        prompt_records: List[Dict[str, Any]] = []
        for item in prompts:
            pid = item["id"]
            capped_out = OUT_DIR / f"spec_{name}_{pid}_capped.json"
            stats_out = OUT_DIR / f"spec_{name}_{pid}_bispec_stats.json"
            log_out = OUT_DIR / f"spec_{name}_{pid}.log"
            rec_out = OUT_DIR / f"spec_{name}_{pid}.json"

            p_env = {**env_vars, "BISPEC_STATS_JSON": str(stats_out)}
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                tf.write(item["prompt"])
                prompt_file = Path(tf.name)

            try:
                inner_cmd = [
                    str(LLAMA_SPECULATIVE),
                    "-m", str(TRUNK_MODEL),
                    "--spec-draft-model", str(DRAFT_MODEL),
                    "--spec-type", "draft-simple",
                    "--spec-draft-n-max", "6",
                    "--spec-draft-ngl", "0",
                    "-ngl", "0",
                    "-t", str(args.threads),
                    "-c", "2048",
                    "-n", "128",
                    "--temp", "0",
                    "--seed", "42",
                    "-lm", "none",
                    "--fit", "off",
                    "--no-escape",
                    "-f", str(prompt_file),
                ]
                rc, stdout, stderr = run_capped_sync(
                    inner_cmd=inner_cmd,
                    capped_json_out=capped_out,
                    log_path=log_out,
                    extra_env=p_env,
                    mem_limit=args.mem_limit,
                    swap_max=args.swap_max,
                    drop_caches=not args.no_drop_caches,
                    timeout=580.0,
                )
            finally:
                try:
                    prompt_file.unlink()
                except OSError:
                    pass

            if rc != 0:
                all_ok = False
            combined_log = stdout + ("\n" + stderr if stderr else "")
            parsed = parse_speculative_output(combined_log, item["prompt"])
            capped_data = read_json_opt(capped_out)
            bispec_data = read_json_opt(stats_out)

            p_rec = {
                "prompt_id": pid,
                "exit_code": rc,
                **parsed,
                "capped": extract_capped_metrics(capped_data),
                "bispec": extract_bispec_metrics(bispec_data),
            }
            write_json(rec_out, p_rec)
            prompt_records.append(p_rec)
            print(
                f"  [{name}/{pid}] rc={rc} enc={p_rec['encoded_tps']} t/s | "
                f"dec={p_rec['decoded_tps']} t/s | accept={p_rec['draft_n_accepted']}/{p_rec['n_drafted']} "
                f"({p_rec['accept_pct']}%) | peak={p_rec['capped'].get('cgroup_peak_mib')} MiB"
            )

        dec_vals = [r["decoded_tps"] for r in prompt_records if r["decoded_tps"] is not None]
        enc_vals = [r["encoded_tps"] for r in prompt_records if r["encoded_tps"] is not None]
        tot_acc = sum(r["draft_n_accepted"] or 0 for r in prompt_records)
        tot_dft = sum(r["n_drafted"] or 0 for r in prompt_records)
        peaks = [r["capped"].get("cgroup_peak_mib") for r in prompt_records if r["capped"].get("cgroup_peak_mib") is not None]
        cfg_summary = {
            "name": name,
            "exit_code": 0 if all(r["exit_code"] == 0 for r in prompt_records) else 1,
            "use_draft": True,
            "env": env_vars,
            "mean_encoded_tps": round(sum(enc_vals) / len(enc_vals), 3) if enc_vals else None,
            "mean_decoded_tps": round(sum(dec_vals) / len(dec_vals), 3) if dec_vals else None,
            "total_draft_n_accepted": tot_acc,
            "total_n_drafted": tot_dft,
            "overall_accept_pct": round(100.0 * tot_acc / tot_dft, 2) if tot_dft > 0 else None,
            "max_cgroup_peak_mib": max(peaks) if peaks else None,
            "prompts": prompt_records,
        }
        write_json(OUT_DIR / f"spec_{name}_summary.json", cfg_summary)
        runs.append(cfg_summary)

    # Check rs_replay parity if both exact4_m1 and exact4_spec_missstop are available
    m1_prompts = [
        p for p in (read_json_opt(OUT_DIR / f"spec_exact4_m1_{it['id']}.json") for it in prompts) if p
    ]
    ms_prompts = [
        p for p in (read_json_opt(OUT_DIR / f"spec_exact4_spec_missstop_{it['id']}.json") for it in prompts) if p
    ]
    parity_checks: List[Dict[str, Any]] = []
    if len(m1_prompts) == len(prompts) and len(ms_prompts) == len(prompts):
        parity_checks = verify_rs_replay_parity(m1_prompts, ms_prompts)
        all_parity_ok = all(c.get("exact_prefix_parity") for c in parity_checks)
        print(f"[stage:spec] rs_replay exact parity (exact4_m1 vs exact4_spec_missstop): {'PASS' if all_parity_ok else 'MISMATCH'}")
        for c in parity_checks:
            print(
                f"  -> {c['prompt_id']}: prefix_parity={c.get('exact_prefix_parity')} "
                f"({c.get('common_prefix_chars')}/{min(c.get('m1_chars', 0), c.get('spec_chars', 0))} chars)"
            )

    # Save / merge stage summary
    existing = read_json_opt(OUT_DIR / "spec_summary.json") or {}
    by_name = {r["name"]: r for r in existing.get("runs", []) if isinstance(r, dict) and "name" in r}
    for r in runs:
        by_name[r["name"]] = r
    ordered_names = [c["name"] for c in SPEC_CONFIGS]
    merged_runs = [by_name[n] for n in ordered_names if n in by_name]
    write_json(
        OUT_DIR / "spec_summary.json",
        {
            "stage": "spec",
            "runs": merged_runs,
            "rs_replay_parity": parity_checks,
        },
    )
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Stage 3: llama-perplexity (WikiText-2, 6 chunks)
# ---------------------------------------------------------------------------

PPL_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "exact4",
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
            "BISPEC_PREFETCH": "0",
        },
    },
    {
        "name": "adaptive25",
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
    {
        "name": "adaptive275",
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.75",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
    {
        "name": "bitaudit25",
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
]


def parse_perplexity_log(log_text: str) -> Dict[str, Any]:
    ppl: Optional[float] = None
    stderr: Optional[float] = None
    chunks: List[float] = []

    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", log_text)
    if m:
        ppl = float(m.group(1))
        stderr = float(m.group(2))

    for cm in re.finditer(r"\[(\d+)\]([\d.]+)", log_text):
        chunks.append(float(cm.group(2)))

    m_pass = re.search(r"([\d.]+)\s+seconds per pass", log_text)
    sec_per_pass = float(m_pass.group(1)) if m_pass else None

    return {
        "ppl": ppl,
        "ppl_stderr": stderr,
        "chunk_ppls": chunks,
        "sec_per_pass": sec_per_pass,
    }


def run_stage_ppl(args: argparse.Namespace) -> int:
    validate_required_files(need_draft=False)
    if not WIKITEXT_PATH.is_file():
        raise FileNotFoundError(f"WikiText-2 test file not found: {WIKITEXT_PATH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected = PPL_CONFIGS
    if args.mode:
        selected = [c for c in PPL_CONFIGS if c["name"] == args.mode]
        if not selected:
            raise ValueError(f"Unknown --mode '{args.mode}' for ppl. Valid: {[c['name'] for c in PPL_CONFIGS]}")

    runs: List[Dict[str, Any]] = []
    all_ok = True
    for cfg in selected:
        name = cfg["name"]
        capped_out = OUT_DIR / f"ppl_{name}_capped.json"
        stats_out = OUT_DIR / f"ppl_{name}_bispec_stats.json"
        log_out = OUT_DIR / f"ppl_{name}.log"
        res_out = OUT_DIR / f"ppl_{name}.json"

        env_vars = {
            "BISPEC_CABP": str(CABP_ARCHIVE),
            "BISPEC_STATS_JSON": str(stats_out),
            **cfg["env"],
        }
        if args.cache_mib is not None:
            env_vars["BISPEC_CACHE_MIB"] = str(args.cache_mib)

        inner_cmd = [
            str(LLAMA_PERPLEXITY),
            "-m", str(TRUNK_MODEL),
            "-f", str(WIKITEXT_PATH),
            "--chunks", "6",
            "-c", "512",
            "-b", "512",
            "-ub", "512",
            "-t", str(args.threads),
            "-lm", "none",
            "-fit", "off",
            "-ngl", "0",
        ]

        print(f"[stage:ppl] Running {name} (WikiText-2, 6 chunks) ...")
        rc, stdout, stderr = run_capped_sync(
            inner_cmd=inner_cmd,
            capped_json_out=capped_out,
            log_path=log_out,
            extra_env=env_vars,
            mem_limit=args.mem_limit,
            swap_max=args.swap_max,
            drop_caches=not args.no_drop_caches,
            timeout=580.0,
        )
        if rc != 0:
            all_ok = False

        parsed = parse_perplexity_log(stdout + "\n" + stderr)
        ppl_val = parsed["ppl"]
        delta_ppl = round(ppl_val - STOCK_PPL_BASELINE, 4) if ppl_val is not None else None
        delta_pct = round(100.0 * (ppl_val - STOCK_PPL_BASELINE) / STOCK_PPL_BASELINE, 3) if ppl_val is not None else None

        rec = {
            "name": name,
            "exit_code": rc,
            "env": env_vars,
            "stock_q4km_ppl": STOCK_PPL_BASELINE,
            "stock_q4km_stderr": STOCK_PPL_STDERR,
            **parsed,
            "delta_ppl": delta_ppl,
            "delta_pct": delta_pct,
            "capped": extract_capped_metrics(read_json_opt(capped_out)),
            "bispec": extract_bispec_metrics(read_json_opt(stats_out)),
        }
        write_json(res_out, rec)
        runs.append(rec)
        print(
            f"  -> {name}: rc={rc} PPL={ppl_val} +/- {parsed['ppl_stderr']} "
            f"(delta={delta_ppl:+} / {delta_pct:+}%) | peak={rec['capped'].get('cgroup_peak_mib')} MiB"
            if ppl_val is not None
            else f"  -> {name}: rc={rc} PPL=N/A | peak={rec['capped'].get('cgroup_peak_mib')} MiB"
        )

    existing = read_json_opt(OUT_DIR / "ppl_summary.json") or {}
    by_name = {r["name"]: r for r in existing.get("runs", []) if isinstance(r, dict) and "name" in r}
    for r in runs:
        by_name[r["name"]] = r
    ordered = [by_name[c["name"]] for c in PPL_CONFIGS if c["name"] in by_name]
    write_json(
        OUT_DIR / "ppl_summary.json",
        {
            "stage": "ppl",
            "baseline": {"name": "stock_q4km", "ppl": STOCK_PPL_BASELINE, "ppl_stderr": STOCK_PPL_STDERR},
            "runs": ordered,
        },
    )
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Stage 4: Logit Fidelity (llama-server + check_logits.py)
# ---------------------------------------------------------------------------

LOGITS_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "exact4",
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
            "BISPEC_PREFETCH": "0",
        },
    },
    {
        "name": "adaptive25",
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
    {
        "name": "bitaudit25",
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": str(DEFAULT_CACHE_MIB),
        },
    },
]


def run_stage_logits(args: argparse.Namespace) -> int:
    validate_required_files(need_draft=False)
    if not REF_LOGITS_PATH.is_file():
        raise FileNotFoundError(f"Reference logits not found: {REF_LOGITS_PATH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected = LOGITS_CONFIGS
    if args.mode:
        selected = [c for c in LOGITS_CONFIGS if c["name"] == args.mode]
        if not selected:
            raise ValueError(f"Unknown --mode '{args.mode}' for logits. Valid: {[c['name'] for c in LOGITS_CONFIGS]}")

    runs: List[Dict[str, Any]] = []
    all_ok = True

    for cfg in selected:
        name = cfg["name"]
        port = find_free_port(18095)
        base_url = f"http://127.0.0.1:{port}"

        capped_out = OUT_DIR / f"logits_{name}_capped.json"
        stats_out = OUT_DIR / f"logits_{name}_bispec_stats.json"
        srv_log = OUT_DIR / f"logits_{name}_server.log"
        cand_out = OUT_DIR / f"logits_{name}_cand.json"
        diff_out = OUT_DIR / f"logits_{name}_diff.json"

        env_vars = {
            "BISPEC_CABP": str(CABP_ARCHIVE),
            "BISPEC_STATS_JSON": str(stats_out),
            **cfg["env"],
        }
        if args.cache_mib is not None:
            env_vars["BISPEC_CACHE_MIB"] = str(args.cache_mib)

        inner_cmd = [
            str(LLAMA_SERVER),
            "-m", str(TRUNK_MODEL),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-t", str(args.threads),
            "-c", "2048",
            "-np", "1",
            "-ngl", "0",
            "-lm", "none",
            "--fit", "off",
            "--no-warmup",
        ]
        capped_cmd = build_run_capped_cmd(
            inner_cmd=inner_cmd,
            capped_json_out=capped_out,
            mem_limit=args.mem_limit,
            swap_max=args.swap_max,
            drop_caches=not args.no_drop_caches,
            quiet=True,
        )

        print(f"[stage:logits] Booting llama-server for {name} on port {port} ...")
        cap_rc = -1
        diff_rc = -1
        with srv_log.open("wb") as lf:
            proc = subprocess.Popen(
                capped_cmd,
                cwd=str(REPO_DIR),
                env=make_env(env_vars),
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            try:
                wait_for_server_ready(base_url, proc, timeout_sec=180.0)
                cap_proc = subprocess.run(
                    [
                        sys.executable,
                        str(CHECK_LOGITS),
                        "--capture-server", base_url,
                        "--n-per-domain", "1",
                        "--n-probs", "20",
                        "--capture-out", str(cand_out),
                    ],
                    cwd=str(REPO_DIR),
                    check=False,
                )
                cap_rc = cap_proc.returncode
                if cap_rc == 0:
                    diff_proc = subprocess.run(
                        [
                            sys.executable,
                            str(CHECK_LOGITS),
                            "--ref", str(REF_LOGITS_PATH),
                            "--cand", str(cand_out),
                            "--json-out", str(diff_out),
                        ],
                        cwd=str(REPO_DIR),
                        check=False,
                    )
                    diff_rc = diff_proc.returncode
            finally:
                srv_rc = stop_capped_server(proc, port, wait_sec=30.0)

        if cap_rc != 0 or diff_rc != 0 or srv_rc != 0:
            all_ok = False

        diff_data = read_json_opt(diff_out) or {}
        rec = {
            "name": name,
            "exit_code": 0 if (cap_rc == 0 and diff_rc == 0 and srv_rc == 0) else 1,
            "server_rc": srv_rc,
            "capture_rc": cap_rc,
            "diff_rc": diff_rc,
            "env": env_vars,
            "overall": diff_data.get("overall"),
            "by_domain": diff_data.get("by_domain"),
            "capped": extract_capped_metrics(read_json_opt(capped_out)),
            "bispec": extract_bispec_metrics(read_json_opt(stats_out)),
        }
        write_json(OUT_DIR / f"logits_{name}_summary.json", rec)
        runs.append(rec)

    existing = read_json_opt(OUT_DIR / "logits_summary.json") or {}
    by_name = {r["name"]: r for r in existing.get("runs", []) if isinstance(r, dict) and "name" in r}
    for r in runs:
        by_name[r["name"]] = r
    ordered = [by_name[c["name"]] for c in LOGITS_CONFIGS if c["name"] in by_name]
    write_json(
        OUT_DIR / "logits_summary.json",
        {"stage": "logits", "ref_logits": str(REF_LOGITS_PATH), "runs": ordered},
    )
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Stage 5: Quality & E2E TPS (bispec-host.py serve + eval_suite.py)
# ---------------------------------------------------------------------------

QUALITY_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "exact4",
        "aliases": ["exact", "exact4"],
        "preset": "exact",
        "extra_host_flags": ["--prefetch", "0"],
    },
    {
        "name": "bitaudit25",
        "aliases": ["bitaudit", "bitaudit25"],
        "preset": "bitaudit",
        "extra_host_flags": ["--avg-bits", "2.5", "--audit-margin", "2.5"],
    },
    {
        "name": "adaptive25",
        "aliases": ["adaptive", "adaptive25"],
        "preset": "adaptive",
        "extra_host_flags": ["--avg-bits", "2.5"],
    },
]


def run_stage_quality(args: argparse.Namespace) -> int:
    validate_required_files(need_draft=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected = QUALITY_CONFIGS
    if args.mode:
        m_low = args.mode.lower()
        selected = [c for c in QUALITY_CONFIGS if m_low in c["aliases"]]
        if not selected:
            valid = [c["name"] for c in QUALITY_CONFIGS]
            raise ValueError(f"Unknown --mode '{args.mode}' for quality. Valid: {valid}")

    tasks = [t.strip() for t in args.quality_tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in ("tps", "gsm8k", "humaneval"):
            raise ValueError(f"Invalid task '{t}' in --quality-tasks")

    runs: List[Dict[str, Any]] = []
    all_ok = True

    for cfg in selected:
        name = cfg["name"]
        port = find_free_port(18105)
        base_url = f"http://127.0.0.1:{port}"

        capped_out = OUT_DIR / f"quality_{name}_capped.json"
        stats_out = OUT_DIR / f"quality_{name}_bispec_stats.json"
        srv_log = OUT_DIR / f"quality_{name}_server.log"

        inner_cmd = [
            sys.executable,
            str(BISPEC_HOST),
            "--subcommand", "serve",
            "--trunk", str(TRUNK_MODEL),
            "--cabp", str(CABP_ARCHIVE),
            "--draft-model", str(DRAFT_MODEL),
            "--preset", cfg["preset"],
            "--laptop-profile", "minimal",
            "--ctx-size", "2048",
            "--parallel", "1",
            "--threads", str(args.threads),
            "--draft-n-max", "6",
            "--load-mode", "none",
            "--no-warmup",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--stats-json", str(stats_out),
            *cfg["extra_host_flags"],
        ]
        if args.cache_mib is not None:
            inner_cmd.extend(["--cache-mib", str(args.cache_mib)])

        capped_cmd = build_run_capped_cmd(
            inner_cmd=inner_cmd,
            capped_json_out=capped_out,
            mem_limit=args.mem_limit,
            swap_max=args.swap_max,
            drop_caches=not args.no_drop_caches,
            quiet=True,
        )

        print(f"[stage:quality] Booting bispec-host.py ({cfg['preset']}) on port {port} ...")
        task_results: Dict[str, Any] = {}
        task_rcs: Dict[str, int] = {}

        with srv_log.open("wb") as lf:
            proc = subprocess.Popen(
                capped_cmd,
                cwd=str(REPO_DIR),
                env=make_env(),
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            try:
                wait_for_server_ready(base_url, proc, timeout_sec=180.0)
                for task in tasks:
                    task_json = OUT_DIR / f"quality_{name}_{task}.json"
                    ev_cmd = [
                        sys.executable,
                        str(EVAL_SUITE),
                        "--server-url", base_url,
                        "--task", task,
                        "--json-out", str(task_json),
                    ]
                    if task in ("gsm8k", "humaneval"):
                        ev_cmd.extend(["--n", "20"])
                    print(f"  [{name}] Running eval_suite --task {task} ...")
                    ev_proc = subprocess.run(ev_cmd, cwd=str(REPO_DIR), check=False)
                    task_rcs[task] = ev_proc.returncode
                    if ev_proc.returncode != 0:
                        all_ok = False
                    ev_data = read_json_opt(task_json) or {}
                    task_results[task] = (ev_data.get("results") or {}).get(task)
            finally:
                srv_rc = stop_capped_server(proc, port, wait_sec=30.0)

        if srv_rc != 0:
            all_ok = False

        rec = {
            "name": name,
            "preset": cfg["preset"],
            "exit_code": 0 if (srv_rc == 0 and all(v == 0 for v in task_rcs.values())) else 1,
            "server_rc": srv_rc,
            "task_rcs": task_rcs,
            "tps": (task_results.get("tps") or {}).get("summary"),
            "tps_domains": (task_results.get("tps") or {}).get("domains"),
            "gsm8k": (task_results.get("gsm8k") or {}).get("summary"),
            "humaneval": (task_results.get("humaneval") or {}).get("summary"),
            "capped": extract_capped_metrics(read_json_opt(capped_out)),
            "bispec": extract_bispec_metrics(read_json_opt(stats_out)),
        }
        write_json(OUT_DIR / f"quality_{name}_summary.json", rec)
        runs.append(rec)

    existing = read_json_opt(OUT_DIR / "quality_summary.json") or {}
    by_name = {r["name"]: r for r in existing.get("runs", []) if isinstance(r, dict) and "name" in r}
    for r in runs:
        by_name[r["name"]] = r
    ordered = [by_name[c["name"]] for c in QUALITY_CONFIGS if c["name"] in by_name]
    write_json(OUT_DIR / "quality_summary.json", {"stage": "quality", "runs": ordered})
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Stage 6: Summarize
# ---------------------------------------------------------------------------

def fmt(val: Any, suffix: str = "", prec: int = 2) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "YES" if val else "NO"
    if isinstance(val, int):
        return f"{val}{suffix}"
    if isinstance(val, float):
        return f"{val:.{prec}f}{suffix}"
    return f"{val}{suffix}"


def render_markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return "_No results found._\n"
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    line_hdr = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    line_sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    lines = [line_hdr, line_sep]
    for r in rows:
        lines.append("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    return "\n".join(lines) + "\n"


def run_stage_summarize(_args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bench = read_json_opt(OUT_DIR / "bench_summary.json")
    spec = read_json_opt(OUT_DIR / "spec_summary.json")
    ppl = read_json_opt(OUT_DIR / "ppl_summary.json")
    logits = read_json_opt(OUT_DIR / "logits_summary.json")
    quality = read_json_opt(OUT_DIR / "quality_summary.json")

    unified = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "Qwen3-Next-80B-A3B-Instruct",
        "ram_cap": {"mem_limit": DEFAULT_MEM_LIMIT, "swap_max": DEFAULT_SWAP_MAX, "drop_caches": 3},
        "stages": {
            "bench": bench,
            "spec": spec,
            "ppl": ppl,
            "logits": logits,
            "quality": quality,
        },
    }
    write_json(OUT_DIR / "summary.json", unified)

    md_parts: List[str] = [
        "# BiSPEC-MoE Ablation Summary (`Qwen3-Next-80B-A3B-Instruct`, `< 9 GB` RAM)\n",
    ]

    # 1. Bench Table
    md_parts.append("## 1. Microbenchmark (`llama-bench`: pp64, tg32)\n")
    bench_rows: List[List[str]] = []
    if bench and bench.get("runs"):
        for r in bench["runs"]:
            cg = r.get("capped") or {}
            bs = r.get("bispec") or {}
            bench_rows.append([
                r.get("name", "?"),
                fmt(r.get("pp64_tps"), " t/s"),
                fmt(r.get("tg32_tps"), " t/s"),
                fmt(bs.get("hit_rate_pct"), "%"),
                fmt(bs.get("io_wait_ms"), " ms", 1),
                fmt(bs.get("compute_ms"), " ms", 1),
                fmt(cg.get("disk_read_gb"), " GB", 3),
                fmt(cg.get("cgroup_peak_mib"), " MiB", 1),
            ])
    md_parts.append(
        render_markdown_table(
            ["Config", "PP64", "TG32", "Cache Hit", "IO Wait", "Compute", "Disk Read", "Cgroup Peak"],
            bench_rows,
        )
    )

    # 2. Speculative Table
    md_parts.append("\n## 2. Speculative Decoding (`llama-speculative` + `Qwen3-0.6B`, `n=128`)\n")
    spec_rows: List[List[str]] = []
    if spec and spec.get("runs"):
        for r in spec["runs"]:
            cg = r.get("capped") or {}
            peak = cg.get("cgroup_peak_mib") or r.get("max_cgroup_peak_mib")
            acc_str = (
                f"{r.get('total_draft_n_accepted')}/{r.get('total_n_drafted')} ({fmt(r.get('overall_accept_pct'), '%')})"
                if r.get("use_draft")
                else "M=1 (no draft)"
            )
            spec_rows.append([
                r.get("name", "?"),
                fmt(r.get("mean_encoded_tps"), " t/s"),
                fmt(r.get("mean_decoded_tps"), " t/s"),
                acc_str,
                fmt(peak, " MiB", 1),
            ])
    md_parts.append(
        render_markdown_table(
            ["Config", "Mean Encoded", "Mean Decoded", "Draft Accepted", "Peak Cgroup"],
            spec_rows,
        )
    )
    if spec and spec.get("rs_replay_parity"):
        par_rows = [
            [
                p.get("prompt_id", "?"),
                str(p.get("m1_chars")),
                str(p.get("spec_chars")),
                str(p.get("common_prefix_chars")),
                fmt(p.get("exact_prefix_parity")),
            ]
            for p in spec["rs_replay_parity"]
        ]
        md_parts.append("\n### `rs_replay` Parity (`exact4_m1` vs `exact4_spec_missstop`)\n")
        md_parts.append(
            render_markdown_table(["Prompt", "M=1 chars", "Spec chars", "LCP chars", "Exact Prefix"], par_rows)
        )

    # 3. Perplexity Table
    md_parts.append("\n## 3. WikiText-2 Perplexity (6 chunks, `c=512`)\n")
    ppl_rows: List[List[str]] = [
        ["stock_q4km (ref)", f"{STOCK_PPL_BASELINE:.4f} +/- {STOCK_PPL_STDERR:.4f}", "0.0000", "0.00%", "N/A", "N/A"]
    ]
    if ppl and ppl.get("runs"):
        for r in ppl["runs"]:
            cg = r.get("capped") or {}
            ppl_s = (
                f"{r['ppl']:.4f} +/- {r['ppl_stderr']:.4f}"
                if r.get("ppl") is not None and r.get("ppl_stderr") is not None
                else fmt(r.get("ppl"), "", 4)
            )
            ppl_rows.append([
                r.get("name", "?"),
                ppl_s,
                fmt(r.get("delta_ppl"), "", 4),
                fmt(r.get("delta_pct"), "%", 2),
                fmt(cg.get("disk_read_gb"), " GB", 3),
                fmt(cg.get("cgroup_peak_mib"), " MiB", 1),
            ])
    md_parts.append(
        render_markdown_table(
            ["Config", "PPL (+/- stderr)", "Delta PPL", "Delta %", "Disk Read", "Cgroup Peak"],
            ppl_rows,
        )
    )

    # 4. Logit Fidelity Table
    md_parts.append("\n## 4. Logit Fidelity vs Stock `Q4_K_M` (`top-20`)\n")
    logit_rows: List[List[str]] = []
    if logits and logits.get("runs"):
        for r in logits["runs"]:
            ov = r.get("overall") or {}
            cg = r.get("capped") or {}
            logit_rows.append([
                r.get("name", "?"),
                fmt(ov.get("top1_agreement_pct"), "%"),
                fmt(ov.get("top5_overlap_pct"), "%"),
                fmt(ov.get("mean_kl_divergence"), "", 6),
                fmt(ov.get("mean_cosine_similarity"), "", 6),
                fmt(cg.get("cgroup_peak_mib"), " MiB", 1),
            ])
    md_parts.append(
        render_markdown_table(
            ["Config", "Top-1 Agree", "Top-5 Overlap", "Mean KL", "Mean Cosine", "Cgroup Peak"],
            logit_rows,
        )
    )

    # 5. End-to-End Quality & TPS Table
    md_parts.append("\n## 5. End-to-End Quality & TPS (`bispec-host.py` + `eval_suite.py`)\n")
    qual_rows: List[List[str]] = []
    if quality and quality.get("runs"):
        for r in quality["runs"]:
            tps = r.get("tps") or {}
            gsm = r.get("gsm8k") or {}
            hev = r.get("humaneval") or {}
            cg = r.get("capped") or {}
            bs = r.get("bispec") or {}
            qual_rows.append([
                r.get("name", "?"),
                fmt(tps.get("avg_steady_tps"), " t/s"),
                fmt(tps.get("avg_ttft_ms"), " ms", 0),
                fmt(gsm.get("accuracy_pct"), "%") + (f" ({gsm.get('avg_tps')} t/s)" if gsm.get("avg_tps") else ""),
                fmt(hev.get("pass_at_1_pct"), "%") + (f" ({hev.get('avg_tps')} t/s)" if hev.get("avg_tps") else ""),
                fmt(bs.get("hit_rate_pct"), "%"),
                fmt(cg.get("cgroup_peak_mib"), " MiB", 1),
            ])
    md_parts.append(
        render_markdown_table(
            ["Config", "4-Dom TPS", "Avg TTFT", "GSM8K (n=20)", "HumanEval (n=20)", "Cache Hit", "Cgroup Peak"],
            qual_rows,
        )
    )

    md_text = "\n".join(md_parts)
    (OUT_DIR / "summary.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[stage:summarize] Wrote {OUT_DIR / 'summary.json'} and {OUT_DIR / 'summary.md'}")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run BiSPEC-MoE ablation stages under strict < 9 GB cgroup v2 memory limits."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=["bench", "spec", "ppl", "logits", "quality", "summarize", "all"],
        help="Ablation stage to run (use individual stages to stay well within 3-8 min per run).",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="Optional mode/config filter within the selected stage (e.g. 'exact4', 'bitaudit', 'cabp_exact4').",
    )
    parser.add_argument(
        "--quality-tasks",
        default="tps,gsm8k,humaneval",
        help="Comma-separated tasks for --stage quality (default: tps,gsm8k,humaneval).",
    )
    parser.add_argument("--threads", "-t", type=int, default=DEFAULT_THREADS, help=f"CPU threads (default: {DEFAULT_THREADS})")
    parser.add_argument("--mem-limit", default=DEFAULT_MEM_LIMIT, help=f"run_capped MemoryMax (default: {DEFAULT_MEM_LIMIT})")
    parser.add_argument("--swap-max", default=DEFAULT_SWAP_MAX, help=f"run_capped MemorySwapMax (default: {DEFAULT_SWAP_MAX})")
    parser.add_argument("--cache-mib", type=int, default=None, help="Optional override for BISPEC_CACHE_MIB")
    parser.add_argument("--no-drop-caches", action="store_true", help="Skip drop_caches=3 before runs (not recommended for benchmarks)")

    args = parser.parse_args()

    dispatch = {
        "bench": run_stage_bench,
        "spec": run_stage_spec,
        "ppl": run_stage_ppl,
        "logits": run_stage_logits,
        "quality": run_stage_quality,
        "summarize": run_stage_summarize,
    }

    if args.stage == "all":
        rc = 0
        for st in ("bench", "spec", "ppl", "logits", "quality", "summarize"):
            rc |= dispatch[st](args)
        return 0 if rc == 0 else 1

    return dispatch[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
