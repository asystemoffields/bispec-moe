#!/usr/bin/env python3
"""Run eval_suite.py (gsm8k / humaneval / tps) against a strictly <9GB capped BiSPEC-MoE llama-server."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = "/home/antigravity/bispec-moe"
SERVER_BIN = f"{ROOT}/llama.cpp/build/bin/llama-server"
TRUNK_MTP_Q2K = f"{ROOT}/models/qwen3-next-80b-trunk-mtp-q2k.gguf"
CABP = f"{ROOT}/models/qwen3-next-80b-experts.cabp"
RUN_CAPPED = f"{ROOT}/bench/run_capped.py"
EVAL_SUITE = f"{ROOT}/bench/eval_suite.py"
OUT_DIR = f"{ROOT}/results/quality_evals"

MODES = {
    "exact4": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5200",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "bitaudit25": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "1.2",
            "BISPEC_CACHE_MIB": "5200",
            "BISPEC_BASE_RATIO": "0.62",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "adaptive25": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_CACHE_MIB": "5200",
            "BISPEC_BASE_RATIO": "0.72",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
}


def wait_health(port, proc, timeout_s=120.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, time.perf_counter() - t0
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True, time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    return False, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODES.keys()))
    ap.add_argument("--task", required=True, choices=["gsm8k", "humaneval", "tps"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--ctx", type=int, default=2048)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{args.mode}_{args.task}_n{args.n}"
    stats_json = f"{OUT_DIR}/{tag}_bispec_stats.json"
    capped_json = f"{OUT_DIR}/{tag}_capped.json"
    eval_json = f"{OUT_DIR}/{tag}_eval.json"
    srv_log = f"{OUT_DIR}/{tag}_server.log"

    for p in (stats_json, capped_json, eval_json, srv_log):
        if os.path.exists(p):
            os.remove(p)

    cfg = MODES[args.mode]
    env = os.environ.copy()
    env["BISPEC_CABP"] = CABP
    env["BISPEC_STATS_JSON"] = stats_json
    env.update(cfg["env"])

    srv_cmd = [
        "python3", RUN_CAPPED,
        "--mem-limit", "8500M",
        "--swap-max", "0",
        "--drop-caches",
        "--json-out", capped_json,
        "--",
        SERVER_BIN,
        "-m", cfg["model"],
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-t", "4",
        "-c", str(args.ctx),
        "-np", "1",
        "-ngl", "0",
        "-lm", "none",
        "--fit", "off",
        "--cache-ram", "0",
        "--no-warmup",
    ] + cfg["extra_args"]

    print(f"=== [{tag}] Launching capped server (8500M, swap=0, drop_caches=3) ===", flush=True)
    log_f = open(srv_log, "w")
    srv = subprocess.Popen(srv_cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    rc = 1
    try:
        ok, boot_s = wait_health(args.port, srv)
        if not ok:
            print(f"ERROR: server failed to boot in {boot_s:.2f}s", flush=True)
            return 1
        print(f"  Server ready in {boot_s:.2f}s", flush=True)

        eval_cmd = [
            "python3", "-u", EVAL_SUITE,
            "--server-url", f"http://127.0.0.1:{args.port}",
            "--task", args.task,
            "--max-tokens", str(args.max_tokens),
            "--temp", "0.0",
            "--seed", "42",
            "--json-out", eval_json,
        ]
        if args.task in ("gsm8k", "humaneval"):
            eval_cmd += ["--n", str(args.n)]
        rc = subprocess.call(eval_cmd)
    finally:
        subprocess.run(["sudo", "-n", "pkill", "-TERM", "-x", "llama-server"], check=False)
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            subprocess.run(["sudo", "-n", "pkill", "-KILL", "-x", "llama-server"], check=False)
            srv.wait(timeout=10)
        log_f.close()

    capped = json.load(open(capped_json)) if os.path.exists(capped_json) else {}
    bstats = json.load(open(stats_json)) if os.path.exists(stats_json) else {}
    cs = capped.get("summary", {})
    print(
        f"=== [{tag}] DONE rc={rc} | peak={cs.get('cgroup_memory_peak_mib')} MiB "
        f"(evmax={cs.get('memory_events', {}).get('max')}, majflt={cs.get('delta_pgmajfault')}) | "
        f"ssd={bstats.get('ssd_bytes_read', 0)/1e9:.2f} GB | "
        f"audit={bstats.get('audit_rollbacks', 0)}/{bstats.get('audit_checks', 0)} | "
        f"ms={bstats.get('missstop_early_stops', 0)}/{bstats.get('missstop_calls', 0)} ===",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
