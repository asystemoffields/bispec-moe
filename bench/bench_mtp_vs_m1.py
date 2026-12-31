#!/usr/bin/env python3
"""Controlled <9GB cgroup benchmark comparing M=1 optimized vs Native MTP (exact4, bitaudit25, bispec2, ngram+mtp)."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = "/home/antigravity/bispec-moe"
SERVER_BIN = f"{ROOT}/llama.cpp/build/bin/llama-server"
TRUNK = f"{ROOT}/models/qwen3-next-80b-trunk.gguf"
TRUNK_MTP = f"{ROOT}/models/qwen3-next-80b-trunk-mtp.gguf"
TRUNK_MTP_Q2K = f"{ROOT}/models/qwen3-next-80b-trunk-mtp-q2k.gguf"
TRUNK_MTP_Q3K = f"{ROOT}/models/qwen3-next-80b-trunk-mtp-q3k.gguf"
CABP = f"{ROOT}/models/qwen3-next-80b-experts.cabp"
RUN_CAPPED = f"{ROOT}/bench/run_capped.py"
OUT_DIR = f"{ROOT}/results/mtp_ablations"

PROMPTS = {
    "prose": (
        "Write a clear, technically rigorous architectural analysis explaining how modern NVMe SSDs, "
        "LPDDR5 memory hierarchies, and L3 caches interact during sparse Mixture-of-Experts language model "
        "inference on consumer laptops with 8 GB RAM. Include how modern systems like RocksDB, Apache Arrow, "
        "and NVIDIA's TensorRT leverage these layers to optimize performance."
    ),
    "coding": (
        "Write a production-quality, thread-safe, bounded LRU+TTL cache in pure Python 3.12 using only "
        "standard library modules. Include O(1) get/put operations, lazy expiration on access, hit/miss/eviction "
        "statistics, and a clean decorator wrapper with customizable key functions."
    ),
    "math": (
        "Solve this step by step and end with '#### <number>': "
        "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins "
        "for her friends every day with four. She sells the remainder at the farmers' market daily for $2 "
        "per fresh duck egg. How much in dollars does she make every day at the farmers' market?"
    ),
    "code_edit": (
        "Refactor the following Python function to add type hints, input validation, and iterative dynamic programming "
        "while preserving the exact behavior and docstrings:\n\n"
        "def compute_edit_distance(source, target):\n"
        "    \"\"\"Compute Levenshtein edit distance between two strings.\"\"\"\n"
        "    if not source:\n"
        "        return len(target)\n"
        "    if not target:\n"
        "        return len(source)\n"
        "    if source[-1] == target[-1]:\n"
        "        return compute_edit_distance(source[:-1], target[:-1])\n"
        "    return 1 + min(\n"
        "        compute_edit_distance(source[:-1], target),\n"
        "        compute_edit_distance(source, target[:-1]),\n"
        "        compute_edit_distance(source[:-1], target[:-1]),\n"
        "    )\n"
    ),
}

CONFIGS = {
    "m1_exact4_opt": {
        "model": TRUNK,
        "extra_args": [],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5600",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
        },
    },
    "m1_bitaudit25_opt": {
        "model": TRUNK,
        "extra_args": [],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": "5600",
            "BISPEC_BASE_RATIO": "0.78",
            "BISPEC_PREFETCH": "0",
        },
    },
    "m1_ngram_exact4": {
        "model": TRUNK,
        "extra_args": ["--spec-type", "ngram-mod", "--spec-draft-n-max", "6"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5600",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
        },
    },
    "mtp_exact4_d3": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_exact4_d5": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_bitaudit25_d3": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.78",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_bitaudit25_d5": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.78",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_bispec2_d4": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
        "env": {
            "BISPEC_MODE": "bispec2",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.63",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_adaptive25_d4": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.78",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "ngram_mtp_bitaudit25": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "4"],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "2.5",
            "BISPEC_CACHE_MIB": "4600",
            "BISPEC_BASE_RATIO": "0.78",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q4k_exact4_d5_c4800": {
        "model": TRUNK_MTP,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "4800",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q2k_exact4_d5_c5300": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q3k_exact4_d5_c5150": {
        "model": TRUNK_MTP_Q3K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5150",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "ngram_mtp_q2k_exact4": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q2k_bitaudit25_t12": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "1.2",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.62",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "ngram_mtp_q2k_bitaudit25": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "bitaudit",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_AUDIT_MARGIN": "1.2",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.62",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q2k_bispec2_d5": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "bispec2",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.60",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q2k_adaptive25_d5": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "adaptive",
            "BISPEC_AVG_BITS": "2.5",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.72",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "1",
        },
    },
    "mtp_q2k_exact4_nomissstop_d5": {
        "model": TRUNK_MTP_Q2K,
        "extra_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"],
        "env": {
            "BISPEC_MODE": "exact4",
            "BISPEC_CACHE_MIB": "5300",
            "BISPEC_BASE_RATIO": "0.556",
            "BISPEC_PREFETCH": "0",
            "BISPEC_MISSSTOP": "0",
        },
    },
}


def query_completion(port, prompt, n_predict=128):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    timings = body.get("timings", {})
    return {
        "wall_s": round(wall, 3),
        "tokens_predicted": body.get("tokens_predicted"),
        "tokens_evaluated": body.get("tokens_evaluated"),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 3),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 3),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "accept_pct": round(100.0 * timings.get("draft_n_accepted", 0) / max(1, timings.get("draft_n", 0)), 2) if timings.get("draft_n", 0) > 0 else None,
        "content": body.get("content", ""),
    }


def run_one(name, port=18090, n_predict=128, domains=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = CONFIGS[name]
    stats_json = f"{OUT_DIR}/{name}_bispec_stats.json"
    capped_json = f"{OUT_DIR}/{name}_capped.json"
    srv_log = f"{OUT_DIR}/{name}_server.log"
    out_json = f"{OUT_DIR}/{name}_results.json"

    for p in (stats_json, capped_json, srv_log):
        if os.path.exists(p):
            os.remove(p)

    env = os.environ.copy()
    env["BISPEC_CABP"] = CABP
    env["BISPEC_STATS_JSON"] = stats_json
    env.update(cfg["env"])

    cmd = [
        "python3", RUN_CAPPED,
        "--mem-limit", "8500M",
        "--swap-max", "0",
        "--drop-caches",
        "--json-out", capped_json,
        "--",
        SERVER_BIN,
        "-m", cfg["model"],
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", "4",
        "-c", "2048",
        "-np", "1",
        "-ngl", "0",
        "-lm", "none",
        "--fit", "off",
        "--no-warmup",
    ] + cfg["extra_args"]

    print(f"\n=== [{name}] Launching under strict 8500M / swap=0 / drop_caches=3 ===", flush=True)
    log_f = open(srv_log, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    ready = False
    t_start = time.perf_counter()
    for _ in range(120):
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(0.5)

    if not ready:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        print(f"  ERROR: server failed to become ready! Tail of {srv_log}:", flush=True)
        print(open(srv_log).read()[-1500:], flush=True)
        return None

    boot_s = time.perf_counter() - t_start
    print(f"  Server ready in {boot_s:.2f}s", flush=True)

    dom_list = domains or ["prose", "coding", "math", "code_edit"]
    results = {}
    try:
        for dom in dom_list:
            r = query_completion(port, PROMPTS[dom], n_predict=n_predict)
            results[dom] = r
            acc_str = f"acc={r['draft_n_accepted']}/{r['draft_n']} ({r['accept_pct']}%)" if r["draft_n"] else "M=1"
            preview = r["content"][:90].replace("\n", "\\n")
            print(f"  [{name}/{dom:9s}] pp={r['prompt_per_second']:6.2f} t/s | tg={r['predicted_per_second']:6.2f} t/s | {acc_str:20s} | {preview}", flush=True)
    finally:
        # Cleanly SIGTERM llama-server inside the scope so BISPEC_STATS_JSON and run_capped both flush!
        subprocess.run(["sudo", "-n", "pkill", "-TERM", "-x", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            subprocess.run(["sudo", "-n", "pkill", "-KILL", "-x", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            proc.kill()
        log_f.close()

    cap = json.load(open(capped_json)) if os.path.exists(capped_json) else {}
    st = json.load(open(stats_json)) if os.path.exists(stats_json) else {}
    summary = {
        "config": name,
        "env": cfg["env"],
        "extra_args": cfg["extra_args"],
        "boot_s": round(boot_s, 3),
        "domains": results,
        "avg_tg_tps": round(sum(r["predicted_per_second"] for r in results.values()) / max(1, len(results)), 3),
        "avg_pp_tps": round(sum(r["prompt_per_second"] for r in results.values()) / max(1, len(results)), 3),
        "cgroup_peak_mib": cap.get("summary", {}).get("cgroup_memory_peak_mib"),
        "peak_rss_mib": round(cap.get("summary", {}).get("peak_child_rss_bytes", 0) / 1048576, 1),
        "peak_anon_mib": round(cap.get("summary", {}).get("peak_anon_bytes", 0) / 1048576, 1),
        "peak_file_mib": round(cap.get("summary", {}).get("peak_file_bytes", 0) / 1048576, 1),
        "memory_events_max": cap.get("summary", {}).get("memory_events", {}).get("max"),
        "pgmajfault": cap.get("summary", {}).get("delta_pgmajfault"),
        "disk_read_gb": round(cap.get("diskstats", {}).get("read_bytes_delta", 0) / 1e9, 2),
        "bispec_stats": st,
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    tot_toks = sum(r["tokens_predicted"] or 0 for r in results.values())
    mb_per_tok = (st.get("ssd_bytes_read", 0) / 1e6) / max(1, tot_toks)
    print(
        f"  => [{name}] AVG tg={summary['avg_tg_tps']:.2f} t/s | pp={summary['avg_pp_tps']:.2f} t/s | "
        f"peak={summary['cgroup_peak_mib']} MiB (rss={summary['peak_rss_mib']} file={summary['peak_file_mib']} evmax={summary['memory_events_max']} majflt={summary['pgmajfault']}) | "
        f"ssd={st.get('ssd_bytes_read',0)/1e9:.2f} GB ({mb_per_tok:.0f} MB/gen_tok) | "
        f"ms={st.get('missstop_early_stops',0)}/{st.get('missstop_calls',0)}/{st.get('missstop_drafted_tokens',0)} | "
        f"audit={st.get('audit_rollbacks',0)}/{st.get('audit_checks',0)}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--domains", nargs="+", default=None)
    args = ap.parse_args()
    for i, c in enumerate(args.configs):
        run_one(c, port=args.port + i, n_predict=args.n_predict, domains=args.domains)


if __name__ == "__main__":
    main()
