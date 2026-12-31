#!/usr/bin/env python3
"""
run_capped.py - Zero-cheating cgroup v2 memory-capped runner and telemetry auditor.

Runs any command inside a dedicated `systemd-run --scope` cgroup v2 slice with
strict MemoryMax (default 8500M = 8.91 GB / 8.30 GiB < 9 GB) and MemorySwapMax=0.
Samples cgroup memory.current, memory.peak, memory.stat (anon, file, slab),
child process RSS, and /proc/diskstats (vda sectors read * 512 bytes) every 0.5s
and captures final cgroup metrics from inside the scope right before exit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MEM_LIMIT = "8500M"
DEFAULT_SWAP_MAX = "0"
DEFAULT_DISK_DEV = "vda"
DEFAULT_SAMPLE_INTERVAL = 0.5
SECTOR_BYTES = 512
NINE_GB_BYTES = 9_000_000_000


def parse_size_bytes(spec: str) -> Optional[int]:
    """Parse systemd size strings (e.g. 8500M, 8G, 0) into bytes."""
    s = spec.strip()
    if s in ("0", "max", "infinity"):
        return 0 if s == "0" else None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGTPE]?)(?:i?B)?", s, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    mult = {
        "": 1,
        "K": 1024,
        "M": 1024**2,
        "G": 1024**3,
        "T": 1024**4,
        "P": 1024**5,
        "E": 1024**6,
    }[unit]
    return int(val * mult)


def fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "N/A"
    mib = n / (1024**2)
    gib = n / (1024**3)
    gb = n / 1e9
    if n >= 1024**3:
        return f"{mib:,.1f} MiB ({gib:.3f} GiB / {gb:.3f} GB)"
    return f"{mib:,.1f} MiB ({gb:.3f} GB)"


def read_text_opt(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def read_int_opt(path: Path) -> Optional[int]:
    txt = read_text_opt(path)
    if txt is None or txt == "max":
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def read_kv_file(path: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    txt = read_text_opt(path)
    if not txt:
        return out
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def get_self_cgroup_dir() -> Path:
    """Resolve cgroup v2 directory path for the current process."""
    cgroup_raw = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    rel = ""
    for line in cgroup_raw.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            rel = parts[2].lstrip("/")
            break
    if not rel:
        # Fallback to last line
        lines = [l.strip() for l in cgroup_raw.splitlines() if l.strip()]
        if lines:
            rel = lines[-1].split(":", 2)[-1].lstrip("/")
    return Path("/sys/fs/cgroup") / rel


def read_diskstats(dev_name: str) -> Optional[Dict[str, int]]:
    """Read /proc/diskstats for a given block device (sectors are 512 bytes)."""
    try:
        txt = Path("/proc/diskstats").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in txt.splitlines():
        cols = line.split()
        if len(cols) >= 14 and cols[2] == dev_name:
            return {
                "reads_completed": int(cols[3]),
                "reads_merged": int(cols[4]),
                "sectors_read": int(cols[5]),
                "read_time_ms": int(cols[6]),
                "writes_completed": int(cols[7]),
                "writes_merged": int(cols[8]),
                "sectors_written": int(cols[9]),
                "write_time_ms": int(cols[10]),
                "bytes_read": int(cols[5]) * SECTOR_BYTES,
                "bytes_written": int(cols[9]) * SECTOR_BYTES,
            }
    return None


def read_cgroup_child_rss_bytes(cg_dir: Path, exclude_pids: set[int]) -> Tuple[int, int]:
    """Sum VmRSS across all processes in cgroup.procs excluding shim PIDs."""
    procs_txt = read_text_opt(cg_dir / "cgroup.procs")
    if not procs_txt:
        return 0, 0
    total_rss = 0
    proc_count = 0
    for line in procs_txt.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid = int(line)
        except ValueError:
            continue
        if pid in exclude_pids:
            continue
        status_txt = read_text_opt(Path(f"/proc/{pid}/status"))
        if not status_txt:
            continue
        proc_count += 1
        for sline in status_txt.splitlines():
            if sline.startswith("VmRSS:"):
                parts = sline.split()
                if len(parts) >= 2:
                    try:
                        total_rss += int(parts[1]) * 1024
                    except ValueError:
                        pass
                break
    return total_rss, proc_count


def snapshot_metrics(
    cg_dir: Path,
    disk_dev: str,
    disk_base: Optional[Dict[str, int]],
    t0: float,
    exclude_pids: set[int],
) -> Dict[str, Any]:
    now = time.monotonic()
    mem_cur = read_int_opt(cg_dir / "memory.current")
    mem_peak = read_int_opt(cg_dir / "memory.peak")
    swap_cur = read_int_opt(cg_dir / "memory.swap.current")
    swap_peak = read_int_opt(cg_dir / "memory.swap.peak")
    mstat = read_kv_file(cg_dir / "memory.stat")
    events = read_kv_file(cg_dir / "memory.events")
    child_rss, child_procs = read_cgroup_child_rss_bytes(cg_dir, exclude_pids)

    disk_now = read_diskstats(disk_dev)
    disk_read_delta = None
    disk_write_delta = None
    disk_reads_delta = None
    if disk_now is not None and disk_base is not None:
        disk_read_delta = disk_now["bytes_read"] - disk_base["bytes_read"]
        disk_write_delta = disk_now["bytes_written"] - disk_base["bytes_written"]
        disk_reads_delta = disk_now["reads_completed"] - disk_base["reads_completed"]

    return {
        "t_sec": round(now - t0, 4),
        "memory_current_bytes": mem_cur,
        "memory_peak_bytes": mem_peak,
        "memory_swap_current_bytes": swap_cur,
        "memory_swap_peak_bytes": swap_peak,
        "anon_bytes": mstat.get("anon"),
        "file_bytes": mstat.get("file"),
        "slab_bytes": mstat.get("slab"),
        "slab_reclaimable_bytes": mstat.get("slab_reclaimable"),
        "slab_unreclaimable_bytes": mstat.get("slab_unreclaimable"),
        "kernel_stack_bytes": mstat.get("kernel_stack"),
        "pgfault": mstat.get("pgfault"),
        "pgmajfault": mstat.get("pgmajfault"),
        "child_rss_bytes": child_rss,
        "child_proc_count": child_procs,
        "disk_read_bytes_delta": disk_read_delta,
        "disk_write_bytes_delta": disk_write_delta,
        "disk_reads_completed_delta": disk_reads_delta,
        "memory_events": events,
    }


def print_summary_table(report: Dict[str, Any]) -> None:
    s = report["summary"]
    cg = report["cgroup"]
    disk = report["diskstats"]

    lines = [
        "",
        "=" * 78,
        "  RUN_CAPPED TELEMETRY SUMMARY (cgroup v2 + /proc/diskstats)",
        "=" * 78,
        f"  Command         : {' '.join(report['command'])}",
        f"  Cgroup Scope    : {cg['path']}",
        f"  MemoryMax       : {fmt_bytes(cg['memory_max_bytes'])}  (SwapMax={cg['memory_swap_max_bytes']})",
        f"  Caches Dropped  : {report['caches_dropped_before_run']}",
        f"  Exit Code       : {report['exit_code']}  (OOM killed: {s['oom_killed']})",
        f"  Elapsed Time    : {s['elapsed_sec']:.3f} s  ({len(report['samples'])} samples @ {report['sample_interval_sec']}s)",
        "-" * 78,
        f"  cgroup memory.peak  : {fmt_bytes(s['cgroup_memory_peak_bytes'])}",
        f"  peak child RSS      : {fmt_bytes(s['peak_child_rss_bytes'])}",
        f"  peak anon (stat)    : {fmt_bytes(s['peak_anon_bytes'])}   (final: {fmt_bytes(s['final_anon_bytes'])})",
        f"  peak file (stat)    : {fmt_bytes(s['peak_file_bytes'])}   (final: {fmt_bytes(s['final_file_bytes'])})",
        f"  peak slab (stat)    : {fmt_bytes(s['peak_slab_bytes'])}   (final: {fmt_bytes(s['final_slab_bytes'])})",
        f"  major page faults   : {s['delta_pgmajfault']}   (minor+major: {s['delta_pgfault']})",
        "-" * 78,
        f"  disk ({disk['device']}) read    : {fmt_bytes(disk['read_bytes_delta'])}  ({disk['reads_completed_delta']} reads, avg {disk['avg_read_mb_s']:.2f} MB/s)",
        f"  disk ({disk['device']}) write   : {fmt_bytes(disk['write_bytes_delta'])}",
        "=" * 78,
        "",
    ]
    print("\n".join(lines), flush=True)


def run_internal_shim(config_path: str) -> int:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cmd: List[str] = cfg["command"]
    cwd: str = cfg["cwd"]
    env: Dict[str, str] = cfg["env"]
    disk_dev: str = cfg["disk_dev"]
    sample_interval: float = cfg["sample_interval"]
    json_out: Optional[str] = cfg.get("json_out")
    partial_out: str = cfg["partial_out"]
    quiet: bool = cfg.get("quiet", False)
    caches_dropped: bool = cfg.get("caches_dropped", False)
    mem_limit_arg: str = cfg["mem_limit"]
    swap_max_arg: str = cfg["swap_max"]
    keep_samples: bool = cfg.get("keep_samples", True)

    os.chdir(cwd)
    cg_dir = get_self_cgroup_dir()
    exclude_pids = {os.getpid()}

    mem_max_bytes = read_int_opt(cg_dir / "memory.max")
    swap_max_bytes = read_int_opt(cg_dir / "memory.swap.max")
    if swap_max_bytes is None:
        raw_swap = read_text_opt(cg_dir / "memory.swap.max")
        if raw_swap == "0":
            swap_max_bytes = 0

    disk_base = read_diskstats(disk_dev)
    stat_base = read_kv_file(cg_dir / "memory.stat")
    t0 = time.monotonic()
    wall_start = time.time()

    def set_child_oom_adj() -> None:
        # Slightly raise child oom_score_adj so kernel OOM-kills workload before shim.
        try:
            Path("/proc/self/oom_score_adj").write_text("50", encoding="utf-8")
        except OSError:
            pass

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        preexec_fn=set_child_oom_adj,
    )

    def forward_sig(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            try:
                proc.send_signal(signum)
            except OSError:
                pass

    signal.signal(signal.SIGTERM, forward_sig)
    signal.signal(signal.SIGINT, forward_sig)

    samples: List[Dict[str, Any]] = []
    # Initial sample immediately after launch
    samples.append(snapshot_metrics(cg_dir, disk_dev, disk_base, t0, exclude_pids))

    exit_code: int
    while True:
        try:
            exit_code = proc.wait(timeout=sample_interval)
            break
        except subprocess.TimeoutExpired:
            samples.append(snapshot_metrics(cg_dir, disk_dev, disk_base, t0, exclude_pids))

    # Critical: capture final cgroup v2 stats BEFORE exiting the transient scope!
    final_snap = snapshot_metrics(cg_dir, disk_dev, disk_base, t0, exclude_pids)
    samples.append(final_snap)
    elapsed = max(time.monotonic() - t0, 1e-6)
    wall_end = time.time()

    def max_field(key: str) -> Optional[int]:
        vals = [s[key] for s in samples if s.get(key) is not None]
        return max(vals) if vals else None

    peak_mem = final_snap["memory_peak_bytes"]
    if peak_mem is None:
        peak_mem = max_field("memory_current_bytes")

    disk_read_delta = final_snap["disk_read_bytes_delta"] or 0
    disk_write_delta = final_snap["disk_write_bytes_delta"] or 0
    disk_reads_delta = final_snap["disk_reads_completed_delta"] or 0

    events = final_snap["memory_events"] or {}
    oom_killed = (events.get("oom_kill", 0) > 0) or (
        exit_code in (-9, 137) and events.get("oom", 0) > 0
    )

    pgfault_delta = None
    if final_snap["pgfault"] is not None and "pgfault" in stat_base:
        pgfault_delta = final_snap["pgfault"] - stat_base["pgfault"]
    pgmajfault_delta = None
    if final_snap["pgmajfault"] is not None and "pgmajfault" in stat_base:
        pgmajfault_delta = final_snap["pgmajfault"] - stat_base["pgmajfault"]

    report: Dict[str, Any] = {
        "schema_version": 1,
        "command": cmd,
        "cwd": cwd,
        "wall_start_epoch": wall_start,
        "wall_end_epoch": wall_end,
        "exit_code": exit_code,
        "sample_interval_sec": sample_interval,
        "caches_dropped_before_run": caches_dropped,
        "cgroup": {
            "path": str(cg_dir),
            "mem_limit_arg": mem_limit_arg,
            "swap_max_arg": swap_max_arg,
            "memory_max_bytes": mem_max_bytes,
            "memory_swap_max_bytes": swap_max_bytes,
            "strictly_under_9gb": (mem_max_bytes is not None and mem_max_bytes < NINE_GB_BYTES),
        },
        "diskstats": {
            "device": disk_dev,
            "sector_bytes": SECTOR_BYTES,
            "baseline": disk_base,
            "read_bytes_delta": disk_read_delta,
            "write_bytes_delta": disk_write_delta,
            "reads_completed_delta": disk_reads_delta,
            "avg_read_mb_s": round((disk_read_delta / 1e6) / elapsed, 3),
        },
        "summary": {
            "elapsed_sec": round(elapsed, 4),
            "oom_killed": oom_killed,
            "cgroup_memory_peak_bytes": peak_mem,
            "cgroup_memory_peak_mib": round(peak_mem / (1024**2), 2) if peak_mem is not None else None,
            "cgroup_memory_peak_gb": round(peak_mem / 1e9, 4) if peak_mem is not None else None,
            "peak_child_rss_bytes": max_field("child_rss_bytes"),
            "peak_anon_bytes": max_field("anon_bytes"),
            "peak_file_bytes": max_field("file_bytes"),
            "peak_slab_bytes": max_field("slab_bytes"),
            "final_memory_current_bytes": final_snap["memory_current_bytes"],
            "final_anon_bytes": final_snap["anon_bytes"],
            "final_file_bytes": final_snap["file_bytes"],
            "final_slab_bytes": final_snap["slab_bytes"],
            "delta_pgfault": pgfault_delta,
            "delta_pgmajfault": pgmajfault_delta,
            "memory_events": events,
        },
        "samples": samples if keep_samples else [],
    }

    payload = json.dumps(report, indent=2)
    Path(partial_out).write_text(payload, encoding="utf-8")
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")

    if not quiet:
        print_summary_table(report)

    return 137 if exit_code == -9 else (128 + abs(exit_code) if exit_code < 0 else exit_code)


def drop_page_caches() -> bool:
    res = subprocess.run(
        ["sudo", "-n", "sh", "-c", "sync && echo 3 > /proc/sys/vm/drop_caches"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(
            f"[run_capped] WARNING: drop_caches failed (rc={res.returncode}): {res.stderr.strip()}",
            file=sys.stderr,
        )
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a command inside a strict systemd-run cgroup v2 memory cap with telemetry."
    )
    parser.add_argument(
        "--mem-limit",
        default=DEFAULT_MEM_LIMIT,
        help=f"systemd MemoryMax limit (default: {DEFAULT_MEM_LIMIT} = 8.91 GB / 8.30 GiB < 9 GB)",
    )
    parser.add_argument(
        "--swap-max",
        default=DEFAULT_SWAP_MAX,
        help=f"systemd MemorySwapMax limit (default: {DEFAULT_SWAP_MAX})",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=DEFAULT_SAMPLE_INTERVAL,
        help=f"Telemetry sampling interval in seconds (default: {DEFAULT_SAMPLE_INTERVAL})",
    )
    parser.add_argument(
        "--disk-dev",
        default=DEFAULT_DISK_DEV,
        help=f"Block device in /proc/diskstats to audit (default: {DEFAULT_DISK_DEV})",
    )
    parser.add_argument(
        "--drop-caches",
        action="store_true",
        help="Run 'sync && echo 3 > /proc/sys/vm/drop_caches' via sudo -n before launching.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Path to write JSON telemetry report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary table output (still writes --json-out).",
    )
    parser.add_argument(
        "--no-samples",
        action="store_true",
        help="Omit time-series samples array from JSON output (keep summary only).",
    )
    parser.add_argument(
        "--_internal-shim",
        dest="internal_shim",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute inside the capped scope (prefix with --).",
    )

    args = parser.parse_args()

    if args.internal_shim:
        return run_internal_shim(args.internal_shim)

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("No command provided. Usage: run_capped.py [options] -- <command...>")

    parsed_bytes = parse_size_bytes(args.mem_limit)
    if parsed_bytes is not None and parsed_bytes >= NINE_GB_BYTES:
        print(
            f"[run_capped] WARNING: --mem-limit {args.mem_limit} ({parsed_bytes / 1e9:.3f} GB) >= 9.0 GB!",
            file=sys.stderr,
        )

    caches_dropped = False
    if args.drop_caches:
        caches_dropped = drop_page_caches()

    with tempfile.TemporaryDirectory(prefix="run_capped_") as tmpdir:
        cfg_path = Path(tmpdir) / "config.json"
        partial_out = Path(tmpdir) / "result.json"
        json_out_abs = str(Path(args.json_out).resolve()) if args.json_out else None

        cfg = {
            "command": cmd,
            "cwd": os.getcwd(),
            "env": dict(os.environ),
            "disk_dev": args.disk_dev,
            "sample_interval": args.sample_interval,
            "json_out": json_out_abs,
            "partial_out": str(partial_out),
            "quiet": args.quiet,
            "caches_dropped": caches_dropped,
            "mem_limit": args.mem_limit,
            "swap_max": args.swap_max,
            "keep_samples": not args.no_samples,
        }
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        uid = os.getuid()
        gid = os.getgid()
        systemd_cmd = [
            "sudo",
            "-n",
            "systemd-run",
            "--scope",
            "--quiet",
            f"--uid={uid}",
            f"--gid={gid}",
            f"-p",
            f"MemoryMax={args.mem_limit}",
            f"-p",
            f"MemorySwapMax={args.swap_max}",
            "-p",
            "MemoryAccounting=yes",
            "--",
            sys.executable,
            os.path.abspath(__file__),
            "--_internal-shim",
            str(cfg_path),
        ]

        res = subprocess.run(systemd_cmd)
        if not partial_out.exists():
            print(
                f"[run_capped] ERROR: Scope terminated abnormally before telemetry flush (exit={res.returncode}).",
                file=sys.stderr,
            )
        return res.returncode


if __name__ == "__main__":
    sys.exit(main())
