#!/usr/bin/env python3
"""
bispec-host.py - Turnkey < 9 GB Laptop Hosting & CLI Launcher for BiSPEC-MoE.

Launches >= 40B MoE models split into `trunk.gguf` + `experts.cabp` across
`llama-server` (OpenAI-compatible HTTP API + Web Chat UI), `llama-cli`
(interactive chat), `llama-speculative` (speculative decoding CLI), or
`llama-bench` (throughput benchmark), while auto-sizing `BISPEC_CACHE_MIB` to stay
strictly inside the target RAM budget (< 9 GB by default).

Pure Python 3.12 stdlib only.
"""

from __future__ import annotations

import argparse
import os
import shlex
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BIN_DIR = SCRIPT_DIR / "llama.cpp" / "build" / "bin"

GB_BYTES = 1_000_000_000
MIB_BYTES = 1024 * 1024
GIB_BYTES = 1024 * 1024 * 1024

DEFAULT_RAM_BUDGET_GB = 8.5
DEFAULT_WORKING_BUFFERS_GB = 0.75
DEFAULT_OS_HEADROOM_MINIMAL_GB = 0.8
DEFAULT_OS_HEADROOM_DESKTOP_GB = 2.0

KV_BYTES_PER_ELEM: Dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

PRESET_ENVS: Dict[str, Dict[str, str]] = {
    "exact": {
        "BISPEC_MODE": "exact4",
        "BISPEC_BASE_RATIO": "0.556",
        "BISPEC_MISSSTOP": "1",
        "BISPEC_PREFETCH": "0",
    },
    "bitaudit": {
        "BISPEC_MODE": "bitaudit",
        "BISPEC_AVG_BITS": "2.5",
        "BISPEC_AUDIT_MARGIN": "1.2",
        "BISPEC_BASE_RATIO": "0.620",
        "BISPEC_MISSSTOP": "1",
        "BISPEC_PREFETCH": "0",
    },
    "bispec2": {
        "BISPEC_MODE": "bispec2",
        "BISPEC_BASE_RATIO": "0.600",
        "BISPEC_MISSSTOP": "1",
        "BISPEC_PREFETCH": "0",
    },
    "adaptive": {
        "BISPEC_MODE": "adaptive",
        "BISPEC_AVG_BITS": "2.5",
        "BISPEC_BASE_RATIO": "0.720",
        "BISPEC_MISSSTOP": "1",
        "BISPEC_PREFETCH": "0",
    },
}

PRESET_DESCRIPTIONS: Dict[str, str] = {
    "exact": "100% full 4-bit exact (no adaptive bitplane drop)",
    "bitaudit": "Margin-certified near-lossless adaptive (recommended for max TPS)",
    "bispec2": "2-stage bitplane-split exact verification",
    "adaptive": "Survival-weighted adaptive bitplane allocation",
}


@dataclass
class GgufMeta:
    arch: str = "unknown"
    n_layer: int = 0
    n_embd: int = 0
    n_head: int = 0
    n_head_kv: int = 0
    head_dim_k: int = 0
    head_dim_v: int = 0
    full_attn_interval: int = 0
    ssm_d_inner: int = 0
    ssm_d_state: int = 0
    ssm_d_conv: int = 0
    ssm_n_group: int = 0
    ssm_dt_rank: int = 0
    n_expert: int = 0
    nextn_predict_layers: int = 0
    parsed: bool = False


@dataclass
class CabpMeta:
    n_layer: int = 0
    n_expert: int = 0
    n_embd: int = 0
    n_ff: int = 0
    total_file_bytes: int = 0
    parsed: bool = False


def read_gguf_metadata(path: Path) -> GgufMeta:
    """Read scalar KV metadata from a GGUF file header using pure stdlib."""
    meta = GgufMeta()
    if not path.is_file():
        return meta
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                return meta
            version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3) or n_kv > 100_000:
                return meta

            scalar_fmts = {
                0: "B",
                1: "b",
                2: "H",
                3: "h",
                4: "I",
                5: "i",
                6: "f",
                7: "?",
                10: "Q",
                11: "q",
                12: "d",
            }

            def read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > 16 * 1024 * 1024:
                    raise ValueError("GGUF string too long")
                return f.read(n).decode("utf-8", errors="replace")

            def read_val(vtype: int) -> Any:
                if vtype in scalar_fmts:
                    fmt = "<" + scalar_fmts[vtype]
                    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if vtype == 8:
                    return read_str()
                if vtype == 9:
                    etype, cnt = struct.unpack("<IQ", f.read(12))
                    if etype in scalar_fmts:
                        sz = struct.calcsize("<" + scalar_fmts[etype])
                        f.seek(sz * cnt, os.SEEK_CUR)
                    else:
                        for _ in range(cnt):
                            read_val(etype)
                    return None
                raise ValueError(f"Unknown GGUF type {vtype}")

            kv: Dict[str, Any] = {}
            for _ in range(n_kv):
                key = read_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                val = read_val(vtype)
                if val is not None:
                    kv[key] = val

        arch = str(kv.get("general.architecture", "unknown"))
        meta.arch = arch
        meta.n_layer = int(kv.get(f"{arch}.block_count", 0) or 0)
        meta.n_embd = int(kv.get(f"{arch}.embedding_length", 0) or 0)
        meta.n_head = int(kv.get(f"{arch}.attention.head_count", 0) or 0)
        meta.n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", meta.n_head) or 0)
        default_hd = (meta.n_embd // meta.n_head) if (meta.n_embd > 0 and meta.n_head > 0) else 128
        meta.head_dim_k = int(kv.get(f"{arch}.attention.key_length", default_hd) or default_hd)
        meta.head_dim_v = int(kv.get(f"{arch}.attention.value_length", meta.head_dim_k) or meta.head_dim_k)
        meta.full_attn_interval = int(kv.get(f"{arch}.full_attention_interval", 0) or 0)
        meta.ssm_d_inner = int(kv.get(f"{arch}.ssm.inner_size", 0) or 0)
        meta.ssm_d_state = int(kv.get(f"{arch}.ssm.state_size", 0) or 0)
        meta.ssm_d_conv = int(kv.get(f"{arch}.ssm.conv_kernel", 0) or 0)
        meta.ssm_n_group = int(kv.get(f"{arch}.ssm.group_count", 0) or 0)
        meta.ssm_dt_rank = int(kv.get(f"{arch}.ssm.time_step_rank", 0) or 0)
        meta.n_expert = int(kv.get(f"{arch}.expert_count", 0) or 0)
        meta.nextn_predict_layers = int(kv.get(f"{arch}.nextn_predict_layers", 0) or 0)
        meta.parsed = True
    except (OSError, struct.error, ValueError):
        pass
    return meta


def read_cabp_metadata(path: Path) -> CabpMeta:
    """Read CABP0001 4 KiB header dimensions."""
    meta = CabpMeta()
    if not path.is_file():
        return meta
    try:
        with path.open("rb") as f:
            hdr = f.read(128)
        if len(hdr) < 128 or hdr[:8] != b"CABP0001":
            return meta
        _ver, _flags, n_layer, n_expert, n_embd, n_ff, _gs, _res0 = struct.unpack("<8I", hdr[8:40])
        total_file_bytes = struct.unpack("<Q", hdr[120:128])[0]
        meta.n_layer = n_layer
        meta.n_expert = n_expert
        meta.n_embd = n_embd
        meta.n_ff = n_ff
        meta.total_file_bytes = total_file_bytes
        meta.parsed = True
    except (OSError, struct.error):
        pass
    return meta


def detect_default_os_headroom() -> Tuple[float, str]:
    """Return default OS headroom in GB (0.8 minimal Linux vs 2.0 desktop laptop)."""
    if sys.platform == "darwin":
        return DEFAULT_OS_HEADROOM_DESKTOP_GB, "auto: macOS desktop"
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_CURRENT_DESKTOP"):
        return DEFAULT_OS_HEADROOM_DESKTOP_GB, "auto: desktop Linux (GUI session detected)"
    return DEFAULT_OS_HEADROOM_MINIMAL_GB, "auto: minimal/headless Linux"


def estimate_kv_recurrent_bytes(
    gguf: GgufMeta,
    cabp: CabpMeta,
    ctx_size: int,
    n_parallel: int,
    cache_type_k: str,
    cache_type_v: str,
) -> Tuple[int, str]:
    """Estimate KV cache + recurrent/SSM state bytes for the target model."""
    bpe_k = KV_BYTES_PER_ELEM.get(cache_type_k, 2.0)
    bpe_v = KV_BYTES_PER_ELEM.get(cache_type_v, 2.0)
    slots = max(1, n_parallel)
    ctx = max(256, ctx_size)

    if gguf.parsed and gguf.n_layer > 0:
        n_layer = gguf.n_layer
        n_head_kv = gguf.n_head_kv if gguf.n_head_kv > 0 else 8
        hd_k = gguf.head_dim_k if gguf.head_dim_k > 0 else 128
        hd_v = gguf.head_dim_v if gguf.head_dim_v > 0 else hd_k

        if gguf.full_attn_interval > 1 or gguf.ssm_d_state > 0:
            interval = gguf.full_attn_interval if gguf.full_attn_interval > 1 else 4
            n_attn = max(1, n_layer // interval)
            n_recr = max(0, n_layer - n_attn)
            kv_bytes = int(n_attn * ctx * slots * n_head_kv * (hd_k * bpe_k + hd_v * bpe_v))

            # Hybrid linear-attention / GatedDeltaNet / Mamba recurrent state (FP32)
            d_state = gguf.ssm_d_state if gguf.ssm_d_state > 0 else 128
            d_conv = max(2, gguf.ssm_d_conv if gguf.ssm_d_conv > 0 else 4)
            d_inner = gguf.ssm_d_inner if gguf.ssm_d_inner > 0 else max(2048, gguf.n_embd * 2)
            n_group = gguf.ssm_n_group if gguf.ssm_n_group > 0 else 16
            dt_rank = gguf.ssm_dt_rank if gguf.ssm_dt_rank > 0 else 32
            n_conv_ch = 2 * n_group * d_state + d_inner
            conv_bytes = (d_conv - 1) * n_conv_ch * 4
            # DeltaNet / linear attn state matrix: dt_rank * d_state * d_state (or d_inner * d_state)
            s_bytes = max(dt_rank * d_state * d_state, d_inner * d_state) * 4
            recr_bytes = n_recr * slots * (conv_bytes + s_bytes)
            total = kv_bytes + recr_bytes
            note = (
                f"from GGUF ({gguf.arch}: {n_attn} attn + {n_recr} recurrent layers, "
                f"ctx={ctx}, kv={cache_type_k}/{cache_type_v})"
            )
            return total, note

        kv_bytes = int(n_layer * ctx * slots * n_head_kv * (hd_k * bpe_k + hd_v * bpe_v))
        note = (
            f"from GGUF ({gguf.arch}: {n_layer} attn layers, {n_head_kv} KV heads, "
            f"ctx={ctx}, kv={cache_type_k}/{cache_type_v})"
        )
        return kv_bytes, note

    # Fallback estimate when trunk.gguf doesn't exist yet (e.g. planning --dry-run)
    n_layer_est = cabp.n_layer if cabp.parsed and cabp.n_layer > 0 else 48
    # Assume typical GQA-8/hybrid ~128 KiB per token across layers at f16, scaled by ctx & types
    per_tok_bytes = n_layer_est * 2 * 1024 * ((bpe_k + bpe_v) / 4.0)
    kv_est = int(ctx * slots * per_tok_bytes)
    return kv_est, f"estimated fallback ({n_layer_est}L, ctx={ctx}, kv={cache_type_k}/{cache_type_v})"


def estimate_draft_bytes(
    draft_path: Optional[Path],
    draft_size_gb: Optional[float],
    ctx_size: int,
    n_parallel: int,
) -> Tuple[int, str]:
    """Estimate RAM needed for optional draft model weights + draft KV cache."""
    if draft_path is None and draft_size_gb is None:
        return 0, "none"

    if draft_path is not None and draft_path.is_file():
        w_bytes = draft_path.stat().st_size
        d_meta = read_gguf_metadata(draft_path)
        if d_meta.parsed and d_meta.n_layer > 0:
            n_kv = d_meta.n_head_kv or 8
            hd = d_meta.head_dim_k or 128
            kv_bytes = d_meta.n_layer * max(256, ctx_size) * max(1, n_parallel) * n_kv * (hd * 2 + (d_meta.head_dim_v or hd) * 2)
        else:
            kv_bytes = 64 * MIB_BYTES
        total = w_bytes + kv_bytes
        return total, f"weights {w_bytes / MIB_BYTES:.1f} MiB + draft KV {kv_bytes / MIB_BYTES:.1f} MiB"

    if draft_size_gb is not None:
        w_bytes = int(draft_size_gb * GB_BYTES)
        kv_bytes = 64 * MIB_BYTES
        return w_bytes + kv_bytes, f"override {draft_size_gb:.2f} GB + 64 MiB draft KV"

    # Dry-run fallback when draft file path isn't present on disk yet
    w_bytes = int(0.40 * GB_BYTES)
    kv_bytes = 64 * MIB_BYTES
    return w_bytes + kv_bytes, "estimated fallback (~0.40 GB weights + 64 MiB KV)"


def fmt_mem(num_bytes: int) -> str:
    sign = "-" if num_bytes < 0 else ""
    b = abs(num_bytes)
    return f"{sign}{b / MIB_BYTES:8.1f} MiB ({sign}{b / GB_BYTES:.3f} GB / {sign}{b / GIB_BYTES:.3f} GiB)"


def build_command_and_env(
    args: argparse.Namespace,
    cache_mib: int,
    gguf_meta: Optional[GgufMeta] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build exact binary command list and BISPEC_* environment variables."""
    bin_dir = Path(args.bin_dir)
    sub = args.subcommand
    if gguf_meta is None:
        gguf_meta = read_gguf_metadata(args.trunk)
    use_mtp = (
        args.draft_model is None
        and not getattr(args, "no_mtp", False)
        and gguf_meta.nextn_predict_layers > 0
    )

    if sub == "serve":
        binary = bin_dir / "llama-server"
        cmd: List[str] = [
            str(binary),
            "-m", str(args.trunk),
            "--host", str(args.host),
            "--port", str(args.port),
            "-c", str(args.ctx_size),
            "-t", str(args.threads),
            "-ngl", "0",
            "-lm", str(args.load_mode),
            "--fit", "off",
            "--cache-type-k", str(args.cache_type_k),
            "--cache-type-v", str(args.cache_type_v),
            "--cache-ram", str(args.cache_ram),
            "-np", str(args.parallel),
            "--metrics",
        ]
        if args.draft_model:
            cmd.extend([
                "--spec-type", "draft-simple",
                "--spec-draft-model", str(args.draft_model),
                "--spec-draft-n-max", str(args.draft_n_max),
                "--spec-draft-ngl", "0",
            ])
            if args.draft_n_min > 0:
                cmd.extend(["--spec-draft-n-min", str(args.draft_n_min)])
            if args.draft_threads is not None:
                cmd.extend(["--spec-draft-threads", str(args.draft_threads)])
        elif use_mtp:
            cmd.extend([
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(args.draft_n_max),
            ])
            if args.draft_n_min > 0:
                cmd.extend(["--spec-draft-n-min", str(args.draft_n_min)])
        if args.no_warmup:
            cmd.append("--no-warmup")

    elif sub == "chat":
        binary = bin_dir / "llama-cli"
        cmd = [
            str(binary),
            "-m", str(args.trunk),
            "-c", str(args.ctx_size),
            "-t", str(args.threads),
            "-ngl", "0",
            "-lm", str(args.load_mode),
            "--fit", "off",
            "--cache-type-k", str(args.cache_type_k),
            "--cache-type-v", str(args.cache_type_v),
        ]
        if args.draft_model:
            cmd.extend([
                "--spec-type", "draft-simple",
                "--spec-draft-model", str(args.draft_model),
                "--spec-draft-n-max", str(args.draft_n_max),
                "--spec-draft-ngl", "0",
            ])
            if args.draft_n_min > 0:
                cmd.extend(["--spec-draft-n-min", str(args.draft_n_min)])
        elif use_mtp:
            cmd.extend([
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(args.draft_n_max),
            ])
            if args.draft_n_min > 0:
                cmd.extend(["--spec-draft-n-min", str(args.draft_n_min)])
        if args.system_prompt:
            cmd.extend(["-sys", str(args.system_prompt)])
        if args.prompt:
            cmd.extend(["-p", str(args.prompt)])
        if args.n_predict is not None:
            cmd.extend(["-n", str(args.n_predict)])

    elif sub == "spec":
        if not args.draft_model:
            raise ValueError("--subcommand spec requires --draft-model <draft.gguf>")
        binary = bin_dir / "llama-speculative"
        cmd = [
            str(binary),
            "-m", str(args.trunk),
            "--spec-type", "draft-simple",
            "--spec-draft-model", str(args.draft_model),
            "--spec-draft-n-max", str(args.draft_n_max),
            "--spec-draft-ngl", "0",
            "-c", str(args.ctx_size),
            "-t", str(args.threads),
            "-ngl", "0",
            "-lm", str(args.load_mode),
            "--fit", "off",
            "--cache-type-k", str(args.cache_type_k),
            "--cache-type-v", str(args.cache_type_v),
            "-n", str(args.n_predict if args.n_predict is not None else 256),
        ]
        if args.draft_n_min > 0:
            cmd.extend(["--spec-draft-n-min", str(args.draft_n_min)])
        if args.draft_threads is not None:
            cmd.extend(["--spec-draft-threads", str(args.draft_threads)])
        if args.prompt:
            cmd.extend(["-p", str(args.prompt)])

    elif sub == "bench":
        binary = bin_dir / "llama-bench"
        cmd = [
            str(binary),
            "-m", str(args.trunk),
            "-t", str(args.threads),
            "-ngl", "0",
            "-lm", str(args.load_mode),
            "-ctk", str(args.cache_type_k),
            "-ctv", str(args.cache_type_v),
            "-p", str(args.bench_prompt_len),
            "-n", str(args.n_predict if args.n_predict is not None else 128),
            "-r", str(args.bench_reps),
            "-o", "md",
        ]
    else:
        raise ValueError(f"Unsupported subcommand: {sub}")

    if args.extra_args:
        cmd.extend(shlex.split(args.extra_args))

    # Build BISPEC environment variables
    bispec_env: Dict[str, str] = {
        "BISPEC_CABP": str(args.cabp),
        "BISPEC_CACHE_MIB": str(cache_mib),
    }
    bispec_env.update(PRESET_ENVS[args.preset])

    if args.avg_bits is not None:
        bispec_env["BISPEC_AVG_BITS"] = f"{args.avg_bits:.2f}"
    if args.audit_margin is not None:
        bispec_env["BISPEC_AUDIT_MARGIN"] = f"{args.audit_margin:.2f}"
    if args.base_ratio is not None:
        bispec_env["BISPEC_BASE_RATIO"] = f"{args.base_ratio:.3f}"
    if args.prefetch is not None:
        bispec_env["BISPEC_PREFETCH"] = "1" if args.prefetch else "0"
    if args.missstop is not None:
        bispec_env["BISPEC_MISSSTOP"] = "1" if args.missstop else "0"
    if args.stats_json:
        bispec_env["BISPEC_STATS_JSON"] = str(args.stats_json)

    return cmd, bispec_env


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Allow optional leading positional subcommand (e.g. `bispec-host.py serve ...`)
    # in addition to `--subcommand serve`.
    positional_sub: Optional[str] = None
    if raw_argv and raw_argv[0] in ("serve", "bench", "chat", "spec") and "--subcommand" not in raw_argv:
        positional_sub = raw_argv.pop(0)

    parser = argparse.ArgumentParser(
        prog="bispec-host.py",
        description=(
            "Turnkey < 9 GB laptop launcher for >= 40B MoE models (trunk.gguf + experts.cabp). "
            "Auto-computes a safe BISPEC_CACHE_MIB from RAM budget, OS headroom, trunk, KV/recurrent state, "
            "drafter, and working buffers."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Presets:\n"
            "  exact     : BISPEC_MODE=exact4, BISPEC_BASE_RATIO=0.556, BISPEC_MISSSTOP=1, BISPEC_PREFETCH=0\n"
            "  bitaudit  : BISPEC_MODE=bitaudit, BISPEC_AVG_BITS=2.5, BISPEC_AUDIT_MARGIN=1.2, BISPEC_BASE_RATIO=0.620, BISPEC_MISSSTOP=1, BISPEC_PREFETCH=0 (recommended)\n"
            "  bispec2   : BISPEC_MODE=bispec2, BISPEC_BASE_RATIO=0.600, BISPEC_MISSSTOP=1, BISPEC_PREFETCH=0\n"
            "  adaptive  : BISPEC_MODE=adaptive, BISPEC_AVG_BITS=2.5, BISPEC_BASE_RATIO=0.720, BISPEC_MISSSTOP=1, BISPEC_PREFETCH=0\n"
        ),
    )
    parser.add_argument(
        "--subcommand",
        choices=["serve", "bench", "chat", "spec"],
        default=positional_sub or "serve",
        help="Target mode: serve (llama-server), bench (llama-bench), chat (llama-cli), spec (llama-speculative). Default: serve",
    )
    parser.add_argument("--trunk", "-m", "--model", required=True, type=Path, help="Path to stripped trunk.gguf")
    parser.add_argument("--cabp", required=True, type=Path, help="Path to experts.cabp archive")
    parser.add_argument("--draft-model", "-md", type=Path, default=None, help="Optional draft GGUF model for speculative decoding")

    parser.add_argument(
        "--preset",
        choices=list(PRESET_ENVS.keys()),
        default="bitaudit",
        help="BiSPEC accuracy/speed preset (default: bitaudit)",
    )
    parser.add_argument("--ram-budget-gb", type=float, default=DEFAULT_RAM_BUDGET_GB, help="Strict total RAM budget in GB (default: 8.5)")
    parser.add_argument(
        "--os-headroom-gb",
        type=float,
        default=None,
        help="OS headroom in GB (default: 0.8 on minimal Linux, 2.0 on desktop laptop)",
    )
    parser.add_argument(
        "--laptop-profile",
        choices=["auto", "minimal", "desktop"],
        default="auto",
        help="OS headroom profile when --os-headroom-gb is omitted (default: auto)",
    )
    parser.add_argument(
        "--working-buffers-gb",
        type=float,
        default=DEFAULT_WORKING_BUFFERS_GB,
        help="CPU repack/scratch/activation/io_uring working buffers in GB (default: 0.75)",
    )
    parser.add_argument("--ctx-size", "-c", type=int, default=4096, help="Context length (default: 4096)")
    parser.add_argument("--parallel", "-np", type=int, default=1, help="Parallel server slots (default: 1)")
    parser.add_argument("--cache-type-k", default="f16", choices=sorted(KV_BYTES_PER_ELEM.keys()), help="KV K type (default: f16)")
    parser.add_argument("--cache-type-v", default="f16", choices=sorted(KV_BYTES_PER_ELEM.keys()), help="KV V type (default: f16)")
    parser.add_argument("--cache-mib", type=int, default=None, help="Override auto-calculated BISPEC_CACHE_MIB")
    parser.add_argument(
        "--cache-ram",
        "-cram",
        type=int,
        default=0,
        help="Prompt cache RAM limit in MiB passed to llama-server via --cache-ram (default: 0, disabled to prevent OOM)",
    )

    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address for serve (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port for serve (default: 8080)")
    parser.add_argument("--threads", "-t", type=int, default=4, help="CPU threads for generation (default: 4)")
    parser.add_argument("--draft-threads", type=int, default=None, help="CPU threads for draft model (default: same as --threads)")
    parser.add_argument("--draft-n-max", type=int, default=5, help="Max speculative draft tokens (--spec-draft-n-max, default: 5)")
    parser.add_argument("--draft-n-min", type=int, default=0, help="Min speculative draft tokens (--spec-draft-n-min, default: 0)")
    parser.add_argument("--no-mtp", action="store_true", help="Disable auto-enabling native MTP when trunk has nextn_predict_layers > 0")
    parser.add_argument(
        "--load-mode",
        "-lm",
        choices=["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"],
        default="none",
        help="llama.cpp trunk loading mode (default: none, POSIX_FADV_DONTNEED zero-page-cache-hoarding loader)",
    )
    parser.add_argument("--no-warmup", action="store_true", help="Pass --no-warmup to llama-server")

    parser.add_argument("--stats-json", type=Path, default=None, help="Path to write BISPEC_STATS_JSON telemetry on exit")
    parser.add_argument("--avg-bits", type=float, default=None, help="Override BISPEC_AVG_BITS (1.0..4.0)")
    parser.add_argument("--audit-margin", type=float, default=None, help="Override BISPEC_AUDIT_MARGIN")
    parser.add_argument("--base-ratio", type=float, default=None, help="Override BISPEC_BASE_RATIO (Pool A fraction)")
    parser.add_argument("--prefetch", type=int, choices=[0, 1], default=None, help="Override BISPEC_PREFETCH (0 or 1)")
    parser.add_argument("--missstop", type=int, choices=[0, 1], default=None, help="Override BISPEC_MISSSTOP (0 or 1)")

    parser.add_argument("--prompt", "-p", default=None, help="Initial prompt for chat/spec")
    parser.add_argument("--system-prompt", "-sys", default=None, help="System prompt for chat")
    parser.add_argument("--n-predict", "-n", type=int, default=None, help="Tokens to generate for chat/spec/bench")
    parser.add_argument("--bench-prompt-len", type=int, default=128, help="Prompt length for bench (default: 128)")
    parser.add_argument("--bench-reps", type=int, default=3, help="Repetitions for bench (default: 3)")

    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR, help=f"Path to llama.cpp bin dir (default: {DEFAULT_BIN_DIR})")
    parser.add_argument("--trunk-size-gb", type=float, default=None, help="Override trunk size in GB (useful for --dry-run planning)")
    parser.add_argument("--draft-size-gb", type=float, default=None, help="Override draft size in GB (useful for --dry-run planning)")
    parser.add_argument("--extra-args", default="", help="Extra CLI flags passed verbatim to the llama.cpp binary")
    parser.add_argument("--dry-run", action="store_true", help="Print memory budget breakdown, env vars, and command without running")

    return parser.parse_args(raw_argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Validate files unless --dry-run
    if not args.dry_run:
        if not args.trunk.is_file():
            print(f"[bispec-host] ERROR: trunk GGUF not found: {args.trunk}", file=sys.stderr)
            return 2
        if not args.cabp.is_file():
            print(f"[bispec-host] ERROR: CABP expert archive not found: {args.cabp}", file=sys.stderr)
            return 2
        if args.draft_model and not args.draft_model.is_file():
            print(f"[bispec-host] ERROR: draft model GGUF not found: {args.draft_model}", file=sys.stderr)
            return 2

    # OS headroom resolution
    if args.os_headroom_gb is not None:
        os_headroom_gb = args.os_headroom_gb
        os_note = "explicit --os-headroom-gb"
    elif args.laptop_profile == "minimal":
        os_headroom_gb = DEFAULT_OS_HEADROOM_MINIMAL_GB
        os_note = "profile: minimal Linux"
    elif args.laptop_profile == "desktop":
        os_headroom_gb = DEFAULT_OS_HEADROOM_DESKTOP_GB
        os_note = "profile: desktop laptop"
    else:
        os_headroom_gb, os_note = detect_default_os_headroom()

    gguf_meta = read_gguf_metadata(args.trunk)
    cabp_meta = read_cabp_metadata(args.cabp)

    # Trunk size
    if args.trunk_size_gb is not None:
        trunk_bytes = int(args.trunk_size_gb * GB_BYTES)
        trunk_note = f"override ({args.trunk_size_gb:.2f} GB)"
    elif args.trunk.is_file():
        trunk_bytes = args.trunk.stat().st_size
        trunk_note = f"file stat ({args.trunk.name})"
    else:
        trunk_bytes = int(2.60 * GB_BYTES)
        trunk_note = "estimated fallback (file absent in --dry-run)"

    # KV / recurrent state estimate
    kv_bytes, kv_note = estimate_kv_recurrent_bytes(
        gguf_meta, cabp_meta, args.ctx_size, args.parallel, args.cache_type_k, args.cache_type_v
    )

    # Draft model estimate
    draft_bytes, draft_note = estimate_draft_bytes(
        args.draft_model, args.draft_size_gb, args.ctx_size, args.parallel
    )

    ram_budget_bytes = int(args.ram_budget_gb * GB_BYTES)
    os_headroom_bytes = int(os_headroom_gb * GB_BYTES)
    work_buf_bytes = int(args.working_buffers_gb * GB_BYTES)

    available_cache_bytes = (
        ram_budget_bytes
        - os_headroom_bytes
        - trunk_bytes
        - kv_bytes
        - draft_bytes
        - work_buf_bytes
    )
    computed_cache_mib = max(0, available_cache_bytes // MIB_BYTES)

    if args.cache_mib is not None:
        cache_mib = args.cache_mib
        cache_note = f"explicit override (--cache-mib {cache_mib})"
    else:
        cache_mib = max(64, computed_cache_mib) if available_cache_bytes > 0 else 0
        cache_note = "auto-sized from available RAM budget"

    projected_app_bytes = trunk_bytes + kv_bytes + draft_bytes + work_buf_bytes + (cache_mib * MIB_BYTES)
    projected_total_bytes = os_headroom_bytes + projected_app_bytes

    try:
        cmd, bispec_env = build_command_and_env(args, cache_mib, gguf_meta=gguf_meta)
    except ValueError as e:
        print(f"[bispec-host] ERROR: {e}", file=sys.stderr)
        return 2

    binary_path = Path(cmd[0])
    mtp_auto_enabled = (
        args.subcommand in ("serve", "chat")
        and args.draft_model is None
        and not args.no_mtp
        and gguf_meta.nextn_predict_layers > 0
    )

    # Print clean summary / memory budget breakdown
    print("=" * 78)
    print(f"  BiSPEC-MoE < 9 GB Laptop Launcher  |  subcommand={args.subcommand}  preset={args.preset}")
    print(f"  Preset info: {PRESET_DESCRIPTIONS[args.preset]}")
    print("=" * 78)
    print("  [Memory Budget Breakdown]")
    print(f"    RAM Budget Target    : {fmt_mem(ram_budget_bytes)}")
    print(f"  - OS Headroom          : {fmt_mem(os_headroom_bytes)}  [{os_note}]")
    print(f"  - Trunk (GGUF)         : {fmt_mem(trunk_bytes)}  [{trunk_note}]")
    print(f"  - KV / Recurrent State : {fmt_mem(kv_bytes)}  [{kv_note}]")
    print(f"  - Draft Model + KV     : {fmt_mem(draft_bytes)}  [{draft_note}]")
    print(f"  - Working Buffers      : {fmt_mem(work_buf_bytes)}  [CPU repack + scratch + io_uring + HTTP]")
    print("  " + "-" * 74)
    print(f"  = Available for Cache  : {fmt_mem(available_cache_bytes)}")
    print(f"  -> BISPEC_CACHE_MIB    : {cache_mib} MiB  [{cache_note}]")
    print(f"  -> Projected Peak App  : {fmt_mem(projected_app_bytes)}  (w/ OS: {projected_total_bytes / GB_BYTES:.3f} GB)")
    if cabp_meta.parsed and cabp_meta.total_file_bytes > 0:
        pct_cached = min(100.0, 100.0 * (cache_mib * MIB_BYTES) / cabp_meta.total_file_bytes)
        print(
            f"  -> CABP Archive        : {cabp_meta.total_file_bytes / GIB_BYTES:.2f} GiB "
            f"({cabp_meta.n_layer}L x {cabp_meta.n_expert}E, ~{pct_cached:.1f}% slab-cacheable)"
        )
    if mtp_auto_enabled:
        missstop_on = bispec_env.get("BISPEC_MISSSTOP", "1") == "1"
        ms_note = " + MissStop" if missstop_on else ""
        print(
            f"  -> Native MTP          : auto-enabled (nextn_predict_layers={gguf_meta.nextn_predict_layers}, "
            f"draft-mtp n_max={args.draft_n_max}){ms_note}"
        )
    elif gguf_meta.nextn_predict_layers > 0 and args.no_mtp and args.subcommand in ("serve", "chat"):
        print(
            f"  -> Native MTP          : disabled via --no-mtp (nextn_predict_layers={gguf_meta.nextn_predict_layers})"
        )
    print("-" * 78)
    print("  [Resolved Environment Variables]")
    for k, v in bispec_env.items():
        print(f"    {k}={v}")
    print("-" * 78)
    print("  [Resolved Command]")
    print(f"    {shlex.join(cmd)}")
    if args.subcommand == "serve":
        print("-" * 78)
        print(f"  OpenAI API & Web Chat UI : http://{args.host}:{args.port}/")
        print(f"  Metrics endpoint         : http://{args.host}:{args.port}/metrics")
    print("=" * 78)

    if available_cache_bytes < 64 * MIB_BYTES and args.cache_mib is None:
        msg = (
            f"[bispec-host] {'WARNING' if args.dry_run else 'ERROR'}: "
            f"Available cache memory ({available_cache_bytes / MIB_BYTES:.1f} MiB) is below 64 MiB minimum! "
            f"Reduce --ctx-size, use --cache-type-k q8_0, omit --draft-model, or increase --ram-budget-gb."
        )
        print(msg, file=sys.stderr)
        if not args.dry_run:
            return 2

    if args.dry_run:
        if not binary_path.is_file():
            print(f"[bispec-host] NOTE: binary not found at {binary_path} (dry-run only).", file=sys.stderr)
        return 0

    if not binary_path.is_file():
        print(f"[bispec-host] ERROR: target binary not found: {binary_path}", file=sys.stderr)
        return 2

    run_env = os.environ.copy()
    run_env.update(bispec_env)
    # Ensure llama.cpp shared libraries next to the binary are resolved cleanly
    bin_dir_str = str(binary_path.parent)
    prev_ld = run_env.get("LD_LIBRARY_PATH", "")
    run_env["LD_LIBRARY_PATH"] = f"{bin_dir_str}:{prev_ld}" if prev_ld else bin_dir_str

    proc = subprocess.run(cmd, env=run_env)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
