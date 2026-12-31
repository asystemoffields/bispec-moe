#!/usr/bin/env python3
"""
check_logits.py - Reference vs Candidate Logit/Probability Fidelity Auditor.

Compares saved reference logits/probabilities (e.g. stock Q4_K_M) against
candidate engine logits on standardized WikiText-2 / GSM8K / Code prefixes.

Computes:
  - Exact Top-1 token agreement (%)
  - Top-5 token overlap (%)
  - Mean KL divergence D_KL(P_ref || P_cand)
  - Mean cosine similarity of logit vectors

Supports:
  - Dense logit arrays (.npy, raw .f32/.bin with --vocab-size, or JSON/JSONL)
  - Sparse top-K token logprobs/probs JSON (e.g. captured from llama-server)
  - Built-in standardized WikiText-2 / GSM8K / Code prefix generator & server capture
"""

from __future__ import annotations

import argparse
import ast
import heapq
import http.client
import json
import math
import os
import struct
import sys
import urllib.parse
from array import array
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_WIKITEXT_PATH = "/home/antigravity/bispec-moe/data/wikitext-2-raw/wiki.test.raw"
DEFAULT_GSM8K_PATH = "/home/antigravity/bispec-moe/data/gsm8k_test.jsonl"
DEFAULT_HUMANEVAL_PATH = "/home/antigravity/bispec-moe/data/HumanEval.jsonl"


# ---------------------------------------------------------------------------
# Standardized Prefix Suite (WikiText-2 / GSM8K / Code)
# ---------------------------------------------------------------------------

def build_standard_prefixes(
    n_per_domain: int = 5,
    wikitext_path: str = DEFAULT_WIKITEXT_PATH,
    gsm8k_path: str = DEFAULT_GSM8K_PATH,
    humaneval_path: str = DEFAULT_HUMANEVAL_PATH,
) -> List[Dict[str, str]]:
    prefixes: List[Dict[str, str]] = []

    # 1. WikiText-2 paragraphs
    if os.path.exists(wikitext_path):
        wt_count = 0
        with open(wikitext_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("=") or len(s) < 160:
                    continue
                prefixes.append({
                    "id": f"wikitext2_{wt_count}",
                    "domain": "wikitext2",
                    "prompt": s[:600],
                })
                wt_count += 1
                if wt_count >= n_per_domain:
                    break

    # 2. GSM8K math prefixes
    if os.path.exists(gsm8k_path):
        with open(gsm8k_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= n_per_domain:
                    break
                obj = json.loads(line)
                prefixes.append({
                    "id": f"gsm8k_{idx}",
                    "domain": "gsm8k",
                    "prompt": f"Question: {obj['question']}\nAnswer: Let's solve this step by step.",
                })

    # 3. Code (HumanEval) prefixes
    if os.path.exists(humaneval_path):
        with open(humaneval_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= n_per_domain:
                    break
                obj = json.loads(line)
                prefixes.append({
                    "id": f"code_{idx}",
                    "domain": "code",
                    "prompt": obj["prompt"],
                })

    return prefixes


# ---------------------------------------------------------------------------
# Pure-Python NPY / Raw Binary / JSON Logit Loaders
# ---------------------------------------------------------------------------

def _read_npy_pure(path: Path) -> Tuple[Tuple[int, ...], List[List[float]]]:
    """Read 1D or 2D float16/float32/float64 .npy without requiring numpy."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: not a valid .npy file")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            hlen = struct.unpack("<H", f.read(2))[0]
        elif major in (2, 3):
            hlen = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported npy version {major}.{minor}")
        header_str = f.read(hlen).decode("latin1")
        header = ast.literal_eval(header_str)
        descr: str = header["descr"]
        fortran: bool = header["fortran_order"]
        shape: Tuple[int, ...] = tuple(header["shape"])
        if fortran:
            raise ValueError(f"{path}: Fortran-order npy not supported")
        if len(shape) == 1:
            rows, cols = 1, shape[0]
        elif len(shape) == 2:
            rows, cols = shape
        else:
            raise ValueError(f"{path}: expected 1D or 2D array, got shape {shape}")

        endian = ">" if descr.startswith(">") else "<"
        dtype_code = descr[1:]
        if dtype_code == "f4":
            arr = array("f")
            arr.fromfile(f, rows * cols)
            if (endian == ">" and sys.byteorder == "little") or (endian == "<" and sys.byteorder == "big"):
                arr.byteswap()
            flat = list(arr)
        elif dtype_code == "f8":
            arr_d = array("d")
            arr_d.fromfile(f, rows * cols)
            if (endian == ">" and sys.byteorder == "little") or (endian == "<" and sys.byteorder == "big"):
                arr_d.byteswap()
            flat = list(arr_d)
        elif dtype_code == "f2":
            raw = f.read(rows * cols * 2)
            flat = [val[0] for val in struct.iter_unpack(f"{endian}e", raw)]
        else:
            raise ValueError(f"{path}: unsupported dtype {descr}")

        matrix = [flat[r * cols : (r + 1) * cols] for r in range(rows)]
        return shape, matrix


def _read_raw_f32(path: Path, vocab_size: int) -> List[List[float]]:
    if vocab_size <= 0:
        raise ValueError("--vocab-size (>0) is required when reading raw .bin/.f32 logit files")
    sz = path.stat().st_size
    if sz % 4 != 0:
        raise ValueError(f"{path}: byte size {sz} is not divisible by 4")
    total_floats = sz // 4
    if total_floats % vocab_size != 0:
        raise ValueError(f"{path}: float count {total_floats} is not divisible by vocab_size={vocab_size}")
    rows = total_floats // vocab_size
    arr = array("f")
    with open(path, "rb") as f:
        arr.fromfile(f, total_floats)
    flat = list(arr)
    return [flat[r * vocab_size : (r + 1) * vocab_size] for r in range(rows)]


class LogitPosition:
    __slots__ = ("pos_id", "domain", "kind", "dense", "sparse")

    def __init__(
        self,
        pos_id: str,
        domain: str,
        kind: str,  # "dense_logits" | "dense_probs" | "sparse_logprobs" | "sparse_probs"
        dense: Optional[List[float]] = None,
        sparse: Optional[Dict[str, float]] = None,
    ) -> None:
        self.pos_id = pos_id
        self.domain = domain
        self.kind = kind
        self.dense = dense
        self.sparse = sparse


def load_positions(path: Path, vocab_size: Optional[int] = None, input_type: str = "auto") -> List[LogitPosition]:
    suf = path.suffix.lower()
    if suf == ".npy":
        _, mat = _read_npy_pure(path)
        kind = "dense_probs" if input_type == "probs" else "dense_logits"
        return [LogitPosition(f"pos_{i}", "default", kind, dense=row) for i, row in enumerate(mat)]

    if suf in (".bin", ".f32"):
        mat = _read_raw_f32(path, vocab_size or 0)
        kind = "dense_probs" if input_type == "probs" else "dense_logits"
        return [LogitPosition(f"pos_{i}", "default", kind, dense=row) for i, row in enumerate(mat)]

    # JSON or JSONL
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if suf == ".jsonl" or ("\n" in text and not text.lstrip().startswith(("{", "["))):
        objs = [json.loads(line) for line in text.splitlines() if line.strip()]
        return _parse_json_structure(objs, input_type)
    data = json.loads(text)
    return _parse_json_structure(data, input_type)


def _parse_json_structure(data: Any, input_type: str) -> List[LogitPosition]:
    out: List[LogitPosition] = []

    def add_dense_list(vec: Sequence[float], pid: str, dom: str) -> None:
        kind = "dense_probs" if input_type == "probs" else "dense_logits"
        out.append(LogitPosition(pid, dom, kind, dense=[float(x) for x in vec]))

    def add_sparse_dict(d: Dict[str, float], pid: str, dom: str, is_prob: bool) -> None:
        kind = "sparse_probs" if (is_prob or input_type == "probs") else "sparse_logprobs"
        out.append(LogitPosition(pid, dom, kind, sparse={str(k): float(v) for k, v in d.items()}))

    if isinstance(data, dict):
        if "items" in data and isinstance(data["items"], list):
            for idx, item in enumerate(data["items"]):
                dom = str(item.get("domain", "default"))
                pid_base = str(item.get("id", f"item_{idx}"))
                if "positions" in item:
                    for p_i, pos in enumerate(item["positions"]):
                        _extract_single_pos(pos, f"{pid_base}#{p_i}", dom, input_type, add_dense_list, add_sparse_dict)
                else:
                    _extract_single_pos(item, pid_base, dom, input_type, add_dense_list, add_sparse_dict)
            return out

        if "logits" in data and isinstance(data["logits"], list):
            rows = data["logits"]
            if rows and isinstance(rows[0], list):
                for i, row in enumerate(rows):
                    add_dense_list(row, f"pos_{i}", str(data.get("domain", "default")))
            elif rows and isinstance(rows[0], (int, float)):
                add_dense_list(rows, "pos_0", str(data.get("domain", "default")))
            return out

        if "probs" in data and isinstance(data["probs"], list):
            rows = data["probs"]
            if rows and isinstance(rows[0], list):
                for i, row in enumerate(rows):
                    out.append(LogitPosition(f"pos_{i}", "default", "dense_probs", dense=[float(x) for x in row]))
            elif rows and isinstance(rows[0], (int, float)):
                out.append(LogitPosition("pos_0", "default", "dense_probs", dense=[float(x) for x in rows]))
            return out

        _extract_single_pos(data, "pos_0", str(data.get("domain", "default")), input_type, add_dense_list, add_sparse_dict)
        return out

    if isinstance(data, list):
        if data and isinstance(data[0], (int, float)):
            add_dense_list(data, "pos_0", "default")
            return out
        if data and isinstance(data[0], list):
            for i, row in enumerate(data):
                add_dense_list(row, f"pos_{i}", "default")
            return out
        for idx, elem in enumerate(data):
            if isinstance(elem, dict):
                dom = str(elem.get("domain", "default"))
                pid = str(elem.get("id", f"pos_{idx}"))
                _extract_single_pos(elem, pid, dom, input_type, add_dense_list, add_sparse_dict)
        return out

    raise ValueError("Unsupported JSON structure for logits/probabilities")


def _extract_single_pos(
    obj: Dict[str, Any],
    pid: str,
    dom: str,
    input_type: str,
    add_dense_list: Any,
    add_sparse_dict: Any,
) -> None:
    if "logits" in obj and isinstance(obj["logits"], list):
        vec = obj["logits"]
        if vec and isinstance(vec[0], list):
            for i, row in enumerate(vec):
                add_dense_list(row, f"{pid}#{i}", dom)
        else:
            add_dense_list(vec, pid, dom)
    elif "probs" in obj and isinstance(obj["probs"], list):
        out_vec = [float(x) for x in obj["probs"]]
        add_dense_list(out_vec, pid, dom)
    elif "top_logprobs" in obj and isinstance(obj["top_logprobs"], dict):
        add_sparse_dict(obj["top_logprobs"], pid, dom, is_prob=False)
    elif "top_probs" in obj and isinstance(obj["top_probs"], dict):
        add_sparse_dict(obj["top_probs"], pid, dom, is_prob=True)


# ---------------------------------------------------------------------------
# Metrics Computation (Dense & Sparse)
# ---------------------------------------------------------------------------

def log_softmax_dense(logits: List[float]) -> Tuple[List[float], List[float]]:
    """Numerically stable log_softmax and softmax in pure Python."""
    m = max(logits)
    shifted = [x - m for x in logits]
    exps = [math.exp(x) for x in shifted]
    s = sum(exps)
    log_s = math.log(s)
    log_probs = [x - log_s for x in shifted]
    probs = [e / s for e in exps]
    return log_probs, probs


def cosine_similarity_dense(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 0.0 else 0.0


def topk_indices_dense(vec: List[float], k: int = 5) -> List[int]:
    # heapq.nlargest is O(V log k), fast even for V=151936!
    return heapq.nlargest(k, range(len(vec)), key=vec.__getitem__)


def compare_dense(ref: List[float], cand: List[float], ref_is_probs: bool, cand_is_probs: bool) -> Dict[str, float]:
    if len(ref) != len(cand):
        raise ValueError(f"Vector length mismatch: ref={len(ref)} vs cand={len(cand)}")

    if ref_is_probs:
        eps = 1e-30
        s_r = sum(max(x, 0.0) for x in ref) or 1.0
        p_ref = [max(x, eps) / s_r for x in ref]
        logp_ref = [math.log(p) for p in p_ref]
    else:
        logp_ref, p_ref = log_softmax_dense(ref)

    if cand_is_probs:
        eps = 1e-30
        s_c = sum(max(x, 0.0) for x in cand) or 1.0
        p_cand = [max(x, eps) / s_c for x in cand]
        logp_cand = [math.log(p) for p in p_cand]
    else:
        logp_cand, _ = log_softmax_dense(cand)

    # Top-1 and Top-5 on raw logit/prob scores
    top5_ref = topk_indices_dense(ref, 5)
    top5_cand = topk_indices_dense(cand, 5)
    top1_match = 1.0 if top5_ref[0] == top5_cand[0] else 0.0
    top5_overlap = len(set(top5_ref) & set(top5_cand)) / min(5, len(ref))

    # D_KL(P_ref || P_cand) = sum P_ref * (log P_ref - log P_cand)
    kl = 0.0
    for pr, lpr, lpc in zip(p_ref, logp_ref, logp_cand):
        if pr > 0.0:
            kl += pr * (lpr - lpc)
    kl = max(0.0, kl)

    cos_sim = cosine_similarity_dense(ref, cand)

    return {
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "kl_div": kl,
        "cosine_sim": cos_sim,
    }


def _sparse_to_probs(d: Dict[str, float], is_prob: bool) -> Dict[str, float]:
    if is_prob:
        return {k: max(v, 0.0) for k, v in d.items()}
    return {k: math.exp(v) for k, v in d.items()}


def compare_sparse(ref_d: Dict[str, float], cand_d: Dict[str, float], ref_is_prob: bool, cand_is_prob: bool) -> Dict[str, float]:
    p_r_raw = _sparse_to_probs(ref_d, ref_is_prob)
    p_c_raw = _sparse_to_probs(cand_d, cand_is_prob)

    top5_r = [k for k, _ in sorted(p_r_raw.items(), key=lambda kv: kv[1], reverse=True)[:5]]
    top5_c = [k for k, _ in sorted(p_c_raw.items(), key=lambda kv: kv[1], reverse=True)[:5]]

    top1_match = 1.0 if (top5_r and top5_c and top5_r[0] == top5_c[0]) else 0.0
    denom_k = max(min(5, len(top5_r), len(top5_c)), 1)
    top5_overlap = len(set(top5_r) & set(top5_c)) / denom_k

    # Union support KL divergence with tiny epsilon floor for missing tail tokens
    keys = set(p_r_raw.keys()) | set(p_c_raw.keys())
    eps = 1e-12
    sum_r = sum(p_r_raw.get(k, 0.0) for k in keys) or 1.0
    sum_c = sum(p_c_raw.get(k, 0.0) for k in keys) or 1.0

    # Normalize on union with epsilon smoothing
    norm_r = {k: max(p_r_raw.get(k, 0.0) / sum_r, eps) for k in keys}
    norm_c = {k: max(p_c_raw.get(k, 0.0) / sum_c, eps) for k in keys}
    sr2 = sum(norm_r.values())
    sc2 = sum(norm_c.values())
    kl = 0.0
    for k in keys:
        pr = norm_r[k] / sr2
        pc = norm_c[k] / sc2
        kl += pr * math.log(pr / pc)
    kl = max(0.0, kl)

    # Cosine similarity on logprob (or prob) vectors over union
    vec_r = [ref_d.get(k, -30.0 if not ref_is_prob else 0.0) for k in keys]
    vec_c = [cand_d.get(k, -30.0 if not cand_is_prob else 0.0) for k in keys]
    cos_sim = cosine_similarity_dense(vec_r, vec_c)

    return {
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "kl_div": kl,
        "cosine_sim": cos_sim,
    }


def compare_positions(ref_pos: List[LogitPosition], cand_pos: List[LogitPosition]) -> Dict[str, Any]:
    if len(ref_pos) != len(cand_pos):
        raise ValueError(f"Position count mismatch: ref={len(ref_pos)} vs cand={len(cand_pos)}")
    if not ref_pos:
        raise ValueError("No positions to compare")

    per_pos: List[Dict[str, Any]] = []
    by_domain: Dict[str, List[Dict[str, float]]] = {}

    for rp, cp in zip(ref_pos, cand_pos):
        if rp.dense is not None and cp.dense is not None:
            m = compare_dense(
                rp.dense,
                cp.dense,
                ref_is_probs=(rp.kind == "dense_probs"),
                cand_is_probs=(cp.kind == "dense_probs"),
            )
            mode = "dense"
        elif rp.sparse is not None and cp.sparse is not None:
            m = compare_sparse(
                rp.sparse,
                cp.sparse,
                ref_is_prob=(rp.kind == "sparse_probs"),
                cand_is_prob=(cp.kind == "sparse_probs"),
            )
            mode = "sparse_topk"
        else:
            raise ValueError(f"Incompatible position types at {rp.pos_id}: {rp.kind} vs {cp.kind}")

        dom = rp.domain if rp.domain != "default" else cp.domain
        by_domain.setdefault(dom, []).append(m)
        per_pos.append({"pos_id": rp.pos_id, "domain": dom, "mode": mode, **m})

    def agg(rows: List[Dict[str, float]]) -> Dict[str, Any]:
        n = len(rows)
        return {
            "count": n,
            "top1_agreement_pct": round(100.0 * sum(r["top1_match"] for r in rows) / n, 4),
            "top5_overlap_pct": round(100.0 * sum(r["top5_overlap"] for r in rows) / n, 4),
            "mean_kl_divergence": round(sum(r["kl_div"] for r in rows) / n, 6),
            "max_kl_divergence": round(max(r["kl_div"] for r in rows), 6),
            "mean_cosine_similarity": round(sum(r["cosine_sim"] for r in rows) / n, 6),
            "min_cosine_similarity": round(min(r["cosine_sim"] for r in rows), 6),
        }

    overall = agg(per_pos)
    domain_summary = {dom: agg(rows) for dom, rows in by_domain.items()}

    return {
        "schema_version": 1,
        "overall": overall,
        "by_domain": domain_summary,
        "positions": per_pos,
    }


# ---------------------------------------------------------------------------
# Server Top-K Capture Helper (llama-server /completion)
# ---------------------------------------------------------------------------

def capture_from_server(
    server_url: str,
    prefixes: List[Dict[str, str]],
    n_probs: int = 64,
    n_predict: int = 1,
) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    endpoint = f"{base_path}/completion"

    items: List[Dict[str, Any]] = []
    for p in prefixes:
        payload = {
            "prompt": p["prompt"],
            "n_predict": n_predict,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": n_probs,
            "post_sampling_probs": False,
            "cache_prompt": False,
        }
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=300.0)
        try:
            conn.request("POST", endpoint, body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} from {endpoint}: {raw[:400]}")
            data = json.loads(raw)
        finally:
            conn.close()

        probs_list = data.get("completion_probabilities") or []
        positions = []
        for idx, tok_entry in enumerate(probs_list):
            top_map: Dict[str, float] = {}
            for cand in tok_entry.get("top_logprobs") or tok_entry.get("probs") or []:
                tok_key = str(cand.get("id", cand.get("token", "")))
                if "logprob" in cand:
                    top_map[tok_key] = float(cand["logprob"])
                elif "prob" in cand:
                    top_map[tok_key] = math.log(max(float(cand["prob"]), 1e-30))
            positions.append({"top_logprobs": top_map})

        items.append({
            "id": p["id"],
            "domain": p["domain"],
            "positions": positions,
        })

    return {
        "schema_version": 1,
        "source_server": server_url,
        "n_probs": n_probs,
        "n_predict": n_predict,
        "items": items,
    }


def print_report(report: Dict[str, Any]) -> None:
    ov = report["overall"]
    print("\n" + "=" * 78)
    print("  CHECK_LOGITS FIDELITY REPORT")
    print("=" * 78)
    print(f"  Positions compared     : {ov['count']}")
    print(f"  Exact Top-1 agreement  : {ov['top1_agreement_pct']:.2f} %")
    print(f"  Top-5 token overlap    : {ov['top5_overlap_pct']:.2f} %")
    print(f"  Mean KL(P_ref||P_cand) : {ov['mean_kl_divergence']:.6f}  (max: {ov['max_kl_divergence']:.6f})")
    print(f"  Mean Cosine Similarity : {ov['mean_cosine_similarity']:.6f}  (min: {ov['min_cosine_similarity']:.6f})")

    if len(report["by_domain"]) > 1:
        print("-" * 78)
        for dom, d in report["by_domain"].items():
            print(
                f"  [{dom:10s}] n={d['count']:3d} | Top1={d['top1_agreement_pct']:6.2f}% | "
                f"Top5={d['top5_overlap_pct']:6.2f}% | KL={d['mean_kl_divergence']:.6f} | "
                f"Cos={d['mean_cosine_similarity']:.6f}"
            )
    print("=" * 78 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare reference vs candidate logits/probabilities.")
    parser.add_argument("--ref", help="Reference logits/probs file (.npy, .bin/.f32, .json, .jsonl)")
    parser.add_argument("--cand", help="Candidate logits/probs file (.npy, .bin/.f32, .json, .jsonl)")
    parser.add_argument("--vocab-size", type=int, default=None, help="Vocab size (required for raw .bin/.f32 files)")
    parser.add_argument(
        "--input-type",
        choices=["auto", "logits", "probs"],
        default="auto",
        help="Whether dense inputs are raw logits or probabilities (default: auto/logits)",
    )
    parser.add_argument("--json-out", default=None, help="Save detailed JSON comparison report")
    parser.add_argument("--min-top1-pct", type=float, default=None, help="Fail (exit 2) if Top-1 agreement < threshold")
    parser.add_argument("--max-mean-kl", type=float, default=None, help="Fail (exit 2) if Mean KL > threshold")

    # Standardized prefix & capture helpers
    parser.add_argument("--list-prefixes", action="store_true", help="Print standardized WikiText-2/GSM8K/Code prefixes and exit")
    parser.add_argument("--export-prefixes", default=None, help="Write standardized prefixes JSON to file and exit")
    parser.add_argument("--n-per-domain", type=int, default=5, help="Prefixes per domain (default: 5)")
    parser.add_argument("--capture-server", default=None, help="Capture top-K logprobs from llama-server /completion on standardized prefixes")
    parser.add_argument("--capture-out", default=None, help="Output JSON file for --capture-server")
    parser.add_argument("--n-probs", type=int, default=64, help="Top-K probs to capture with --capture-server (default: 64)")

    args = parser.parse_args()

    if args.list_prefixes or args.export_prefixes:
        prefixes = build_standard_prefixes(n_per_domain=args.n_per_domain)
        if args.export_prefixes:
            p = Path(args.export_prefixes)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(prefixes, indent=2), encoding="utf-8")
            print(f"Exported {len(prefixes)} standardized prefixes to {p}")
        else:
            for item in prefixes:
                print(f"[{item['domain']}] {item['id']}: {item['prompt'][:90].replace(chr(10), ' ')}...")
        return 0

    if args.capture_server:
        if not args.capture_out:
            parser.error("--capture-out is required with --capture-server")
        prefixes = build_standard_prefixes(n_per_domain=args.n_per_domain)
        captured = capture_from_server(args.capture_server, prefixes, n_probs=args.n_probs)
        out_p = Path(args.capture_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(captured, indent=2), encoding="utf-8")
        print(f"Captured {len(captured['items'])} items to {out_p}")
        return 0

    if not args.ref or not args.cand:
        parser.error("Provide --ref and --cand (or use --list-prefixes / --export-prefixes / --capture-server).")

    ref_pos = load_positions(Path(args.ref), vocab_size=args.vocab_size, input_type=args.input_type)
    cand_pos = load_positions(Path(args.cand), vocab_size=args.vocab_size, input_type=args.input_type)
    report = compare_positions(ref_pos, cand_pos)
    print_report(report)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[check_logits] Saved report to {out_p}")

    ov = report["overall"]
    if args.min_top1_pct is not None and ov["top1_agreement_pct"] < args.min_top1_pct:
        print(f"FAIL: Top-1 agreement {ov['top1_agreement_pct']:.2f}% < {args.min_top1_pct:.2f}%", file=sys.stderr)
        return 2
    if args.max_mean_kl is not None and ov["mean_kl_divergence"] > args.max_mean_kl:
        print(f"FAIL: Mean KL {ov['mean_kl_divergence']:.6f} > {args.max_mean_kl:.6f}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
