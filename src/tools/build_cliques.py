#!/usr/bin/env python3
"""BiSPEC-MoE co-activation clique analyzer and disk-layout optimizer.

Reads binary routing trace records ("TRAC0001") emitted by llama.cpp,
computes routing statistics (Zipf skew, top-k% coverage, Markov persistence),
constructs per-layer co-activation graphs, runs a greedy max-co-activation-weight
tour over window W (default 4) to produce logical_to_disk permutations ("CLIQ0001"),
and reports simulated contiguous-run reduction before vs after reordering.

Pure Python stdlib (no numpy dependency required).
"""

import argparse
import json
import math
import struct
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


TRAC_MAGIC = b"TRAC0001"
CLIQ_MAGIC = b"CLIQ0001"


def read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def count_contiguous_runs(sorted_ids: List[int]) -> int:
    if not sorted_ids:
        return 0
    runs = 1
    for i in range(1, len(sorted_ids)):
        if sorted_ids[i] != sorted_ids[i - 1] + 1:
            runs += 1
    return runs


def fit_zipf_exponent(counts: List[int]) -> Tuple[float, float]:
    """OLS fit of log(count) = c - alpha * log(rank) over positive counts."""
    pos = sorted((c for c in counts if c > 0), reverse=True)
    n = len(pos)
    if n < 2:
        return 0.0, 0.0
    xs = [math.log(i + 1) for i in range(n)]
    ys = [math.log(c) for c in pos]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0.0:
        return 0.0, 0.0
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    return -slope, r2


def normalized_entropy(counts: List[int]) -> float:
    total = sum(counts)
    n = len(counts)
    if total <= 0 or n <= 1:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h / math.log(n)


def top_coverage(counts: List[int], frac: float) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    k = max(1, int(math.ceil(frac * len(counts))))
    top_sum = sum(sorted(counts, reverse=True)[:k])
    return top_sum / total


def greedy_clique_tour(
    n_expert: int,
    freq: List[int],
    coact: List[Dict[int, int]],
    window: int,
) -> List[int]:
    """Greedy max-co-activation-weight tour looking back at last W placed experts.

    Returns logical_to_disk[logical_e] = disk_idx (a bijection on [0, n_expert)).
    """
    if n_expert == 0:
        return []
    used = [False] * n_expert
    tour: List[int] = []

    # Start from the hottest expert (lowest index breaks ties).
    first = max(range(n_expert), key=lambda e: (freq[e], -e))
    tour.append(first)
    used[first] = True

    remaining = set(range(n_expert))
    remaining.remove(first)

    while remaining:
        recent = tour[-window:] if window > 0 else []
        scores: Dict[int, int] = {}
        for r in recent:
            nbrs = coact[r]
            for u, w in nbrs.items():
                if not used[u]:
                    scores[u] = scores.get(u, 0) + w

        if scores:
            best_u = max(scores.keys(), key=lambda u: (scores[u], freq[u], -u))
        else:
            best_u = max(remaining, key=lambda u: (freq[u], -u))

        tour.append(best_u)
        used[best_u] = True
        remaining.remove(best_u)

    logical_to_disk = [0] * n_expert
    for disk_idx, logical_e in enumerate(tour):
        logical_to_disk[logical_e] = disk_idx
    return logical_to_disk


def analyze_trace(trace_path: str, window: int) -> Tuple[int, int, List[List[int]], dict]:
    with open(trace_path, "rb") as f:
        hdr = read_exact(f, 16)
        magic, n_layer, n_expert = struct.unpack("<8sII", hdr)
        if magic != TRAC_MAGIC:
            raise ValueError(f"Invalid trace magic: {magic!r} (expected {TRAC_MAGIC!r})")
        if n_layer == 0 or n_expert == 0:
            raise ValueError(f"Invalid trace dims: n_layer={n_layer}, n_expert={n_expert}")

        freq: List[List[int]] = [[0] * n_expert for _ in range(n_layer)]
        weight_sum: List[List[float]] = [[0.0] * n_expert for _ in range(n_layer)]
        coact: List[List[Dict[int, int]]] = [
            [defaultdict(int) for _ in range(n_expert)] for _ in range(n_layer)
        ]
        token_sets: List[List[List[int]]] = [[] for _ in range(n_layer)]

        prev_set: List[Optional[set]] = [None] * n_layer
        markov_num: List[float] = [0.0] * n_layer
        markov_den: List[int] = [0] * n_layer
        total_records = 0

        while True:
            rec_hdr = f.read(12)
            if not rec_hdr:
                break
            if len(rec_hdr) != 12:
                raise ValueError(f"Truncated record header: got {len(rec_hdr)} bytes")
            il, n_tokens, n_used = struct.unpack("<III", rec_hdr)
            if il >= n_layer:
                raise ValueError(f"Record layer index {il} out of range [0, {n_layer})")
            count = n_tokens * n_used
            ids_raw = read_exact(f, count * 4)
            wts_raw = read_exact(f, count * 4)
            ids = struct.unpack(f"<{count}i", ids_raw) if count > 0 else ()
            wts = struct.unpack(f"<{count}f", wts_raw) if count > 0 else ()
            total_records += 1

            layer_freq = freq[il]
            layer_wsum = weight_sum[il]
            layer_coact = coact[il]
            layer_tokens = token_sets[il]

            for t in range(n_tokens):
                base = t * n_used
                tok_ids = ids[base : base + n_used]
                tok_wts = wts[base : base + n_used]
                uniq = set()
                for e, w in zip(tok_ids, tok_wts):
                    if e < 0 or e >= n_expert:
                        raise ValueError(f"Expert ID {e} out of range [0, {n_expert}) at layer {il}")
                    layer_freq[e] += 1
                    layer_wsum[e] += w
                    uniq.add(e)

                if prev_set[il] is not None and uniq:
                    overlap = len(uniq & prev_set[il])
                    markov_num[il] += overlap / len(uniq)
                    markov_den[il] += 1
                prev_set[il] = uniq

                u_list = sorted(uniq)
                layer_tokens.append(u_list)
                lu = len(u_list)
                for i in range(lu):
                    a = u_list[i]
                    ca = layer_coact[a]
                    for j in range(i + 1, lu):
                        b = u_list[j]
                        ca[b] += 1
                        layer_coact[b][a] += 1

    # Build cliques and compute metrics.
    logical_to_disk: List[List[int]] = []
    per_layer_stats = []

    sum_runs_before = 0
    sum_runs_after = 0
    sum_tokens = 0
    sum_span_before = 0.0
    sum_span_after = 0.0
    sum_pair_total = 0
    sum_pair_near_before = 0
    sum_pair_near_after = 0

    for il in range(n_layer):
        l_freq = freq[il]
        l2d = greedy_clique_tour(n_expert, l_freq, coact[il], window)
        logical_to_disk.append(l2d)

        # Sanity bijection check.
        if sorted(l2d) != list(range(n_expert)):
            raise RuntimeError(f"Clique tour at layer {il} is not a valid bijection!")

        zipf_alpha, zipf_r2 = fit_zipf_exponent(l_freq)
        ent = normalized_entropy(l_freq)
        cov10 = top_coverage(l_freq, 0.10)
        cov20 = top_coverage(l_freq, 0.20)
        cov30 = top_coverage(l_freq, 0.30)
        rho = (markov_num[il] / markov_den[il]) if markov_den[il] > 0 else 0.0
        active_cnt = sum(1 for c in l_freq if c > 0)

        runs_b = 0
        runs_a = 0
        span_b = 0.0
        span_a = 0.0
        pair_total = 0
        pair_near_b = 0
        pair_near_a = 0

        for u_list in token_sets[il]:
            if not u_list:
                continue
            runs_b += count_contiguous_runs(u_list)
            mapped = sorted(l2d[e] for e in u_list)
            runs_a += count_contiguous_runs(mapped)
            if len(u_list) >= 2:
                span_b += u_list[-1] - u_list[0]
                span_a += mapped[-1] - mapped[0]
                for i in range(len(u_list)):
                    for j in range(i + 1, len(u_list)):
                        pair_total += 1
                        if (u_list[j] - u_list[i]) <= window:
                            pair_near_b += 1
                        if (mapped[j] - mapped[i]) <= window:
                            pair_near_a += 1

        n_tok = len(token_sets[il])
        run_red_pct = (100.0 * (runs_b - runs_a) / runs_b) if runs_b > 0 else 0.0
        mean_runs_b = (runs_b / n_tok) if n_tok > 0 else 0.0
        mean_runs_a = (runs_a / n_tok) if n_tok > 0 else 0.0
        mean_span_b = (span_b / n_tok) if n_tok > 0 else 0.0
        mean_span_a = (span_a / n_tok) if n_tok > 0 else 0.0

        sum_runs_before += runs_b
        sum_runs_after += runs_a
        sum_tokens += n_tok
        sum_span_before += span_b
        sum_span_after += span_a
        sum_pair_total += pair_total
        sum_pair_near_before += pair_near_b
        sum_pair_near_after += pair_near_a

        per_layer_stats.append({
            "layer": il,
            "tokens": n_tok,
            "active_experts": active_cnt,
            "zipf_alpha": round(zipf_alpha, 4),
            "zipf_r2": round(zipf_r2, 4),
            "normalized_entropy": round(ent, 4),
            "coverage_top10": round(cov10, 4),
            "coverage_top20": round(cov20, 4),
            "coverage_top30": round(cov30, 4),
            "markov_persistence_rho": round(rho, 4),
            "runs_before": runs_b,
            "runs_after": runs_a,
            "mean_runs_before": round(mean_runs_b, 4),
            "mean_runs_after": round(mean_runs_a, 4),
            "run_reduction_pct": round(run_red_pct, 2),
            "mean_span_before": round(mean_span_b, 2),
            "mean_span_after": round(mean_span_a, 2),
            "pair_within_window_before": round(pair_near_b / pair_total, 4) if pair_total > 0 else 0.0,
            "pair_within_window_after": round(pair_near_a / pair_total, 4) if pair_total > 0 else 0.0,
            "frequency": l_freq,
            "logical_to_disk": l2d,
        })

    n_valid = sum(1 for s in per_layer_stats if s["tokens"] > 0)
    def avg_field(key: str) -> float:
        vals = [s[key] for s in per_layer_stats if s["tokens"] > 0]
        return sum(vals) / len(vals) if vals else 0.0

    global_run_red = (100.0 * (sum_runs_before - sum_runs_after) / sum_runs_before) if sum_runs_before > 0 else 0.0
    stats = {
        "trace_path": trace_path,
        "n_layer": n_layer,
        "n_expert": n_expert,
        "window": window,
        "total_records": total_records,
        "valid_layers": n_valid,
        "global": {
            "mean_zipf_alpha": round(avg_field("zipf_alpha"), 4),
            "mean_normalized_entropy": round(avg_field("normalized_entropy"), 4),
            "mean_coverage_top10": round(avg_field("coverage_top10"), 4),
            "mean_coverage_top20": round(avg_field("coverage_top20"), 4),
            "mean_coverage_top30": round(avg_field("coverage_top30"), 4),
            "mean_markov_persistence_rho": round(avg_field("markov_persistence_rho"), 4),
            "total_runs_before": sum_runs_before,
            "total_runs_after": sum_runs_after,
            "mean_runs_before": round(sum_runs_before / sum_tokens, 4) if sum_tokens > 0 else 0.0,
            "mean_runs_after": round(sum_runs_after / sum_tokens, 4) if sum_tokens > 0 else 0.0,
            "run_reduction_pct": round(global_run_red, 2),
            "mean_span_before": round(sum_span_before / sum_tokens, 2) if sum_tokens > 0 else 0.0,
            "mean_span_after": round(sum_span_after / sum_tokens, 2) if sum_tokens > 0 else 0.0,
            "pair_within_window_before": round(sum_pair_near_before / sum_pair_total, 4) if sum_pair_total > 0 else 0.0,
            "pair_within_window_after": round(sum_pair_near_after / sum_pair_total, 4) if sum_pair_total > 0 else 0.0,
        },
        "layers": per_layer_stats,
    }
    return n_layer, n_expert, logical_to_disk, stats


def write_cliques(out_path: str, n_layer: int, n_expert: int, logical_to_disk: List[List[int]]) -> None:
    flat = []
    for il in range(n_layer):
        row = logical_to_disk[il]
        if len(row) != n_expert:
            raise ValueError(f"Layer {il} permutation length mismatch")
        flat.extend(row)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sII", CLIQ_MAGIC, n_layer, n_expert))
        f.write(struct.pack(f"<{len(flat)}i", *flat))


def main() -> int:
    ap = argparse.ArgumentParser(description="BiSPEC-MoE co-activation clique analyzer")
    ap.add_argument("--trace", required=True, help="Input binary routing trace (TRAC0001)")
    ap.add_argument("--out-cliques", required=True, help="Output clique permutation file (CLIQ0001)")
    ap.add_argument("--out-stats", default="", help="Optional JSON path for detailed statistics")
    ap.add_argument("--window", type=int, default=4, help="Greedy tour lookback window W (default: 4)")
    args = ap.parse_args()

    if args.window < 1:
        print("Error: --window must be >= 1", file=sys.stderr)
        return 1

    n_layer, n_expert, l2d, stats = analyze_trace(args.trace, args.window)
    write_cliques(args.out_cliques, n_layer, n_expert, l2d)

    g = stats["global"]
    print(f"[build_cliques] Analyzed {args.trace}: n_layer={n_layer}, n_expert={n_expert}, records={stats['total_records']}, W={args.window}")
    print(f"  Mean Zipf alpha          : {g['mean_zipf_alpha']:.4f}  (norm entropy={g['mean_normalized_entropy']:.4f})")
    print(f"  Mean top-k coverage      : top10%={g['mean_coverage_top10']*100:.2f}%  top20%={g['mean_coverage_top20']*100:.2f}%  top30%={g['mean_coverage_top30']*100:.2f}%")
    print(f"  Mean Markov persistence ρ: {g['mean_markov_persistence_rho']:.4f}")
    print(f"  Contiguous runs (before) : {g['total_runs_before']} (mean {g['mean_runs_before']:.3f}/tok, span {g['mean_span_before']:.2f}, pair<=W {g['pair_within_window_before']*100:.2f}%)")
    print(f"  Contiguous runs (after)  : {g['total_runs_after']} (mean {g['mean_runs_after']:.3f}/tok, span {g['mean_span_after']:.2f}, pair<=W {g['pair_within_window_after']*100:.2f}%)")
    print(f"  Run reduction            : {g['run_reduction_pct']:.2f}%")

    for s in stats["layers"]:
        if s["tokens"] == 0:
            continue
        print(
            f"  [L{s['layer']:02d}] tok={s['tokens']} active={s['active_experts']}/{n_expert} "
            f"zipf={s['zipf_alpha']:.2f} cov={s['coverage_top10']*100:.1f}/{s['coverage_top20']*100:.1f}/{s['coverage_top30']*100:.1f}% "
            f"ρ={s['markov_persistence_rho']:.3f} "
            f"runs={s['mean_runs_before']:.2f}->{s['mean_runs_after']:.2f} ({s['run_reduction_pct']:+.1f}%) "
            f"span={s['mean_span_before']:.1f}->{s['mean_span_after']:.1f}"
        )

    if args.out_stats:
        with open(args.out_stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"[build_cliques] Saved stats JSON to {args.out_stats}")

    print(f"[build_cliques] Wrote clique map to {args.out_cliques}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
