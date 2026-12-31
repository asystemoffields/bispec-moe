#!/usr/bin/env python3
"""
eval_suite.py - Zero-cheating evaluation & latency/TPS benchmark harness.

Supports any running OpenAI-compatible HTTP server (--server-url) or a local
llama-cli / llama-completion binary (--binary --model).

Tasks:
  - gsm8k     : GSM8K subset exact-match accuracy + TPS + TTFT
  - humaneval : HumanEval subset pass@1 (isolated 5s subprocess) + TPS + TTFT
  - tps       : Multi-domain TPS & Latency across:
                  (a) Prose/Essay
                  (b) Python Coding
                  (c) Technical Math/Reasoning
                  (d) Code-Editing / Structured Context (prompt-lookup / spec-decode)
  - all       : Run tps + gsm8k + humaneval sequentially
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.parse
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_GSM8K_PATH = "/home/antigravity/bispec-moe/data/gsm8k_test.jsonl"
DEFAULT_HUMANEVAL_PATH = "/home/antigravity/bispec-moe/data/HumanEval.jsonl"


def percentile(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def mean_opt(vals: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in vals if v is not None]
    return sum(clean) / len(clean) if clean else None


# ---------------------------------------------------------------------------
# Multi-domain TPS prompts
# ---------------------------------------------------------------------------

TPS_DOMAINS: List[Dict[str, str]] = [
    {
        "domain": "prose",
        "label": "Prose / Essay",
        "prompt": (
            "Write a detailed, well-structured historical and technical essay explaining how "
            "memory hierarchy—from CPU registers and L1/L2/L3 caches to DRAM and NVMe SSDs—shaped "
            "the evolution of database storage engines and modern machine learning inference systems. "
            "Cover B-trees, LSM-trees, page caches, and memory-mapped I/O with concrete architectural trade-offs."
        ),
    },
    {
        "domain": "coding",
        "label": "Python Coding",
        "prompt": (
            "Implement a thread-safe, bounded LRU+TTL cache in pure Python 3.12 with O(1) get/put "
            "operations, background-free lazy expiration, hit/miss/eviction statistics, and a decorator "
            "wrapper supporting customizable key functions. Include type annotations and edge-case handling."
        ),
    },
    {
        "domain": "math",
        "label": "Technical Math / Reasoning",
        "prompt": (
            "Solve the following problem step by step with complete mathematical rigor:\n"
            "A Mixture-of-Experts transformer layer has 512 routed experts of which k=10 are activated per token, "
            "plus 1 shared expert always active. Each expert MLP has hidden dimension d_ff=512 and model dimension d=2048 "
            "with SwiGLU (3 weight matrices per expert). Suppose weights are quantized to Q4_K_M (~4.5 bits/weight). "
            "(1) Compute the exact total parameter count and memory footprint of one MoE FFN layer. "
            "(2) If a 48-layer model streams uncached routed experts from NVMe at 3.5 GB/s, derive the maximum "
            "theoretical tokens/sec for batch size 1 assuming zero expert reuse between consecutive tokens, "
            "and compare with the case where an LRU RAM cache of 6.0 GB achieves a 78% expert cache hit rate."
        ),
    },
    {
        "domain": "code_edit",
        "label": "Code-Editing / Structured Context",
        "prompt": textwrap.dedent("""\
            You are given the following Python module `kv_pager.py`. Refactor and extend it cleanly:
            1. Add a `pin_block(block_id: int)` and `unpin_block(block_id: int)` method using reference counts so pinned blocks cannot be evicted.
            2. Update `allocate_block()` to skip pinned blocks during LRU eviction and raise `MemoryError("All KV blocks are pinned")` if none can be evicted.
            3. Add a `stats()` method returning a dictionary of hits, misses, evictions, pinned_count, and free_count.
            Keep all existing signatures, docstrings, and logic intact where unchanged, and output the complete updated `kv_pager.py` file.

            ```python
            from collections import OrderedDict
            from dataclasses import dataclass, field
            from typing import Dict, List, Optional


            @dataclass
            class KVBlock:
                block_id: int
                layer_idx: int
                seq_id: int
                tokens: List[int] = field(default_factory=list)
                dirty: bool = False


            class KVPager:
                \"\"\"Simple LRU KV-cache block manager with fixed capacity.\"\"\"

                def __init__(self, capacity: int) -> None:
                    if capacity <= 0:
                        raise ValueError("capacity must be positive")
                    self.capacity = capacity
                    self._blocks: OrderedDict[int, KVBlock] = OrderedDict()
                    self.hits = 0
                    self.misses = 0
                    self.evictions = 0

                def get_block(self, block_id: int) -> Optional[KVBlock]:
                    blk = self._blocks.get(block_id)
                    if blk is None:
                        self.misses += 1
                        return None
                    self.hits += 1
                    self._blocks.move_to_end(block_id)
                    return blk

                def allocate_block(self, block_id: int, layer_idx: int, seq_id: int) -> KVBlock:
                    if block_id in self._blocks:
                        blk = self._blocks[block_id]
                        self._blocks.move_to_end(block_id)
                        return blk
                    if len(self._blocks) >= self.capacity:
                        evicted_id, _ = self._blocks.popitem(last=False)
                        self.evictions += 1
                    blk = KVBlock(block_id=block_id, layer_idx=layer_idx, seq_id=seq_id)
                    self._blocks[block_id] = blk
                    return blk

                def free_sequence(self, seq_id: int) -> int:
                    to_delete = [bid for bid, blk in self._blocks.items() if blk.seq_id == seq_id]
                    for bid in to_delete:
                        del self._blocks[bid]
                    return len(to_delete)
            ```
        """),
    },
]


# ---------------------------------------------------------------------------
# Inference Backends (HTTP OpenAI-compatible Server & llama-cli/completion)
# ---------------------------------------------------------------------------

class InferenceResult:
    def __init__(
        self,
        text: str,
        reasoning_text: str = "",
        prompt_tokens: Optional[int] = None,
        gen_tokens: Optional[int] = None,
        ttft_ms: Optional[float] = None,
        elapsed_ms: float = 0.0,
        steady_tps: Optional[float] = None,
        overall_tps: Optional[float] = None,
        tpot_ms_list: Optional[List[float]] = None,
        server_timings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.text = text
        self.reasoning_text = reasoning_text
        self.prompt_tokens = prompt_tokens
        self.gen_tokens = gen_tokens
        self.ttft_ms = ttft_ms
        self.elapsed_ms = elapsed_ms
        self.steady_tps = steady_tps
        self.overall_tps = overall_tps
        self.tpot_ms_list = tpot_ms_list or []
        self.server_timings = server_timings or {}


def query_openai_server(
    server_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    api_mode: str = "chat",
    model_name: str = "default",
    system_prompt: Optional[str] = None,
    stop: Optional[List[str]] = None,
    timeout: float = 600.0,
) -> InferenceResult:
    parsed = urllib.parse.urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")

    use_chat = api_mode == "chat"
    endpoint = f"{base_path}/v1/chat/completions" if use_chat else f"{base_path}/v1/completions"

    payload: Dict[str, Any] = {
        "model": model_name,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
    }
    if stop:
        payload["stop"] = stop

    if use_chat:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload["messages"] = messages
    else:
        payload["prompt"] = prompt

    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    t_prev: Optional[float] = None
    t_last: Optional[float] = None
    token_timestamps: List[float] = []
    tpot_ms_list: List[float] = []
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    chunk_count = 0
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    try:
        conn.request(
            "POST",
            endpoint,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} from {endpoint}: {err_body[:500]}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]

            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if use_chat:
                delta = c0.get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            else:
                txt = c0.get("text") or ""
                rtxt = ""

            if txt or rtxt:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                else:
                    if t_prev is not None:
                        tpot_ms_list.append((now - t_prev) * 1000.0)
                t_prev = now
                t_last = now
                token_timestamps.append(now)
                chunk_count += 1
                if txt:
                    content_chunks.append(txt)
                if rtxt:
                    reasoning_chunks.append(rtxt)
    finally:
        conn.close()

    t_end = time.perf_counter()
    elapsed_ms = (t_end - t_start) * 1000.0
    ttft_ms = (t_first - t_start) * 1000.0 if t_first is not None else elapsed_ms

    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n")
    gen_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or chunk_count

    overall_tps: Optional[float] = None
    if gen_tokens and elapsed_ms > 0:
        overall_tps = gen_tokens / (elapsed_ms / 1000.0)

    steady_tps: Optional[float] = None
    if timings.get("predicted_per_second"):
        steady_tps = float(timings["predicted_per_second"])
    elif gen_tokens and gen_tokens > 1 and t_first is not None and t_last is not None and t_last > t_first:
        steady_tps = (gen_tokens - 1) / (t_last - t_first)

    return InferenceResult(
        text="".join(content_chunks),
        reasoning_text="".join(reasoning_chunks),
        prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
        gen_tokens=int(gen_tokens) if gen_tokens is not None else None,
        ttft_ms=ttft_ms,
        elapsed_ms=elapsed_ms,
        steady_tps=steady_tps,
        overall_tps=overall_tps,
        tpot_ms_list=tpot_ms_list,
        server_timings=timings,
    )


def query_llama_binary(
    binary: str,
    model_path: Optional[str],
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    raw_completion: bool = False,
    extra_args: Optional[List[str]] = None,
    timeout: float = 600.0,
) -> InferenceResult:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(prompt)
        prompt_file = tf.name

    try:
        cmd: List[str] = [binary]
        if model_path:
            cmd.extend(["-m", model_path])
        cmd.extend([
            "-f", prompt_file,
            "-n", str(max_tokens),
            "--temp", str(temperature),
            "-s", str(seed),
            "--no-display-prompt",
        ])
        bname = os.path.basename(binary)
        if raw_completion:
            cmd.append("-no-cnv")
        elif "cli" in bname:
            cmd.append("-st")
        if extra_args:
            cmd.extend(extra_args)

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(
                f"{binary} exited with {proc.returncode}: {proc.stderr[-600:]}"
            )

        stderr = proc.stderr
        prompt_tokens: Optional[int] = None
        gen_tokens: Optional[int] = None
        ttft_ms: Optional[float] = None
        steady_tps: Optional[float] = None

        m_prompt = re.search(
            r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", stderr
        )
        if m_prompt:
            ttft_ms = float(m_prompt.group(1))
            prompt_tokens = int(m_prompt.group(2))

        m_eval = re.search(
            r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
            stderr,
        )
        if m_eval:
            eval_ms = float(m_eval.group(1))
            gen_tokens = int(m_eval.group(2))
            steady_tps = float(m_eval.group(3))
            if eval_ms > 0 and gen_tokens > 0:
                tpot = eval_ms / gen_tokens
            else:
                tpot = None
        else:
            tpot = None

        overall_tps = (
            (gen_tokens / (elapsed_ms / 1000.0))
            if (gen_tokens is not None and elapsed_ms > 0)
            else None
        )

        return InferenceResult(
            text=proc.stdout.strip(),
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            ttft_ms=ttft_ms,
            elapsed_ms=elapsed_ms,
            steady_tps=steady_tps,
            overall_tps=overall_tps,
            tpot_ms_list=[tpot] if tpot is not None else [],
        )
    finally:
        try:
            os.unlink(prompt_file)
        except OSError:
            pass


def run_inference(args: argparse.Namespace, prompt: str, max_tokens: int, system_prompt: Optional[str] = None, stop: Optional[List[str]] = None, raw_completion: bool = False) -> InferenceResult:
    if args.server_url:
        api_mode = "completions" if (args.api_mode == "completions" or (args.api_mode == "auto" and raw_completion)) else "chat"
        return query_openai_server(
            server_url=args.server_url,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=args.temp,
            seed=args.seed,
            api_mode=api_mode,
            model_name=args.model_name,
            system_prompt=system_prompt,
            stop=stop,
        )
    extra = shlex.split(args.extra_args) if args.extra_args else []
    return query_llama_binary(
        binary=args.binary,
        model_path=args.model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=args.temp,
        seed=args.seed,
        raw_completion=raw_completion,
        extra_args=extra,
    )


# ---------------------------------------------------------------------------
# GSM8K Parsing & Grading
# ---------------------------------------------------------------------------

def load_gsm8k(path: str, n: Optional[int] = None, offset: int = 0) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if idx < offset:
                idx += 1
                continue
            idx += 1
            obj = json.loads(line)
            items.append(obj)
            if n is not None and len(items) >= n:
                break
    return items


def normalize_number(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip()
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    # Strip trailing % or units if attached
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)", s)
    if not m:
        return None
    num_str = m.group(1)
    try:
        d = Decimal(num_str).normalize()
        # Convert -0 to 0 and avoid scientific notation for normal ints
        if d == 0:
            return "0"
        txt = format(d, "f")
        if "." in txt:
            txt = txt.rstrip("0").rstrip(".")
        return txt
    except InvalidOperation:
        return num_str


def extract_gsm8k_ground_truth(answer_field: str) -> Optional[str]:
    m = re.search(r"####\s*([^\n]+)", answer_field)
    if m:
        return normalize_number(m.group(1))
    return normalize_number(answer_field.splitlines()[-1])


def extract_boxed_contents(text: str) -> List[str]:
    results: List[str] = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1])
        idx = i
    return results


def extract_gsm8k_prediction(text: str) -> Optional[str]:
    if not text:
        return None
    # 1. Explicit #### marker (last match)
    hashes = re.findall(r"####\s*([+-]?\$?\s*[\d,]+(?:\.\d+)?)", text)
    if hashes:
        val = normalize_number(hashes[-1])
        if val is not None:
            return val

    # 2. \boxed{...} (last match)
    boxed = extract_boxed_contents(text)
    if boxed:
        # Look for number inside last boxed expression
        nums = re.findall(r"([+-]?\$?\s*[\d,]+(?:\.\d+)?)", boxed[-1])
        if nums:
            val = normalize_number(nums[-1])
            if val is not None:
                return val

    # 3. Common concluding phrases
    phrase_matches = re.findall(
        r"(?:final\s+answer|the\s+answer|total)\s*(?:is|=|:)\s*\$?\s*([+-]?[\d,]+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        val = normalize_number(phrase_matches[-1])
        if val is not None:
            return val

    # 4. Fallback: last number in response
    all_nums = re.findall(r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", text)
    if all_nums:
        return normalize_number(all_nums[-1])
    return None


def eval_gsm8k(args: argparse.Namespace) -> Dict[str, Any]:
    items = load_gsm8k(args.gsm8k_path, args.n, getattr(args, "offset", 0))
    print(f"\n[GSM8K] Evaluating {len(items)} problems (temp={args.temp}, max_tokens={args.max_tokens}, seed={args.seed})")

    sys_prompt = (
        "Solve the math word problem step by step. "
        "At the very end, put your final numeric answer after #### (e.g. #### 42)."
    )
    results: List[Dict[str, Any]] = []
    correct_count = 0

    for i, item in enumerate(items):
        q = item["question"]
        gt = extract_gsm8k_ground_truth(item["answer"])
        prompt = f"Question: {q}\nLet's think step by step and end with #### <number>."

        res = run_inference(args, prompt, max_tokens=args.max_tokens, system_prompt=sys_prompt)
        full_text = res.text if res.text.strip() else res.reasoning_text
        pred = extract_gsm8k_prediction(full_text)
        is_correct = (pred is not None and gt is not None and pred == gt)
        if is_correct:
            correct_count += 1

        results.append({
            "idx": i,
            "gt": gt,
            "pred": pred,
            "correct": is_correct,
            "prompt_tokens": res.prompt_tokens,
            "gen_tokens": res.gen_tokens,
            "ttft_ms": round(res.ttft_ms, 2) if res.ttft_ms is not None else None,
            "elapsed_ms": round(res.elapsed_ms, 2),
            "overall_tps": round(res.overall_tps, 2) if res.overall_tps is not None else None,
            "steady_tps": round(res.steady_tps, 2) if res.steady_tps is not None else None,
            "question": q,
            "output": full_text,
        })

        status = "OK" if is_correct else "WRONG"
        tps_s = f"{res.steady_tps:.1f}" if res.steady_tps else (f"{res.overall_tps:.1f}" if res.overall_tps else "N/A")
        ttft_s = f"{res.ttft_ms:.0f}ms" if res.ttft_ms is not None else "N/A"
        print(f"  [{i+1:02d}/{len(items):02d}] {status:5s} | gt={gt} pred={pred} | TTFT={ttft_s} TPS={tps_s}")

    acc = 100.0 * correct_count / len(items) if items else 0.0
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    tps_vals = [r["steady_tps"] if r["steady_tps"] is not None else r["overall_tps"] for r in results]
    avg_tps = mean_opt(tps_vals)

    summary = {
        "task": "gsm8k",
        "n": len(items),
        "correct": correct_count,
        "accuracy_pct": round(acc, 2),
        "avg_tps": round(avg_tps, 2) if avg_tps is not None else None,
        "avg_ttft_ms": round(mean_opt(ttfts), 2) if ttfts else None,
        "p50_ttft_ms": round(percentile(ttfts, 50), 2) if ttfts else None,
        "p99_ttft_ms": round(percentile(ttfts, 99), 2) if ttfts else None,
    }
    print(f"[GSM8K Summary] {correct_count}/{len(items)} = {acc:.2f}% | Avg TPS: {summary['avg_tps']} | Avg TTFT: {summary['avg_ttft_ms']} ms")
    return {"summary": summary, "problems": results}


# ---------------------------------------------------------------------------
# HumanEval Parsing & Isolated Execution
# ---------------------------------------------------------------------------

def load_humaneval(path: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
            if n is not None and len(items) >= n:
                break
    return items


def extract_python_completion(prompt: str, entry_point: str, raw_output: str) -> str:
    """Assemble a runnable Python solution from model output + HumanEval prompt."""
    text = raw_output or ""
    # Prefer fenced code block if present
    fences = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fences:
        # Pick fence containing def entry_point if any, else first fence
        chosen = fences[0]
        for fc in fences:
            if f"def {entry_point}" in fc:
                chosen = fc
                break
        code = chosen
    else:
        code = text

    # Strip trailing __main__ or test asserts if appended
    code = re.split(r"\nif\s+__name__\s*==\s*['\"]__main__['\"]\s*:", code)[0]

    # Case 1: Model outputted the full function definition (maybe without prompt's top-level imports)
    if re.search(rf"^def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        # Extract any imports/helper defs from prompt prior to def entry_point
        m_prompt_def = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, flags=re.MULTILINE)
        prefix = prompt[: m_prompt_def.start()] if m_prompt_def else ""
        # Avoid duplicate imports if code already starts with prefix lines
        if prefix.strip() and prefix.strip().splitlines()[0] not in code:
            return prefix + "\n" + code.lstrip("\n")
        return code

    # Case 2: Model outputted only the function body (indented or unindented)
    lines = code.splitlines()
    # Filter out leading non-code prose before first indented line if any
    if lines and not lines[0].startswith((" ", "\t")):
        # Check if later lines are indented; otherwise indent everything by 4 spaces
        if any(l.startswith((" ", "\t")) for l in lines[1:]):
            # Drop leading prose line
            idx = next(i for i, l in enumerate(lines) if l.startswith((" ", "\t")))
            lines = lines[idx:]
        else:
            lines = ["    " + l if l.strip() else "" for l in lines]

    body = "\n".join(lines)
    return prompt.rstrip("\n") + "\n" + body + "\n"


def execute_humaneval_test(program: str, test_code: str, entry_point: str, timeout_sec: float = 5.0) -> Tuple[bool, str]:
    full_script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="heval_") as tmpdir:
        script_path = Path(tmpdir) / "solution_test.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode == 0:
                return True, "passed"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            last_err = err[-1] if err else f"exit={proc.returncode}"
            return False, last_err[:240]
        except subprocess.TimeoutExpired:
            return False, f"TimeoutExpired (>{timeout_sec}s)"


def eval_humaneval(args: argparse.Namespace) -> Dict[str, Any]:
    items = load_humaneval(args.humaneval_path, args.n)
    print(f"\n[HumanEval] Evaluating {len(items)} problems (temp={args.temp}, max_tokens={args.max_tokens}, timeout=5s)")

    sys_prompt = (
        "You are an expert Python programmer. Complete the given Python function cleanly. "
        "Return only valid Python code inside a ```python code block without tests or explanations."
    )

    results: List[Dict[str, Any]] = []
    passed_count = 0

    for i, item in enumerate(items):
        task_id = item["task_id"]
        prompt_code = item["prompt"]
        entry_point = item["entry_point"]
        test_code = item["test"]

        if args.api_mode == "completions":
            user_prompt = prompt_code
            raw_comp = True
            stops = ["\ndef ", "\nclass ", "\nif __name__"]
        else:
            user_prompt = f"Complete the following Python function:\n\n```python\n{prompt_code}```"
            raw_comp = False
            stops = None

        res = run_inference(
            args,
            user_prompt,
            max_tokens=args.max_tokens,
            system_prompt=sys_prompt if not raw_comp else None,
            stop=stops,
            raw_completion=raw_comp,
        )
        raw_out = res.text if res.text.strip() else res.reasoning_text
        assembled = extract_python_completion(prompt_code, entry_point, raw_out)
        passed, status_msg = execute_humaneval_test(assembled, test_code, entry_point, timeout_sec=5.0)
        if passed:
            passed_count += 1

        results.append({
            "task_id": task_id,
            "entry_point": entry_point,
            "passed": passed,
            "status": status_msg,
            "prompt_tokens": res.prompt_tokens,
            "gen_tokens": res.gen_tokens,
            "ttft_ms": round(res.ttft_ms, 2) if res.ttft_ms is not None else None,
            "elapsed_ms": round(res.elapsed_ms, 2),
            "overall_tps": round(res.overall_tps, 2) if res.overall_tps is not None else None,
            "steady_tps": round(res.steady_tps, 2) if res.steady_tps is not None else None,
            "assembled_code": assembled,
        })

        tps_s = f"{res.steady_tps:.1f}" if res.steady_tps else (f"{res.overall_tps:.1f}" if res.overall_tps else "N/A")
        print(f"  [{i+1:02d}/{len(items):02d}] {task_id:14s} | {'PASS' if passed else 'FAIL':4s} | TPS={tps_s} | {status_msg}")

    pass_at_1 = 100.0 * passed_count / len(items) if items else 0.0
    tps_vals = [r["steady_tps"] if r["steady_tps"] is not None else r["overall_tps"] for r in results]
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    avg_tps = mean_opt(tps_vals)

    summary = {
        "task": "humaneval",
        "n": len(items),
        "passed": passed_count,
        "pass_at_1_pct": round(pass_at_1, 2),
        "avg_tps": round(avg_tps, 2) if avg_tps is not None else None,
        "avg_ttft_ms": round(mean_opt(ttfts), 2) if ttfts else None,
    }
    print(f"[HumanEval Summary] pass@1 = {passed_count}/{len(items)} ({pass_at_1:.2f}%) | Avg TPS: {summary['avg_tps']}")
    return {"summary": summary, "problems": results}


# ---------------------------------------------------------------------------
# Multi-domain TPS & Latency Benchmark
# ---------------------------------------------------------------------------

def eval_tps(args: argparse.Namespace) -> Dict[str, Any]:
    print(f"\n[TPS Benchmark] Running {len(TPS_DOMAINS)} domains x {args.tps_repeats} repeat(s) (max_tokens={args.max_tokens})")
    domain_records: List[Dict[str, Any]] = []
    all_tpots: List[float] = []

    for dom in TPS_DOMAINS:
        dom_runs: List[Dict[str, Any]] = []
        for r_idx in range(args.tps_repeats):
            res = run_inference(
                args,
                dom["prompt"],
                max_tokens=args.max_tokens,
                system_prompt="You are a concise, accurate technical assistant.",
            )
            all_tpots.extend(res.tpot_ms_list)
            p50_tpot = percentile(res.tpot_ms_list, 50)
            p99_tpot = percentile(res.tpot_ms_list, 99)
            draft_n = res.server_timings.get("draft_n")
            draft_acc = res.server_timings.get("draft_n_accepted")
            dom_runs.append({
                "repeat": r_idx,
                "prompt_tokens": res.prompt_tokens,
                "gen_tokens": res.gen_tokens,
                "ttft_ms": round(res.ttft_ms, 2) if res.ttft_ms is not None else None,
                "elapsed_ms": round(res.elapsed_ms, 2),
                "overall_tps": round(res.overall_tps, 2) if res.overall_tps is not None else None,
                "steady_tps": round(res.steady_tps, 2) if res.steady_tps is not None else None,
                "p50_tpot_ms": round(p50_tpot, 2) if p50_tpot is not None else None,
                "p99_tpot_ms": round(p99_tpot, 2) if p99_tpot is not None else None,
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
                "draft_accept_pct": round(100.0 * draft_acc / draft_n, 2) if (draft_n and draft_acc is not None) else None,
            })

        avg_ttft = mean_opt([x["ttft_ms"] for x in dom_runs])
        avg_steady = mean_opt([x["steady_tps"] for x in dom_runs])
        avg_overall = mean_opt([x["overall_tps"] for x in dom_runs])
        dom_tpots = [t for x in dom_runs for t in ([x["p50_tpot_ms"]] if x["p50_tpot_ms"] is not None else [])]
        avg_p50 = mean_opt([x["p50_tpot_ms"] for x in dom_runs])
        max_p99 = max([x["p99_tpot_ms"] for x in dom_runs if x["p99_tpot_ms"] is not None], default=None)

        rec = {
            "domain": dom["domain"],
            "label": dom["label"],
            "avg_ttft_ms": round(avg_ttft, 2) if avg_ttft is not None else None,
            "avg_steady_tps": round(avg_steady, 2) if avg_steady is not None else None,
            "avg_overall_tps": round(avg_overall, 2) if avg_overall is not None else None,
            "p50_tpot_ms": round(avg_p50, 2) if avg_p50 is not None else None,
            "p99_tpot_ms": round(max_p99, 2) if max_p99 is not None else None,
            "runs": dom_runs,
        }
        domain_records.append(rec)
        print(
            f"  [{dom['domain']:10s}] TTFT={rec['avg_ttft_ms']}ms | "
            f"Steady TPS={rec['avg_steady_tps']} | Overall TPS={rec['avg_overall_tps']} | "
            f"TPOT P50={rec['p50_tpot_ms']}ms P99={rec['p99_tpot_ms']}ms"
        )

    summary = {
        "task": "tps",
        "domains": len(domain_records),
        "avg_ttft_ms": round(mean_opt([d["avg_ttft_ms"] for d in domain_records]), 2) if domain_records else None,
        "avg_steady_tps": round(mean_opt([d["avg_steady_tps"] for d in domain_records]), 2) if domain_records else None,
        "avg_overall_tps": round(mean_opt([d["avg_overall_tps"] for d in domain_records]), 2) if domain_records else None,
        "p50_tpot_ms": round(percentile(all_tpots, 50), 2) if all_tpots else None,
        "p99_tpot_ms": round(percentile(all_tpots, 99), 2) if all_tpots else None,
    }
    print(
        f"[TPS Summary] Avg Steady TPS={summary['avg_steady_tps']} | "
        f"Avg TTFT={summary['avg_ttft_ms']}ms | Global TPOT P50={summary['p50_tpot_ms']}ms P99={summary['p99_tpot_ms']}ms"
    )
    return {"summary": summary, "domains": domain_records}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="80B MoE Evaluation & TPS/Latency Benchmark Suite")
    target_grp = parser.add_mutually_exclusive_group(required=True)
    target_grp.add_argument("--server-url", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8080)")
    target_grp.add_argument("--binary", help="Path to llama-cli or llama-completion binary")

    parser.add_argument("--model", help="Path to GGUF model (used with --binary)")
    parser.add_argument("--model-name", default="default", help="Model name field for HTTP requests")
    parser.add_argument("--api-mode", choices=["auto", "chat", "completions"], default="auto", help="OpenAI endpoint mode")
    parser.add_argument("--extra-args", default="", help="Extra CLI arguments passed to --binary")

    parser.add_argument(
        "--task",
        required=True,
        choices=["gsm8k", "humaneval", "tps", "all"],
        help="Evaluation task to run",
    )
    parser.add_argument("--n", type=int, default=None, help="Number of examples (default: 40 for gsm8k, 30 for humaneval)")
    parser.add_argument("--offset", type=int, default=0, help="Starting index offset for gsm8k (default: 0)")
    parser.add_argument("--max-tokens", type=int, default=384, help="Max tokens to generate per prompt (default: 384)")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument("--tps-repeats", type=int, default=1, help="Number of repeats per domain for --task tps")
    parser.add_argument("--gsm8k-path", default=DEFAULT_GSM8K_PATH, help="Path to gsm8k_test.jsonl")
    parser.add_argument("--humaneval-path", default=DEFAULT_HUMANEVAL_PATH, help="Path to HumanEval.jsonl")
    parser.add_argument("--json-out", default=None, help="Output JSON report path")

    args = parser.parse_args()

    out: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": {
            "server_url": args.server_url,
            "binary": args.binary,
            "model": args.model,
            "api_mode": args.api_mode,
        },
        "params": {
            "task": args.task,
            "n": args.n,
            "max_tokens": args.max_tokens,
            "temp": args.temp,
            "seed": args.seed,
        },
        "results": {},
    }

    if args.task in ("tps", "all"):
        out["results"]["tps"] = eval_tps(args)
    if args.task in ("gsm8k", "all"):
        gsm_args = argparse.Namespace(**vars(args))
        if gsm_args.n is None:
            gsm_args.n = 40
        out["results"]["gsm8k"] = eval_gsm8k(gsm_args)
    if args.task in ("humaneval", "all"):
        he_args = argparse.Namespace(**vars(args))
        if he_args.n is None:
            he_args.n = 30
        out["results"]["humaneval"] = eval_humaneval(he_args)

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n[eval_suite] Saved report to {p}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
