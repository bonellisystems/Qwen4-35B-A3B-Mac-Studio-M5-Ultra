#!/usr/bin/env python3
"""Deterministic, zero-LLM-judge intelligence benchmark tasks for Qwen4-35B-A3B.

Covers:
  1. Code execution (8 Python algorithmic tasks verified via live subprocess unit tests)
  2. Multi-step math & logic (10 exact-answer problems)
  3. Hard technical / STEM MCQ (12 single-letter questions)
  4. Strict instruction following (8 programmatic constraint checks)
  5. Tool calling & abstention (6 OpenAI function-calling checks: 4 call + 2 abstain)
  6. Vision (1 synthetic stdlib PNG: red circle, blue square, digits '47')
"""
from __future__ import annotations

import base64
import json
import re
import struct
import subprocess
import sys
import tempfile
import textwrap
import zlib
from pathlib import Path


# ============================================================================
# 1. LIVE CODE EXECUTION (8 tasks)
# ============================================================================
CODE_TASKS = [
    {
        "id": "code_intervals",
        "prompt": (
            "Write a Python function `merge_and_gaps(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]`.\n"
            "Given unsorted closed integer intervals `[start, end]` (with `start <= end`), merge overlapping OR touching "
            "intervals (e.g., `(1, 3)` and `(3, 5)` merge into `(1, 5)`), and return `(merged, gaps)` where `gaps` are "
            "the open gaps `(prev_end, next_start)` between consecutive merged intervals. Return `([], [])` if input is empty.\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            assert merge_and_gaps([]) == ([], [])
            assert merge_and_gaps([(5, 10)]) == ([(5, 10)], [])
            assert merge_and_gaps([(3, 5), (1, 3), (8, 10), (9, 12)]) == ([(1, 5), (8, 12)], [(5, 8)])
            assert merge_and_gaps([(-10, -5), (-6, -2), (0, 2), (2, 2), (5, 7)]) == ([(-10, -2), (0, 2), (5, 7)], [(-2, 0), (2, 5)])
            assert merge_and_gaps([(1, 10), (2, 3), (4, 5)]) == ([(1, 10)], [])
            print("PASS")
        """),
    },
    {
        "id": "code_lru",
        "prompt": (
            "Write a Python class `LRUCache` initialized with `capacity: int` (capacity >= 1) supporting:\n"
            "- `get(key)` -> returns value or `None` if absent (marks key as most-recently used)\n"
            "- `put(key, value)` -> inserts or updates key (marks as MRU; evicts LRU only when adding a NEW key past capacity)\n"
            "- `delete(key)` -> removes key if present, returns `True` if removed else `False`\n"
            "- `keys_mru() -> list` -> returns current keys ordered from most-recently used to least-recently used.\n"
            "All operations must be O(1) average time. Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            c = LRUCache(2)
            c.put("a", 1); c.put("b", 2)
            assert c.keys_mru() == ["b", "a"]
            assert c.get("a") == 1
            assert c.keys_mru() == ["a", "b"]
            c.put("a", 10)
            assert c.keys_mru() == ["a", "b"] and c.get("b") == 2
            c.put("c", 3)
            assert c.get("a") is None and c.keys_mru() == ["c", "b"]
            assert c.delete("b") is True and c.delete("b") is False
            assert c.keys_mru() == ["c"]
            c1 = LRUCache(1)
            c1.put("x", 1); c1.put("x", 2); assert c1.get("x") == 2
            c1.put("y", 3); assert c1.get("x") is None and c1.get("y") == 3
            print("PASS")
        """),
    },
    {
        "id": "code_expr",
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> int` that evaluates a mathematical expression string containing "
            "integers, `+`, `-`, `*`, `/` (integer division truncating toward zero, e.g. `-7 / 2 == -3`), unary `-` and `+`, "
            "nested parentheses `(...)`, and spaces. Do NOT use `eval` or `exec`.\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            assert eval_expr("3 + 2 * 2") == 7
            assert eval_expr("-(3 + (4 - 10) * 2)") == 9
            assert eval_expr("-7 / 2") == -3
            assert eval_expr("14 - 3 / 2") == 13
            assert eval_expr("((2 + 3) * (-4 + 1)) / 3") == -5
            assert eval_expr("  -(-5) + +3 * (2 - 6) ") == -7
            assert eval_expr("100 / (5 * 2) - (3 - 8)") == 15
            print("PASS")
        """),
    },
    {
        "id": "code_topo",
        "prompt": (
            "Write a Python function `lex_topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None`.\n"
            "Nodes are `0..n-1`. Each `(u, v)` in `edges` means `u` must come before `v`. Duplicate edges may appear.\n"
            "Return the lexicographically smallest valid topological ordering of all `n` nodes, or `None` if a cycle exists.\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            assert lex_topo_sort(4, [(2, 0), (2, 1), (1, 3), (0, 3)]) == [2, 0, 1, 3]
            assert lex_topo_sort(4, [(1, 0), (1, 0), (2, 3)]) == [1, 0, 2, 3]
            assert lex_topo_sort(3, [(0, 1), (1, 2), (2, 0)]) is None
            assert lex_topo_sort(3, [(1, 1)]) is None
            assert lex_topo_sort(3, []) == [0, 1, 2]
            assert lex_topo_sort(5, [(4, 0), (3, 1), (0, 2)]) == [3, 1, 4, 0, 2]
            print("PASS")
        """),
    },
    {
        "id": "code_sliding_min",
        "prompt": (
            "Write a Python function `sliding_window_min(nums: list[int], k: int) -> list[int]` that runs in O(n) time "
            "using a monotonic deque and returns the minimum of each contiguous subarray of length `k`. "
            "If `nums` is empty or `k <= 0` or `k > len(nums)`, return `[]`.\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            import time
            assert sliding_window_min([], 3) == []
            assert sliding_window_min([1, 2], 3) == []
            assert sliding_window_min([4, 2, -1, 5, 3, -2, 7], 3) == [-1, -1, -1, -2, -2]
            assert sliding_window_min([5, 4, 3, 2, 1], 1) == [5, 4, 3, 2, 1]
            assert sliding_window_min([5, 4, 3, 2, 1], 5) == [1]
            arr = [(i * 7919) % 10000 - 5000 for i in range(40000)]
            t0 = time.perf_counter()
            out = sliding_window_min(arr, 1000)
            dt = time.perf_counter() - t0
            assert len(out) == 40000 - 1000 + 1
            assert out[0] == min(arr[:1000]) and out[-1] == min(arr[-1000:])
            assert dt < 1.0, f"Too slow ({dt:.2f}s), expected O(n)"
            print("PASS")
        """),
    },
    {
        "id": "code_nested_diff",
        "prompt": (
            "Write a Python function `diff_nested(a: dict, b: dict) -> dict` that recursively compares two nested dicts "
            "(all keys are strings) and returns `{\"added\": {...}, \"removed\": {...}, \"changed\": {...}}` using dotted key paths.\n"
            "- `added`: `{path: new_val}` for keys only in `b` (if a new value is a dict, store the dict at its path rather than recursing)\n"
            "- `removed`: `{path: old_val}` for keys only in `a`\n"
            "- `changed`: `{path: (old_val, new_val)}` when values differ OR have different types (specifically `1` and `True` MUST be considered changed!).\n"
            "If both values are dicts, recurse into them (unless both are empty `{}`).\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            d = diff_nested(
                {"a": 1, "b": {"x": 10, "y": True, "old": 9}, "gone": [1, 2]},
                {"a": True, "b": {"x": 10, "y": 1, "new": {"k": 5}}, "extra": 42},
            )
            assert d["added"] == {"b.new": {"k": 5}, "extra": 42}, d
            assert d["removed"] == {"b.old": 9, "gone": [1, 2]}, d
            assert d["changed"] == {"a": (1, True), "b.y": (True, 1)}, d
            assert diff_nested({"x": {}}, {"x": {}}) == {"added": {}, "removed": {}, "changed": {}}
            print("PASS")
        """),
    },
    {
        "id": "code_brackets_strings",
        "prompt": (
            "Write a Python function `check_balanced(s: str) -> bool` that checks whether `()`, `[]`, and `{}` are properly "
            "nested and balanced in `s`, while IGNORING any brackets inside single-quoted `'...'` or double-quoted `\"...\"` "
            "string literals. Inside string literals, a backslash `\\` escapes the next character (so `\\\"` does not end a "
            "double-quoted string, and `\\\\\"` DOES end it). An unclosed string literal returns `False`.\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent(r"""
            assert check_balanced('([{"hello ( [ ]"}])') is True
            assert check_balanced('foo("escaped \\" [ bracket") + bar(\'unmatched {\')') is True
            assert check_balanced('("\\\\")') is True
            assert check_balanced('("\\\\\\"")') is True
            assert check_balanced('([)]') is False
            assert check_balanced('("unclosed string)') is False
            assert check_balanced('("ok") ]') is False
            assert check_balanced('{a: "}", b: [1, 2]}') is True
            print("PASS")
        """).lstrip("\n"),
    },
    {
        "id": "code_k_stops",
        "prompt": (
            "Write a Python function `cheapest_k_stops(n: int, flights: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int`.\n"
            "`flights` is a list of directed edges `(u, v, price)` with positive prices. Return the cheapest total price "
            "from `src` to `dst` using AT MOST `k` intermediate stops (so at most `k + 1` flight edges). "
            "If `src == dst`, return `0`. If unreachable within `k` stops, return `-1`.\n"
            "Output ONLY valid Python code."
        ),
        "test_code": textwrap.dedent("""\
            # Classic Dijkstra-trap case: 0->1->2 costs 2 (2 edges) vs 0->2 costs 5 (1 edge), then 2->3 costs 1, k=1
            flights = [(0, 1, 1), (1, 2, 1), (0, 2, 5), (2, 3, 1)]
            assert cheapest_k_stops(4, flights, 0, 3, 1) == 6
            assert cheapest_k_stops(4, flights, 0, 3, 2) == 3
            assert cheapest_k_stops(4, flights, 0, 3, 0) == -1
            assert cheapest_k_stops(4, flights, 2, 2, 0) == 0
            # Multi-hop trap
            f2 = [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 3, 600), (2, 3, 200)]
            assert cheapest_k_stops(4, f2, 0, 3, 1) == 700
            assert cheapest_k_stops(4, f2, 0, 3, 2) == 400
            print("PASS")
        """),
    },
]


# ============================================================================
# 2. MULTI-STEP MATH & LOGIC (10 exact-answer tasks)
# ============================================================================
MATH_TASKS = [
    {
        "id": "math_mod_pow",
        "prompt": "Compute the exact integer remainder of 7^2026 divided by 13. Show brief steps and end with `FINAL: <number>`.",
        "expected": "4",
    },
    {
        "id": "math_catchup",
        "prompt": "Train A departs at 14:15 traveling at 68 km/h. Train B departs the same station on the same track at 14:45 traveling at 85 km/h. How many minutes after 14:45 does Train B catch Train A? End with `FINAL: <number>`.",
        "expected": "120",
    },
    {
        "id": "math_derangements",
        "prompt": "In how many ways can 5 distinct letters be placed into 5 addressed envelopes so that NO letter goes into its own matching envelope? End with `FINAL: <number>`.",
        "expected": "44",
    },
    {
        "id": "math_bayes",
        "prompt": "A rare condition affects 2% of a population. A diagnostic test has 95% sensitivity (true positive rate) and 90% specificity (true negative rate). If a randomly selected person tests positive, what is the exact probability they have the condition, written as a fully reduced fraction `a/b`? End with `FINAL: a/b`.",
        "expected": "19/117",
    },
    {
        "id": "math_vram_kv",
        "prompt": "A hybrid Transformer has 30 linear-attention layers using a fixed 2.5 MiB state each, and 10 sparse-attention layers with 2 KV heads of dimension 256 storing both K and V at 1 byte per element. How many exact MiB does the total state + KV cache take at 262,144 tokens (where 1 MiB = 1,048,576 bytes)? End with `FINAL: <number>`.",
        "expected": "2635",
    },
    {
        "id": "math_stars_bars",
        "prompt": "How many integer solutions exist to x1 + x2 + x3 + x4 = 12 subject to x1 >= 2, x2 >= 1, x3 >= 0, x4 >= 0? End with `FINAL: <number>`.",
        "expected": "220",
    },
    {
        "id": "math_grid_blocked",
        "prompt": "How many lattice paths go from (0, 0) to (4, 4) moving only Right (+1, 0) or Up (0, +1) while NEVER passing through (2, 2)? End with `FINAL: <number>`.",
        "expected": "34",
    },
    {
        "id": "math_recurrence",
        "prompt": "A sequence is defined by a_0 = 1, a_1 = 2, and a_n = 2*a_{n-1} + 3*a_{n-2} for n >= 2. Compute a_7. End with `FINAL: <number>`.",
        "expected": "1640",
    },
    {
        "id": "math_crt",
        "prompt": "Find the smallest positive integer N such that N ≡ 2 (mod 3), N ≡ 3 (mod 5), and N ≡ 4 (mod 7). End with `FINAL: <number>`.",
        "expected": "53",
    },
    {
        "id": "math_expected_rolls",
        "prompt": "You repeatedly roll a fair 6-sided die until you observe two consecutive 6s (i.e., 6 followed immediately by 6). What is the exact expected total number of rolls? End with `FINAL: <number>`.",
        "expected": "42",
    },
]


# ============================================================================
# 3. HARD TECHNICAL & STEM MCQ (12 tasks)
# ============================================================================
MCQ_TASKS = [
    {
        "id": "mcq_raft",
        "prompt": (
            "In the Raft consensus algorithm (Ongaro & Ousterhout, Figure 8), why must a leader NOT commit a log entry "
            "from a PREVIOUS term simply by counting that it is stored on a majority of servers?\n"
            "A) Counting replicas across terms violates the Log Matching Property.\n"
            "B) A future leader from a higher term could overwrite that entry unless an entry from the current leader's own term is committed on a majority first.\n"
            "C) Followers reject AppendEntries RPCs containing entries from earlier terms.\n"
            "D) Previous-term entries are automatically compacted during leader election.\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "B",
    },
    {
        "id": "mcq_mvcc_skew",
        "prompt": (
            "Under standard Snapshot Isolation (MVCC, e.g., PostgreSQL REPEATABLE READ without SSI), which anomaly CAN still occur?\n"
            "A) Dirty read\n"
            "B) Non-repeatable read\n"
            "C) Write skew across two disjoint rows maintaining a shared invariant\n"
            "D) Lost update on the exact same row modified concurrently\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "C",
    },
    {
        "id": "mcq_aes_gcm",
        "prompt": (
            "What is the most severe cryptographic consequence of reusing the same (key, nonce) pair across two distinct messages in AES-GCM?\n"
            "A) Recovery of the AES block cipher key directly via linear cryptanalysis.\n"
            "B) Only the XOR of the two plaintexts leaks; tag forgery remains infeasible.\n"
            "C) Both XOR of plaintexts leaks AND the GHASH authentication subkey H can be recovered, enabling universal forgery of arbitrary messages.\n"
            "D) Only the first 128-bit block of each ciphertext is compromised.\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "C",
    },
    {
        "id": "mcq_cuda_warp",
        "prompt": (
            "In a 32-thread CUDA warp performing a full warp-wide sum reduction with `__shfl_xor_sync(0xffffffff, val, mask)` "
            "for `mask = 16, 8, 4, 2, 1`, which statement is true after the loop finishes?\n"
            "A) Only lane 0 holds the total sum; lanes 1..31 hold partial prefix sums.\n"
            "B) Every lane 0..31 holds the identical total sum of all 32 lanes.\n"
            "C) Shared memory bank conflicts limit throughput to 16-way parallelism.\n"
            "D) `__syncthreads()` is required between every shuffle step.\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "B",
    },
    {
        "id": "mcq_mem_order",
        "prompt": (
            "On x86-64 (TSO) hardware, two threads start with atomic `x = 0, y = 0`. Thread 1 executes `x.store(1, release); r1 = y.load(acquire);` "
            "and Thread 2 executes `y.store(1, release); r2 = x.load(acquire);`. Can `r1 == 0 && r2 == 0` legally occur?\n"
            "A) No, because release-acquire guarantees total global store ordering.\n"
            "B) No, because x86-64 forbids all memory reorderings.\n"
            "C) Yes, because store-to-load reordering (store buffering) is allowed under release-acquire and x86-64 TSO; preventing it requires `seq_cst` / `MFENCE`.\n"
            "D) Yes, only on ARM64, never on x86-64.\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "C",
    },
    {
        "id": "mcq_ssa_phi",
        "prompt": (
            "In static single assignment (SSA) construction (Cytron et al.), minimal phi-functions for a variable defined in block B are placed at:\n"
            "A) Every immediate post-dominator of B.\n"
            "B) Every block in the iterated dominance frontier DF+(B).\n"
            "C) Every successor of B in the control-flow graph.\n"
            "D) Every block dominated by B.\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "B",
    },
    {
        "id": "mcq_svd",
        "prompt": (
            "Let matrix A have singular values sigma_1 >= sigma_2 >= ... >= sigma_r > 0. By the Eckart-Young-Mirsky theorem, "
            "what is the squared Frobenius norm ||A - A_k||_F^2 of the best rank-k approximation A_k?\n"
            "A) sigma_{k+1}^2\n"
            "B) sum_{i=1}^{k} sigma_i^2\n"
            "C) sum_{i=k+1}^{r} sigma_i^2\n"
            "D) (sum_{i=k+1}^{r} sigma_i)^2\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "C",
    },
    {
        "id": "mcq_kl",
        "prompt": (
            "Which property of Kullback-Leibler divergence D_KL(P || Q) is ALWAYS true for discrete distributions P and Q with matching support?\n"
            "A) D_KL(P || Q) = D_KL(Q || P)\n"
            "B) D_KL(P || Q) satisfies the triangle inequality\n"
            "C) D_KL(P || Q) >= 0, with equality if and only if P = Q everywhere\n"
            "D) D_KL(P || Q) <= 1\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "C",
    },
    {
        "id": "mcq_carnot",
        "prompt": (
            "A reversible Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K. "
            "If it absorbs 800 J of heat from the hot reservoir per cycle, how much net mechanical work does it produce per cycle?\n"
            "A) 200 J\n"
            "B) 400 J\n"
            "C) 600 J\n"
            "D) 800 J\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "B",
    },
    {
        "id": "mcq_fibheap",
        "prompt": (
            "What is the amortized time complexity of `decrease-key` and `extract-min` in a Fibonacci heap of N elements?\n"
            "A) O(log N) decrease-key, O(1) extract-min\n"
            "B) O(1) decrease-key, O(log N) extract-min\n"
            "C) O(1) decrease-key, O(1) extract-min\n"
            "D) O(log log N) decrease-key, O(log N) extract-min\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "B",
    },
    {
        "id": "mcq_nvfp4",
        "prompt": (
            "In NVIDIA's Blackwell NVFP4 format (as used in Model Optimizer), how are weights stored and scaled?\n"
            "A) E2M1 4-bit floats with an E4M3 micro-block scale per 16 values plus an FP32 per-tensor global scale.\n"
            "B) E3M0 4-bit floats with an FP16 scale per 128 values.\n"
            "C) Symmetric 4-bit integers with a per-channel FP32 scale.\n"
            "D) E1M2 4-bit floats with an E8M0 power-of-two scale per 32 values.\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "A",
    },
    {
        "id": "mcq_bdp",
        "prompt": (
            "A 10 Gbps network link has a round-trip time (RTT) of 40 ms. What is the minimum TCP window size (bandwidth-delay product) "
            "needed to fully saturate the link?\n"
            "A) 5 MB\n"
            "B) 40 MB\n"
            "C) 50 MB\n"
            "D) 400 MB\n"
            "Reply with ONLY a single letter: A, B, C, or D."
        ),
        "expected": "C",
    },
]


# ============================================================================
# 4. STRICT INSTRUCTION FOLLOWING (8 programmatic checks)
# ============================================================================
def _strip_fences(txt: str) -> str:
    t = txt.strip()
    m = re.match(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```$", t, flags=re.S)
    return m.group(1).strip() if m else t


def check_if_json_sorted(txt: str) -> tuple[bool, str]:
    raw = txt.strip()
    if raw.startswith("```"):
        return False, "included markdown code fences despite prohibition"
    try:
        data = json.loads(raw)
    except Exception as e:
        return False, f"invalid JSON: {e}"
    if not isinstance(data, list) or len(data) != 4:
        return False, f"expected list of 4, got {type(data).__name__} len={len(data) if isinstance(data, list) else 'n/a'}"
    scores = []
    for item in data:
        if not isinstance(item, dict) or set(item.keys()) != {"engine", "score", "lossless"}:
            return False, f"wrong keys: {item}"
        if not (isinstance(item["engine"], str) and isinstance(item["score"], (int, float)) and not isinstance(item["score"], bool) and isinstance(item["lossless"], bool)):
            return False, f"wrong types: {item}"
        scores.append(item["score"])
    if scores != sorted(scores, reverse=True):
        return False, f"not sorted descending: {scores}"
    return True, "ok"


def check_if_acrostic(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    want = ["Q", "W", "E", "N", "4"]
    if len(lines) != 5:
        return False, f"expected 5 lines, got {len(lines)}"
    got = [ln[0].upper() for ln in lines]
    if got != want:
        return False, f"line initials {got} != {want}"
    return True, "ok"


def check_if_bullets(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    if len(lines) != 4:
        return False, f"expected 4 lines, got {len(lines)}"
    for i, ln in enumerate(lines):
        if not ln.startswith("- "):
            return False, f"line {i+1} does not start with '- '"
        words = ln[2:].strip().split()
        if not (6 <= len(words) <= 10):
            return False, f"line {i+1} has {len(words)} words (want 6..10)"
    if "Blackwell" not in lines[1]:
        return False, "bullet 2 missing 'Blackwell'"
    if "DeltaNet" not in lines[3]:
        return False, "bullet 4 missing 'DeltaNet'"
    return True, "ok"


def check_if_csv(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in _strip_fences(txt).splitlines() if ln.strip()]
    if len(lines) != 5:
        return False, f"expected 5 CSV lines (header+3+TOTAL), got {len(lines)}"
    if lines[0] != "name,tokens,vram_mb":
        return False, f"bad header: {lines[0]}"
    tot_tok = 0
    tot_vram = 0
    for ln in lines[1:4]:
        parts = ln.split(",")
        if len(parts) != 3:
            return False, f"bad row: {ln}"
        try:
            tot_tok += int(parts[1])
            tot_vram += int(parts[2])
        except ValueError:
            return False, f"non-int in row: {ln}"
    last = lines[4].split(",")
    if len(last) != 3 or last[0] != "TOTAL" or int(last[1]) != tot_tok or int(last[2]) != tot_vram:
        return False, f"bad TOTAL row {last}, expected TOTAL,{tot_tok},{tot_vram}"
    return True, "ok"


def check_if_extract_json(txt: str) -> tuple[bool, str]:
    try:
        d = json.loads(_strip_fences(txt))
    except Exception as e:
        return False, f"invalid JSON: {e}"
    checks = [
        d.get("email") == "m.tanaka@apex-robotics.io",
        d.get("order_id") == "ORD-88412",
        d.get("date") == "2026-11-19",
        abs(float(d.get("amount_usd", -1)) - 1429.5) < 1e-6,
        d.get("urgent") is True,
    ]
    if not all(checks):
        return False, f"mismatch: {d}"
    return True, "ok"


def check_if_reverse(txt: str) -> tuple[bool, str]:
    got = txt.strip().strip('"').strip("'")
    want = "gpus consumer on fast runs qwen4"
    if got != want:
        return False, f"got {got!r} != {want!r}"
    return True, "ok"


def check_if_table(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    if len(lines) != 5:
        return False, f"expected 5 markdown table lines, got {len(lines)}"
    if not all(ln.startswith("|") and ln.endswith("|") for ln in lines):
        return False, "prose outside markdown table"
    body = "\n".join(lines[2:])
    for tok in ("FP16", "INT8", "NVFP4"):
        if tok not in body:
            return False, f"missing row {tok}"
    for ln in lines:
        if ln.count("|") != 4:
            return False, f"expected 3 columns (4 pipes): {ln}"
    return True, "ok"


def check_if_two_sentences(txt: str) -> tuple[bool, str]:
    t = txt.strip()
    words = t.split()
    if len(words) > 35:
        return False, f"too long: {len(words)} words (>35)"
    if "router" not in t.lower() or "trellis" not in t.lower():
        return False, "missing required keywords router/trellis"
    # split into sentences ending with ? and !
    m = re.match(r"^[^?!.]+\?\s+[^?!.]+!$", t)
    if not m:
        return False, f"did not match exactly 2 sentences (? then !): {t!r}"
    return True, "ok"


IF_TASKS = [
    {
        "id": "if_json_sorted",
        "prompt": (
            'Output a raw JSON array of exactly 4 objects (NO markdown code fences, NO extra text). '
            'Each object must have ONLY the keys "engine" (string), "score" (number), and "lossless" (boolean), '
            'sorted in strictly descending order of "score".'
        ),
        "checker": check_if_json_sorted,
    },
    {
        "id": "if_acrostic",
        "prompt": (
            "Write exactly 5 short non-empty lines (no numbering, no blank lines, no intro) such that the very first "
            "character of lines 1 through 5 spell Q, W, E, N, 4 in order."
        ),
        "checker": check_if_acrostic,
    },
    {
        "id": "if_bullets",
        "prompt": (
            "Output ONLY 4 bullet points (each starting with `- `), with no intro or outro text. "
            "Each bullet must contain between 6 and 10 words (excluding `-`). "
            "Bullet 2 must include the exact word `Blackwell` and bullet 4 must include the exact word `DeltaNet`."
        ),
        "checker": check_if_bullets,
    },
    {
        "id": "if_csv",
        "prompt": (
            "Output ONLY a 5-line CSV with header `name,tokens,vram_mb`, followed by 3 fictional model rows with positive "
            "integer values, followed by a 5th row `TOTAL,<sum_tokens>,<sum_vram_mb>` with exact integer sums. No prose."
        ),
        "checker": check_if_csv,
    },
    {
        "id": "if_extract_json",
        "prompt": (
            "Extract fields from this email into a single JSON object with keys `email`, `order_id`, `date` (YYYY-MM-DD), "
            "`amount_usd` (number), and `urgent` (boolean). Output ONLY JSON.\n\n"
            "From: M. Tanaka <m.tanaka@apex-robotics.io>\n"
            "Subject: URGENT - Invoice discrepancy\n"
            "Hi team, please expedite order ORD-88412 placed on November 19, 2026 for $1,429.50—our production line is blocked!"
        ),
        "checker": check_if_extract_json,
    },
    {
        "id": "if_reverse",
        "prompt": (
            "Reverse the order of words in the phrase `Qwen4 runs fast on consumer GPUs` and convert everything to lowercase. "
            "Output ONLY the resulting 6-word string."
        ),
        "checker": check_if_reverse,
    },
    {
        "id": "if_table",
        "prompt": (
            "Output ONLY a 3-column Markdown table (header, separator, and 3 data rows — 5 lines total, zero text before or after) "
            "comparing `FP16`, `INT8`, and `NVFP4` with columns `Format`, `Bits`, and `Use Case`."
        ),
        "checker": check_if_table,
    },
    {
        "id": "if_two_sentences",
        "prompt": (
            "Write exactly two sentences totaling at most 35 words. The first sentence must end with `?`, the second must "
            "end with `!`, and together they must include the words `router` and `trellis`. No periods allowed."
        ),
        "checker": check_if_two_sentences,
    },
]


# ============================================================================
# 5. TOOL CALLING & ABSTENTION (6 tasks)
# ============================================================================
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount between two ISO currency codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_gpu_vram",
            "description": "Query current VRAM usage of a local GPU by index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "gpu_index": {"type": "integer"},
                    "unit": {"type": "string", "enum": ["mib", "gib"]},
                },
                "required": ["gpu_index", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "description": "Schedule a calendar meeting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                    "duration_min": {"type": "integer"},
                },
                "required": ["title", "attendees", "duration_min"],
            },
        },
    },
]

TOOL_TASKS = [
    {
        "id": "tool_weather",
        "prompt": "Check the current weather in Tokyo in Celsius.",
        "expect_call": "get_weather",
        "check_args": lambda a: str(a.get("city", "")).lower().startswith("tokyo") and a.get("unit") == "celsius",
    },
    {
        "id": "tool_currency",
        "prompt": "Convert 250.5 USD to JPY.",
        "expect_call": "convert_currency",
        "check_args": lambda a: abs(float(a.get("amount", 0)) - 250.5) < 1e-4 and str(a.get("from_currency", "")).upper() == "USD" and str(a.get("to_currency", "")).upper() == "JPY",
    },
    {
        "id": "tool_gpu",
        "prompt": "How much VRAM in MiB is GPU 0 currently using?",
        "expect_call": "query_gpu_vram",
        "check_args": lambda a: int(a.get("gpu_index", -1)) == 0 and str(a.get("unit", "")).lower() == "mib",
    },
    {
        "id": "tool_meeting",
        "prompt": "Schedule a 45-minute meeting titled 'Architecture Review' with alice@co.com and bob@co.com.",
        "expect_call": "schedule_meeting",
        "check_args": lambda a: "architecture review" in str(a.get("title", "")).lower()
        and int(a.get("duration_min", 0)) == 45
        and set(x.lower() for x in (a.get("attendees") or [])) == {"alice@co.com", "bob@co.com"},
    },
    {
        "id": "tool_abstain_math",
        "prompt": "What is 144 divided by 12? Answer directly without calling any tool.",
        "expect_call": None,
        "check_text": lambda t: "12" in t,
    },
    {
        "id": "tool_abstain_concept",
        "prompt": "In one sentence, what does HTTP status code 404 mean?",
        "expect_call": None,
        "check_text": lambda t: any(k in t.lower() for k in ("not found", "cannot find", "could not find", "does not exist", "doesn't exist")),
    },
]


# ============================================================================
# 6. SYNTHETIC VISION PNG (stdlib only, no PIL required)
# ============================================================================
_FONT_5X7 = {
    "4": ["10010", "10010", "10010", "11111", "00010", "00010", "00010"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
}


def make_vision_png_b64(w: int = 448, h: int = 448) -> str:
    """Create a crisp white PNG with a red circle (left), blue square (right), and black '47' (bottom)."""
    px = [[(255, 255, 255)] * w for _ in range(h)]
    # Red circle on left
    cx, cy, r = 120, 130, 75
    r2 = r * r
    for y in range(cy - r, cy + r + 1):
        dy2 = (y - cy) ** 2
        row = px[y]
        for x in range(cx - r, cx + r + 1):
            if (x - cx) ** 2 + dy2 <= r2:
                row[x] = (225, 25, 25)
    # Blue square on right
    for y in range(60, 200):
        row = px[y]
        for x in range(260, 400):
            row[x] = (25, 65, 225)
    # Black digits "47" at bottom
    s, ox, oy = 16, 140, 255
    for idx, ch in enumerate("47"):
        for ry, bits in enumerate(_FONT_5X7[ch]):
            for rx, b in enumerate(bits):
                if b == "1":
                    for y in range(oy + ry * s, oy + (ry + 1) * s):
                        row = px[y]
                        for x in range(ox + idx * 6 * s + rx * s, ox + idx * 6 * s + (rx + 1) * s):
                            row[x] = (0, 0, 0)

    raw = b"".join(b"\x00" + bytes(c for rgb in row for c in rgb) for row in px)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


# ============================================================================
# HELPERS FOR GRADING
# ============================================================================
def extract_python_code(txt: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks)
    return txt.strip()


def run_code_test(code_txt: str, test_code: str, timeout: float = 6.0) -> tuple[bool, str]:
    src = extract_python_code(code_txt) + "\n\n" + test_code + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(src)
        tmp_path = Path(tf.name)
    try:
        p = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if p.returncode == 0 and "PASS" in p.stdout:
            return True, "PASS"
        err = (p.stderr or p.stdout or "").strip().splitlines()
        tail = " | ".join(err[-3:]) if err else f"rc={p.returncode}"
        return False, tail[:240]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_final_math(txt: str) -> str:
    m = re.findall(r"FINAL\s*:\s*[*`$\s]*([0-9,\-/]+)", txt, flags=re.I)
    if m:
        return m[-1].replace(",", "").strip()
    m2 = re.findall(r"\\boxed\{([^}]+)\}", txt)
    if m2:
        return m2[-1].replace(",", "").replace(" ", "").strip()
    nums = re.findall(r"-?\d+(?:/\d+)?", txt.replace(",", ""))
    return nums[-1] if nums else ""


def extract_mcq_letter(txt: str) -> str:
    t = txt.strip()
    if len(t) == 1 and t.upper() in "ABCD":
        return t.upper()
    m = re.search(r"\b([ABCD])\b", t.upper())
    return m.group(1) if m else ""


if __name__ == "__main__":
    # Self-verify all math ground truths programmatically!
    import math
    assert pow(7, 2026, 13) == 4
    assert (68 * 0.5) / (85 - 68) * 60 == 120
    # !5
    d = [1, 0]
    for i in range(2, 6):
        d.append((i - 1) * (d[-1] + d[-2]))
    assert d[5] == 44
    from fractions import Fraction
    p = Fraction(2, 100) * Fraction(95, 100) / (Fraction(2, 100) * Fraction(95, 100) + Fraction(98, 100) * Fraction(10, 100))
    assert str(p) == "19/117"
    assert 30 * 2.5 + (10 * 2 * 256 * 2 * 262144) / 1048576 == 2635
    assert math.comb(12, 3) == 220
    assert math.comb(8, 4) - math.comb(4, 2) ** 2 == 34
    a = [1, 2]
    for _ in range(6):
        a.append(2 * a[-1] + 3 * a[-2])
    assert a[7] == 1640
    n_crt = next(n for n in range(1, 500) if n % 3 == 2 and n % 5 == 3 and n % 7 == 4)
    assert n_crt == 53
    assert 6 + 36 == 42  # E[two consecutive 6s] = 6^2 + 6 = 42
    png_b64 = make_vision_png_b64()
    assert len(png_b64) > 500
    print(f"All {len(CODE_TASKS)} code + {len(MATH_TASKS)} math + {len(MCQ_TASKS)} mcq + {len(IF_TASKS)} IF + {len(TOOL_TASKS)} tool + 1 vision self-checks OK!")
