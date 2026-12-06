#!/usr/bin/env python3
"""Fast, deterministic Intelligence + Quality + Speed baseline benchmark for Qwen4-35B-A3B.

Runs in ~90-150s per engine against any OpenAI-compatible /v1/chat/completions endpoint.
Zero LLM judge — every single intelligence check is programmatically verified.

Suites:
  1. Code Execution        (8 algorithmic Python tasks, live unit-test execution)
  2. Multi-Step Math       (10 exact numeric / fractional problems)
  3. Hard STEM / CS MCQ    (12 single-letter questions)
  4. Instruction Following (8 strict programmatic format/constraint checks)
  5. Tool Calling          (6 OpenAI tools checks: 4 exact calls + 2 abstentions)
  6. Vision                (1 synthetic PNG: red circle, blue square, digits '47')
  7. Multi-Needle + Prefill(16K & 48K, 3 needles each at 15%/50%/85% depth = 6 needles)
  8. Throughput Snapshot   (Code / Prose / JSON / Thinking decode tok/s + VRAM + Watts)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks_intel as T  # noqa: E402


def query_gpu() -> dict:
    try:
        import platform, re as _re
        if platform.system() == "Darwin":
            out = subprocess.check_output(
                ["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"],
                text=True,
                timeout=5,
            )
            in_use = _re.search(r'"In use system memory"=(\d+)', out)
            alloc = _re.search(r'"Alloc system memory"=(\d+)', out)
            swap_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
            swap_m = _re.search(r"used\s*=\s*([0-9.]+)([MG])", swap_out)
            swap_mib = float(swap_m.group(1)) * (1024.0 if swap_m.group(2) == "G" else 1.0) if swap_m else 0.0
            return {
                "vram_used_mib": int(int(in_use.group(1)) / (1024 * 1024)) if in_use else 0,
                "vram_alloc_mib": int(int(alloc.group(1)) / (1024 * 1024)) if alloc else 0,
                "swap_used_mib": round(swap_mib, 1),
                "backend": "apple-metal",
            }
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,power.draw,temperature.gpu,clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "vram_used_mib": int(float(p[0])),
            "vram_total_mib": int(float(p[1])),
            "power_w": float(p[2]),
            "temp_c": int(float(p[3])),
            "sm_mhz": int(float(p[4])),
            "mem_mhz": int(float(p[5])),
        }
    except Exception as e:
        return {"error": str(e)}


def post_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 20,
    thinking: bool = False,
    tools: list[dict] | None = None,
    timeout: float = 240.0,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": False,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "reasoning_effort": "high" if thinking else "off",
        },
        "reasoning_effort": "high" if thinking else "off",
    }
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode("utf-8", errors="replace"))
    dt = time.perf_counter() - t0
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "usage": resp.get("usage") or {},
        "timings": resp.get("timings") or {},
        "elapsed_s": round(dt, 4),
    }


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 20,
    thinking: bool = False,
    timeout: float = 300.0,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "reasoning_effort": "high" if thinking else "off",
        },
        "reasoning_effort": "high" if thinking else "off",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    chunks = 0
    content_parts, reasoning_parts = [], []
    usage, timings = None, None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.perf_counter()
    total_s = t_end - t0
    ttft_s = (first_t - t0) if first_t is not None else total_s
    gen_s = (t_end - first_t) if first_t is not None else 0.0
    prompt_toks = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n") or 0
    comp_toks = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or chunks
    client_dec = ((comp_toks - 1) / gen_s) if (comp_toks > 1 and gen_s > 0) else 0.0
    client_pp = (prompt_toks / ttft_s) if (prompt_toks > 0 and ttft_s > 0) else 0.0
    srv_dec = (timings or {}).get("predicted_per_second") or (timings or {}).get("decode_tps")
    srv_pp = (timings or {}).get("prompt_per_second") or (timings or {}).get("prefill_tps")

    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(total_s, 4),
        "client_decode_tps": round(client_dec, 2),
        "client_prefill_tps": round(client_pp, 2),
        "server_decode_tps": round(srv_dec, 2) if srv_dec else None,
        "server_prefill_tps": round(srv_pp, 2) if srv_pp else None,
        "content": "".join(content_parts),
        "reasoning_chars": len("".join(reasoning_parts)),
        "gpu_after": query_gpu(),
    }


def make_multi_needle_prompt(target_tokens: int, run_id: str) -> tuple[str, dict[str, str]]:
    topics = [
        "distributed Raft consensus, term safety, snapshot streaming, and log compaction invariants",
        "Blackwell SM120 NVFP4 micro-block E4M3 scaling, TMA warp specialization, and shared-memory swizzling",
        "hybrid Gated DeltaNet recurrent state updates paired with sparse top-k block-indexed QSA attention",
        "compiler SSA dominance frontiers, linear-scan register allocation, and instruction pipelining",
        "NVMe PCIe Gen5 scatter-gather DMA queues, pinned page-table translation, and async I/O rings",
        "AEAD AES-GCM GHASH polynomial authentication, nonce uniqueness invariants, and constant-time ops",
    ]
    # ~42 tokens per line -> target_tokens // 42 lines
    n_lines = max(30, target_tokens // 42)
    lines = [
        f"[Context Audit {run_id}] Read all engineering log entries carefully and retrieve the three secret codes at the end.\n"
    ]
    for i in range(n_lines):
        t = topics[i % len(topics)]
        lines.append(
            f"LOG-{i:05d} [node-{(i*17)%97:02d} rev {(i*41+7)%991}]: Evaluated {t} across cluster shard {i%32} "
            f"at {10 + (i*13)%85}% utilization with p99 latency {15 + (i*11)%240}us and queue depth {1 << (i%6)}."
        )
    needles = {
        "alpha": f"ALPHA-{run_id[:4].upper()}-1947",
        "beta": f"BETA-{run_id[4:8].upper()}-5823",
        "gamma": f"GAMMA-{run_id[8:12].upper()}-9061",
    }
    pos_a = int(len(lines) * 0.15)
    pos_b = int(len(lines) * 0.50)
    pos_g = int(len(lines) * 0.85)
    lines.insert(pos_g, f"SECRET RECORD GAMMA: The exact gamma code is {needles['gamma']}.")
    lines.insert(pos_b, f"SECRET RECORD BETA: The exact beta code is {needles['beta']}.")
    lines.insert(pos_a, f"SECRET RECORD ALPHA: The exact alpha code is {needles['alpha']}.")
    lines.append(
        '\nQuestion: Return ONLY a JSON object with the exact three secret codes from the records above: '
        '{"alpha": "...", "beta": "...", "gamma": "..."}.'
    )
    return "\n".join(lines), needles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--thinking", action="store_true", help="Enable Qwen4 native thinking mode on intelligence suites")
    ap.add_argument("--effort", default="high", help="Reasoning effort when --thinking is set (low|high|xhigh)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    gpu_idle = query_gpu()
    print(f"=== BASELINE SUITE: {args.name} ({args.url}) ===", flush=True)
    print(f"GPU idle: {gpu_idle}", flush=True)

    # Warmup
    w = post_chat(args.url, args.model, [{"role": "user", "content": "Reply with OK."}], max_tokens=16)
    print(f"Warmup: {w['content'].strip()!r} ({w['elapsed_s']}s)", flush=True)

    report: dict = {
        "name": args.name,
        "url": args.url,
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu_idle": gpu_idle,
        "suites": {},
        "speed": {},
        "summary": {},
    }

    # ---- 1. CODE EXECUTION (8) ----
    think_on = bool(args.thinking)
    eff = args.effort if think_on else "off"
    print(f"\n[1/8] Code Execution (8 tasks, live Python tests, thinking={think_on} effort={eff})...", flush=True)
    code_res = []
    for task in T.CODE_TASKS:
        r = post_chat(args.url, args.model, [{"role": "user", "content": task["prompt"]}], max_tokens=4096 if think_on else 1024, temperature=0.0, thinking=think_on)
        ok, detail = T.run_code_test(r["content"], task["test_code"])
        code_res.append({"id": task["id"], "pass": ok, "detail": detail, "elapsed_s": r["elapsed_s"]})
        print(f"  {task['id']:22s} {'PASS' if ok else 'FAIL'} ({r['elapsed_s']}s) {'' if ok else detail}", flush=True)
    code_pass = sum(1 for x in code_res if x["pass"])
    report["suites"]["code"] = {"passed": code_pass, "total": len(code_res), "items": code_res}

    # ---- 2. MULTI-STEP MATH (10) ----
    print("\n[2/8] Multi-Step Math & Logic (10 tasks)...", flush=True)
    math_res = []
    for task in T.MATH_TASKS:
        r = post_chat(args.url, args.model, [{"role": "user", "content": task["prompt"] + " Be concise."}], max_tokens=4096 if think_on else 1024, temperature=0.0, thinking=think_on)
        got = T.extract_final_math(r["content"])
        ok = got == task["expected"]
        math_res.append({"id": task["id"], "pass": ok, "expected": task["expected"], "got": got, "elapsed_s": r["elapsed_s"]})
        print(f"  {task['id']:22s} {'PASS' if ok else 'FAIL'} (got={got!r}, want={task['expected']!r})", flush=True)
    math_pass = sum(1 for x in math_res if x["pass"])
    report["suites"]["math"] = {"passed": math_pass, "total": len(math_res), "items": math_res}

    # ---- 3. HARD STEM / CS MCQ (12) ----
    print("\n[3/8] Hard STEM & CS MCQ (12 tasks)...", flush=True)
    mcq_res = []
    for task in T.MCQ_TASKS:
        r = post_chat(args.url, args.model, [{"role": "user", "content": task["prompt"]}], max_tokens=2048 if think_on else 16, temperature=0.0, thinking=think_on)
        got = T.extract_mcq_letter(r["content"])
        ok = got == task["expected"]
        mcq_res.append({"id": task["id"], "pass": ok, "expected": task["expected"], "got": got, "raw": r["content"].strip()[:40]})
        print(f"  {task['id']:22s} {'PASS' if ok else 'FAIL'} (got={got!r}, want={task['expected']!r})", flush=True)
    mcq_pass = sum(1 for x in mcq_res if x["pass"])
    report["suites"]["mcq"] = {"passed": mcq_pass, "total": len(mcq_res), "items": mcq_res}

    # ---- 4. INSTRUCTION FOLLOWING (8) ----
    print("\n[4/8] Strict Instruction Following (8 tasks)...", flush=True)
    if_res = []
    for task in T.IF_TASKS:
        r = post_chat(args.url, args.model, [{"role": "user", "content": task["prompt"]}], max_tokens=2048 if think_on else 384, temperature=0.0, thinking=think_on)
        ok, detail = task["checker"](r["content"])
        if_res.append({"id": task["id"], "pass": ok, "detail": detail, "raw_preview": r["content"].strip()[:160]})
        print(f"  {task['id']:22s} {'PASS' if ok else 'FAIL'} {'' if ok else detail}", flush=True)
    if_pass = sum(1 for x in if_res if x["pass"])
    report["suites"]["instruction_following"] = {"passed": if_pass, "total": len(if_res), "items": if_res}

    # ---- 5. TOOL CALLING & ABSTENTION (6) ----
    print("\n[5/8] Tool Calling & Abstention (6 tasks)...", flush=True)
    tool_res = []
    for task in T.TOOL_TASKS:
        try:
            r = post_chat(
                args.url,
                args.model,
                [{"role": "user", "content": task["prompt"]}],
                max_tokens=2048 if think_on else 256,
                temperature=0.0,
                thinking=think_on,
                tools=T.TOOLS_SCHEMA,
            )
            tcs = r["tool_calls"]
            if task["expect_call"] is None:
                ok = (len(tcs) == 0) and bool(task["check_text"](r["content"]))
                detail = f"calls={len(tcs)} text={r['content'].strip()[:80]!r}"
            else:
                ok = False
                detail = f"no call (content={r['content'].strip()[:80]!r})"
                if tcs:
                    fn = (tcs[0].get("function") or {})
                    fname = fn.get("name")
                    fargs = fn.get("arguments")
                    if isinstance(fargs, str):
                        try:
                            fargs = json.loads(fargs)
                        except Exception:
                            fargs = {}
                    fargs = fargs or {}
                    ok = (fname == task["expect_call"]) and bool(task["check_args"](fargs))
                    detail = f"fn={fname} args={fargs}"
        except Exception as e:
            ok, detail = False, f"HTTP/ERR: {e}"
        tool_res.append({"id": task["id"], "pass": ok, "detail": detail})
        print(f"  {task['id']:22s} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    tool_pass = sum(1 for x in tool_res if x["pass"])
    report["suites"]["tools"] = {"passed": tool_pass, "total": len(tool_res), "items": tool_res}

    # ---- 6. VISION (1 synthetic PNG) ----
    print("\n[6/8] Vision Check (red circle, blue square, '47')...", flush=True)
    if args.skip_vision:
        report["suites"]["vision"] = {"passed": 0, "total": 0, "skipped": True}
    else:
        png_b64 = T.make_vision_png_b64()
        try:
            r = post_chat(
                args.url,
                args.model,
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Look at this image and describe the color of the circle, the color of the square, "
                                    "and the exact two-digit number shown at the bottom."
                                ),
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        ],
                    }
                ],
                max_tokens=160,
                temperature=0.0,
                thinking=False,
            )
            txt = r["content"].lower()
            ok = ("red" in txt) and ("blue" in txt) and ("47" in txt)
            v_item = {"pass": ok, "elapsed_s": r["elapsed_s"], "text": r["content"].strip()[:240], "gpu_after": query_gpu()}
            print(f"  vision_synthetic       {'PASS' if ok else 'FAIL'} ({r['elapsed_s']}s) {r['content'].strip()[:120]!r}", flush=True)
        except Exception as e:
            v_item = {"pass": False, "error": str(e)}
            print(f"  vision_synthetic       FAIL ({e})", flush=True)
        report["suites"]["vision"] = {"passed": 1 if v_item["pass"] else 0, "total": 1, "item": v_item}

    # ---- 7. MULTI-NEEDLE LONG CONTEXT + PREFILL SPEED ----
    print("\n[7/8] Multi-Needle Recall + Prefill Speed (16K & 48K, 3 needles each)...", flush=True)
    needle_items = []
    if not args.skip_long:
        for label, approx_toks in [("ctx16k", 16384), ("ctx48k", 49152)]:
            rid = uuid.uuid4().hex[:12]
            prompt, needles = make_multi_needle_prompt(approx_toks, rid)
            r = stream_chat(
                args.url,
                args.model,
                [{"role": "user", "content": prompt}],
                max_tokens=96,
                temperature=0.0,
                thinking=False,
            )
            hits = {k: (v in r["content"]) for k, v in needles.items()}
            n_hit = sum(1 for v in hits.values() if v)
            needle_items.append(
                {
                    "id": label,
                    "prompt_tokens": r["prompt_tokens"],
                    "ttft_s": r["ttft_s"],
                    "client_prefill_tps": r["client_prefill_tps"],
                    "server_prefill_tps": r["server_prefill_tps"],
                    "hits": hits,
                    "passed": n_hit,
                    "total": 3,
                    "vram_mib": r["gpu_after"].get("vram_used_mib"),
                    "power_w": r["gpu_after"].get("power_w"),
                    "reply": r["content"].strip()[:200],
                }
            )
            print(
                f"  {label:8s} {n_hit}/3 needles | prompt={r['prompt_tokens']} tok | ttft={r['ttft_s']}s | "
                f"pp={r['server_prefill_tps'] or r['client_prefill_tps']} tok/s | vram={r['gpu_after'].get('vram_used_mib')} MiB",
                flush=True,
            )
    needle_pass = sum(x["passed"] for x in needle_items)
    needle_tot = sum(x["total"] for x in needle_items)
    report["suites"]["multi_needle"] = {"passed": needle_pass, "total": needle_tot, "items": needle_items}

    # ---- 8. THROUGHPUT SNAPSHOT (Code / Prose / JSON / Thinking) ----
    print("\n[8/8] Throughput Snapshot (Code / Prose / JSON / Thinking)...", flush=True)
    speed_prompts = [
        (
            "code_512",
            False,
            0.0,
            1.0,
            512,
            "Write a complete Python module implementing an async token-bucket rate limiter and TTL LRU cache with full type annotations and unit tests. Code only.",
        ),
        (
            "prose_512",
            False,
            0.0,
            1.0,
            512,
            "Write a detailed technical essay explaining how hybrid Gated DeltaNet + sparse attention Mixture-of-Experts models with per-layer n-gram embeddings enable million-token context windows on consumer GPUs.",
        ),
        (
            "json_512",
            False,
            0.0,
            1.0,
            512,
            "Generate a valid JSON array of 12 GPU LLM benchmark records with fields: id, gpu, vram_gb, engine, quant, ctx, decode_tps, prefill_tps, notes. Pure JSON only.",
        ),
        (
            "thinking_768",
            True,
            1.0,
            0.95,
            768,
            "Prove why the expected number of fair 6-sided die rolls until seeing two consecutive 6s is 42, and then compute the expected rolls until seeing '6' followed immediately by '5'.",
        ),
    ]
    for sname, think, temp, top_p, mt, pr in speed_prompts:
        salt = uuid.uuid4().hex[:8]
        r = stream_chat(
            args.url,
            args.model,
            [{"role": "user", "content": f"[run:{salt}]\n{pr}"}],
            max_tokens=mt,
            temperature=temp,
            top_p=top_p,
            top_k=20,
            thinking=think,
        )
        r_save = {k: v for k, v in r.items() if k != "content"}
        report["speed"][sname] = r_save
        print(
            f"  {sname:14s} {r['completion_tokens']:4d} tok | client={r['client_decode_tps']:6.2f} tok/s | "
            f"server={str(r['server_decode_tps']):>6s} | ttft={r['ttft_s']}s | "
            f"vram={r['gpu_after'].get('vram_used_mib')} MiB | pwr={r['gpu_after'].get('power_w')}W",
            flush=True,
        )

    # ---- SUMMARY ----
    tot_pass = sum(s.get("passed", 0) for s in report["suites"].values())
    tot_checks = sum(s.get("total", 0) for s in report["suites"].values())
    wall_s = round(time.perf_counter() - t_start, 1)
    report["summary"] = {
        "intel_passed": tot_pass,
        "intel_total": tot_checks,
        "intel_pct": round(100.0 * tot_pass / tot_checks, 2) if tot_checks else 0.0,
        "by_suite": {k: f"{v.get('passed', 0)}/{v.get('total', 0)}" for k, v in report["suites"].items()},
        "wall_s": wall_s,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== SUMMARY ({args.name}) in {wall_s}s ===", flush=True)
    print(f"  Intelligence: {tot_pass}/{tot_checks} ({report['summary']['intel_pct']}%)", flush=True)
    for k, v in report["summary"]["by_suite"].items():
        print(f"    {k:22s}: {v}", flush=True)
    print(f"  Saved: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
