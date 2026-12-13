#!/usr/bin/env python3
"""Cold prefill sweep (4K, 8K, 32K, 128K) + 1.02M cold (3-needle) + 1.02M warm cache benchmark."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path


def query_mem() -> dict:
    vram_gib = 0.0
    swap_mib = 0.0
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"], text=True, timeout=5)
        m = re.search(r'"In use system memory"=(\d+)', out)
        if m:
            vram_gib = round(int(m.group(1)) / (1024**3), 2)
    except Exception:
        pass
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        sm = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw)
        if sm:
            swap_mib = round(float(sm.group(1)) * (1024.0 if sm.group(2) == "G" else 1.0), 1)
    except Exception:
        pass
    return {"vram_gib": vram_gib, "swap_mib": swap_mib}


def stream_chat(url: str, model: str, messages: list[dict], max_tokens: int = 32) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    parts: list[str] = []
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            ch = (ev.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or r:
                if first_t is None:
                    first_t = time.perf_counter()
                if c:
                    parts.append(c)
    t_end = time.perf_counter()
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = (t_end - first_t) if first_t is not None else 0.0
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    prefill_tps = round(pt / ttft_s, 1) if pt > 0 and ttft_s > 0 else 0.0
    decode_tps = round(max(ct - 1, 1) / gen_s, 1) if ct > 1 and gen_s > 0 else 0.0
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t_end - t0, 4),
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "content": "".join(parts),
        "mem": query_mem(),
    }


TOPICS = [
    "Apple M5 Ultra 80-core Metal 4 unified memory fabric with 1.2 TB/s bandwidth and zero-copy page tables",
    "Hybrid Gated DeltaNet recurrent states combined with INT8 exact sparse attention over 1M token context",
    "RadixArk DFlash2 block-diffusion speculative decoding with exact verification and full-K PLAIN8 NAX matmuls",
    "Distributed Raft consensus log compaction, monotonic term guarantees, and deterministic state machine snapshots",
    "Modern compiler SSA dominance frontiers, polyhedral loop fusion, register coalescing, and vectorization passes",
    "NVMe Gen5 scatter-gather DMA rings, copy-on-write APFS block clones, and atomic fsync metadata journaling",
]


def build_single_needle_haystack(target_tokens: int) -> tuple[str, str]:
    run_id = uuid.uuid4().hex[:8].upper()
    code = f"N-{uuid.uuid4().hex[:6].upper()}"
    n_lines = max(32, int(target_tokens / 53.15))
    lines = [f"[Cold Prefill Audit {run_id}] Telemetry log follows.\n"]
    for i in range(n_lines):
        lines.append(f"LOG-{i:06d}: {TOPICS[i % len(TOPICS)]} (rev={i % 97}, shard={i % 13}, run={run_id}).")
    lines.insert(len(lines) // 2, f"CRITICAL RECORD: The exact verification code is {code}.")
    return "\n".join(lines), code


def build_1m_haystack(target_tokens: int = 1018000) -> tuple[str, dict[str, str]]:
    run_id = uuid.uuid4().hex[:8].upper()
    needles = {
        "alpha": f"A-{uuid.uuid4().hex[:6].upper()}",
        "beta": f"B-{uuid.uuid4().hex[:6].upper()}",
        "gamma": f"G-{uuid.uuid4().hex[:6].upper()}",
    }
    n_lines = max(1000, int(target_tokens / 53.15))
    lines = [f"[1M Context Audit {run_id}] Engineering telemetry archive follows.\n"]
    for i in range(n_lines):
        lines.append(f"LOG-{i:06d}: {TOPICS[i % len(TOPICS)]} (rev={i % 97}, shard={i % 13}, run={run_id}).")
    lines.insert(int(len(lines) * 0.85), f"CRITICAL RECORD GAMMA: The exact gamma code is {needles['gamma']}.")
    lines.insert(int(len(lines) * 0.50), f"CRITICAL RECORD BETA: The exact beta code is {needles['beta']}.")
    lines.insert(int(len(lines) * 0.15), f"CRITICAL RECORD ALPHA: The exact alpha code is {needles['alpha']}.")
    return "\n".join(lines), needles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18891")
    ap.add_argument("--model", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Short warmup request (not counted)
    _ = stream_chat(args.url, args.model, [{"role": "user", "content": "Say OK."}], max_tokens=8)

    cold_sweep = []
    for label, target in [("4K", 4080), ("8K", 7880), ("32K", 29300), ("128K", 129500)]:
        hay, code = build_single_needle_haystack(target)
        res = stream_chat(
            args.url,
            args.model,
            [
                {"role": "system", "content": hay},
                {"role": "user", "content": "Return ONLY the exact verification code from CRITICAL RECORD."},
            ],
            max_tokens=32,
        )
        hit = code in res["content"]
        row = {
            "label": label,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "ttft_s": res["ttft_s"],
            "prefill_tps": res["prefill_tps"],
            "hit": hit,
            "vram_gib": res["mem"]["vram_gib"],
            "swap_mib": res["mem"]["swap_mib"],
        }
        cold_sweep.append(row)
        print(
            f"[COLD {label:>4}] pt={row['prompt_tokens']:,} cached={row['cached_tokens']} "
            f"ttft={row['ttft_s']:.4f}s ({row['prefill_tps']:,.1f} tok/s) hit={hit} "
            f"vram={row['vram_gib']} GiB swap={row['swap_mib']} MiB",
            flush=True,
        )

    hay1m, needles = build_1m_haystack(target_tokens=1018000)
    q1 = (
        '\nQuestion: Return ONLY a valid JSON object containing the exact three secret codes from the archive above: '
        '{"alpha": "...", "beta": "...", "gamma": "..."}.'
    )
    print(f"[COLD 1.02M] Built haystack ({len(hay1m):,} chars). Starting cold prefill...", flush=True)
    c1m = stream_chat(
        args.url,
        args.model,
        [{"role": "system", "content": hay1m}, {"role": "user", "content": q1}],
        max_tokens=160,
    )
    hits = {k: (v in c1m["content"]) for k, v in needles.items()}
    ctx_1m_cold = {
        "prompt_tokens": c1m["prompt_tokens"],
        "cached_tokens": c1m["cached_tokens"],
        "completion_tokens": c1m["completion_tokens"],
        "ttft_s": c1m["ttft_s"],
        "gen_s": c1m["gen_s"],
        "total_s": c1m["total_s"],
        "prefill_tps": c1m["prefill_tps"],
        "decode_tps": c1m["decode_tps"],
        "mem": c1m["mem"],
        "needles_passed": sum(hits.values()),
        "needles_total": 3,
        "hits": hits,
    }
    print(
        f"[COLD 1.02M] pt={ctx_1m_cold['prompt_tokens']:,} cached={ctx_1m_cold['cached_tokens']} "
        f"ttft={ctx_1m_cold['ttft_s']:.4f}s ({ctx_1m_cold['prefill_tps']:,.1f} tok/s) "
        f"dec={ctx_1m_cold['decode_tps']} tok/s needles={ctx_1m_cold['needles_passed']}/3 ({hits}) "
        f"mem={ctx_1m_cold['mem']}",
        flush=True,
    )

    q2 = "Return ONLY the exact beta code from CRITICAL RECORD BETA."
    w1m = stream_chat(
        args.url,
        args.model,
        [{"role": "system", "content": hay1m}, {"role": "user", "content": q2}],
        max_tokens=32,
    )
    warm_hit = needles["beta"] in w1m["content"]
    ctx_1m_warm = {
        "prompt_tokens": w1m["prompt_tokens"],
        "cached_tokens": w1m["cached_tokens"],
        "completion_tokens": w1m["completion_tokens"],
        "ttft_s": w1m["ttft_s"],
        "gen_s": w1m["gen_s"],
        "total_s": w1m["total_s"],
        "prefill_tps": w1m["prefill_tps"],
        "decode_tps": w1m["decode_tps"],
        "mem": w1m["mem"],
        "hit": warm_hit,
    }
    print(
        f"[WARM 1.02M] pt={ctx_1m_warm['prompt_tokens']:,} cached={ctx_1m_warm['cached_tokens']:,} "
        f"ttft={ctx_1m_warm['ttft_s']:.4f}s dec={ctx_1m_warm['decode_tps']} tok/s "
        f"hit={warm_hit} mem={ctx_1m_warm['mem']}",
        flush=True,
    )

    out_data = {
        "commit": args.commit,
        "model": args.model,
        "cold_sweep_4k_128k": cold_sweep,
        "ctx_1m_cold": ctx_1m_cold,
        "ctx_1m_warm": ctx_1m_warm,
    }
    Path(args.out).write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
