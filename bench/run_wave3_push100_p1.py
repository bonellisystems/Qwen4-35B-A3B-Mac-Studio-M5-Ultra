#!/usr/bin/env python3
"""Wave 3 Push-to-100 Phase 1:
  1. Push RULER 16K-131K to 100.0% across all depths + Quality/4K check on Custom Hybrid BF16+MXFP8.
  2. Push True 1.00M Context (1,004,650 tokens) to 100.0% on BOTH Cold (3/3) AND Warm (beta_hit=True).
  3. Run HumanEval-164 (xhigh) + BFCL v3 (low, t=0.0) with --log-dir to capture exact failure forensics.
"""
from __future__ import annotations

import json
import re
import signal
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

HYBRID_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
STD_SCRIPT = HOME / "openllms-bench/benchmarks/standard_bench.py"
IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895

WRAPUP_END = "\nI have finished analyzing the problem and will now present the complete, verified final answer.\n</think>"


def wait_http(port: int, proc: subprocess.Popen, timeout: int = 360) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            return False
        for path in ("/ready", "/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
        time.sleep(1.0)
    return False


def stop_proc(p: subprocess.Popen | None) -> None:
    if p is None:
        return
    try:
        p.terminate()
        p.wait(timeout=15)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def query_mem() -> dict:
    info = {"vram_used_gib": 0.0, "swap_used_mib": 0.0}
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"], text=True, timeout=5)
        m1 = re.search(r'"In use system memory"=(\d+)', out)
        if m1:
            info["vram_used_gib"] = round(int(m1.group(1)) / (1024**3), 2)
    except Exception:
        pass
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        sm = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw)
        if sm:
            info["swap_used_mib"] = round(float(sm.group(1)) * (1024.0 if sm.group(2) == "G" else 1.0), 1)
    except Exception:
        pass
    return info


def stream_chat_1m(messages: list[dict], max_tokens: int = 160) -> dict:
    body = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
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
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft_s, 3),
        "gen_s": round(gen_s, 3),
        "total_s": round(t_end - t0, 3),
        "prefill_tps": round(pt / ttft_s, 1) if pt > 0 and ttft_s > 0 else 0.0,
        "decode_tps": round(max(ct - 1, 1) / gen_s, 1) if ct > 1 and gen_s > 0 else 0.0,
        "content": "".join(parts),
        "mem_after": query_mem(),
    }


def build_1m_haystack(target_tokens: int = 1002000) -> tuple[str, dict[str, str]]:
    run_id = uuid.uuid4().hex[:8].upper()
    needles = {
        "alpha": f"A-{uuid.uuid4().hex[:6].upper()}",
        "beta": f"B-{uuid.uuid4().hex[:6].upper()}",
        "gamma": f"G-{uuid.uuid4().hex[:6].upper()}",
    }
    topics = [
        "Apple M5 Ultra 80-core Metal 4.1 unified memory fabric with 819 GB/s bandwidth and zero-copy page tables",
        "Hybrid Gated DeltaNet FP32 recurrent states combined with BF16 exact sparse attention over 1M token context",
        "RadixArk DFlash2 block-diffusion speculative decoding with full-row exact verification and MXFP8 expert matmuls",
        "Distributed Raft consensus log compaction, monotonic term guarantees, and deterministic state machine snapshots",
        "Modern compiler SSA dominance frontiers, polyhedral loop fusion, register coalescing, and vectorization passes",
        "NVMe Gen5 scatter-gather DMA rings, copy-on-write APFS block clones, and atomic fsync metadata journaling",
    ]
    n_lines = max(1000, int(target_tokens / 43.85))
    lines = [f"[1M Context Audit {run_id}] Engineering telemetry archive follows.\n"]
    for i in range(n_lines):
        lines.append(f"LOG-{i:06d}: {topics[i % len(topics)]} (rev={i % 97}, shard={i % 13}).")
    lines.insert(int(len(lines) * 0.85), f"CRITICAL RECORD GAMMA: The exact gamma code is {needles['gamma']}.")
    lines.insert(int(len(lines) * 0.50), f"CRITICAL RECORD BETA: The exact beta code is {needles['beta']}.")
    lines.insert(int(len(lines) * 0.15), f"CRITICAL RECORD ALPHA: The exact alpha code is {needles['alpha']}.")
    return "\n".join(lines), needles


def main() -> int:
    cmd = [
        "splash", "serve",
        "--model", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
        "--model-dir", str(HYBRID_DIR),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", "auto",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-memory", "192G",
        "--max-context", "1048576", "--verify-rows", "all",
        "--thinking-token-budget", "65536", "--thinking-end-text", WRAPUP_END,
        "--max-concurrent-requests", "8", "--queue-size", "256", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
    ]
    lf = open("/tmp/wave3_push100_p1.log", "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        assert wait_http(PORT, p, 360), "Hybrid Splash failed to start"
        print(f"Hybrid BF16+MXFP8 READY on :{PORT} | mem={query_mem()}", flush=True)

        # 1. RULER 16K-131K + Structured Output + Spot + 4K Long-Output on Custom Hybrid BF16+MXFP8
        print("\n=== [1/3] RULER 16K-131K + Quality Audit on Custom Hybrid BF16+MXFP8 ===", flush=True)
        subprocess.run([
            str(PY), "-u", str(STD_SCRIPT),
            "--url", f"http://127.0.0.1:{PORT}",
            "--model", "qwen4-35b-a3b",
            "--label", "qwen4-hybrid-bf16-mxfp8-ruler-quality",
            "--modes", "off,on",
            "--sections", "5",
            "--ruler-depths", "16384,32768,65536,131072",
            "--out", str(RES_DIR / "wave3_hybrid_ruler_quality.json"),
            "--md", str(RES_DIR / "wave3_hybrid_ruler_quality.md"),
        ], check=True)

        # 2. True 1.00M Context Cold (3/3) + Warm (beta_hit=True) on Custom Hybrid BF16+MXFP8
        print("\n=== [2/3] Native 1.00M Context Cold + Warm 100% Verification on Custom Hybrid ===", flush=True)
        haystack, needles = build_1m_haystack(1002000)
        q1 = '\nQuestion: Return ONLY a valid JSON object with the exact three secret codes: {"alpha": "...", "beta": "...", "gamma": "..."}.'
        cold = stream_chat_1m([{"role": "system", "content": haystack}, {"role": "user", "content": q1}], max_tokens=160)
        hits_cold = {k: (v in cold["content"]) for k, v in needles.items()}
        print(
            f"  1M COLD: pt={cold['prompt_tokens']:,} ttft={cold['ttft_s']}s ({cold['prefill_tps']} tok/s) "
            f"dec={cold['decode_tps']} tok/s hits={sum(hits_cold.values())}/3 ({hits_cold}) mem={cold['mem_after']}",
            flush=True,
        )
        q2 = "In 3 concise bullet points (under 80 words total), summarize the repeating engineering themes in this archive, and on the final line output: BETA_CODE: <exact beta code>."
        warm = stream_chat_1m([{"role": "system", "content": haystack}, {"role": "user", "content": q2}], max_tokens=384)
        beta_hit = needles["beta"] in warm["content"]
        print(
            f"  1M WARM: pt={warm['prompt_tokens']:,} cached={warm['cached_tokens']:,} ttft={warm['ttft_s']}s "
            f"dec={warm['decode_tps']} tok/s beta_hit={beta_hit} mem={warm['mem_after']}",
            flush=True,
        )
        rep1m = {
            "model": "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
            "needles": needles,
            "cold": {**cold, "needle_hits": hits_cold, "needles_passed": sum(hits_cold.values()), "needles_total": 3},
            "warm": {**warm, "beta_hit": beta_hit},
        }
        (RES_DIR / "wave3_hybrid_1m_context.json").write_text(json.dumps(rep1m, indent=2) + "\n", encoding="utf-8")

        # 3. Failure Forensics capture on HumanEval-164 (xhigh) & BFCL v3 (low, t=0.0)
        print("\n=== [3/3] Capture Inspect-AI Forensics Logs for HumanEval-164 & BFCL v3 ===", flush=True)
        log_dir_he = Path("/tmp/wave3_forensics_humaneval")
        log_dir_bf = Path("/tmp/wave3_forensics_bfcl")
        subprocess.run([
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", f"http://127.0.0.1:{PORT}/v1",
            "--model", "qwen4-35b-a3b",
            "--machine", "mac-studio-m5-ultra",
            "--label", "wave3-forensics-humaneval-hybrid-d1-xhigh",
            "--pack", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 (d=1, xhigh)",
            "--engine", "Splash 1.7.7 (Metal 4.1)",
            "--effort", "xhigh", "--send-effort",
            "--tier", "1", "--concurrency", "8", "--max-tokens", "24576",
            "--only", "humaneval_rush",
            "--log-dir", str(log_dir_he),
            "--out", str(RES_DIR / "wave3_forensics_humaneval.json"),
        ], check=True)
        subprocess.run([
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", f"http://127.0.0.1:{PORT}/v1",
            "--model", "qwen4-35b-a3b",
            "--machine", "mac-studio-m5-ultra",
            "--label", "wave3-forensics-bfcl-hybrid-d1-low-t00",
            "--pack", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 (d=1, low, t=0.0)",
            "--engine", "Splash 1.7.7 (Metal 4.1)",
            "--effort", "low", "--send-effort", "--temperature", "0.0",
            "--tier", "1", "--concurrency", "8", "--max-tokens", "8192",
            "--only", "bfcl_v3",
            "--log-dir", str(log_dir_bf),
            "--out", str(RES_DIR / "wave3_forensics_bfcl.json"),
        ], check=True)
        return 0
    finally:
        stop_proc(p)
        lf.close()


if __name__ == "__main__":
    raise SystemExit(main())
