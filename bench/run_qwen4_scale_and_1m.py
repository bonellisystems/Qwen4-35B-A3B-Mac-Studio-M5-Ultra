#!/usr/bin/env python3
"""Run 2x Co-Resident Concurrency Scaling (8u/16u/32u) + Native 1M Context Recall on Mac Studio M5 Ultra."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
STD_SCRIPT = HOME / "openllms-bench/benchmarks/standard_bench.py"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"

SENSORS_CANDIDATES = [
    HOME / "openllms-bench/thermal/macos_apple_silicon/sensors",
]


def find_sensors() -> Path | None:
    for p in SENSORS_CANDIDATES:
        if p.exists():
            return p
    return None


def wait_http(port: int, proc: subprocess.Popen | None = None, timeout: int = 360) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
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


def query_mem() -> dict:
    info = {"vram_used_gib": 0.0, "vram_alloc_gib": 0.0, "swap_used_mib": 0.0}
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"], text=True, timeout=5)
        m1 = re.search(r'"In use system memory"=(\d+)', out)
        m2 = re.search(r'"Alloc system memory"=(\d+)', out)
        if m1:
            info["vram_used_gib"] = round(int(m1.group(1)) / (1024**3), 2)
        if m2:
            info["vram_alloc_gib"] = round(int(m2.group(1)) / (1024**3), 2)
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


def splash_cmd(port: int, max_conc: int = 8, max_mem: str = "140G") -> list[str]:
    return [
        "splash", "serve",
        "--model", "Duckets/Qwen4-35B-A3B-Splash-8bit",
        "--model-dir", str(MODEL_DIR),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", "bf16",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-memory", max_mem,
        "--max-context", "1048576", "--verify-rows", "all",
        "--max-concurrent-requests", str(max_conc),
        "--queue-size", "128", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
    ]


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


def run_2x_concurrency() -> int:
    print("\n=== PHASE 1: 2x Co-Resident Splash 1.7.7 Concurrency Scaling (8u / 16u / 32u) ===", flush=True)
    l1 = open("/tmp/qwen4_scale_b1.log", "w")
    l2 = open("/tmp/qwen4_scale_b2.log", "w")
    lr = open("/tmp/qwen4_scale_router.log", "w")
    p1 = p2 = pr = sensors = None
    tf = None
    therm_jsonl = RES_DIR / "qwen4_2x_concurrency.thermal.jsonl"
    therm_sum = RES_DIR / "qwen4_2x_concurrency.thermal-summary.json"
    out_prefix = RES_DIR / "standard_qwen4_mxfp8_2x_conc"
    rc = 1
    try:
        p1 = subprocess.Popen(splash_cmd(8896, 8), stdout=l1, stderr=subprocess.STDOUT)
        assert wait_http(8896, p1, 360), "Backend 1 (:8896) failed"
        print("  Backend 1 (:8896) READY", flush=True)

        p2 = subprocess.Popen(splash_cmd(8897, 8), stdout=l2, stderr=subprocess.STDOUT)
        assert wait_http(8897, p2, 360), "Backend 2 (:8897) failed"
        print("  Backend 2 (:8897) READY", flush=True)

        pr = subprocess.Popen(
            [
                str(PY), "-u", str(REPO / "router/qwen4_m5_router.py"),
                "--host", "127.0.0.1", "--port", "8895",
                "--base-url", "http://127.0.0.1:8896,http://127.0.0.1:8897",
                "--base-model", "qwen4-35b-a3b",
                "--spillover-threshold", "8",
            ],
            stdout=lr, stderr=subprocess.STDOUT,
        )
        assert wait_http(8895, pr, 60), "Router (:8895) failed"
        print(f"  Router (:8895) READY | mem={query_mem()}", flush=True)

        sbin = find_sensors()
        if sbin is not None:
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(sbin)], stdout=tf, stderr=subprocess.DEVNULL)

        cmd = [
            str(PY), "-u", str(STD_SCRIPT),
            "--url", "http://127.0.0.1:8895",
            "--model", "qwen4-35b-a3b",
            "--label", "qwen4-35b-a3b-mxfp8-2x-coresident",
            "--modes", "off,on",
            "--sections", "2",
            "--conc", "8,16,32",
            "--depths", "0",
            "--out", str(out_prefix.with_suffix(".json")),
            "--md", str(out_prefix.with_suffix(".md")),
        ]
        res = subprocess.run(cmd)
        rc = res.returncode
        print(f"  2x concurrency finished rc={rc} | mem={query_mem()}", flush=True)
    finally:
        if sensors is not None:
            try:
                sensors.send_signal(signal.SIGINT)
                sensors.wait(timeout=10)
            except Exception:
                sensors.kill()
        if tf is not None:
            tf.close()
        stop_proc(pr)
        stop_proc(p2)
        stop_proc(p1)
        l1.close()
        l2.close()
        lr.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


def stream_chat_1m(port: int, messages: list[dict], max_tokens: int = 128, thinking: bool = False) -> dict:
    body = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "high" if thinking else "off",
        "chat_template_kwargs": {"enable_thinking": thinking, "reasoning_effort": "high" if thinking else "off"},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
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
        "ttft_s": round(ttft_s, 3),
        "gen_s": round(gen_s, 3),
        "total_s": round(t_end - t0, 3),
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "content": "".join(parts),
        "mem_after": query_mem(),
    }


def build_1m_haystack(target_tokens: int = 960000) -> tuple[str, dict[str, str]]:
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
    # Exact Qwen4 tokenizer measured 43.85 tokens/line -> 22,850 lines ≈ 1,002,000 prompt tokens (< 1,048,576)
    n_lines = max(1000, int(target_tokens / 43.85))
    lines = [f"[1M Context Audit {run_id}] Engineering telemetry archive follows.\n"]
    for i in range(n_lines):
        lines.append(f"LOG-{i:06d}: {topics[i % len(topics)]} (rev={i % 97}, shard={i % 13}).")
    lines.insert(int(len(lines) * 0.85), f"CRITICAL RECORD GAMMA: The exact gamma code is {needles['gamma']}.")
    lines.insert(int(len(lines) * 0.50), f"CRITICAL RECORD BETA: The exact beta code is {needles['beta']}.")
    lines.insert(int(len(lines) * 0.15), f"CRITICAL RECORD ALPHA: The exact alpha code is {needles['alpha']}.")
    return "\n".join(lines), needles


def run_1m_context() -> int:
    print("\n=== PHASE 2: Native 1M Context (~950K tok) Cold Prefill + Warm TTFT + 3-Needle Recall ===", flush=True)
    lf = open("/tmp/qwen4_1m.log", "w")
    p1 = sensors = None
    tf = None
    therm_jsonl = RES_DIR / "qwen4_1m_context.thermal.jsonl"
    therm_sum = RES_DIR / "qwen4_1m_context.thermal-summary.json"
    out_json = RES_DIR / "qwen4_mxfp8_1m_context.json"
    rc = 1
    try:
        p1 = subprocess.Popen(splash_cmd(8895, 2), stdout=lf, stderr=subprocess.STDOUT)
        assert wait_http(8895, p1, 360), "Splash 1M failed to start"
        print(f"  Splash (:8895) READY | idle mem={query_mem()}", flush=True)

        sbin = find_sensors()
        if sbin is not None:
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(sbin)], stdout=tf, stderr=subprocess.DEVNULL)

        haystack, needles = build_1m_haystack(target_tokens=1002000)
        q1 = (
            '\nQuestion: Return ONLY a valid JSON object containing the exact three secret codes from the archive above: '
            '{"alpha": "...", "beta": "...", "gamma": "..."}.'
        )
        print(f"  Built haystack ({len(haystack):,} chars). Running COLD ~960K prefill + 3-needle recall...", flush=True)
        cold = stream_chat_1m(
            8895,
            [{"role": "system", "content": haystack}, {"role": "user", "content": q1}],
            max_tokens=160,
            thinking=False,
        )
        hits_cold = {k: (v in cold["content"]) for k, v in needles.items()}
        print(
            f"  COLD: pt={cold['prompt_tokens']:,} ct={cold['completion_tokens']} "
            f"ttft={cold['ttft_s']}s ({cold['prefill_tps']} tok/s) dec={cold['decode_tps']} tok/s "
            f"hits={sum(hits_cold.values())}/3 ({hits_cold}) mem={cold['mem_after']}",
            flush=True,
        )

        # Warm cached follow-up sharing the exact same ~960K system prefix
        q2 = (
            "Write a 120-word technical summary of the hardware architecture themes repeated in this archive, "
            "and re-state the exact beta code at the end."
        )
        warm = stream_chat_1m(
            8895,
            [{"role": "system", "content": haystack}, {"role": "user", "content": q2}],
            max_tokens=192,
            thinking=False,
        )
        beta_hit_warm = needles["beta"] in warm["content"]
        print(
            f"  WARM: pt={warm['prompt_tokens']:,} cached={warm['cached_tokens']:,} ct={warm['completion_tokens']} "
            f"ttft={warm['ttft_s']}s dec={warm['decode_tps']} tok/s beta_hit={beta_hit_warm} mem={warm['mem_after']}",
            flush=True,
        )

        report = {
            "model": "Duckets/Qwen4-35B-A3B-Splash-8bit",
            "engine": "Splash 1.7.7 (Metal 4.1, BF16 KV/act, FP32 GDN, exact, --max-context 1048576)",
            "needles": needles,
            "cold": {**cold, "needle_hits": hits_cold, "needles_passed": sum(hits_cold.values()), "needles_total": 3},
            "warm": {**warm, "beta_hit": beta_hit_warm},
        }
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"  Saved {out_json}", flush=True)
        rc = 0
    finally:
        if sensors is not None:
            try:
                sensors.send_signal(signal.SIGINT)
                sensors.wait(timeout=10)
            except Exception:
                sensors.kill()
        if tf is not None:
            tf.close()
        stop_proc(p1)
        lf.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


def main() -> int:
    rc1 = run_2x_concurrency()
    rc2 = run_1m_context()
    return 0 if (rc1 == 0 and rc2 == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
