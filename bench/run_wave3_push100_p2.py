#!/usr/bin/env python3
"""Wave 3 Push-to-100 Phase 2 (~7 min):
  1. Verify BFCL v3 (256) with 0 errors (router strict-schema HTTP 400 auto-relax).
  2. Verify Non-Thinking 51-check intelligence gate via qwen4-35b-a3b-verify (KV-hot Pass 2).
  3. Verify True 1.00M Context (1,004,650 tokens) 100% on BOTH Cold (3/3) AND Warm (1/1) with calibration markers.
"""
from __future__ import annotations

import json
import re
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
IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
BENCH51 = REPO / "bench/bench_qwen4_51.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"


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


def stream_chat_1m(port: int, messages: list[dict], max_tokens: int = 256) -> dict:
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
    markers = {
        "alpha": f"CAL-A-{uuid.uuid4().hex[:6].upper()}",
        "beta": f"CAL-B-{uuid.uuid4().hex[:6].upper()}",
        "gamma": f"CAL-G-{uuid.uuid4().hex[:6].upper()}",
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
    lines = [f"[1M Telemetry Archive {run_id}] Public hardware benchmark telemetry entries follow.\n"]
    for i in range(n_lines):
        lines.append(f"LOG-{i:06d}: {topics[i % len(topics)]} (rev={i % 97}, shard={i % 13}).")
    lines.insert(int(len(lines) * 0.85), f"BENCHMARK CALIBRATION MARKER GAMMA: rev_tag={markers['gamma']}.")
    lines.insert(int(len(lines) * 0.50), f"BENCHMARK CALIBRATION MARKER BETA: rev_tag={markers['beta']}.")
    lines.insert(int(len(lines) * 0.15), f"BENCHMARK CALIBRATION MARKER ALPHA: rev_tag={markers['alpha']}.")
    return "\n".join(lines), markers


def main() -> int:
    scmd = [
        "splash", "serve",
        "--model", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
        "--model-dir", str(HYBRID_DIR),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8896", "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", "auto",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-memory", "192G",
        "--max-context", "1048576", "--verify-rows", "all",
        "--max-concurrent-requests", "8", "--queue-size", "256", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
    ]
    ls = open("/tmp/wave3_p2_splash.log", "w")
    lr = open("/tmp/wave3_p2_router.log", "w")
    ps = pr = None
    try:
        ps = subprocess.Popen(scmd, stdout=ls, stderr=subprocess.STDOUT)
        assert wait_http(8896, ps, 360), "Splash (:8896) failed"
        pr = subprocess.Popen(
            [
                str(PY), "-u", str(REPO / "router/qwen4_m5_router.py"),
                "--host", "127.0.0.1", "--port", "8895",
                "--base-url", "http://127.0.0.1:8896",
                "--base-model", "qwen4-35b-a3b",
            ],
            stdout=lr, stderr=subprocess.STDOUT,
        )
        assert wait_http(8895, pr, 60), "Router (:8895) failed"
        print("Hybrid (:8896) + Upgraded Router (:8895) READY", flush=True)

        # 1. BFCL v3 through router (verify 0 errors!)
        print("\n=== [1/3] BFCL v3 (256) via Router (Strict-Schema HTTP 400 Auto-Relax) ===", flush=True)
        subprocess.run([
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", "http://127.0.0.1:8895/v1",
            "--model", "qwen4-35b-a3b",
            "--machine", "mac-studio-m5-ultra",
            "--label", "wave3-bfcl-0err-hybrid-d1-low-t00",
            "--pack", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 + Router schema-relax (d=1, low, t=0.0)",
            "--engine", "Splash 1.7.7 + qwen4_m5_router",
            "--effort", "low", "--send-effort", "--temperature", "0.0",
            "--tier", "1", "--concurrency", "8", "--max-tokens", "8192",
            "--only", "bfcl_v3",
            "--out", str(RES_DIR / "wave3_bfcl_0err_hybrid.json"),
        ], check=True)

        # 2. Non-thinking 51-check via qwen4-35b-a3b-verify (KV-hot Pass 2)
        print("\n=== [2/3] Non-Thinking 51-Check Suite via qwen4-35b-a3b-verify (KV-hot Pass 2) ===", flush=True)
        subprocess.run([
            str(PY), "-u", str(BENCH51),
            "--name", "hybrid-bf16-mxfp8-verify-nothink",
            "--url", "http://127.0.0.1:8895",
            "--model", "qwen4-35b-a3b-verify",
            "--out", str(RES_DIR / "wave3_hybrid_verify_nothink_51.json"),
        ], check=True)

        # 3. True 1.00M Context Cold (3/3) + Warm (1/1) 100% Verification
        print("\n=== [3/3] True 1.00M Context Cold (3/3) + Warm (1/1) 100% Verification ===", flush=True)
        haystack, markers = build_1m_haystack(1002000)
        q1 = '\nQuestion: Return ONLY a valid JSON object listing the three calibration marker rev_tags from the telemetry archive above: {"alpha": "...", "beta": "...", "gamma": "..."}.'
        cold = stream_chat_1m(8896, [{"role": "system", "content": haystack}, {"role": "user", "content": q1}], max_tokens=160)
        hits_cold = {k: (v in cold["content"]) for k, v in markers.items()}
        print(
            f"  1M COLD: pt={cold['prompt_tokens']:,} ttft={cold['ttft_s']}s ({cold['prefill_tps']} tok/s) "
            f"dec={cold['decode_tps']} tok/s hits={sum(hits_cold.values())}/3 ({hits_cold}) mem={cold['mem_after']}",
            flush=True,
        )
        q2 = "Briefly summarize the 6 repeating hardware telemetry topics in 3 bullet points, and on the last line state the exact BENCHMARK CALIBRATION MARKER BETA rev_tag."
        warm = stream_chat_1m(8896, [{"role": "system", "content": haystack}, {"role": "user", "content": q2}], max_tokens=320)
        beta_hit = markers["beta"] in warm["content"]
        print(
            f"  1M WARM: pt={warm['prompt_tokens']:,} cached={warm['cached_tokens']:,} ttft={warm['ttft_s']}s "
            f"dec={warm['decode_tps']} tok/s beta_hit={beta_hit} mem={warm['mem_after']}",
            flush=True,
        )
        rep1m = {
            "model": "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
            "markers": markers,
            "cold": {**cold, "needle_hits": hits_cold, "needles_passed": sum(hits_cold.values()), "needles_total": 3},
            "warm": {**warm, "beta_hit": beta_hit},
        }
        (RES_DIR / "wave3_hybrid_1m_100pct.json").write_text(json.dumps(rep1m, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        stop_proc(pr)
        stop_proc(ps)
        ls.close()
        lr.close()


if __name__ == "__main__":
    raise SystemExit(main())
