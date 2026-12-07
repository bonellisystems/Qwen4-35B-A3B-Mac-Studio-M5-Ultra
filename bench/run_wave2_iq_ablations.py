#!/usr/bin/env python3
"""Wave 2 Intelligence Ablations:
  1. BFCL v3 (256) effort & temp tuning (Duckets d=1 vs Custom Hybrid BF16+MXFP8 d=1).
  2. HumanEval-164 + APPS-Competition + AIME 2025 + AIME 2026 at effort=xhigh, tb=65536, max_tokens=73728,
     with wrap-up --thinking-end-text on:
       (a) Duckets d=1 (--activations auto --verify-rows all)
       (b) Custom Hybrid BF16+MXFP8 Looped T=3 (72 layers, 646 pure BF16 layers)
"""
from __future__ import annotations

import json
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

DUCKETS_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
HYBRID_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"

IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895

WRAPUP_END = "\nI have finished analyzing the problem and will now present the complete, verified final answer.\n</think>"


def wait_ready(proc: subprocess.Popen, timeout: int = 360) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            return False
        for path in ("/ready", "/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=2) as r:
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


def start_splash(slug: str, model_id: str, model_dir: Path, extra: list[str]) -> tuple[subprocess.Popen, object]:
    cmd = [
        "splash", "serve",
        "--model", model_id,
        "--model-dir", str(model_dir),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-context", "1048576", "--verify-rows", "all",
        "--max-concurrent-requests", "8", "--queue-size", "128", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
        *extra,
    ]
    lf = open(f"/tmp/wave2_abl_{slug}.log", "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    assert wait_ready(p, 360), f"Splash failed to start for {slug}"
    return p, lf


def run_iq_slice(
    slug: str,
    pack: str,
    only: str,
    effort: str,
    max_tokens: int,
    apps_limit: int = 98304,
    temp: float | None = None,
) -> dict:
    out_json = RES_DIR / f"wave2_abl_{slug}.json"
    cmd = [
        str(PY), "-u", str(IQ_SCRIPT),
        "--url", f"http://127.0.0.1:{PORT}/v1",
        "--model", "qwen4-35b-a3b",
        "--machine", "mac-studio-m5-ultra",
        "--label", slug,
        "--pack", pack,
        "--engine", "Splash 1.7.7 (Metal 4.1)",
        "--effort", effort,
        "--send-effort",
        "--tier", "1",
        "--concurrency", "8",
        "--max-tokens", str(max_tokens),
        "--apps-token-limit", str(apps_limit),
        "--only", only,
        "--out", str(out_json),
    ]
    if temp is not None:
        cmd += ["--temperature", str(temp)]
    subprocess.run(cmd, check=True)
    d = json.loads(out_json.read_text())
    scores = {b["id"]: {"score": b["score_pct"], "avg_tok": b["avg_completion_tokens"], "empty": b["empty_replies"], "cut": b["truncations"], "wall_s": b["wall_clock_s"]} for b in d["benchmarks"]}
    print(f"  >>> [{slug}] {scores}", flush=True)
    return scores


def main() -> int:
    report: dict = {}

    # ---- PHASE 1: Duckets d=1 (--activations auto --verify-rows all --thinking-token-budget 65536) ----
    print("\n=== PHASE 1: Duckets d=1 (BFCL tuning + xhigh 64K HumanEval/APPS/AIME) ===", flush=True)
    p, lf = start_splash(
        "duckets_d1_tb64k",
        "Duckets/Qwen4-35B-A3B-Splash-8bit",
        DUCKETS_DIR,
        ["--activations", "auto", "--thinking-token-budget", "65536", "--thinking-end-text", WRAPUP_END],
    )
    try:
        report["bfcl_duckets_low_t10"] = run_iq_slice("bfcl_duckets_low_t10", "Duckets MXFP8 d=1", "bfcl_v3", "low", 8192, temp=1.0)
        report["bfcl_duckets_low_t00"] = run_iq_slice("bfcl_duckets_low_t00", "Duckets MXFP8 d=1", "bfcl_v3", "low", 8192, temp=0.0)
        report["bfcl_duckets_none_t00"] = run_iq_slice("bfcl_duckets_none_t00", "Duckets MXFP8 d=1", "bfcl_v3", "none", 4096, temp=0.0)
        report["hard_duckets_d1_xhigh_tb64k"] = run_iq_slice(
            "hard_duckets_d1_xhigh_tb64k",
            "Duckets MXFP8 d=1 (xhigh, tb=64K, act=auto)",
            "humaneval_rush,apps_competition,aime2025,aime2026",
            "xhigh",
            73728,
            apps_limit=98304,
        )
    finally:
        stop_proc(p)
        lf.close()

    # ---- PHASE 2: Custom Hybrid BF16+MXFP8 d=1 (BFCL check) ----
    print("\n=== PHASE 2: Custom Hybrid BF16+MXFP8 d=1 (BFCL check) ===", flush=True)
    p, lf = start_splash(
        "hybrid_d1_bfcl",
        "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
        HYBRID_DIR,
        ["--activations", "auto", "--thinking-token-budget", "65536", "--thinking-end-text", WRAPUP_END],
    )
    try:
        report["bfcl_hybrid_high_t10"] = run_iq_slice("bfcl_hybrid_high_t10", "Hybrid BF16+MXFP8 d=1", "bfcl_v3", "high", 8192, temp=1.0)
        report["bfcl_hybrid_low_t00"] = run_iq_slice("bfcl_hybrid_low_t00", "Hybrid BF16+MXFP8 d=1", "bfcl_v3", "low", 8192, temp=0.0)
    finally:
        stop_proc(p)
        lf.close()

    # ---- PHASE 3: Custom Hybrid BF16+MXFP8 Looped T=3 (72 layers, xhigh, tb=64K) ----
    print("\n=== PHASE 3: Custom Hybrid BF16+MXFP8 Looped T=3 (72 layers, xhigh, 64K HumanEval/APPS/AIME) ===", flush=True)
    p, lf = start_splash(
        "hybrid_t3_tb64k",
        "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
        HYBRID_DIR,
        ["--activations", "auto", "--loop-adapter", str(LOOP_T3), "--thinking-token-budget", "65536", "--thinking-end-text", WRAPUP_END],
    )
    try:
        report["hard_hybrid_t3_xhigh_tb64k"] = run_iq_slice(
            "hard_hybrid_t3_xhigh_tb64k",
            "Hybrid BF16+MXFP8 Looped T=3 (72L, xhigh, tb=64K)",
            "humaneval_rush,apps_competition,aime2025,aime2026",
            "xhigh",
            73728,
            apps_limit=98304,
        )
    finally:
        stop_proc(p)
        lf.close()

    out = RES_DIR / "wave2_iq_ablations_summary.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n================ WAVE 2 IQ ABLATIONS SUMMARY ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
