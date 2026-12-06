#!/usr/bin/env python3
"""Run Full 1,108-Item OpenLLMs Intelligence Index v1 on Qwen4-35B-A3B M5 Ultra (d=1 & Looped T=2) + Thermal."""
from __future__ import annotations

import argparse
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T2 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"

IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
SENSORS_CANDIDATES = [
    HOME / "openllms-bench/thermal/macos_apple_silicon/sensors",
]
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895


def find_sensors() -> Path | None:
    for p in SENSORS_CANDIDATES:
        if p.exists():
            return p
    return None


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("d1", "loop_t2", "loop_t3"), default="d1")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--thinking-budget", type=int, default=28672)
    ap.add_argument("--apps-token-limit", type=int, default=65536)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tag", default="", help="Optional suffix for result slug (e.g. tb28k)")
    args = ap.parse_args()

    slug = f"qwen4-35b-a3b-mxfp8-{args.mode}-{args.effort}" + (f"-{args.tag}" if args.tag else "")
    log_path = Path(f"/tmp/qwen4_iq_{slug}.log")
    out_json = RES_DIR / f"iq_v1_{slug}.json"
    therm_jsonl = RES_DIR / f"iq_v1_{slug}.thermal.jsonl"
    therm_sum = RES_DIR / f"iq_v1_{slug}.thermal-summary.json"

    cmd = [
        "splash", "serve",
        "--model", "Duckets/Qwen4-35B-A3B-Splash-8bit",
        "--model-dir", str(MODEL_DIR),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", "bf16",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-context", "1048576", "--verify-rows", "all",
        "--max-concurrent-requests", str(min(args.concurrency, 8)),
        "--queue-size", "128", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
    ]
    if args.thinking_budget > 0:
        cmd += ["--thinking-token-budget", str(args.thinking_budget)]
    if args.mode == "loop_t2":
        cmd += ["--loop-adapter", str(LOOP_T2)]
    elif args.mode == "loop_t3":
        cmd += ["--loop-adapter", str(LOOP_T3)]

    print(f"=== Launching Splash 1.7.7 for OpenLLMs IQ v1: {slug} ===", flush=True)
    lf = open(log_path, "w")
    srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    sensors = None
    tf = None
    rc = 1
    try:
        assert wait_ready(srv, 360), f"Splash failed to start for {slug}"
        print(f"Splash 1.7.7 READY on :{PORT} ({slug})", flush=True)

        sbin = find_sensors()
        if sbin is not None:
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(sbin)], stdout=tf, stderr=subprocess.DEVNULL)

        iq_cmd = [
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", f"http://127.0.0.1:{PORT}/v1",
            "--model", "qwen4-35b-a3b",
            "--machine", "mac-studio-m5-ultra",
            "--label", slug,
            "--pack", f"Duckets/Qwen4-35B-A3B-Splash-8bit (MXFP8 + DFlash2, BF16 KV/act, FP32 GDN, {args.mode}, tb={args.thinking_budget})",
            "--engine", "Splash 1.7.7 (Metal 4.1)",
            "--effort", args.effort,
            "--send-effort",
            "--tier", "1",
            "--concurrency", str(args.concurrency),
            "--max-tokens", str(args.max_tokens),
            "--apps-token-limit", str(args.apps_token_limit),
            "--out", str(out_json),
        ]
        res = subprocess.run(iq_cmd)
        rc = res.returncode
    finally:
        if sensors is not None:
            try:
                sensors.send_signal(signal.SIGINT)
                sensors.wait(timeout=10)
            except Exception:
                sensors.kill()
        if tf is not None:
            tf.close()
        try:
            srv.terminate()
            srv.wait(timeout=15)
        except Exception:
            srv.kill()
        lf.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        print("=== Thermal Summary ===", flush=True)
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
