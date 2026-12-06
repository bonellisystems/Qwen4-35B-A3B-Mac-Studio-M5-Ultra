#!/usr/bin/env python3
"""Run Splash 1.7.7 zero-loss Qwen4-35B-A3B matrix (d=1, Looped T=2, Looped T=3) on port 8895."""
from __future__ import annotations

import os
import subprocess
import sys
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

BENCH_51 = REPO / "bench/bench_qwen4_51.py"
TOOL_AUDIT = HOME / "openllms-bench/benchmarks/tool_audit.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895


def wait_ready(proc: subprocess.Popen, timeout: int = 420) -> bool:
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
        time.sleep(1.5)
    return False


def run_arm(arm_name: str, extra_flags: list[str], run_tool_audit: bool = True) -> int:
    log_path = Path(f"/tmp/qwen4_splash_{arm_name}.log")
    cmd = [
        "splash", "serve",
        "--model", "Duckets/Qwen4-35B-A3B-Splash-8bit",
        "--model-dir", str(MODEL_DIR),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--no-webui",
        "--weights", "original",
        "--kv-format", "bf16",
        "--state-format", "fp32",
        "--cached-states", "exact",
        "--activations", "bf16",
        "--ple-memory", "off",
        "--expert-memory", "off",
        "--max-context", "1048576",
        "--verify-rows", "all",
        "--max-concurrent-requests", "8",
        "--queue-size", "128",
        "--idle-release", "off",
    ] + extra_flags

    print(f"\n============================================================", flush=True)
    print(f"=== ARM: {arm_name} (log: {log_path}) ===", flush=True)
    print(f"============================================================", flush=True)
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    rc = 1
    try:
        if not wait_ready(proc, 420):
            print(f"ERROR: Splash failed to become ready for {arm_name}. Tail of log:", flush=True)
            lf.flush()
            print(log_path.read_text(errors="ignore")[-2000:], flush=True)
            return 1
        print(f"Splash 1.7.7 READY on :{PORT} ({arm_name})", flush=True)

        # Print startup summary from log
        lf.flush()
        for line in log_path.read_text(errors="ignore").splitlines()[-25:]:
            print("  [srv]", line, flush=True)

        out_51 = RES_DIR / f"splash177_mxfp8_{arm_name}_51.json"
        r1 = subprocess.run([
            str(PY), "-u", str(BENCH_51),
            "--name", f"splash177-mxfp8-{arm_name}",
            "--url", f"http://127.0.0.1:{PORT}",
            "--model", "qwen4-35b-a3b",
            "--out", str(out_51),
        ])
        rc = r1.returncode

        if run_tool_audit and rc == 0:
            out_ta = RES_DIR / f"splash177_mxfp8_{arm_name}_tool_audit.json"
            print(f"\n--- Running tool_audit.py ({arm_name}) ---", flush=True)
            subprocess.run([
                str(PY), "-u", str(TOOL_AUDIT),
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", "qwen4-35b-a3b",
                "--thinking-both",
                "--out", str(out_ta),
            ])
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lf.close()
        time.sleep(2.0)
    return rc


def main() -> int:
    arms = [
        ("d1_bf16kv_exact", [], True),
        ("loop_t2_bf16kv_exact", ["--loop-adapter", str(LOOP_T2)], True),
        ("loop_t3_bf16kv_exact", ["--loop-adapter", str(LOOP_T3)], False),
    ]
    for name, flags, do_ta in arms:
        rc = run_arm(name, flags, run_tool_audit=do_ta)
        print(f">>> Arm {name} finished with rc={rc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
