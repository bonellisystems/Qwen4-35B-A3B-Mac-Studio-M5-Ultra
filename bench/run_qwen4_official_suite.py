#!/usr/bin/env python3
"""Official Mac Studio M5 Ultra Qwen4-35B-A3B Benchmark + Live Looping & Dreaming Verification Suite."""
from __future__ import annotations

import json
import os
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

C1_SCRIPT = HOME / "openllms-bench/benchmarks/c1_five_workloads.py"
STD_SCRIPT = HOME / "openllms-bench/benchmarks/standard_bench.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
ROUTER = REPO / "router/qwen4_m5_router.py"
DREAM_CLI = REPO / "dreaming/qwen4_dream.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 360) -> bool:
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


def start_splash(port: int, log_path: Path, loop_dir: Path | None = None, verify_rows: str = "all") -> tuple[subprocess.Popen, object]:
    cmd = [
        "splash", "serve",
        "--model", "Duckets/Qwen4-35B-A3B-Splash-8bit",
        "--model-dir", str(MODEL_DIR),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", "bf16",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-context", "1048576", "--verify-rows", verify_rows,
        "--max-concurrent-requests", "8", "--queue-size", "128", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
    ]
    if loop_dir is not None:
        cmd += ["--loop-adapter", str(loop_dir)]
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    return proc, lf


def stop_proc(proc: subprocess.Popen | None, lf=None) -> None:
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
    if lf is not None:
        lf.close()


def main() -> int:
    # ------------------------------------------------------------------
    # 1. Section 3 (c=1 5-Workload, 3-rep median) + Section 4 (standard_bench 0K-524K + 1u..8u + RULER/JSON/Tools/Spot/4K) on d=1
    # ------------------------------------------------------------------
    print("\n=== PART 1: d=1 Lossless Splash 1.7.7 (c=1 5-Workloads + 0K-524K & 1u..8u standard_bench + Thermal) ===", flush=True)
    srv, lf = start_splash(8895, Path("/tmp/qwen4_official_d1.log"), loop_dir=None, verify_rows="all")
    therm_jsonl = RES_DIR / "qwen4_splash_mxfp8_d1_standard.thermal.jsonl"
    therm_sum = RES_DIR / "qwen4_splash_mxfp8_d1_standard.thermal-summary.json"
    sensors = None
    tf = None
    try:
        assert wait_ready(8895, srv, 360), "d=1 Splash failed to start"
        print("d=1 Splash READY on :8895", flush=True)

        # c=1 5-Workloads (3 reps)
        print("\n--- Section 3: c=1 5-Workloads (d=1, 3 reps) ---", flush=True)
        subprocess.run([
            str(PY), "-u", str(C1_SCRIPT),
            "--url", "http://127.0.0.1:8895/v1",
            "--model", "qwen4-35b-a3b",
            "--reps", "3",
            "--out", str(RES_DIR / "c1_qwen4_mxfp8_d1_5workloads.json"),
        ])

        # Start thermal capture for standard_bench
        if SENSORS_BIN.exists():
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(SENSORS_BIN)], stdout=tf, stderr=subprocess.DEVNULL)

        print("\n--- Section 4: standard_bench (0K-524K + 1u..8u OFF & ON + RULER 16K-131K + JSON/Tools/Spot/4K) ---", flush=True)
        subprocess.run([
            str(PY), "-u", str(STD_SCRIPT),
            "--url", "http://127.0.0.1:8895",
            "--model", "qwen4-35b-a3b",
            "--label", "qwen4-splash177-mxfp8-d1-full",
            "--prefix-cache", "--modes", "off,on", "--sections", "1,2,4,5",
            "--conc", "1,2,4,8",
            "--depths", "0,16384,32768,65536,131072,262144,524288",
            "--depths-on", "0,16384,32768,65536",
            "--max-context", "0",
            "--ruler-depths", "16384,32768,65536,131072",
            "--no-dashboard",
            "--out", str(RES_DIR / "standard_qwen4_mxfp8_d1_full.json"),
        ])
    finally:
        if sensors is not None:
            try:
                sensors.send_signal(signal.SIGINT)
                sensors.wait(timeout=10)
            except Exception:
                sensors.kill()
        if tf is not None:
            tf.close()
        stop_proc(srv, lf)
        time.sleep(2.5)

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        print("\n--- Thermal Summary (standard_bench) ---", flush=True)
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])

    # ------------------------------------------------------------------
    # 2. Section 3 (c=1 5-Workloads) on Looped T=2 + Live Co-Resident Looping & Dreaming Verification
    # ------------------------------------------------------------------
    print("\n=== PART 2: Co-Resident d=1 (:8896) + Looped T=2 (:8897) + M5 Router (:8895) + Dreaming Tiers 1-3 ===", flush=True)
    srv_d1, lf1 = start_splash(8896, Path("/tmp/qwen4_cores_d1.log"), loop_dir=None, verify_rows="all")
    srv_t2, lf2 = None, None
    rtr = None
    try:
        assert wait_ready(8896, srv_d1, 360), "co-resident d=1 failed"
        srv_t2, lf2 = start_splash(8897, Path("/tmp/qwen4_cores_t2.log"), loop_dir=LOOP_T2, verify_rows="all")
        assert wait_ready(8897, srv_t2, 360), "co-resident T=2 failed"
        print("BOTH Co-Resident Splash 1.7.7 servers READY (d=1 :8896 + Looped T=2 :8897)!", flush=True)

        dream_state = HOME / "qwen4-m5/dream_state"
        rtr = subprocess.Popen([
            str(PY), "-u", str(ROUTER),
            "--host", "127.0.0.1", "--port", "8895",
            "--base-url", "http://127.0.0.1:8896", "--base-model", "qwen4-35b-a3b",
            "--loop-t2-url", "http://127.0.0.1:8897", "--loop-t2-model", "qwen4-35b-a3b",
            "--trace-dir", str(dream_state / "traces"),
            "--dream-state-dir", str(dream_state),
        ])
        assert wait_ready(8895, rtr, 30), "M5 router failed"
        print("M5 Ultra Co-Resident Router READY on :8895!", flush=True)

        # c=1 5-Workloads on Looped T=2 via router alias `qwen4-35b-a3b-loop`
        print("\n--- Section 3: c=1 5-Workloads (Looped T=2 via qwen4-35b-a3b-loop, 3 reps) ---", flush=True)
        subprocess.run([
            str(PY), "-u", str(C1_SCRIPT),
            "--url", "http://127.0.0.1:8895/v1",
            "--model", "qwen4-35b-a3b-loop",
            "--reps", "3",
            "--out", str(RES_DIR / "c1_qwen4_mxfp8_loop_t2_5workloads.json"),
        ])

        # Verify simultaneous d=1 + loop_depth=2 + Dreaming Tiers 1/2/3
        print("\n--- Live Nighttime Dreaming Verification (Tiers 1 + 2 + 3 Opt-In Gate) ---", flush=True)
        subprocess.run([str(PY), str(DREAM_CLI), "status"], check=False)
        subprocess.run([str(PY), str(DREAM_CLI), "run", "--tier", "2"], check=True)
        r3_refuse = subprocess.run([str(PY), str(DREAM_CLI), "run", "--tier", "3"])
        print(f"Tier 3 without opt-in flags returned rc={r3_refuse.returncode} (expected 2 = REFUSED)", flush=True)
        subprocess.run([str(PY), str(DREAM_CLI), "status"], check=False)
    finally:
        stop_proc(rtr)
        stop_proc(srv_t2, lf2)
        stop_proc(srv_d1, lf1)
        time.sleep(2.0)

    print("\n=== ALL OFFICIAL SECTION 3/4 + LOOPING + DREAMING TESTS COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
