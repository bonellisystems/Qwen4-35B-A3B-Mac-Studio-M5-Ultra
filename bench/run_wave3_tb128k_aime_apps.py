#!/usr/bin/env python3
"""Wave 3 Step 4: Push AIME 25+26 (59/60 -> 60/60 = 100%) & APPS-Competition (63-67% -> 75%+)
using 128K Thinking Budget (--thinking-token-budget 131072, --max-tokens 139264) on
2x Co-Resident bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 + Looped T=3 (72L, --max-memory 128G x 2) + Thermal Watchdog.
"""
from __future__ import annotations

import json
import re
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

HYBRID_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"
IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"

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


def query_wired_gib() -> tuple[float, float]:
    vram_gib, swap_mib = 0.0, 0.0
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"], text=True, timeout=5)
        m = re.search(r'"In use system memory"=(\d+)', out)
        if m:
            vram_gib = int(m.group(1)) / (1024**3)
    except Exception:
        pass
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        sm = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw)
        if sm:
            swap_mib = float(sm.group(1)) * (1024.0 if sm.group(2) == "G" else 1.0)
    except Exception:
        pass
    return vram_gib, swap_mib


def main() -> int:
    slug = "wave3-hybrid-t3-xhigh-tb128k-aime-apps"
    out_json = RES_DIR / f"{slug}.json"
    therm_jsonl = RES_DIR / f"{slug}.thermal.jsonl"
    therm_sum = RES_DIR / f"{slug}.thermal-summary.json"

    def scmd(port: int) -> list[str]:
        return [
            "splash", "serve",
            "--model", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8",
            "--model-dir", str(HYBRID_DIR),
            "--draft-model", str(DRAFT_DIR),
            "--loop-adapter", str(LOOP_T3),
            "--served-model-name", "qwen4-35b-a3b",
            "--host", "127.0.0.1", "--port", str(port), "--no-webui",
            "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
            "--cached-states", "exact", "--activations", "auto",
            "--ple-memory", "off", "--expert-memory", "off",
            "--max-memory", "128G",
            "--max-context", "1048576", "--verify-rows", "all",
            "--thinking-token-budget", "131072", "--thinking-end-text", WRAPUP_END,
            "--max-concurrent-requests", "8", "--queue-size", "256", "--idle-release", "off",
            "--sampling-default", "temperature=1.0",
            "--sampling-default", "top_p=0.95",
            "--sampling-default", "top_k=20",
        ]

    l1 = open(f"/tmp/{slug}_b1.log", "w")
    l2 = open(f"/tmp/{slug}_b2.log", "w")
    lr = open(f"/tmp/{slug}_router.log", "w")
    procs: list[subprocess.Popen] = []
    sensors = None
    tf = None
    rc = 1
    try:
        p1 = subprocess.Popen(scmd(8896), stdout=l1, stderr=subprocess.STDOUT)
        procs.append(p1)
        assert wait_http(8896, p1, 360), "b1 failed"
        p2 = subprocess.Popen(scmd(8897), stdout=l2, stderr=subprocess.STDOUT)
        procs.append(p2)
        assert wait_http(8897, p2, 360), "b2 failed"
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
        procs.append(pr)
        assert wait_http(8895, pr, 60), "router failed"
        print(f"2x Hybrid T=3 (128G x 2, tb=128K) READY on :8895", flush=True)

        if SENSORS_BIN.exists():
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(SENSORS_BIN)], stdout=tf, stderr=subprocess.DEVNULL)

        iq_cmd = [
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", "http://127.0.0.1:8895/v1",
            "--model", "qwen4-35b-a3b",
            "--machine", "mac-studio-m5-ultra",
            "--label", slug,
            "--pack", "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 (646 BF16 + MXFP8 MoE, Looped T=3, xhigh, tb=128K)",
            "--engine", "Splash 1.7.7 (Metal 4.1, 2x 128G cap)",
            "--effort", "xhigh", "--send-effort",
            "--tier", "1", "--concurrency", "16",
            "--max-tokens", "139264",
            "--apps-token-limit", "163840",
            "--timeout", "5400",
            "--only", "apps_competition,aime2025,aime2026",
            "--log-dir", "/tmp/wave3_tb128k_evals",
            "--out", str(out_json),
        ]
        iq_proc = subprocess.Popen(iq_cmd)
        stop_watch = threading.Event()
        abort_reason: list[str] = []

        def watchdog() -> None:
            while not stop_watch.wait(60.0):
                vgib, smib = query_wired_gib()
                print(f"  [mem-watch] GPU wired={vgib:.1f} GiB | swap={smib:.1f} MiB (cap=380.0 GiB)", flush=True)
                if vgib >= 380.0:
                    abort_reason.append(f"wired {vgib:.1f} GiB >= 380")
                    stop_proc(iq_proc)
                    for p in reversed(procs):
                        stop_proc(p)
                    return

        wt = threading.Thread(target=watchdog, daemon=True)
        wt.start()
        try:
            rc = iq_proc.wait()
        finally:
            stop_watch.set()
            wt.join(timeout=2.0)
        if abort_reason:
            rc = 99
    finally:
        if sensors is not None:
            try:
                sensors.send_signal(signal.SIGINT)
                sensors.wait(timeout=10)
            except Exception:
                sensors.kill()
        if tf is not None:
            tf.close()
        for p in reversed(procs):
            stop_proc(p)
        l1.close()
        l2.close()
        lr.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
