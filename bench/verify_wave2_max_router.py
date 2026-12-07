#!/usr/bin/env python3
"""Verify qwen4-35b-a3b-max (Parallel Best-of-3 Consensus) on HumanEval-164 Rush (effort=xhigh)
and verify qwen4-35b-a3b-auto task-adaptive routing (d=1 vs T=3).
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

DUCKETS_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"

WRAPUP_END = "\nI have finished analyzing the problem and will now present the complete, verified final answer.\n</think>"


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


def main() -> int:
    # Launch 2x co-resident Duckets d=1 (:8896 + :8897) behind router (:8895) so Best-of-3 parallel fans out cleanly across 16 slots!
    def scmd(port: int) -> list[str]:
        return [
            "splash", "serve",
            "--model", "Duckets/Qwen4-35B-A3B-Splash-8bit",
            "--model-dir", str(DUCKETS_DIR),
            "--draft-model", str(DRAFT_DIR),
            "--served-model-name", "qwen4-35b-a3b",
            "--host", "127.0.0.1", "--port", str(port), "--no-webui",
            "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
            "--cached-states", "exact", "--activations", "auto",
            "--ple-memory", "off", "--expert-memory", "off",
            "--max-memory", "140G",
            "--max-context", "1048576", "--verify-rows", "all",
            "--thinking-token-budget", "16384", "--thinking-end-text", WRAPUP_END,
            "--max-concurrent-requests", "8", "--queue-size", "256", "--idle-release", "off",
            "--sampling-default", "temperature=1.0",
            "--sampling-default", "top_p=0.95",
            "--sampling-default", "top_k=20",
        ]

    l1 = open("/tmp/wave2_max_b1.log", "w")
    l2 = open("/tmp/wave2_max_b2.log", "w")
    lr = open("/tmp/wave2_max_router.log", "w")
    p1 = p2 = pr = None
    try:
        p1 = subprocess.Popen(scmd(8896), stdout=l1, stderr=subprocess.STDOUT)
        assert wait_http(8896, p1, 360), "b1 failed"
        p2 = subprocess.Popen(scmd(8897), stdout=l2, stderr=subprocess.STDOUT)
        assert wait_http(8897, p2, 360), "b2 failed"
        pr = subprocess.Popen(
            [
                str(PY), "-u", str(REPO / "router/qwen4_m5_router.py"),
                "--host", "127.0.0.1", "--port", "8895",
                "--base-url", "http://127.0.0.1:8896,http://127.0.0.1:8897",
                "--base-model", "qwen4-35b-a3b",
                "--spillover-threshold", "4",
            ],
            stdout=lr, stderr=subprocess.STDOUT,
        )
        assert wait_http(8895, pr, 60), "router failed"
        print("2x Duckets d=1 + Router (:8895) READY — running HumanEval-164 via qwen4-35b-a3b-max (Best-of-3 consensus)...", flush=True)

        out_json = RES_DIR / "wave2_humaneval_best_of_3_max.json"
        subprocess.run([
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", "http://127.0.0.1:8895/v1",
            "--model", "qwen4-35b-a3b-max",
            "--machine", "mac-studio-m5-ultra",
            "--label", "qwen4-35b-a3b-max-bestof3-humaneval",
            "--pack", "Duckets MXFP8 d=1 + Router Parallel Best-of-3 Consensus (xhigh)",
            "--engine", "Splash 1.7.7 (2x Co-Resident + qwen4_m5_router)",
            "--effort", "xhigh",
            "--send-effort",
            "--tier", "1",
            "--concurrency", "5",
            "--max-tokens", "20480",
            "--only", "humaneval_rush",
            "--out", str(out_json),
        ], check=True)
        d = json.loads(out_json.read_text())
        b = d["benchmarks"][0]
        print(f"=== qwen4-35b-a3b-max (Best-of-3) HumanEval-164: {b['score_pct']}% ({b['wall_clock_s']}s, empty={b['empty_replies']}, leaks={b['dsml_leaks']}) ===", flush=True)
        return 0
    finally:
        stop_proc(pr)
        stop_proc(p2)
        stop_proc(p1)
        l1.close()
        l2.close()
        lr.close()


if __name__ == "__main__":
    raise SystemExit(main())
