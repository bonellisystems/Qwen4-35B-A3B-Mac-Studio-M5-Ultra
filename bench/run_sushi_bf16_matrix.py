#!/usr/bin/env python3
"""Run Sushi v1.9.2 on Official Unquantized BF16 Qwen/Qwen4-35B-A3B (d=1, T=2, T=3, T=3+CD, DFlash2 vs MTP) + KLD capture."""
from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SUSHI = HOME / "tools/sushi/sushi-macos-arm64/sushi"
BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T2 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/sushi/default_t2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/sushi/default_t3"

BENCH_51 = REPO / "bench/bench_qwen4_51.py"
TOOL_AUDIT = HOME / "openllms-bench/benchmarks/tool_audit.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895


def wait_ready(proc: subprocess.Popen, timeout: int = 360) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            return False
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=2) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
        time.sleep(1.5)
    return False


def get_served_model() -> str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
            import json
            data = json.loads(r.read().decode())
            if data.get("data"):
                return data["data"][0]["id"]
    except Exception:
        pass
    return "Qwen--Qwen4-35B-A3B"


def run_arm(arm_name: str, extra_flags: list[str], run_tool_audit: bool = False) -> int:
    log_path = Path(f"/tmp/qwen4_sushi_bf16_{arm_name}.log")
    cmd = [
        str(SUSHI),
        "--model", str(BF16_DIR),
        "--serve",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--kv-quant", "off",
        "--qwen-gdn", "32",
        "--vision-bf16",
        "--max-concurrent", "8",
        "--prefix-cache-mem", "32GB",
        "--no-update-check",
    ] + extra_flags

    print(f"\n============================================================", flush=True)
    print(f"=== SUSHI BF16 ARM: {arm_name} (log: {log_path}) ===", flush=True)
    print(f"============================================================", flush=True)
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    rc = 1
    try:
        if not wait_ready(proc, 360):
            print(f"ERROR: Sushi failed to start for {arm_name}. Log tail:", flush=True)
            lf.flush()
            print(log_path.read_text(errors="ignore")[-2500:], flush=True)
            return 1
        model_id = get_served_model()
        print(f"Sushi v1.9.2 READY on :{PORT} (model={model_id})", flush=True)
        lf.flush()
        for line in log_path.read_text(errors="ignore").splitlines()[-20:]:
            print("  [srv]", line, flush=True)

        out_51 = RES_DIR / f"sushi192_bf16_{arm_name}_51.json"
        r1 = subprocess.run([
            str(PY), "-u", str(BENCH_51),
            "--name", f"sushi192-bf16-{arm_name}",
            "--url", f"http://127.0.0.1:{PORT}",
            "--model", model_id,
            "--out", str(out_51),
        ])
        rc = r1.returncode

        if run_tool_audit and rc == 0:
            out_ta = RES_DIR / f"sushi192_bf16_{arm_name}_tool_audit.json"
            print(f"\n--- Running tool_audit.py ({arm_name}) ---", flush=True)
            subprocess.run([
                str(PY), "-u", str(TOOL_AUDIT),
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", model_id,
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
        ("d1_mtp", ["--mtp"], True),
        ("d1_dflash2", ["--drafter", str(DRAFT_DIR)], False),
        ("loop_t2_mtp", ["--mtp", "--loop", str(LOOP_T2), "--loop-depth", "2"], True),
        ("loop_t3_mtp", ["--mtp", "--loop", str(LOOP_T3), "--loop-depth", "3"], False),
    ]
    for name, flags, do_ta in arms:
        rc = run_arm(name, flags, run_tool_audit=do_ta)
        print(f">>> Sushi BF16 arm {name} finished rc={rc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
