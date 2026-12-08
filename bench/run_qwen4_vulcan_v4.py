#!/usr/bin/env python3
"""Run VulcanBench Frontier v4 (cii-v4, 23 real coding-agent repos) on Qwen4-35B-A3B Mac Studio M5 Ultra.

Stack:
  - Splash 1.7.7 (:8895) serving bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 (646 BF16 + MXFP8 MoE + DFlash2)
    with --max-memory 192G, --max-context 1048576, --kv-format bf16, --state-format fp32,
    --cached-states exact, --activations auto, --verify-rows all, --thinking-token-budget 32768.
  - openllms-bench/benchmarks/vulcan_proxy.py (:8896 -> :8895) preserving interleaved reasoning_content
    across multi-turn agentic tool calls and stripping VulcanBench's greedy temp=0 so Qwen4 uses its
    official thinking card (temp=1.0, top_p=0.95, top_k=20) + reasoning_effort=xhigh.
  - Continuous Apple Silicon IOReport/SMC thermal logger + 380 GiB wired-RAM / fan-lockout watchdog.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results/vulcanbench"
RES_DIR.mkdir(parents=True, exist_ok=True)

HYBRID_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
DUCKETS_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"
PROXY_PY = HOME / "openllms-bench/benchmarks/vulcan_proxy.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
VULCAN_DIR = HOME / "tools/VulcanBench"
VULCAN_VENV_BIN = VULCAN_DIR / ".venv/bin"
PY = HOME / "tools/openllms-iq-venv/bin/python"

WRAPUP_END = "\nI have finished analyzing the problem and will now execute or output the verified solution.\n</think>"


def wait_http(port: int, proc: subprocess.Popen, timeout: int = 360) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            return False
        for path in ("/ready", "/health", "/v1/models", "/proxy/stats"):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-type", choices=("hybrid", "duckets"), default="hybrid")
    ap.add_argument("--mode", choices=("d1", "loop_t3"), default="d1")
    ap.add_argument("--effort", default="max", help="VulcanBench CLI --effort (low|high|max)")
    ap.add_argument("--qwen-effort", default="xhigh", help="Qwen4 Splash reasoning_effort (high|xhigh)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-memory", default="192G")
    ap.add_argument("--max-context", default="1048576")
    ap.add_argument("--activations", choices=("auto", "bf16"), default="auto")
    ap.add_argument("--strict-thinking", action="store_true")
    ap.add_argument("--splash-bin", default="splash")
    ap.add_argument("--loop-cd-omega", type=float, default=None)
    ap.add_argument("--loop-cd-ref", choices=("first", "prev"), default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--only-missing", action="store_true")
    args = ap.parse_args()

    model_id = "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8" if args.pack_type == "hybrid" else "Duckets/Qwen4-35B-A3B-Splash-8bit"
    model_dir = HYBRID_DIR if args.pack_type == "hybrid" else DUCKETS_DIR
    slug = f"qwen4-35b-a3b-{args.pack_type}-{args.mode}-cii-v4-{args.qwen_effort}" + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else (HOME / "qwen4-m5/vulcanbench_runs" / slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    therm_jsonl = RES_DIR / f"{slug}.thermal.jsonl"
    therm_sum = RES_DIR / f"{slug}.thermal-summary.json"

    scmd = [
        args.splash_bin, "serve",
        "--model", model_id,
        "--model-dir", str(model_dir),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8895", "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", args.activations,
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-memory", args.max_memory,
        "--max-context", str(args.max_context), "--verify-rows", "all",
        "--reasoning-effort", args.qwen_effort,
        "--thinking-token-budget", "32768", "--thinking-end-text", WRAPUP_END,
        "--max-concurrent-requests", str(min(max(args.concurrency, 4), 32)),
        "--queue-size", "128", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
    ]
    if args.strict_thinking:
        scmd.append("--strict-thinking")
    if args.mode == "loop_t3":
        scmd += ["--loop-adapter", str(LOOP_T3)]
        if args.loop_cd_omega is not None:
            scmd += ["--loop-cd-omega", str(args.loop_cd_omega)]
        if args.loop_cd_ref is not None:
            scmd += ["--loop-cd-ref", args.loop_cd_ref]

    ls = open(f"/tmp/vulcan_{slug}_splash.log", "w")
    lp = open(f"/tmp/vulcan_{slug}_proxy.log", "w")
    ps = pp = sensors = None
    tf = None
    rc = 1
    try:
        ps = subprocess.Popen(scmd, stdout=ls, stderr=subprocess.STDOUT)
        assert wait_http(8895, ps, 360), "Splash (:8895) failed"
        print(f"Splash 1.7.7 READY on :8895 ({model_id}, {args.mode}, effort={args.qwen_effort}, cap={args.max_memory})", flush=True)

        pp = subprocess.Popen(
            [
                str(PY), "-u", str(PROXY_PY),
                "--port", "8896",
                "--upstream", "http://127.0.0.1:8895",
                "--reasoning-effort", args.qwen_effort,
                "--timeout", "1800",
            ],
            stdout=lp, stderr=subprocess.STDOUT,
        )
        assert wait_http(8896, pp, 60), "Vulcan proxy (:8896) failed"
        print(f"Vulcan proxy READY on :8896 -> :8895 | output_dir={out_dir}", flush=True)

        if SENSORS_BIN.exists():
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(SENSORS_BIN)], stdout=tf, stderr=subprocess.DEVNULL)

        env = dict(os.environ)
        env["PATH"] = f"{VULCAN_VENV_BIN}:{env.get('PATH', '')}"
        env["OLLAMA_BASE_URL"] = "http://127.0.0.1:8896/v1"

        vcmd = [
            str(VULCAN_VENV_BIN / "vulcanbench"), "run",
            "--suite", "cii-v4",
            "--model", "ollama:qwen4-35b-a3b",
            "--effort", args.effort,
            "--sandbox", "local",
            "--no-judges",
            "--max-concurrency", str(args.concurrency),
            "--timeout", "10800",
            "--max-infra-retries", "0",
            "--output-dir", str(out_dir),
        ]
        if args.only_missing:
            vcmd.append("--only-missing")

        print("Launching VulcanBench Frontier v4 (cii-v4, 23 repos)...", flush=True)
        vproc = subprocess.Popen(vcmd, cwd=str(VULCAN_DIR), env=env)
        stop_watch = threading.Event()
        abort_reason: list[str] = []

        def watchdog() -> None:
            while not stop_watch.wait(60.0):
                vgib, smib = query_wired_gib()
                print(f"  [mem-watch] GPU wired={vgib:.1f} GiB | swap={smib:.1f} MiB (cap=380.0 GiB)", flush=True)
                if vgib >= 380.0:
                    abort_reason.append(f"wired {vgib:.1f} GiB >= 380")
                    stop_proc(vproc)
                    stop_proc(pp)
                    stop_proc(ps)
                    return

        wt = threading.Thread(target=watchdog, daemon=True)
        wt.start()
        try:
            rc = vproc.wait()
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
        stop_proc(pp)
        stop_proc(ps)
        ls.close()
        lp.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        print("=== VulcanBench Thermal Summary ===", flush=True)
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
