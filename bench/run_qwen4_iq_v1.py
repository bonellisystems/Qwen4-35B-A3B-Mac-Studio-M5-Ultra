#!/usr/bin/env python3
"""Run Full 1,108-Item OpenLLMs Intelligence Index v1 on Qwen4-35B-A3B M5 Ultra (Duckets or Hybrid BF16+MXFP8, d=1/T=2/T=3, 1x or 2x Co-Resident) + Thermal."""
from __future__ import annotations

import argparse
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

DUCKETS_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
HYBRID_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
R2_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-AF8G64"
AF8G64_DIR = HOME / "models/qwen4/mlx-community--Qwen4-35B-A3B-8bit"
BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
DEFAULT_SPLASH = str(HOME / "bonelli-splash-m5/splash")
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T2 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"

IQ_SCRIPT = HOME / "openllms-bench/benchmarks/iq_standard.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895

WRAPUP_END = "\nI have finished analyzing the problem and will now present the complete, verified final answer.\n</think>"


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-type", choices=("duckets", "hybrid", "r2", "af8g64", "bf16"), default="r2")
    ap.add_argument("--mode", choices=("d1", "loop_t2", "loop_t3"), default="d1")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--thinking-budget", type=int, default=28672)
    ap.add_argument("--apps-token-limit", type=int, default=98304)
    ap.add_argument("--kv-format", choices=("auto", "bf16", "int8"), default="auto")
    ap.add_argument("--activations", choices=("auto", "bf16"), default="auto")
    ap.add_argument("--strict-thinking", action="store_true")
    ap.add_argument("--max-context", default="524288")
    ap.add_argument("--splash-bin", default=DEFAULT_SPLASH)
    ap.add_argument("--wrapup-end", action="store_true", help="Attach clean wrap-up --thinking-end-text")
    ap.add_argument("--replicas", type=int, choices=(1, 2), default=1, help="1x direct Splash or 2x co-resident behind router")
    ap.add_argument("--max-memory", default="", help="Per-replica Metal memory cap (default: 240G for 1x, 128G for 2x)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--tag", default="", help="Optional suffix for result slug (e.g. tb64k-w4)")
    args = ap.parse_args()

    pack_info = {
        "hybrid": (
            "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8", HYBRID_DIR, "hybrid-bf16-mxfp8", "bf16",
            f"bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8 (646 BF16 + MXFP8 MoE + DFlash2, {args.mode}, tb={args.thinking_budget})",
        ),
        "r2": (
            "bonelli/Qwen4-35B-A3B-M5-BF16-AF8G64", R2_DIR, "r2-bf16-af8g64", "bf16",
            f"bonelli/Qwen4-35B-A3B-M5-BF16-AF8G64 (646 BF16 + AF8G64 MoE + DFlash2, {args.mode}, tb={args.thinking_budget})",
        ),
        "af8g64": (
            "mlx-community/Qwen4-35B-A3B-8bit", AF8G64_DIR, "af8g64", "int8",
            f"mlx-community/Qwen4-35B-A3B-8bit (AF8G64 + int8 KV + DFlash2, {args.mode}, tb={args.thinking_budget})",
        ),
        "bf16": (
            "Qwen/Qwen4-35B-A3B", BF16_DIR, "pure-bf16", "bf16",
            f"Qwen/Qwen4-35B-A3B (Pure 106GB BF16 + DFlash2, {args.mode}, tb={args.thinking_budget})",
        ),
        "duckets": (
            "Duckets/Qwen4-35B-A3B-Splash-8bit", DUCKETS_DIR, "mxfp8", "bf16",
            f"Duckets/Qwen4-35B-A3B-Splash-8bit (MXFP8 + DFlash2, BF16 KV, FP32 GDN, {args.mode}, tb={args.thinking_budget})",
        ),
    }
    model_id, model_dir, pack_short, default_kv, pack_label = pack_info[args.pack_type]
    kv_format = default_kv if args.kv_format == "auto" else args.kv_format

    slug = f"qwen4-35b-a3b-{pack_short}-{args.mode}-{args.effort}" + (f"-{args.tag}" if args.tag else "")
    out_json = RES_DIR / f"iq_v1_{slug}.json"
    therm_jsonl = RES_DIR / f"iq_v1_{slug}.thermal.jsonl"
    therm_sum = RES_DIR / f"iq_v1_{slug}.thermal-summary.json"

    per_replica_mem = args.max_memory or ("128G" if args.replicas == 2 else "240G")
    try:
        eng_sha = subprocess.check_output(
            ["git", "-C", str(Path(args.splash_bin).resolve().parent), "rev-parse", "--short", "HEAD"],
            text=True, timeout=5,
        ).strip()
    except Exception:
        eng_sha = "unknown"
    engine_label = f"bonelli-splash-m5 @ {eng_sha} (Metal 4.1, {args.replicas}x)"

    def build_splash_cmd(port: int, max_conc: int) -> list[str]:
        c = [
            args.splash_bin, "serve",
            "--model", model_id,
            "--model-dir", str(model_dir),
            "--draft-model", str(DRAFT_DIR),
            "--served-model-name", "qwen4-35b-a3b",
            "--host", "127.0.0.1", "--port", str(port), "--no-webui",
            "--weights", "original", "--kv-format", kv_format, "--state-format", "fp32",
            "--cached-states", "exact", "--activations", args.activations,
            "--ple-memory", "off", "--expert-memory", "off",
            "--max-memory", per_replica_mem,
            "--max-context", str(args.max_context), "--verify-rows", "all",
            "--max-concurrent-requests", str(min(max(max_conc, 8), 32)),
            "--queue-size", "256", "--idle-release", "off",
            "--sampling-default", "temperature=1.0",
            "--sampling-default", "top_p=0.95",
            "--sampling-default", "top_k=20",
        ]
        if args.strict_thinking:
            c.append("--strict-thinking")
        if args.thinking_budget > 0:
            c += ["--thinking-token-budget", str(args.thinking_budget)]
        if args.wrapup_end:
            c += ["--thinking-end-text", WRAPUP_END]
        if args.mode == "loop_t2":
            c += ["--loop-adapter", str(LOOP_T2)]
        elif args.mode == "loop_t3":
            c += ["--loop-adapter", str(LOOP_T3)]
        return c

    print(f"=== Launching {engine_label} for OpenLLMs IQ v1: {slug} (kv={kv_format}, act={args.activations}, cap={per_replica_mem}) ===", flush=True)
    procs: list[subprocess.Popen] = []
    files = []
    sensors = None
    tf = None
    rc = 1
    try:
        if args.replicas == 1:
            lf = open(f"/tmp/qwen4_iq_{slug}.log", "w")
            files.append(lf)
            p = subprocess.Popen(build_splash_cmd(PORT, args.concurrency), stdout=lf, stderr=subprocess.STDOUT)
            procs.append(p)
            assert wait_ready(PORT, p, 360), f"Splash failed to start for {slug}"
            print(f"{engine_label} READY on :{PORT} ({slug})", flush=True)
        else:
            bports = [8896, 8897]
            for i, bp in enumerate(bports, 1):
                lf = open(f"/tmp/qwen4_iq_{slug}_b{i}.log", "w")
                files.append(lf)
                p = subprocess.Popen(build_splash_cmd(bp, 8), stdout=lf, stderr=subprocess.STDOUT)
                procs.append(p)
                assert wait_ready(bp, p, 360), f"Backend {i} (:{bp}) failed for {slug}"
                print(f"  Backend {i} READY on :{bp}", flush=True)
            lr = open(f"/tmp/qwen4_iq_{slug}_router.log", "w")
            files.append(lr)
            pr = subprocess.Popen(
                [
                    str(PY), "-u", str(REPO / "router/qwen4_m5_router.py"),
                    "--host", "127.0.0.1", "--port", str(PORT),
                    "--base-url", ",".join(f"http://127.0.0.1:{bp}" for bp in bports),
                    "--base-model", "qwen4-35b-a3b",
                    "--spillover-threshold", "8",
                ],
                stdout=lr, stderr=subprocess.STDOUT,
            )
            procs.append(pr)
            assert wait_ready(PORT, pr, 60), f"Router failed for {slug}"
            print(f"2x Co-Resident Router READY on :{PORT} ({slug})", flush=True)

        if SENSORS_BIN.exists():
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(SENSORS_BIN)], stdout=tf, stderr=subprocess.DEVNULL)

        iq_cmd = [
            str(PY), "-u", str(IQ_SCRIPT),
            "--url", f"http://127.0.0.1:{PORT}/v1",
            "--model", "qwen4-35b-a3b",
            "--machine", "mac-studio-m5-ultra",
            "--label", slug,
            "--pack", pack_label,
            "--engine", engine_label,
            "--effort", args.effort,
            "--send-effort",
            "--tier", "1",
            "--concurrency", str(args.concurrency),
            "--max-tokens", str(args.max_tokens),
            "--apps-token-limit", str(args.apps_token_limit),
            "--timeout", "3600",
            "--out", str(out_json),
        ]
        iq_proc = subprocess.Popen(iq_cmd)
        stop_watch = threading.Event()
        abort_reason: list[str] = []

        def mem_watchdog() -> None:
            import json as _json
            while not stop_watch.wait(60.0):
                vgib, smib = query_wired_gib()
                tp_str = ""
                try:
                    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
                        with open(therm_jsonl, "rb") as _f:
                            _f.seek(max(0, therm_jsonl.stat().st_size - 8192))
                            _last = _f.read().decode("utf-8", errors="ignore").strip().splitlines()[-1]
                        _d = _json.loads(_last)
                        _smc = _d.get("smc") or {}
                        _tp = _d.get("thermal_pressure")
                        _f0 = _smc.get("F0Ac")
                        _gw = _d.get("gpu_w")
                        tp_str = f" | gpu={_gw}W tp={_tp} F0={_f0}rpm"
                        if _tp is not None and int(_tp) >= 3 and (_f0 is not None and float(_f0) < 500.0):
                            msg = f"ABORT: SMC fan/thermal lockout detected (tp={_tp}, F0Ac={_f0} rpm)"
                            print(f"  [mem-watch] {msg}", flush=True)
                            abort_reason.append(msg)
                            stop_proc(iq_proc)
                            for p in reversed(procs):
                                stop_proc(p)
                            return
                except Exception:
                    pass
                print(f"  [mem-watch] GPU wired={vgib:.1f} GiB | swap={smib:.1f} MiB{tp_str} (guardrail=380.0 GiB)", flush=True)
                if vgib >= 380.0:
                    msg = f"ABORT: GPU wired memory reached {vgib:.1f} GiB >= 380.0 GiB safety ceiling"
                    print(f"  [mem-watch] {msg}", flush=True)
                    abort_reason.append(msg)
                    stop_proc(iq_proc)
                    for p in reversed(procs):
                        stop_proc(p)
                    return

        wt = threading.Thread(target=mem_watchdog, daemon=True)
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
        for f in files:
            f.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        print("=== Thermal Summary ===", flush=True)
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
