#!/usr/bin/env python3
"""Wave 2 Shootout: Official Unquantized BF16 in Splash 1.7.7 + DFlash2 + Loop T=3, --weights auto, and Splash speed flags."""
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

BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
DUCKETS_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"

BENCH51 = REPO / "bench/bench_qwen4_51.py"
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
        time.sleep(1.0)
    return False


def run_config(
    slug: str,
    model_id: str,
    model_dir: Path,
    extra_splash: list[str],
    run_nothink: bool = True,
    run_think: bool = True,
    run_tools: bool = False,
    skip_vision: bool = False,
) -> dict:
    log_path = Path(f"/tmp/wave2_{slug}.log")
    cmd = [
        "splash", "serve",
        "--model", model_id,
        "--model-dir", str(model_dir),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-context", "1048576",
        "--max-concurrent-requests", "4", "--idle-release", "off",
        *extra_splash,
    ]
    print(f"\n================ [{slug}] ================", flush=True)
    lf = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    out: dict = {"slug": slug, "ready": False}
    try:
        if not wait_ready(p, 420):
            lf.flush()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
            print(f"  FAILED TO START ({slug}):\n{tail}", flush=True)
            out["error"] = tail[-600:]
            return out
        out["ready"] = True
        print(f"  READY: {slug}", flush=True)

        if run_nothink:
            nt_out = RES_DIR / f"wave2_{slug}_nothink_51.json"
            nt_cmd = [
                str(PY), "-u", str(BENCH51),
                "--name", f"{slug}-nothink",
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", "qwen4-35b-a3b",
                "--out", str(nt_out),
            ]
            if skip_vision:
                nt_cmd.append("--skip-vision")
            subprocess.run(nt_cmd, check=True)
            d = json.loads(nt_out.read_text())
            out["nothink"] = {
                "score": f"{d['summary']['intel_passed']}/{d['summary']['intel_total']}",
                "code": d["speed"]["code_512"]["client_decode_tps"],
                "json": d["speed"]["json_512"]["client_decode_tps"],
                "think_spd": d["speed"]["thinking_768"]["client_decode_tps"],
                "pp27k": d["suites"]["multi_needle"]["items"][0]["client_prefill_tps"],
                "pp80k": d["suites"]["multi_needle"]["items"][1]["client_prefill_tps"],
                "vram_mib": d["speed"]["thinking_768"]["gpu_after"].get("vram_used_mib"),
            }

        if run_think:
            th_out = RES_DIR / f"wave2_{slug}_think_51.json"
            th_cmd = [
                str(PY), "-u", str(BENCH51),
                "--name", f"{slug}-think",
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", "qwen4-35b-a3b",
                "--thinking", "--effort", "high",
                "--out", str(th_out),
            ]
            if skip_vision:
                th_cmd.append("--skip-vision")
            subprocess.run(th_cmd, check=True)
            d = json.loads(th_out.read_text())
            out["think"] = {
                "score": f"{d['summary']['intel_passed']}/{d['summary']['intel_total']}",
                "by_suite": d["summary"]["by_suite"],
                "code": d["speed"]["code_512"]["client_decode_tps"],
                "json": d["speed"]["json_512"]["client_decode_tps"],
                "think_spd": d["speed"]["thinking_768"]["client_decode_tps"],
                "pp27k": d["suites"]["multi_needle"]["items"][0]["client_prefill_tps"],
                "pp80k": d["suites"]["multi_needle"]["items"][1]["client_prefill_tps"],
                "vram_mib": d["speed"]["thinking_768"]["gpu_after"].get("vram_used_mib"),
            }

        if run_tools:
            ta_out = RES_DIR / f"wave2_{slug}_tool_audit.json"
            res = subprocess.run([
                str(PY), "-u", str(TOOL_AUDIT),
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", "qwen4-35b-a3b",
                "--out", str(ta_out),
            ])
            out["tool_audit_rc"] = res.returncode
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        lf.close()
    return out


def main() -> int:
    summary = []
    # 1. Official Unquantized BF16 + Splash 1.7.7 + DFlash2 (--weights original, 0.000 quant loss!)
    summary.append(run_config(
        "bf16_orig_d1",
        "Qwen/Qwen4-35B-A3B",
        BF16_DIR,
        ["--weights", "original", "--activations", "bf16", "--verify-rows", "all"],
        run_nothink=True, run_think=True, run_tools=True,
    ))
    # 2. Official Unquantized BF16 + Looped T=3 (72 layers, 0.000 quant loss!)
    if summary[-1].get("ready"):
        summary.append(run_config(
            "bf16_orig_loop_t3",
            "Qwen/Qwen4-35B-A3B",
            BF16_DIR,
            ["--weights", "original", "--activations", "bf16", "--verify-rows", "all", "--loop-adapter", str(LOOP_T3)],
            run_nothink=False, run_think=True, run_tools=False,
        ))
    # 3. Official BF16 with Splash --weights auto (Q8_0 projections + MXFP8 experts in-memory!)
    summary.append(run_config(
        "bf16_wauto_d1",
        "Qwen/Qwen4-35B-A3B",
        BF16_DIR,
        ["--weights", "auto", "--activations", "bf16", "--verify-rows", "all"],
        run_nothink=True, run_think=True, run_tools=False,
    ))
    # 4. Duckets MXFP8 + --activations auto --verify-rows all (M5 8-bit prefill matmul speedup check!)
    summary.append(run_config(
        "duckets_actauto_vall_d1",
        "Duckets/Qwen4-35B-A3B-Splash-8bit",
        DUCKETS_DIR,
        ["--weights", "original", "--activations", "auto", "--verify-rows", "all"],
        run_nothink=True, run_think=True, run_tools=False,
    ))
    # 5. Duckets MXFP8 + --activations auto --verify-rows auto (maximum speed check!)
    summary.append(run_config(
        "duckets_actauto_vauto_d1",
        "Duckets/Qwen4-35B-A3B-Splash-8bit",
        DUCKETS_DIR,
        ["--weights", "original", "--activations", "auto", "--verify-rows", "auto"],
        run_nothink=True, run_think=True, run_tools=False,
    ))

    out_path = RES_DIR / "wave2_shootout_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n================ WAVE 2 SHOOTOUT SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
