#!/usr/bin/env python3
"""Wave 2 Phase B & C: Benchmark Custom M5 Hybrid (646 BF16 layers + MXFP8 MoE) + 4x Co-Resident Concurrency (16u/32u/64u)."""
from __future__ import annotations

import json
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
RES_DIR = REPO / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

HYBRID_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
DUCKETS_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
LOOP_T3 = HOME / "models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3"

BENCH51 = REPO / "bench/bench_qwen4_51.py"
TOOL_AUDIT = HOME / "openllms-bench/benchmarks/tool_audit.py"
STD_SCRIPT = HOME / "openllms-bench/benchmarks/standard_bench.py"
SENSORS_BIN = HOME / "openllms-bench/thermal/macos_apple_silicon/sensors"
REPORT_PY = HOME / "openllms-bench/thermal/macos_apple_silicon/report.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"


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


def query_mem() -> dict:
    info = {"vram_used_gib": 0.0, "vram_alloc_gib": 0.0, "swap_used_mib": 0.0}
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"], text=True, timeout=5)
        m1 = re.search(r'"In use system memory"=(\d+)', out)
        m2 = re.search(r'"Alloc system memory"=(\d+)', out)
        if m1:
            info["vram_used_gib"] = round(int(m1.group(1)) / (1024**3), 2)
        if m2:
            info["vram_alloc_gib"] = round(int(m2.group(1)) / (1024**3), 2)
    except Exception:
        pass
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        sm = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw)
        if sm:
            info["swap_used_mib"] = round(float(sm.group(1)) * (1024.0 if sm.group(2) == "G" else 1.0), 1)
    except Exception:
        pass
    return info


def splash_cmd(port: int, model_id: str, model_dir: Path, max_conc: int = 8, extra: list[str] | None = None, max_mem: str = "96G") -> list[str]:
    return [
        "splash", "serve",
        "--model", model_id,
        "--model-dir", str(model_dir),
        "--draft-model", str(DRAFT_DIR),
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        "--weights", "original", "--kv-format", "bf16", "--state-format", "fp32",
        "--cached-states", "exact", "--activations", "bf16",
        "--ple-memory", "off", "--expert-memory", "off",
        "--max-memory", max_mem,
        "--max-context", "1048576", "--verify-rows", "all",
        "--max-concurrent-requests", str(max_conc),
        "--queue-size", "256", "--idle-release", "off",
        "--sampling-default", "temperature=1.0",
        "--sampling-default", "top_p=0.95",
        "--sampling-default", "top_k=20",
        *(extra or []),
    ]


def bench_hybrid() -> dict:
    print("\n================ [PHASE A: Custom M5 Hybrid BF16+MXFP8] ================", flush=True)
    res: dict = {"hybrid_ok": False}
    for mode, extra in [("d1", []), ("loop_t3", ["--loop-adapter", str(LOOP_T3)])]:
        log_path = Path(f"/tmp/wave2_hybrid_{mode}.log")
        lf = open(log_path, "w")
        p = subprocess.Popen(
            splash_cmd(8895, "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8", HYBRID_DIR, 4, extra),
            stdout=lf, stderr=subprocess.STDOUT,
        )
        try:
            if not wait_http(8895, p, 360):
                lf.flush()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
                print(f"  HYBRID {mode} FAILED:\n{tail}", flush=True)
                res[mode] = {"error": tail[-800:]}
                if mode == "d1":
                    return res
                continue
            print(f"  HYBRID {mode} READY | mem={query_mem()}", flush=True)
            res["hybrid_ok"] = True
            mode_res: dict = {"mem": query_mem()}
            if mode == "d1":
                nt_out = RES_DIR / "wave2_hybrid_bf16_mxfp8_d1_nothink_51.json"
                subprocess.run([str(PY), "-u", str(BENCH51), "--name", "hybrid-bf16-mxfp8-d1-nothink", "--url", "http://127.0.0.1:8895", "--model", "qwen4-35b-a3b", "--out", str(nt_out)], check=True)
                d = json.loads(nt_out.read_text())
                mode_res["nothink"] = {
                    "score": f"{d['summary']['intel_passed']}/{d['summary']['intel_total']}",
                    "by_suite": d["summary"]["by_suite"],
                    "code": d["speed"]["code_512"]["client_decode_tps"],
                    "json": d["speed"]["json_512"]["client_decode_tps"],
                    "think_spd": d["speed"]["thinking_768"]["client_decode_tps"],
                    "pp27k": d["suites"]["multi_needle"]["items"][0]["client_prefill_tps"],
                }
            th_out = RES_DIR / f"wave2_hybrid_bf16_mxfp8_{mode}_think_51.json"
            subprocess.run([str(PY), "-u", str(BENCH51), "--name", f"hybrid-bf16-mxfp8-{mode}-think", "--url", "http://127.0.0.1:8895", "--model", "qwen4-35b-a3b", "--thinking", "--effort", "high", "--out", str(th_out)], check=True)
            d = json.loads(th_out.read_text())
            mode_res["think"] = {
                "score": f"{d['summary']['intel_passed']}/{d['summary']['intel_total']}",
                "by_suite": d["summary"]["by_suite"],
                "code": d["speed"]["code_512"]["client_decode_tps"],
                "json": d["speed"]["json_512"]["client_decode_tps"],
                "think_spd": d["speed"]["thinking_768"]["client_decode_tps"],
                "pp27k": d["suites"]["multi_needle"]["items"][0]["client_prefill_tps"],
            }
            if mode == "d1":
                ta_out = RES_DIR / "wave2_hybrid_bf16_mxfp8_d1_tool_audit.json"
                r = subprocess.run([str(PY), "-u", str(TOOL_AUDIT), "--url", "http://127.0.0.1:8895", "--model", "qwen4-35b-a3b", "--out", str(ta_out)])
                mode_res["tool_audit_rc"] = r.returncode
            res[mode] = mode_res
        finally:
            stop_proc(p)
            lf.close()
    return res


def bench_4x_concurrency(use_hybrid: bool) -> int:
    model_id = "bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8" if use_hybrid else "Duckets/Qwen4-35B-A3B-Splash-8bit"
    model_dir = HYBRID_DIR if use_hybrid else DUCKETS_DIR
    tag = "hybrid" if use_hybrid else "mxfp8"
    print(f"\n================ [PHASE B: 4x Co-Resident Splash 1.7.7 ({tag}) — 16u / 32u / 64u] ================", flush=True)
    ports = [8896, 8897, 8898, 8899]
    procs: list[subprocess.Popen] = []
    logs = []
    pr = sensors = None
    tf = None
    therm_jsonl = RES_DIR / f"qwen4_4x_{tag}_concurrency.thermal.jsonl"
    therm_sum = RES_DIR / f"qwen4_4x_{tag}_concurrency.thermal-summary.json"
    out_prefix = RES_DIR / f"standard_qwen4_{tag}_4x_conc"
    rc = 1
    try:
        for i, port in enumerate(ports, 1):
            lf = open(f"/tmp/qwen4_4x_b{i}.log", "w")
            logs.append(lf)
            p = subprocess.Popen(splash_cmd(port, model_id, model_dir, 8), stdout=lf, stderr=subprocess.STDOUT)
            procs.append(p)
            assert wait_http(port, p, 360), f"Backend {i} (:{port}) failed"
            print(f"  Backend {i} (:{port}) READY | mem={query_mem()}", flush=True)

        lr = open("/tmp/qwen4_4x_router.log", "w")
        logs.append(lr)
        base_urls = ",".join(f"http://127.0.0.1:{p}" for p in ports)
        pr = subprocess.Popen(
            [
                str(PY), "-u", str(REPO / "router/qwen4_m5_router.py"),
                "--host", "127.0.0.1", "--port", "8895",
                "--base-url", base_urls,
                "--base-model", "qwen4-35b-a3b",
                "--spillover-threshold", "8",
            ],
            stdout=lr, stderr=subprocess.STDOUT,
        )
        assert wait_http(8895, pr, 60), "Router (:8895) failed"
        print(f"  4x Router (:8895) READY | mem={query_mem()}", flush=True)

        if SENSORS_BIN.exists():
            tf = open(therm_jsonl, "w")
            sensors = subprocess.Popen([str(SENSORS_BIN)], stdout=tf, stderr=subprocess.DEVNULL)

        cmd = [
            str(PY), "-u", str(STD_SCRIPT),
            "--url", "http://127.0.0.1:8895",
            "--model", "qwen4-35b-a3b",
            "--label", f"qwen4-35b-a3b-{tag}-4x-coresident",
            "--modes", "off,on",
            "--sections", "2",
            "--conc", "16,32,64",
            "--depths", "0",
            "--out", str(out_prefix.with_suffix(".json")),
            "--md", str(out_prefix.with_suffix(".md")),
        ]
        res = subprocess.run(cmd)
        rc = res.returncode
        print(f"  4x concurrency finished rc={rc} | mem={query_mem()}", flush=True)
    finally:
        if sensors is not None:
            try:
                sensors.send_signal(signal.SIGINT)
                sensors.wait(timeout=10)
            except Exception:
                sensors.kill()
        if tf is not None:
            tf.close()
        stop_proc(pr)
        for p in reversed(procs):
            stop_proc(p)
        for lf in logs:
            lf.close()

    if therm_jsonl.exists() and therm_jsonl.stat().st_size > 0:
        subprocess.run([str(PY), str(REPORT_PY), "--jsonl", str(therm_jsonl), "--summary-json", str(therm_sum)])
    return rc


def main() -> int:
    hres = bench_hybrid()
    (RES_DIR / "wave2_hybrid_summary.json").write_text(json.dumps(hres, indent=2) + "\n", encoding="utf-8")
    print("\n=== HYBRID SUMMARY ===", json.dumps(hres, indent=2), flush=True)
    # Run 4x concurrency on hybrid if it booted and hit 51/51, else Duckets
    use_h = bool(hres.get("hybrid_ok")) and hres.get("d1", {}).get("think", {}).get("score") == "51/51"
    rc = bench_4x_concurrency(use_hybrid=use_h)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
