#!/usr/bin/env python3
"""Exact Full-Vocab KLD vs Official BF16 + Splash 1.7.7 Zero-Loss 8-bit MLX Shootout."""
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

SUSHI = HOME / "tools/sushi/sushi-macos-arm64/sushi"
BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
DRAFT_DIR = HOME / "models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2"
KLD_FIXTURE = HOME / "models/qwen4/kld_teacher_bf16_standard4"

BENCH_51 = REPO / "bench/bench_qwen4_51.py"
TOOL_AUDIT = HOME / "openllms-bench/benchmarks/tool_audit.py"
PY = HOME / "tools/openllms-iq-venv/bin/python"
PORT = 8895

CANDIDATES = [
    ("duckets_mxfp8", "Duckets/Qwen4-35B-A3B-Splash-8bit", HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit", False),
    ("novaeon_oq8_fp16", "NovaeonStudio/Qwen4-35B-A3B-oQ8-fp16-mtp", HOME / "models/qwen4/NovaeonStudio--Qwen4-35B-A3B-oQ8-fp16-mtp", True),
    ("automatosx_mxfp8_mtp", "AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP8-MTP", HOME / "models/qwen4/AutomatosX--AX-Qwen4-35B-A3B-MLX-AXQ-MXFP8-MTP", True),
    ("ian139_8bit_gs32", "ian139/Qwen4-35B-A3B-MLX-8bit-gs32", HOME / "models/qwen4/ian139--Qwen4-35B-A3B-MLX-8bit-gs32", True),
]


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


def run_kld_suite() -> None:
    print("\n============================================================", flush=True)
    print("=== PART A: EXACT FULL-VOCAB KLD vs OFFICIAL UNQUANTIZED BF16 ===", flush=True)
    print("============================================================", flush=True)
    if not (KLD_FIXTURE / "baseline.json").is_file():
        KLD_FIXTURE.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(SUSHI), "kld", "capture",
            "--model", str(BF16_DIR),
            "--prompts", "standard4",
            "--tokens", "64",
            "--kv-quant", "16",
            "--qwen-gdn", "32",
            "--label", "official-bf16",
            "--out", str(KLD_FIXTURE),
        ]
        print("Capturing BF16 teacher fixture...", flush=True)
        subprocess.run(cmd, check=True)
    else:
        print(f"Reusing existing BF16 teacher fixture at {KLD_FIXTURE}", flush=True)

    for slug, repo_id, mdir, _ in CANDIDATES:
        if not mdir.is_dir() or not (mdir / "config.json").is_file():
            print(f"  [KLD SKIP] {slug} not ready at {mdir}", flush=True)
            continue
        out_json = RES_DIR / f"kld_vs_bf16_{slug}.json"
        print(f"\n--- Comparing {slug} ({repo_id}) vs BF16 teacher ---", flush=True)
        res = subprocess.run([
            str(SUSHI), "kld", "compare",
            "--model", str(mdir),
            "--fixture", str(KLD_FIXTURE),
            "--kv-quant", "16",
            "--qwen-gdn", "32",
            "--label", slug,
            "--json", str(out_json),
        ])
        print(f"  [KLD {slug}] rc={res.returncode} -> {out_json}", flush=True)


def run_splash_shootout() -> None:
    print("\n============================================================", flush=True)
    print("=== PART B: SPLASH 1.7.7 + DFLASH2 ZERO-LOSS 8-BIT MLX SHOOTOUT ===", flush=True)
    print("============================================================", flush=True)
    for slug, repo_id, mdir, should_run in CANDIDATES:
        if not should_run:
            continue
        if not mdir.is_dir() or not (mdir / "config.json").is_file():
            print(f"  [SPLASH SKIP] {slug} not ready at {mdir}", flush=True)
            continue
        log_path = Path(f"/tmp/qwen4_splash_{slug}.log")
        cmd = [
            "splash", "serve",
            "--model", repo_id,
            "--model-dir", str(mdir),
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
        ]
        print(f"\n=== Splash 1.7.7 ARM: {slug} ({repo_id}) ===", flush=True)
        lf = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not wait_ready(proc, 420):
                print(f"ERROR: Splash failed for {slug}. Log tail:", flush=True)
                lf.flush()
                print(log_path.read_text(errors="ignore")[-2000:], flush=True)
                continue
            lf.flush()
            for line in log_path.read_text(errors="ignore").splitlines()[-15:]:
                print("  [srv]", line, flush=True)

            out_51 = RES_DIR / f"splash177_{slug}_d1_51.json"
            r1 = subprocess.run([
                str(PY), "-u", str(BENCH_51),
                "--name", f"splash177-{slug}-d1",
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", "qwen4-35b-a3b",
                "--out", str(out_51),
            ])
            if r1.returncode == 0:
                out_ta = RES_DIR / f"splash177_{slug}_d1_tool_audit.json"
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


def main() -> int:
    run_kld_suite()
    run_splash_shootout()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
