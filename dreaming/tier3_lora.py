#!/usr/bin/env python3
"""Tier 3 Nighttime Dreaming (STRICTLY OPT-IN): 51/51 (100%) intelligence-gated adapter/pack promotion."""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_tier3(cfg: dict[str, Any], accept_downtime: bool = False, dry_run: bool = False) -> dict[str, Any]:
    if not bool(cfg.get("general", {}).get("tier3_opt_in", False)) or not accept_downtime:
        return {
            "tier": 3,
            "status": "refused_opt_in_required",
            "downtime_s": 0.0,
            "promoted": False,
            "reason": "Requires BOTH tier3_opt_in = true in dreaming.toml AND --accept-downtime-window",
        }

    adapters_dir = Path(os.path.expanduser(cfg["paths"]["adapters_dir"]))
    staged = adapters_dir / "staged"
    active = adapters_dir / "active"
    adapters_dir.mkdir(parents=True, exist_ok=True)

    if not staged.exists():
        return {
            "tier": 3,
            "status": "no_staged_candidate",
            "downtime_s": 0.0,
            "promoted": False,
        }

    gates = cfg.get("gates", {})
    min_pass = int(gates.get("min_intel_pass", 51))
    min_total = int(gates.get("min_intel_total", 51))
    ep_cfg = cfg.get("endpoints", {})
    router_url = ep_cfg.get("router_url", "http://127.0.0.1:8895")
    model_name = ep_cfg.get("loop_model_name", "qwen4-35b-a3b-loop")

    if dry_run:
        return {
            "tier": 3,
            "status": "dry_run_ready",
            "downtime_s": 0.0,
            "promoted": False,
            "gate_requirement": f"{min_pass}/{min_total} (100.0%)",
        }

    # Execute mandatory 51-check intelligence gate before any promotion
    bench_script = Path(__file__).resolve().parent.parent / "bench" / "bench_qwen4_51.py"
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    gate_out = adapters_dir / f"tier3_gate_{stamp}.json"

    cmd = [
        sys.executable,
        str(bench_script),
        "--name", f"tier3-canary-{stamp}",
        "--url", router_url,
        "--model", model_name,
        "--out", str(gate_out),
    ]
    if bool(gates.get("gate_thinking", True)):
        cmd += ["--thinking", "--effort", str(gates.get("gate_effort", "high"))]

    res = subprocess.run(cmd, capture_output=True, text=True)

    passed, total = 0, 0
    if gate_out.is_file():
        try:
            rep = json.loads(gate_out.read_text(encoding="utf-8"))
            summary = rep.get("summary") or {}
            passed = int(summary.get("intel_passed", summary.get("total_passed", 0)))
            total = int(summary.get("intel_total", summary.get("total_checks", 0)))
        except Exception:
            pass

    gate_ok = (res.returncode == 0) and (passed >= min_pass) and (total >= min_total)
    if not gate_ok:
        # Strict rollback: archive rejected candidate, never touch active symlink or base weights
        rejected = adapters_dir / f"rejected_{stamp}"
        staged.rename(rejected)
        return {
            "tier": 3,
            "status": "rejected_and_rolled_back",
            "downtime_s": 0.0,
            "promoted": False,
            "gate": f"{passed}/{total} < {min_pass}/{min_total}",
            "archived_to": str(rejected),
            "base_weights_modified": False,
        }

    # Atomic symlink promotion
    promoted_dir = adapters_dir / f"promoted_{stamp}"
    staged.rename(promoted_dir)
    tmp_link = adapters_dir / ".active_tmp"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(promoted_dir)
    tmp_link.replace(active)

    return {
        "tier": 3,
        "status": "promoted",
        "downtime_s": 0.0,
        "promoted": True,
        "gate": f"{passed}/{total} (100.0% PASS)",
        "active": str(promoted_dir),
        "base_weights_modified": False,
    }
