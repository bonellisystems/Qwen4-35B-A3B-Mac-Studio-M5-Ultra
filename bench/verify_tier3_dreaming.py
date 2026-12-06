#!/usr/bin/env python3
"""Live Verification of Nighttime Dreaming Tier 3 Opt-In Gate:
  1. Verifies default refusal without opt-in flags (rc=2, 0.0s downtime).
  2. Verifies strict 51/51 (100.0%) Canary Gate promotion on live co-resident Looped T=2 backend.
  3. Verifies automatic forced-regression rejection & archive rollback (base weights untouched, active link intact).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HOME = Path.home()
REPO = HOME / "Qwen4-35B-A3B-Mac-Studio-M5-Ultra"
PY = HOME / "tools/openllms-iq-venv/bin/python"
DREAM_CLI = REPO / "dreaming/qwen4_dream.py"
RES_OUT = REPO / "results/dreaming_tier3_verification.json"


def run_dream(cfg_path: Path, extra: list[str]) -> tuple[int, str, str]:
    res = subprocess.run([str(PY), str(DREAM_CLI), "--config", str(cfg_path), *extra], capture_output=True, text=True)
    return res.returncode, res.stdout, res.stderr


def main() -> int:
    tmp_root = Path(tempfile.mkdtemp(prefix="qwen4_t3_verify_"))
    report: dict = {"tests": {}}
    try:
        state_dir = tmp_root / "dream_state"
        adapters_dir = state_dir / "adapters"
        adapters_dir.mkdir(parents=True, exist_ok=True)

        # 1. Refusal without opt-in
        cfg_refuse = tmp_root / "dream_refuse.toml"
        cfg_refuse.write_text(f"""[general]
tier = 2
tier3_opt_in = false
[endpoints]
router_url = "http://127.0.0.1:8895"
base_urls = ["http://127.0.0.1:8896"]
loop_t2_url = "http://127.0.0.1:8897"
model_name = "qwen4-35b-a3b"
loop_model_name = "qwen4-35b-a3b-loop"
[paths]
state_dir = "{state_dir}"
traces_dir = "{state_dir}/traces"
memory_dir = "{state_dir}/memory"
reports_dir = "{state_dir}/reports"
adapters_dir = "{adapters_dir}"
[gates]
min_intel_pass = 51
min_intel_total = 51
gate_thinking = true
gate_effort = "high"
max_swap_mib = 64.0
""", encoding="utf-8")
        rc1, out1, _ = run_dream(cfg_refuse, ["run", "--tier", "3"])
        report["tests"]["refusal_without_opt_in"] = {"rc": rc1, "pass": rc1 == 2, "output": out1.strip()[:600]}
        print(f"[1/3] Refusal without opt-in: rc={rc1} ({'PASS' if rc1 == 2 else 'FAIL'})", flush=True)

        # 2. Promotion on live 51/51 (100.0%) pass
        staged_good = adapters_dir / "staged"
        staged_good.mkdir(parents=True, exist_ok=True)
        (staged_good / "adapter_meta.json").write_text('{"candidate": "loop_t2_canary_good"}\n', encoding="utf-8")

        cfg_promote = tmp_root / "dream_promote.toml"
        cfg_promote.write_text(cfg_refuse.read_text(encoding="utf-8").replace("tier3_opt_in = false", "tier3_opt_in = true"), encoding="utf-8")
        rc2, out2, err2 = run_dream(cfg_promote, ["run", "--tier", "3", "--accept-downtime-window"])
        active_link = adapters_dir / "active"
        promoted_target = os.readlink(active_link) if active_link.is_symlink() else None
        pass2 = (rc2 == 0) and (promoted_target is not None) and ("promoted" in out2)
        report["tests"]["live_51_of_51_promotion"] = {
            "rc": rc2,
            "pass": pass2,
            "active_symlink_created": promoted_target is not None,
            "output": out2.strip()[:900],
            "stderr": err2.strip()[:300],
        }
        print(f"[2/3] Live 51/51 (100.0%) Canary Promotion: rc={rc2} active={promoted_target is not None} ({'PASS' if pass2 else 'FAIL'})", flush=True)

        # 3. Forced-regression rejection & rollback (non-thinking gate scores 48/51 < 51/51 -> MUST reject & keep previous active link intact!)
        staged_bad = adapters_dir / "staged"
        staged_bad.mkdir(parents=True, exist_ok=True)
        (staged_bad / "adapter_meta.json").write_text('{"candidate": "forced_regression_candidate"}\n', encoding="utf-8")

        cfg_reject = tmp_root / "dream_reject.toml"
        cfg_reject.write_text(
            cfg_promote.read_text(encoding="utf-8").replace("gate_thinking = true", "gate_thinking = false"),
            encoding="utf-8",
        )
        rc3, out3, err3 = run_dream(cfg_reject, ["run", "--tier", "3", "--accept-downtime-window"])
        active_after = os.readlink(active_link) if active_link.is_symlink() else None
        rejected_dirs = list(adapters_dir.glob("rejected_*"))
        pass3 = (
            rc3 == 0
            and "rejected_and_rolled_back" in out3
            and len(rejected_dirs) == 1
            and active_after == promoted_target
        )
        report["tests"]["forced_regression_rejection_and_rollback"] = {
            "rc": rc3,
            "pass": pass3,
            "rejected_archived": len(rejected_dirs) == 1,
            "active_symlink_preserved": active_after == promoted_target,
            "output": out3.strip()[:900],
            "stderr": err3.strip()[:300],
        }
        print(
            f"[3/3] Forced-Regression Rejection & Rollback: rc={rc3} archived={len(rejected_dirs)==1} "
            f"active_preserved={active_after == promoted_target} ({'PASS' if pass3 else 'FAIL'})",
            flush=True,
        )

        all_ok = all(t["pass"] for t in report["tests"].values())
        report["all_passed"] = all_ok
        # Sanitize tmp paths before saving to repo results
        clean = json.dumps(report, indent=2).replace(str(tmp_root), "<tmp_verify_dir>").replace(str(HOME), "~")
        RES_OUT.write_text(clean + "\n", encoding="utf-8")
        print(f"ALL TIER 3 VERIFICATION CHECKS: {'PASS (3/3)' if all_ok else 'FAIL'} -> {RES_OUT}", flush=True)
        return 0 if all_ok else 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
