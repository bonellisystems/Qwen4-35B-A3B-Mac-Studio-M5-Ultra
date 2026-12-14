#!/usr/bin/env python3
"""qwen4_dream.py — Mac Studio M5 Ultra Nighttime Dreaming CLI for Qwen4-35B-A3B (Tiers 1 + 2 + 3)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier1_memory import run_tier1  # noqa: E402
from tier2_drafter import run_tier2  # noqa: E402
from tier3_lora import run_tier3  # noqa: E402

DEFAULT_CFG_PATH = Path(os.path.expanduser("~/qwen4-m5/dreaming.toml"))
EXAMPLE_CFG_PATH = Path(__file__).resolve().parent / "dreaming.toml.example"


def load_config(path: Path) -> dict:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EXAMPLE_CFG_PATH, path)
    with open(path, "rb") as f:
        return tomllib.load(f)


def write_report(
    cfg: dict,
    results: list[dict],
    effective_tier: int,
    sim_summary: dict | None = None,
) -> Path:
    rdir = Path(os.path.expanduser(cfg["paths"]["reports_dir"]))
    rdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    jpath = rdir / f"dream_{stamp}.json"
    mpath = rdir / f"dream_{stamp}.md"
    payload: dict = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "effective_tier": effective_tier,
        "results": results,
    }
    if sim_summary is not None:
        payload["sim"] = sim_summary
    jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# Qwen4-35B-A3B Mac Studio M5 Ultra Nighttime Dream Report ({stamp} UTC)",
        f"- **Active Tier:** `Tier {effective_tier}`",
        "",
        "| Tier | Status | Downtime | Promoted | Details |",
        "|---:|---|---:|---|---|",
    ]
    for r in results:
        det = ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("tier", "status", "downtime_s", "promoted"))
        lines.append(f"| **Tier {r.get('tier')}** | `{r.get('status')}` | `{r.get('downtime_s', 0.0)}s` | `{r.get('promoted', False)}` | {det} |")
    if sim_summary is not None:
        v = sim_summary.get("verdicts") or {}
        lines.extend([
            "",
            "## Self-Improvement Memory (SIM — arXiv:2611.18856)",
            f"- **Total Records:** `{sim_summary.get('total_records', 0)}` "
            f"(retained=`{v.get('retained', 0)}`, revised=`{v.get('revised', 0)}`, discarded=`{v.get('discarded', 0)}`)",
            f"- **Problem Clusters:** `{len(sim_summary.get('problem_clusters') or {})}`",
        ])
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mpath


def cmd_status(cfg: dict) -> int:
    gen = cfg.get("general", {})
    paths = cfg["paths"]
    mem_dir = Path(os.path.expanduser(paths["memory_dir"]))
    rdir = Path(os.path.expanduser(paths["reports_dir"]))
    hints = Path(os.path.expanduser(paths["state_dir"])) / "drafter" / "router_hints.json"
    act = Path(os.path.expanduser(paths["adapters_dir"])) / "active"
    ep_file = mem_dir / "episodes.jsonl"
    n_ep = sum(1 for _ in open(ep_file, encoding="utf-8")) if ep_file.is_file() else 0
    reports = sorted(rdir.glob("dream_*.md")) if rdir.is_dir() else []
    print("=== Qwen4-35B-A3B Mac Studio M5 Ultra Nighttime Dreaming Status ===")
    print(f"  Default Tier       : Tier {gen.get('tier', 2)} (Zero downtime, 0% IQ risk)")
    print(f"  Tier 3 Opt-In      : {gen.get('tier3_opt_in', False)} (Strict 51/51 = 100% Canary gate)")
    print(f"  Consolidated Mem   : {n_ep} episodes ({mem_dir})")
    print(f"  Active Router Hints: {hints} ({'present' if hints.is_file() else 'default'})")
    print(f"  Active Tier 3 Link : {os.readlink(act) if act.is_symlink() else 'none (frozen lossless base)'}")
    print(f"  Last Dream Report  : {reports[-1] if reports else 'none yet'}")
    return 0


def cmd_rollback(cfg: dict) -> int:
    state_dir = Path(os.path.expanduser(cfg["paths"]["state_dir"]))
    hints = state_dir / "drafter" / "router_hints.json"
    prevs = sorted((state_dir / "drafter").glob("router_hints_prev_*.json")) if (state_dir / "drafter").is_dir() else []
    if prevs:
        shutil.copy2(prevs[-1], hints)
        print(f"Restored router hints from {prevs[-1]}")
    elif hints.is_file():
        hints.unlink()
        print("Cleared active router hints")
    act = Path(os.path.expanduser(cfg["paths"]["adapters_dir"])) / "active"
    if act.is_symlink():
        act.unlink()
        print("Removed active Tier 3 adapter symlink (reverted to clean lossless base)")
    return 0


def cmd_schedule_plist(cfg: dict, hour: int, minute: int, tier: int) -> int:
    script = str(Path(__file__).resolve())
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.bonellisystems.qwen4-m5-dream</string>
  <key>ProgramArguments</key>
  <array>
    <string>{sys.executable}</string>
    <string>{script}</string>
    <string>run</string>
    <string>--tier</string>
    <string>{tier}</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>{hour}</integer><key>Minute</key><integer>{minute}</integer></dict>
  <key>StandardOutPath</key><string>/tmp/qwen4-m5-dream.out.log</string>
  <key>StandardErrorPath</key><string>/tmp/qwen4-m5-dream.err.log</string>
</dict>
</plist>
"""
    print(plist)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qwen4-dream")
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    ap.add_argument("--sim-report", action="store_true", help="Print Self-Improvement Memory (SIM) report and exit")
    ap.add_argument("--sim-json", action="store_true", help="Emit JSON for --sim-report")
    ap.add_argument("--sim-memory", default=None, help="Optional path to SIM memory.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=False)
    sub.add_parser("status")
    sub.add_parser("rollback")
    p_pl = sub.add_parser("schedule-plist")
    p_pl.add_argument("--tier", type=int, choices=(1, 2), default=2)
    p_pl.add_argument("--hour", type=int, default=2)
    p_pl.add_argument("--minute", type=int, default=30)
    p_run = sub.add_parser("run")
    p_run.add_argument("--tier", type=int, choices=(1, 2, 3), default=None)
    p_run.add_argument("--accept-downtime-window", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.sim_report:
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from sim.sim_memory import load_default_memory

        mem = load_default_memory(args.sim_memory)
        inv = mem.verify_invariants(check_opsec=True)
        summ = mem.summarize()
        if args.sim_json:
            print(json.dumps({"invariants": inv, "summary": summ}, indent=2))
        else:
            print(mem.render_markdown_report())
        return 0 if inv["ok"] else 1

    if not args.cmd:
        ap.error("one of status, rollback, schedule-plist, run, or --sim-report is required")

    cfg = load_config(Path(args.config).expanduser())
    if args.cmd == "status":
        return cmd_status(cfg)
    if args.cmd == "rollback":
        return cmd_rollback(cfg)
    if args.cmd == "schedule-plist":
        return cmd_schedule_plist(cfg, args.hour, args.minute, args.tier)

    tier = args.tier if args.tier is not None else int(cfg.get("general", {}).get("tier", 2))
    results = [run_tier1(cfg, dry_run=args.dry_run)]
    if tier >= 2:
        results.append(run_tier2(cfg, dry_run=args.dry_run))
    if tier >= 3:
        r3 = run_tier3(cfg, accept_downtime=args.accept_downtime_window, dry_run=args.dry_run)
        results.append(r3)
        if r3.get("status") == "refused_opt_in_required":
            mpath = write_report(cfg, results, tier)
            print(json.dumps(results, indent=2))
            print(f"Report: {mpath}")
            return 2

    sim_sum = None
    try:
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from sim.sim_memory import load_default_memory

        sim_sum = load_default_memory(args.sim_memory).summarize()
    except Exception:
        sim_sum = None

    mpath = write_report(cfg, results, tier, sim_summary=sim_sum)
    print(json.dumps(results, indent=2))
    print(f"Report: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
