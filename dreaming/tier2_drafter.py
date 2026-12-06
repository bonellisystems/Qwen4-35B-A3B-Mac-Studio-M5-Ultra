#!/usr/bin/env python3
"""Tier 2 Nighttime Dreaming (DEFAULT): Zero-downtime routing calibration, speed canary & Apple Silicon health."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def check_m5_health() -> dict[str, Any]:
    """Read-only Apple Silicon unified VRAM + swap audit."""
    info: dict[str, Any] = {"vram_used_gib": 0.0, "swap_used_mib": 0.0, "ok": True}
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-w", "0"], text=True, timeout=5)
        m = re.search(r'"In use system memory"=(\d+)', out)
        if m:
            info["vram_used_gib"] = round(int(m.group(1)) / (1024**3), 2)
    except Exception:
        pass
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        sm = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw)
        if sm:
            val = float(sm.group(1)) * (1024.0 if sm.group(2) == "G" else 1.0)
            info["swap_used_mib"] = round(val, 1)
    except Exception:
        pass
    return info


def run_speed_canary(router_url: str, model_name: str) -> dict[str, Any]:
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Write a concise Python binary search function with docstring."}],
        "max_tokens": 192,
        "temperature": 0.0,
        "stream": False,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    req = urllib.request.Request(
        f"{router_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        dt_s = time.perf_counter() - t0
        toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
        tps = round(toks / dt_s, 1) if dt_s > 0 and toks > 0 else 0.0
        return {"ok": toks > 0, "tokens": toks, "elapsed_s": round(dt_s, 3), "tps": tps}
    except Exception as e:
        return {"ok": False, "error": str(e), "tps": 0.0}


def reload_router(router_url: str) -> bool:
    req = urllib.request.Request(f"{router_url.rstrip('/')}/v1/dream/reload", data=b"{}", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def run_tier2(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    state_dir = Path(os.path.expanduser(cfg["paths"]["state_dir"]))
    mem_dir = Path(os.path.expanduser(cfg["paths"]["memory_dir"]))
    drafter_dir = state_dir / "drafter"
    drafter_dir.mkdir(parents=True, exist_ok=True)

    ep_cfg = cfg.get("endpoints", {})
    router_url = ep_cfg.get("router_url", "http://127.0.0.1:8895")
    base_urls = ep_cfg.get("base_urls") or ["http://127.0.0.1:8896"]
    model_name = ep_cfg.get("model_name", "qwen4-35b-a3b")

    # Build balanced prefix pins from Tier 1 hot prefixes
    hot_file = mem_dir / "hot_prefixes.json"
    hot_list = []
    if hot_file.is_file():
        try:
            hot_list = json.loads(hot_file.read_text(encoding="utf-8")).get("hot_prefixes", [])
        except Exception:
            hot_list = []

    prefix_pins = {hp["hash"]: idx % max(1, len(base_urls)) for idx, hp in enumerate(hot_list)}
    hints_path = drafter_dir / "router_hints.json"

    reloaded = False
    if not dry_run:
        if hints_path.is_file():
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
            shutil.copy2(hints_path, drafter_dir / f"router_hints_prev_{stamp}.json")
        hints_path.write_text(
            json.dumps(
                {
                    "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "prefix_pins": prefix_pins,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        reloaded = reload_router(router_url)

    health = check_m5_health()
    canary = run_speed_canary(router_url, model_name) if not dry_run else {"ok": True, "tps": 0.0, "dry_run": True}
    max_swap = float(cfg.get("gates", {}).get("max_swap_mib", 64.0))
    swap_ok = health.get("swap_used_mib", 0.0) <= max_swap

    return {
        "tier": 2,
        "status": "ok" if (canary.get("ok") and swap_ok) else "warn",
        "downtime_s": 0.0,
        "promoted": (not dry_run) and reloaded,
        "pinned_prefixes": len(prefix_pins),
        "router_reloaded": reloaded,
        "canary_tps": canary.get("tps", 0.0),
        "vram_gib": health.get("vram_used_gib", 0.0),
        "swap_mib": health.get("swap_used_mib", 0.0),
    }
