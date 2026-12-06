#!/usr/bin/env python3
"""Tier 1 Nighttime Dreaming: Zero-downtime episodic memory consolidation + KV prefix pre-warming."""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


def prewarm_prefix(url: str, model: str, prefix_text: str) -> bool:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": prefix_text}, {"role": "user", "content": "OK"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except Exception:
        return False


def run_tier1(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    traces_dir = Path(os.path.expanduser(cfg["paths"]["traces_dir"]))
    mem_dir = Path(os.path.expanduser(cfg["paths"]["memory_dir"]))
    mem_dir.mkdir(parents=True, exist_ok=True)

    trace_file = traces_dir / "traces.jsonl"
    episodes_file = mem_dir / "episodes.jsonl"
    memory_md = mem_dir / "MEMORY.md"
    hot_file = mem_dir / "hot_prefixes.json"

    prefix_counts: Counter[str] = Counter()
    prefix_previews: dict[str, str] = {}
    new_eps: list[dict[str, Any]] = []

    if trace_file.is_file():
        for line in trace_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            ph = str(ev.get("prefix_hash", ""))
            if ph:
                prefix_counts[ph] += 1
                if ev.get("prefix_preview"):
                    prefix_previews[ph] = str(ev["prefix_preview"])
            new_eps.append(ev)

    hot_prefixes = [
        {"hash": h, "count": c, "preview": prefix_previews.get(h, "")}
        for h, c in prefix_counts.most_common(16)
    ]

    warmed = 0
    ep_cfg = cfg.get("endpoints", {})
    router_url = ep_cfg.get("router_url", "http://127.0.0.1:8895")
    model_name = ep_cfg.get("model_name", "qwen4-35b-a3b")

    if not dry_run:
        if new_eps:
            with open(episodes_file, "a", encoding="utf-8") as f:
                for ep in new_eps:
                    f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            # Rotate processed traces cleanly
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
            trace_file.rename(traces_dir / f"traces_archived_{stamp}.jsonl")

        hot_file.write_text(json.dumps({"updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "hot_prefixes": hot_prefixes}, indent=2) + "\n", encoding="utf-8")

        md_lines = [
            "# Qwen4-35B-A3B Mac Studio M5 Ultra — Consolidated Sleep Memory",
            f"- Updated: `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
            f"- New episodes consolidated: `{len(new_eps)}`",
            "",
            "## Top Hot Prefixes (KV Cache Pre-Warm Targets)",
        ]
        for hp in hot_prefixes[:8]:
            md_lines.append(f"- `{hp['hash']}` (`{hp['count']}x`): {hp['preview'][:120]}")
        memory_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        for hp in hot_prefixes[:4]:
            if hp["preview"] and prewarm_prefix(router_url, model_name, hp["preview"]):
                warmed += 1

    return {
        "tier": 1,
        "status": "ok",
        "downtime_s": 0.0,
        "promoted": not dry_run,
        "episodes_consolidated": len(new_eps),
        "hot_prefixes": len(hot_prefixes),
        "prefixes_prewarmed": warmed,
    }
