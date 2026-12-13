#!/usr/bin/env python3
"""Concurrent multi-lane echo isolation check (verifies 0 cross-lane contamination)."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
import aiohttp


async def probe_lane(session: aiohttp.ClientSession, url: str, model: str, lane_id: int) -> tuple[bool, str]:
    nonce = f"LANE-{lane_id:04d}-{uuid.uuid4().hex[:8].upper()}"
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": f"Repeat this exact token verbatim and nothing else: {nonce}"}
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    try:
        async with session.post(f"{url.rstrip('/')}/v1/chat/completions", json=body, timeout=aiohttp.ClientTimeout(total=120)) as resp:
            if resp.status != 200:
                return False, f"lane {lane_id}: HTTP {resp.status}"
            data = await resp.json()
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            ok = (nonce in text) and (text.count("LANE-") == 1)
            if not ok:
                return False, f"lane {lane_id}: expected {nonce}, got {text!r}"
            return True, nonce
    except Exception as e:
        return False, f"lane {lane_id}: {type(e).__name__}: {e}"


async def run_check(url: str, model: str, lanes: int) -> int:
    conn = aiohttp.TCPConnector(limit=max(lanes + 64, 512))
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(connector=conn) as session:
        results = await asyncio.gather(*(probe_lane(session, url, model, i) for i in range(lanes)))
    dt = time.perf_counter() - t0
    passed = sum(1 for ok, _ in results if ok)
    failed = [(i, msg) for i, (ok, msg) in enumerate(results) if not ok]
    print(f"ECHO_ISOLATION {passed}/{lanes} PASS | contamination={len(failed)} | wall={dt:.2f}s", flush=True)
    for i, msg in failed[:10]:
        print(f"  FAIL: {msg}", flush=True)
    return 0 if passed == lanes else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18892")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lanes", type=int, default=256)
    args = ap.parse_args()
    return asyncio.run(run_check(args.url, args.model, args.lanes))


if __name__ == "__main__":
    raise SystemExit(main())
