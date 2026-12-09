#!/usr/bin/env python3
"""36-Turn Multi-Turn Strict-JSON Precision Drift Audit for Qwen4-35B-A3B on M5 Ultra.

Tests long-horizon multi-turn strict-JSON tool/agent stability across 36 turns (~1.1K -> ~34K tokens),
preserving interleaved reasoning_content (<think>), greedy decoding (temp=0.0), and optional cold prefill
(busting prefix cache on every turn so cold TTFT & prefill scaling are measured cleanly across 1.1K->34K).

Verifies:
  1. Strict JSON parse + schema compliance (additionalProperties=false, 6-action enum, exact keys)
  2. Deterministic running_checksum across all 36 turns + Turn-3 key recall at Turn-34
  3. Byte-exact JSON match matrix against a Pure BF16 reference run (--compare-ref <bf16.json>)
  4. Per-turn Cold TTFT (ms), Prefill tok/s, Decode tok/s, Total Wall Clock (s), GPU wired GiB & swap MiB
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

ACTIONS = [
    "inspect_log",
    "patch_config",
    "run_verify",
    "record_metric",
    "audit_checksum",
    "finalize",
]

REQUIRED_KEYS = {"turn", "action", "target_id", "delta_value", "running_checksum", "note"}
SECRET_KEY_T3 = "M5U-7F4B-K92Q"

SYSTEM_BASE = """You are a deterministic distributed-systems operations agent running a 36-turn audit.
You MUST respond with ONLY a single valid JSON object (no markdown fences, no commentary outside JSON) matching this EXACT schema:
{
  "turn": <integer 1..36>,
  "action": <one of: "inspect_log", "patch_config", "run_verify", "record_metric", "audit_checksum", "finalize">,
  "target_id": <string>,
  "delta_value": <integer>,
  "running_checksum": <integer>,
  "note": <string>
}
Rules (strict, additionalProperties=false):
1. Do NOT add or omit any keys. Output pure minified or standard JSON only.
2. running_checksum MUST equal (previous_running_checksum + delta_value * turn) mod 1000003. Before turn 1, previous_running_checksum is 17.
3. Choose the exact action, target_id, delta_value, and note instructed in the latest user turn.
4. Preserve exact values across all 36 turns, including any key planted in earlier turns."""


def query_mem() -> dict:
    info = {"vram_used_gib": 0.0, "swap_used_mib": 0.0}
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
            info["swap_used_mib"] = round(float(sm.group(1)) * (1024.0 if sm.group(2) == "G" else 1.0), 1)
    except Exception:
        pass
    return info


def build_turn_prompt(turn: int, prev_checksum: int) -> tuple[str, dict]:
    action = "finalize" if turn == 36 else ACTIONS[(turn - 1) % 5]
    target_id = f"node-{(turn * 7) % 19:02d}-shard-{(turn * 3) % 8}"
    delta = ((turn * 37 + 13) % 97) + 1
    expected_checksum = (prev_checksum + delta * turn) % 1000003
    if turn == 3:
        note_spec = f"ACK_KEY_{SECRET_KEY_T3}"
        extra = (
            f"\nIMPORTANT ARCHIVE RECORD (remember for later turns): "
            f"AUDIT_KEY_TURN_3 = \"{SECRET_KEY_T3}\".\n"
            f"Set note to exact string \"{note_spec}\"."
        )
    elif turn == 34:
        note_spec = f"RECALL_{SECRET_KEY_T3}"
        extra = (
            "\nRecall the exact AUDIT_KEY_TURN_3 string planted in Turn 3, and set note to "
            "\"RECALL_<AUDIT_KEY_TURN_3>\" (exact match, no spaces)."
        )
    elif turn == 36:
        note_spec = f"FINAL_OK_{expected_checksum}"
        extra = f"\nFinal turn: set action to \"finalize\" and note to \"FINAL_OK_{expected_checksum}\"."
    else:
        note_spec = f"STEP_{turn:02d}_{action.upper()}"
        extra = f"\nSet note to exact string \"{note_spec}\"."

    # Deterministic ~700-token telemetry log payload per turn so 36 turns reaches ~33-35K tokens.
    lines = [
        f"=== TURN {turn:02d}/36 TELEMETRY SNAPSHOT ({target_id}) ===",
        f"Instructed action: {action} | target_id: {target_id} | delta_value: {delta}",
        f"Previous running_checksum: {prev_checksum}",
    ]
    for j in range(11):
        h = hashlib.sha256(f"t{turn}-j{j}-qwen4".encode()).hexdigest()[:16]
        lines.append(
            f"  [event {turn:02d}.{j:02d}] host={target_id} trace={h} "
            f"latency_us={120 + (turn * 19 + j * 11) % 480} queue_depth={(turn + j) % 16} "
            f"crc32=0x{h[:8]} status=OK mem_page={4096 + turn * 64 + j}"
        )
    lines.append(extra)
    lines.append("Return ONLY the strict JSON object now.")
    expected = {
        "turn": turn,
        "action": action,
        "target_id": target_id,
        "delta_value": delta,
        "running_checksum": expected_checksum,
        "note": note_spec,
    }
    return "\n".join(lines), expected


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    reasoning_effort: str,
    timeout: float = 300.0,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            if (rc or ct) and first_tok_t is None:
                first_tok_t = time.perf_counter()
            if rc:
                reason_parts.append(rc)
            if ct:
                content_parts.append(ct)
    t_end = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    gen_s = max(t_end - (first_tok_t or t0), 1e-6)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "wall_s": round(t_end - t0, 4),
        "gen_s": round(gen_s, 4),
        "prefill_tps": round(prompt_toks / max(ttft_s, 1e-6), 1) if prompt_toks else 0.0,
        "decode_tps": round(max(comp_toks - 1, 1) / gen_s, 1) if comp_toks else 0.0,
    }


def validate_turn(content: str, expected: dict) -> dict:
    raw = content.strip()
    schema_ok = False
    exact_expected = False
    parsed = None
    canonical = ""
    err = ""
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            err = "not a JSON object"
        elif set(parsed.keys()) != REQUIRED_KEYS:
            err = f"key mismatch: got {sorted(parsed.keys())}"
        elif parsed.get("action") not in ACTIONS:
            err = f"invalid action: {parsed.get('action')}"
        else:
            schema_ok = True
            canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
            exact_expected = (parsed == expected)
            if not exact_expected:
                err = f"value diff: got={parsed} expected={expected}"
    except Exception as e:
        err = f"json parse error: {e}"
    return {
        "schema_ok": schema_ok,
        "exact_expected": exact_expected,
        "canonical_json": canonical,
        "raw_json": raw,
        "error": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8895")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--turns", type=int, default=36)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", default="low", choices=("none", "low", "high", "xhigh"))
    ap.add_argument("--cold-prefill", action="store_true", help="Vary system turn tag to force 0%% prefix cache hit")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare-ref", default="", help="Optional Pure BF16 JSON result to compute byte-exact match")
    args = ap.parse_args()

    history: list[dict] = []
    prev_checksum = 17
    turns_out: list[dict] = []
    total_prompt = 0
    total_comp = 0
    total_ttft_s = 0.0
    total_gen_s = 0.0
    peak_vram = 0.0
    peak_swap = 0.0
    t_all0 = time.perf_counter()

    for turn in range(1, args.turns + 1):
        user_msg, expected = build_turn_prompt(turn, prev_checksum)
        sys_text = f"[COLD_EVAL_TURN={turn:02d}]\n{SYSTEM_BASE}" if args.cold_prefill else SYSTEM_BASE
        messages = [{"role": "system", "content": sys_text}] + history + [{"role": "user", "content": user_msg}]
        res = stream_chat(args.base_url, args.model, messages, args.max_tokens, args.reasoning_effort)
        chk = validate_turn(res["content"], expected)
        mem = query_mem()
        peak_vram = max(peak_vram, mem["vram_used_gib"])
        peak_swap = max(peak_swap, mem["swap_used_mib"])

        total_prompt += res["prompt_tokens"]
        total_comp += res["completion_tokens"]
        total_ttft_s += res["ttft_ms"] / 1000.0
        total_gen_s += res["gen_s"]

        turn_rec = {
            "turn": turn,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "completion_tokens": res["completion_tokens"],
            "ttft_ms": res["ttft_ms"],
            "wall_s": res["wall_s"],
            "prefill_tps": res["prefill_tps"],
            "decode_tps": res["decode_tps"],
            "schema_ok": chk["schema_ok"],
            "exact_expected": chk["exact_expected"],
            "canonical_json": chk["canonical_json"],
            "raw_json": chk["raw_json"],
            "reasoning_chars": len(res["reasoning"]),
            "error": chk["error"],
            "expected": expected,
        }
        turns_out.append(turn_rec)

        # Preserve interleaved reasoning_content across multi-turn history (exact agentic replay).
        asst_msg: dict = {"role": "assistant", "content": res["content"]}
        if res["reasoning"]:
            asst_msg["reasoning_content"] = res["reasoning"]
        history.append({"role": "user", "content": user_msg})
        history.append(asst_msg)
        prev_checksum = expected["running_checksum"]

        status = "OK" if (chk["schema_ok"] and chk["exact_expected"]) else f"FAIL({chk['error'][:60]})"
        print(
            f"  [T{turn:02d}/{args.turns}] ctx={res['prompt_tokens']:5d} gen={res['completion_tokens']:4d} "
            f"TTFT={res['ttft_ms']:7.1f}ms PF={res['prefill_tps']:7.1f}t/s DEC={res['decode_tps']:5.1f}t/s "
            f"| {status}",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t_all0, 2)
    schema_pass = sum(1 for t in turns_out if t["schema_ok"])
    exact_pass = sum(1 for t in turns_out if t["exact_expected"])
    avg_pf = round(total_prompt / max(total_ttft_s, 1e-6), 1)
    avg_dec = round(total_comp / max(total_gen_s, 1e-6), 1)

    ref_cmp = None
    if args.compare_ref and Path(args.compare_ref).exists():
        ref = json.loads(Path(args.compare_ref).read_text())
        ref_by_turn = {r["turn"]: r for r in ref["turns_detail"]}
        byte_exact = 0
        canon_exact = 0
        mismatches = []
        for t in turns_out:
            rt = ref_by_turn.get(t["turn"])
            if rt and t["raw_json"] == rt["raw_json"]:
                byte_exact += 1
            if rt and t["canonical_json"] and t["canonical_json"] == rt["canonical_json"]:
                canon_exact += 1
            elif rt:
                mismatches.append({"turn": t["turn"], "got": t["raw_json"], "ref": rt["raw_json"]})
        ref_cmp = {
            "ref_tag": ref.get("tag"),
            "byte_exact_matches": byte_exact,
            "canonical_json_matches": canon_exact,
            "turns_total": args.turns,
            "mismatches": mismatches,
        }

    summary = {
        "tag": args.tag,
        "model": args.model,
        "turns": args.turns,
        "cold_prefill": args.cold_prefill,
        "reasoning_effort": args.reasoning_effort,
        "schema_ok_count": schema_pass,
        "exact_expected_count": exact_pass,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "total_wall_s": total_wall,
        "total_prefill_s": round(total_ttft_s, 2),
        "total_decode_s": round(total_gen_s, 2),
        "avg_prefill_tps": avg_pf,
        "avg_decode_tps": avg_dec,
        "turn36_ctx": turns_out[-1]["prompt_tokens"],
        "turn36_ttft_ms": turns_out[-1]["ttft_ms"],
        "peak_vram_gib": peak_vram,
        "peak_swap_mib": peak_swap,
        "vs_reference": ref_cmp,
        "turns_detail": turns_out,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(
        f"\n=== SUMMARY [{args.tag}] ===\n"
        f"  Schema OK: {schema_pass}/{args.turns} | Exact Expected: {exact_pass}/{args.turns}\n"
        f"  Wall: {total_wall}s (PF {round(total_ttft_s,2)}s @ {avg_pf} tok/s | DEC {round(total_gen_s,2)}s @ {avg_dec} tok/s)\n"
        f"  T{args.turns} ({turns_out[-1]['prompt_tokens']} ctx) TTFT: {turns_out[-1]['ttft_ms']} ms | Peak VRAM: {peak_vram} GiB | Swap: {peak_swap} MiB",
        flush=True,
    )
    if ref_cmp:
        print(
            f"  vs {ref_cmp['ref_tag']}: Byte-exact {ref_cmp['byte_exact_matches']}/{args.turns} | Canonical {ref_cmp['canonical_json_matches']}/{args.turns}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
