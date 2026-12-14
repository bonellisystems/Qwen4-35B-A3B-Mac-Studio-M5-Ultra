#!/usr/bin/env python3
"""SearchEvo 4-Layer Evolvable Agent Harness for Frozen Qwen4-35B-A3B.

Inspired by SearchEvo (KlingAI Research, Dec 2026): treats the agent harness around a
frozen LLM as four orthogonal, evolvable layers improved bottom-up (`L4 -> L3 -> L2 -> L1`),
one primary layer per iteration, under locked evaluation and explicit SIM ledger logging:

  - Layer 4 (`RetrievalTools`):
      Structured, budget-bounded evidence extractors (compact line-numbered file slices,
      regex/symbol search, structured test-failure digest capturing exit code + failing
      test names + concise tracebacks instead of 20KB stdout dumps).
  - Layer 3 (`EvidenceLedger` / `EvidenceMemory`):
      Append-only structured ledger of verified file/line facts, passing/failing test
      matrix, touched files, and ruled-out hypotheses — deterministic over `messages[:wm]`
      so it can be injected stably at sticky compaction epoch watermarks while preserving
      >97% KV prefix cache hits.
  - Layer 2 (`LoopControl`):
      Automatic tool-call thrash / oscillation detector (identical args repeated,
      alternating A/B/A/B edit-revert cycles, zero-progress failing error retries) that
      emits a surgical corrective nudge, plus a `verify_before_exit` gate requiring clean
      verification before concluding.
  - Layer 1 (`ResearchPlanner` + `EvolutionRunner`):
      Concise upfront decomposition & hypothesis-tracking scaffold + locked-eval
      bottom-up evolution runner enforcing 1 primary layer per iteration and logging
      every Accept / Reject / Invalidate decision to `sim/memory.jsonl`.

Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim.sim_memory import (  # noqa: E402
    DEFAULT_MEMORY_PATH,
    SIMMemory,
    SIMRecord,
    VALID_LAYERS,
)

# ============================================================================
# Shared Generic Parsers (zero repo/benchmark hardcoding)
# ============================================================================

_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    "target",
})

_ERROR_LINE_RE = re.compile(
    r"(Traceback \(most recent call last\)|"
    r"(?:Syntax|Type|Value|Key|Index|Import|ModuleNotFound|Attribute|Name|Assertion|Runtime|FileNotFound|ZeroDivision|Recursion)Error\b|"
    r"\b(?:FAILED|ERROR|MISMATCH|Exception|Segmentation fault|timed out|Command exited with|panicked at)\b)",
    re.IGNORECASE,
)
_PYTEST_FAIL_RE = re.compile(r"^\s*(?:FAILED|ERROR)\s+([^\s]+(?:::[^\s]+)?)(?:\s*-\s*(.*))?$")
_UNITTEST_FAIL_RE = re.compile(r"^\s*(?:FAIL|ERROR):\s+([A-Za-z0-9_.-]+(?:\s+\([^)]+\))?)")
_PASS_TEST_RE = re.compile(r"^\s*(?:PASSED|ok)\s+([^\s]+(?:::[^\s]+)?)|^([A-Za-z0-9_.-]+\s+\([^)]+\))\s+\.\.\.\s+ok\s*$")
_SUMMARY_COUNTS_RE = re.compile(r"\b(\d+)\s+(passed|failed|error|errors|skipped)\b", re.IGNORECASE)
_UNITTEST_RAN_RE = re.compile(r"\bRan\s+(\d+)\s+tests?\s+in\b", re.IGNORECASE)
_FILE_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9_./-]+\.(?:py|c|cu|cuh|h|hpp|cpp|cc|rs|go|js|jsx|ts|tsx|sh|zsh|md|txt|json|toml|yaml|yml|sql|diff|patch))"
)
_EXIT_CODE_RE = re.compile(
    r"(?:['\"]?exit_code['\"]?\s*[:=]\s*(-?\d+)|\brc\s*=\s*(-?\d+)|\bexit(?:ed)?(?:\s+with)?\s+(?:code\s+)?(-?\d+))",
    re.IGNORECASE,
)
_EDIT_TOOL_NAME_RE = re.compile(
    r"(?:write|edit|patch|replace|create|modify|save|apply_diff|insert|update_file|str_replace)",
    re.IGNORECASE,
)
_READ_TOOL_NAME_RE = re.compile(
    r"(?:read|view|open|cat|grep|search|find|list|glob|slice|inspect)",
    re.IGNORECASE,
)
_SHELL_EDIT_CMD_RE = re.compile(
    r"(?:\bcat\s*<<|\bsed\s+-i\b|\btee\s+|\bpatch\s+|\bperl\s+-pi\b|open\s*\([^)]*['\"][wa])",
    re.IGNORECASE,
)
_VERIFY_TOOL_NAME_RE = re.compile(
    r"(?:test|verify|check|run|exec|bash|shell|command|terminal|pytest|unittest)",
    re.IGNORECASE,
)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _trim_line(line: str, max_chars: int = 220) -> str:
    if len(line) <= max_chars:
        return line
    half = max(20, (max_chars - 24) // 2)
    return f"{line[:half]} ...[{len(line) - 2 * half} chars]... {line[-half:]}"


def _extract_structured_tool_fields(raw_text: str) -> tuple[int | None, str, str]:
    s = (raw_text or "").strip()
    parsed: dict[str, Any] | None = None
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            try:
                obj = ast.literal_eval(s)
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None
    if parsed is not None:
        ec = parsed.get("exit_code")
        if ec is None:
            ec = parsed.get("returncode")
        ec_int: int | None = None
        if ec is not None:
            try:
                ec_int = int(ec)
            except (TypeError, ValueError):
                ec_int = None
        stdout = str(parsed.get("stdout") or parsed.get("output") or parsed.get("result") or "")
        stderr = str(parsed.get("stderr") or parsed.get("error") or "")
        if stdout or stderr or ec_int is not None:
            return ec_int, stdout, stderr

    m = _EXIT_CODE_RE.search(raw_text or "")
    ec_int = None
    if m:
        raw_ec = next((g for g in m.groups() if g is not None), None)
        if raw_ec is not None:
            try:
                ec_int = int(raw_ec)
            except ValueError:
                ec_int = None
    return ec_int, raw_text or "", ""


def _parse_tool_call_info(tc: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments", "")
    parsed: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        parsed = raw_args
        args_str = json.dumps(raw_args, sort_keys=True, ensure_ascii=False, default=str)
    else:
        args_str = str(raw_args or "")
        try:
            obj = json.loads(args_str)
            if isinstance(obj, dict):
                parsed = obj
                args_str = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
        except Exception:
            pass
    return name, args_str, parsed


def _extract_target_path(args_dict: dict[str, Any], args_str: str) -> str:
    for k in ("path", "file", "file_path", "filepath", "filename", "target", "target_file"):
        v = args_dict.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    m = _FILE_PATH_RE.search(args_str)
    return m.group(0) if m else ""


# ============================================================================
# Layer 4: RetrievalTools (Structured, Budget-Bounded Evidence Extractors)
# ============================================================================

class RetrievalTools:
    """SearchEvo Layer 4: Structured, budget-bounded file, symbol, and test extractors."""

    @staticmethod
    def read_file_slice(
        path: str | Path,
        *,
        start_line: int = 1,
        end_line: int | None = 120,
        max_chars: int = 4_000,
        max_line_chars: int = 240,
    ) -> dict[str, Any]:
        """Return a compact, line-numbered file slice strictly bounded by `max_chars`."""
        p = Path(path).expanduser()
        if not p.is_file():
            return {
                "ok": False,
                "path": str(path),
                "error": f"file not found: {path}",
                "content": "",
            }
        raw = p.read_text(encoding="utf-8", errors="replace")
        all_lines = raw.splitlines()
        total_lines = len(all_lines)
        s = max(1, int(start_line))
        e = total_lines if end_line is None else min(total_lines, max(s, int(end_line)))

        rendered: list[str] = []
        used = 0
        actual_end = s - 1
        truncated = False
        for lineno in range(s, e + 1):
            row = f"{lineno:5d}: {_trim_line(all_lines[lineno - 1], max_line_chars)}"
            if rendered and used + len(row) + 1 > max_chars:
                truncated = True
                break
            if not rendered and len(row) > max_chars:
                row = row[: max(32, max_chars - 16)] + "...[truncated]"
                rendered.append(row)
                used += len(row)
                actual_end = lineno
                truncated = True
                break
            rendered.append(row)
            used += len(row) + 1
            actual_end = lineno

        body = "\n".join(rendered)
        omitted_after = max(0, total_lines - actual_end)
        header = f"[file_slice path={p.name} lines={s}-{actual_end}/{total_lines} truncated={int(truncated)}]"
        return {
            "ok": True,
            "path": str(p),
            "start_line": s,
            "end_line": actual_end,
            "total_lines": total_lines,
            "omitted_after": omitted_after,
            "truncated": truncated,
            "sha256_short": hashlib.sha256(raw.encode("utf-8", "ignore")).hexdigest()[:12],
            "content": f"{header}\n{body}" if body else header,
        }

    @staticmethod
    def search_symbol(
        root: str | Path,
        pattern: str,
        *,
        extensions: tuple[str, ...] | None = None,
        max_matches: int = 40,
        context_lines: int = 1,
        max_chars: int = 4_000,
        regex: bool = True,
        ignore_case: bool = False,
    ) -> dict[str, Any]:
        """Search workspace for a symbol/regex returning compact `file:line: snippet` hits."""
        root_p = Path(root).expanduser()
        if not root_p.exists():
            return {"ok": False, "root": str(root), "error": "root not found", "matches": [], "content": ""}

        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(pattern if regex else re.escape(pattern), flags)
        except re.error as exc:
            return {"ok": False, "root": str(root), "error": f"invalid regex: {exc}", "matches": [], "content": ""}

        ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions} if extensions else None
        matches: list[dict[str, Any]] = []
        blocks: list[str] = []
        used_chars = 0
        truncated = False
        files_scanned = 0

        candidates: list[Path] = []
        if root_p.is_file():
            candidates = [root_p]
        else:
            for dirpath, dirnames, filenames in os.walk(root_p):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
                for fn in sorted(filenames):
                    fp = Path(dirpath) / fn
                    if ext_set is not None and fp.suffix.lower() not in ext_set:
                        continue
                    candidates.append(fp)

        for fp in candidates:
            if len(matches) >= max_matches or truncated:
                break
            try:
                if fp.stat().st_size > 2_000_000:
                    continue
                raw_bytes = fp.read_bytes()
                if b"\x00" in raw_bytes[:2048]:
                    continue
                lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            except OSError:
                continue
            files_scanned += 1
            rel = str(fp.relative_to(root_p)) if root_p.is_dir() else fp.name
            for idx, ln in enumerate(lines):
                if not rx.search(ln):
                    continue
                lo = max(0, idx - context_lines)
                hi = min(len(lines), idx + context_lines + 1)
                ctx_rows = [
                    f"  {rel}:{j + 1}{'>' if j == idx else ':'} {_trim_line(lines[j], 200)}"
                    for j in range(lo, hi)
                ]
                blk = "\n".join(ctx_rows)
                if blocks and used_chars + len(blk) + 1 > max_chars:
                    truncated = True
                    break
                matches.append({"file": rel, "line": idx + 1, "text": _trim_line(ln.strip(), 200)})
                blocks.append(blk)
                used_chars += len(blk) + 1
                if len(matches) >= max_matches:
                    truncated = True
                    break

        header = (
            f"[symbol_search pattern={pattern!r} matches={len(matches)} "
            f"files_scanned={files_scanned} truncated={int(truncated)}]"
        )
        return {
            "ok": True,
            "pattern": pattern,
            "files_scanned": files_scanned,
            "match_count": len(matches),
            "truncated": truncated,
            "matches": matches,
            "content": f"{header}\n" + "\n".join(blocks) if blocks else header,
        }

    @staticmethod
    def digest_test_output(
        raw_output: str,
        *,
        exit_code: int | None = None,
        max_chars: int = 3_600,
    ) -> dict[str, Any]:
        """Extract structured exit code, pass/fail counts, failing tests, and concise tracebacks."""
        parsed_ec, stdout, stderr = _extract_structured_tool_fields(raw_output)
        eff_ec = exit_code if exit_code is not None else parsed_ec
        combined = stdout if not stderr else (f"{stdout}\n[stderr]\n{stderr}" if stdout else f"[stderr]\n{stderr}")
        lines = combined.splitlines()

        failing_tests: list[str] = []
        passing_tests: list[str] = []
        error_sigs: list[str] = []
        tb_blocks: list[str] = []

        seen_fail: set[str] = set()
        seen_pass: set[str] = set()
        seen_err: set[str] = set()

        counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
        ran_total = 0

        i = 0
        while i < len(lines):
            ln = lines[i]
            m_pf = _PYTEST_FAIL_RE.match(ln)
            if m_pf:
                tname = m_pf.group(1).strip()
                if tname and tname not in seen_fail:
                    seen_fail.add(tname)
                    failing_tests.append(tname)
            else:
                m_uf = _UNITTEST_FAIL_RE.match(ln)
                if m_uf:
                    tname = m_uf.group(1).strip()
                    if tname and tname not in seen_fail:
                        seen_fail.add(tname)
                        failing_tests.append(tname)

            m_ok = _PASS_TEST_RE.match(ln)
            if m_ok:
                tname = (m_ok.group(1) or m_ok.group(2) or "").strip()
                if tname and tname not in seen_pass:
                    seen_pass.add(tname)
                    passing_tests.append(tname)

            m_ran = _UNITTEST_RAN_RE.search(ln)
            if m_ran:
                ran_total = max(ran_total, int(m_ran.group(1)))

            for cm in _SUMMARY_COUNTS_RE.finditer(ln):
                n_val = int(cm.group(1))
                kind = cm.group(2).lower()
                if kind == "error":
                    kind = "errors"
                if kind in counts:
                    counts[kind] = max(counts[kind], n_val)

            if "Traceback (most recent call last):" in ln:
                block = [_trim_line(ln, 220)]
                j = i + 1
                while j < len(lines) and len(block) < 14:
                    cur = lines[j]
                    if not cur.strip() and len(block) >= 3:
                        break
                    block.append(_trim_line(cur, 220))
                    if _ERROR_LINE_RE.search(cur) and not cur.startswith(" "):
                        j += 1
                        break
                    j += 1
                tb_blocks.append("\n".join(block))
                i = j
                continue

            if _ERROR_LINE_RE.search(ln):
                trimmed = _trim_line(ln.strip(), 220)
                if trimmed and trimmed not in seen_err and len(error_sigs) < 12:
                    seen_err.add(trimmed)
                    error_sigs.append(trimmed)
            i += 1

        if counts["failed"] == 0 and failing_tests:
            counts["failed"] = len(failing_tests)
        if counts["passed"] == 0 and ran_total > 0 and (eff_ec == 0 or (not failing_tests and counts["errors"] == 0)):
            counts["passed"] = max(0, ran_total - counts["failed"] - counts["errors"])

        has_failure = (
            (eff_ec is not None and eff_ec != 0)
            or counts["failed"] > 0
            or counts["errors"] > 0
            or bool(failing_tests)
            or bool(error_sigs)
        )
        status = "fail" if has_failure else "pass"

        parts: list[str] = [
            f"[test_digest status={status} exit_code={eff_ec if eff_ec is not None else '?'} "
            f"passed={counts['passed']} failed={counts['failed']} errors={counts['errors']} "
            f"orig_chars={len(raw_output)} orig_lines={len(lines)}]"
        ]
        if failing_tests:
            parts.append("failing_tests:\n" + "\n".join(f"  - {t}" for t in failing_tests[:20]))
        if error_sigs:
            parts.append("error_signatures:\n" + "\n".join(f"  ! {e}" for e in error_sigs[:10]))
        if tb_blocks:
            parts.append("tracebacks:\n" + "\n---\n".join(tb_blocks[-3:]))
        elif has_failure and lines:
            tail = [_trim_line(x, 220) for x in lines[-12:]]
            parts.append("tail:\n" + "\n".join(tail))

        compact = "\n".join(parts)
        if len(compact) > max_chars:
            keep_h = max_chars // 2
            keep_t = max(64, max_chars - keep_h - 48)
            compact = compact[:keep_h] + "\n[... digest truncated ...]\n" + compact[-keep_t:]

        return {
            "status": status,
            "exit_code": eff_ec,
            "passed_count": counts["passed"],
            "failed_count": counts["failed"],
            "error_count": counts["errors"],
            "skipped_count": counts["skipped"],
            "failing_tests": failing_tests,
            "passing_tests": passing_tests,
            "error_signatures": error_sigs,
            "tracebacks": tb_blocks[-3:],
            "compact_text": compact,
        }


# ============================================================================
# Layer 3: EvidenceLedger / EvidenceMemory (Structured Working Memory)
# ============================================================================

@dataclass(frozen=True)
class FactEntry:
    source: str
    summary: str
    lines: str = ""
    turn_idx: int = -1


@dataclass(frozen=True)
class TestStatus:
    name: str
    status: str  # pass | fail | error | skip
    detail: str = ""
    turn_idx: int = -1


@dataclass(frozen=True)
class HypothesisEntry:
    hypothesis: str
    reason: str
    turn_idx: int = -1


class EvidenceLedger:
    """SearchEvo Layer 3: Append-only structured working memory of facts, tests, and ruled-out fixes.

    Deterministic over `messages[:watermark_idx]` so injecting its rendered block at a
    sticky epoch watermark preserves byte-identical KV prefixes across subsequent turns.
    """

    def __init__(self) -> None:
        self.verified_facts: list[FactEntry] = []
        self._fact_keys: set[tuple[str, str]] = set()
        self.test_matrix: dict[str, TestStatus] = {}
        self.ruled_out: list[HypothesisEntry] = []
        self._ruled_keys: set[tuple[str, str]] = set()
        self.files_read: list[str] = []
        self.files_edited: list[str] = []
        self._read_set: set[str] = set()
        self._edited_set: set[str] = set()

    def record_file(self, path: str, *, action: str = "read") -> None:
        p = path.strip()
        if not p:
            return
        if action == "edit":
            if p not in self._edited_set:
                self._edited_set.add(p)
                self.files_edited.append(p)
        else:
            if p not in self._read_set:
                self._read_set.add(p)
                self.files_read.append(p)

    def add_fact(self, source: str, summary: str, *, lines: str = "", turn_idx: int = -1) -> None:
        src = source.strip() or "workspace"
        summ = _trim_line(summary.strip(), 180)
        if not summ:
            return
        key = (src, summ)
        if key in self._fact_keys:
            return
        self._fact_keys.add(key)
        self.verified_facts.append(FactEntry(source=src, summary=summ, lines=lines.strip(), turn_idx=turn_idx))

    def record_test(self, test_name: str, status: str, *, detail: str = "", turn_idx: int = -1) -> None:
        tn = test_name.strip()
        if not tn:
            return
        st = status.lower().strip()
        if st not in ("pass", "fail", "error", "skip"):
            st = "fail"
        self.test_matrix[tn] = TestStatus(name=tn, status=st, detail=_trim_line(detail.strip(), 140), turn_idx=turn_idx)

    def rule_out(self, hypothesis: str, reason: str, *, turn_idx: int = -1) -> None:
        hyp = _trim_line(hypothesis.strip(), 140)
        rsn = _trim_line(reason.strip(), 160)
        if not hyp or not rsn:
            return
        key = (hyp, rsn)
        if key in self._ruled_keys:
            return
        self._ruled_keys.add(key)
        self.ruled_out.append(HypothesisEntry(hypothesis=hyp, reason=rsn, turn_idx=turn_idx))

    @classmethod
    def from_messages(
        cls,
        messages: list[dict[str, Any]],
        *,
        up_to_idx: int | None = None,
    ) -> "EvidenceLedger":
        """Deterministically build an EvidenceLedger from OpenAI tool-calling history."""
        ledger = cls()
        limit = len(messages) if up_to_idx is None else max(0, min(int(up_to_idx), len(messages)))
        call_meta: dict[str, tuple[str, str, dict[str, Any], int]] = {}
        turn_idx = 0

        for idx in range(limit):
            m = messages[idx]
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                if tcs:
                    turn_idx += 1
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tid = str(tc.get("id") or "")
                    tname, args_str, args_dict = _parse_tool_call_info(tc)
                    if tid:
                        call_meta[tid] = (tname, args_str, args_dict, turn_idx)
                    target = _extract_target_path(args_dict, args_str)
                    if target:
                        if _EDIT_TOOL_NAME_RE.search(tname) or _SHELL_EDIT_CMD_RE.search(args_str):
                            ledger.record_file(target, action="edit")
                        elif _READ_TOOL_NAME_RE.search(tname):
                            ledger.record_file(target, action="read")
            elif role == "tool":
                tid = str(m.get("tool_call_id") or "")
                txt = _content_to_text(m.get("content"))
                tname, args_str, args_dict, t_turn = call_meta.get(tid, (str(m.get("name") or "tool"), "", {}, turn_idx))
                target = _extract_target_path(args_dict, args_str)

                # Capture any mentioned files
                for pm in _FILE_PATH_RE.finditer(txt[:2000]):
                    if len(ledger.files_read) < 20:
                        ledger.record_file(pm.group(0), action="read")

                digest = RetrievalTools.digest_test_output(txt)
                for ft in digest["failing_tests"]:
                    detail = digest["error_signatures"][0] if digest["error_signatures"] else f"exit={digest['exit_code']}"
                    ledger.record_test(ft, "fail", detail=detail, turn_idx=t_turn)
                for pt in digest["passing_tests"]:
                    ledger.record_test(pt, "pass", detail="ok", turn_idx=t_turn)

                if digest["status"] == "fail":
                    sig = digest["error_signatures"][0] if digest["error_signatures"] else f"exit_code={digest['exit_code']}"
                    cmd_hint = str(args_dict.get("cmd") or args_dict.get("command") or target or tname)
                    ledger.rule_out(f"{tname}({cmd_hint[:80]})", sig, turn_idx=t_turn)
                else:
                    if _VERIFY_TOOL_NAME_RE.search(tname) and digest["passed_count"] > 0:
                        cmd_hint = str(args_dict.get("cmd") or args_dict.get("command") or tname)
                        ledger.add_fact(
                            cmd_hint[:60],
                            f"passed={digest['passed_count']} failed={digest['failed_count']} exit=0",
                            turn_idx=t_turn,
                        )
                    elif _READ_TOOL_NAME_RE.search(tname) and target:
                        line_span = ""
                        if "start_line" in args_dict or "end_line" in args_dict:
                            line_span = f"L{args_dict.get('start_line', 1)}-L{args_dict.get('end_line', '?')}"
                        first_nonempty = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
                        if first_nonempty:
                            ledger.add_fact(target, first_nonempty[:140], lines=line_span, turn_idx=t_turn)
        return ledger

    def has_content(self) -> bool:
        return bool(
            self.verified_facts
            or self.test_matrix
            or self.ruled_out
            or self.files_edited
            or self.files_read
        )

    def render_block(self, *, max_chars: int = 1_800) -> str:
        """Render a deterministic, compact `[SEARCHEVO_EVIDENCE_LEDGER]` working-memory block."""
        if not self.has_content():
            return ""
        lines: list[str] = ["[SEARCHEVO_EVIDENCE_LEDGER]"]
        if self.files_edited:
            lines.append("edited_files: " + ", ".join(self.files_edited[:12]))
        if self.files_read:
            only_read = [f for f in self.files_read if f not in self._edited_set]
            if only_read:
                lines.append("inspected_files: " + ", ".join(only_read[:12]))
        if self.test_matrix:
            failing = sorted(t.name for t in self.test_matrix.values() if t.status in ("fail", "error"))
            passing = sorted(t.name for t in self.test_matrix.values() if t.status == "pass")
            lines.append(f"test_matrix: pass={len(passing)} fail={len(failing)}")
            for fn in failing[:8]:
                st = self.test_matrix[fn]
                lines.append(f"  [FAIL] {fn}" + (f" :: {st.detail}" if st.detail else ""))
            for pn in passing[:6]:
                lines.append(f"  [PASS] {pn}")
        if self.verified_facts:
            lines.append("verified_facts:")
            for fe in self.verified_facts[-8:]:
                loc = f"{fe.source}({fe.lines})" if fe.lines else fe.source
                lines.append(f"  - {loc}: {fe.summary}")
        if self.ruled_out:
            lines.append("ruled_out_attempts:")
            for he in self.ruled_out[-6:]:
                lines.append(f"  x {he.hypothesis} -> {he.reason}")
        lines.append("[/SEARCHEVO_EVIDENCE_LEDGER]")
        text = "\n".join(lines)
        if len(text) > max_chars:
            keep = max(120, max_chars - 40)
            text = text[:keep].rstrip() + "\n[/SEARCHEVO_EVIDENCE_LEDGER]"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_edited": list(self.files_edited),
            "files_read": list(self.files_read),
            "verified_facts": [fe.__dict__ for fe in self.verified_facts],
            "test_matrix": {k: v.__dict__ for k, v in self.test_matrix.items()},
            "ruled_out": [he.__dict__ for he in self.ruled_out],
        }


EvidenceMemory = EvidenceLedger


# ============================================================================
# Layer 2: LoopControl (Thrash/Oscillation Detector + Verify-Before-Exit Gate)
# ============================================================================

class LoopControl:
    """SearchEvo Layer 2: Tool thrash/oscillation detection and verify-before-exit gate."""

    @staticmethod
    def detect_thrash(
        messages: list[dict[str, Any]],
        *,
        window: int = 12,
        repeat_threshold: int = 3,
    ) -> dict[str, Any]:
        """Detect identical tool repeats, A/B/A/B oscillations, and zero-progress error loops."""
        call_sigs: list[tuple[str, str]] = []  # (sig, display)
        error_sigs: list[str] = []

        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "assistant":
                for tc in m.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    tname, args_str, _ = _parse_tool_call_info(tc)
                    norm_args = re.sub(r"\s+", " ", args_str).strip()
                    sig = f"{tname}:{hashlib.sha256(norm_args.encode('utf-8', 'ignore')).hexdigest()[:12]}"
                    disp = f"{tname}({norm_args[:90]})"
                    call_sigs.append((sig, disp))
            elif role == "tool":
                txt = _content_to_text(m.get("content"))
                digest = RetrievalTools.digest_test_output(txt)
                if digest["status"] == "fail":
                    es = digest["error_signatures"][0] if digest["error_signatures"] else f"exit={digest['exit_code']}"
                    error_sigs.append(f"ec={digest['exit_code']}|{es[:120]}")

        recent_calls = call_sigs[-max(1, window) :]
        recent_errs = error_sigs[-max(1, window) :]

        kinds: list[str] = []
        details: list[str] = []
        max_repeat = 0
        primary_sig = ""

        # 1. Identical tool-call repeat (same tool + same normalized arguments)
        if recent_calls:
            tail_sig, tail_disp = recent_calls[-1]
            same_cnt = sum(1 for s, _ in recent_calls if s == tail_sig)
            if same_cnt >= repeat_threshold:
                kinds.append("identical_tool_repeat")
                details.append(f"Repeated identical tool call {same_cnt}x in last {len(recent_calls)} calls: {tail_disp}")
                max_repeat = max(max_repeat, same_cnt)
                primary_sig = primary_sig or tail_sig

        # 2. Alternating A -> B -> A -> B oscillation (e.g. edit/revert or ping-pong commands)
        if len(recent_calls) >= 4:
            a1, b1, a2, b2 = recent_calls[-4], recent_calls[-3], recent_calls[-2], recent_calls[-1]
            if a1[0] == a2[0] and b1[0] == b2[0] and a1[0] != b1[0]:
                kinds.append("oscillation")
                details.append(f"Detected alternating A/B/A/B oscillation between {a1[1]} and {b1[1]}")
                max_repeat = max(max_repeat, 2)
                primary_sig = primary_sig or f"osc:{a1[0]}<->{b1[0]}"

        # 3. Zero-progress repeated identical error signature
        if len(recent_errs) >= repeat_threshold:
            tail_err = recent_errs[-1]
            err_cnt = sum(1 for e in recent_errs if e == tail_err)
            if err_cnt >= repeat_threshold:
                kinds.append("zero_progress_errors")
                details.append(f"Same failure repeated {err_cnt}x without progress: {tail_err}")
                max_repeat = max(max_repeat, err_cnt)
                primary_sig = primary_sig or tail_err

        return {
            "detected": bool(kinds),
            "kinds": kinds,
            "repeat_count": max_repeat,
            "signature": primary_sig,
            "details": details,
        }

    @staticmethod
    def build_corrective_nudge(
        thrash_report: dict[str, Any],
        ledger: EvidenceLedger | None = None,
    ) -> str:
        """Build a concise Layer 2 corrective nudge breaking thrash/oscillation loops."""
        bullets = [f"- {d}" for d in (thrash_report.get("details") or [])[:4]]
        if not bullets:
            bullets = ["- Recent tool calls are repeating without measurable progress."]
        parts = [
            "[LoopControl Notice] Potential thrash/oscillation detected:",
            *bullets,
            "Stop repeating the same call or alternating edits. Instead:",
            "1. Re-read the exact failing traceback/line and identify the root cause hypothesis.",
            "2. Choose a genuinely distinct diagnostic read or targeted fix not already ruled out.",
            "3. Verify the change with a focused test command before making further edits.",
        ]
        if ledger is not None and ledger.has_content():
            block = ledger.render_block(max_chars=900)
            if block:
                parts.append(block)
        return "\n".join(parts)

    @staticmethod
    def assess_exit_gate(
        messages: list[dict[str, Any]],
        *,
        min_tool_turns: int = 8,
        long_session_turns: int = 30,
    ) -> dict[str, Any]:
        """General verify-before-exit gate requiring clean verification after edits."""
        tool_turns = 0
        last_edit_idx = -1
        last_verify_idx = -1
        last_verify_tc_ids: set[str] = set()
        last_verify_failed = False

        for idx, m in enumerate(messages):
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                if not tcs:
                    continue
                tool_turns += 1
                turn_edited = False
                turn_verified = False
                turn_v_ids: set[str] = set()
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tname, args_str, _ = _parse_tool_call_info(tc)
                    if _EDIT_TOOL_NAME_RE.search(tname) or _SHELL_EDIT_CMD_RE.search(args_str):
                        turn_edited = True
                    if _VERIFY_TOOL_NAME_RE.search(tname) and not _EDIT_TOOL_NAME_RE.search(tname):
                        if not _SHELL_EDIT_CMD_RE.search(args_str):
                            turn_verified = True
                            tid = tc.get("id")
                            if isinstance(tid, str) and tid:
                                turn_v_ids.add(tid)
                if turn_edited:
                    last_edit_idx = idx
                if turn_verified:
                    last_verify_idx = idx
                    last_verify_tc_ids = turn_v_ids
                    last_verify_failed = False
            elif role == "tool" and last_verify_idx >= 0:
                tid = m.get("tool_call_id")
                if (not last_verify_tc_ids and idx == last_verify_idx + 1) or (
                    isinstance(tid, str) and tid in last_verify_tc_ids
                ):
                    if RetrievalTools.digest_test_output(_content_to_text(m.get("content")))["status"] == "fail":
                        last_verify_failed = True

        unverified_edit = (last_edit_idx >= 0) and (last_edit_idx > last_verify_idx)
        unresolved_failure = (last_verify_idx >= 0) and last_verify_failed
        long_session_audit = (tool_turns >= long_session_turns) and (last_edit_idx >= 0)

        reasons: list[str] = []
        if unverified_edit:
            reasons.append("unverified_edit")
        if unresolved_failure:
            reasons.append("unresolved_failure")
        if long_session_audit:
            reasons.append("long_session_audit")

        return {
            "should_nudge": (tool_turns >= min_tool_turns) and bool(reasons),
            "reasons": reasons,
            "tool_turns": tool_turns,
            "last_edit_idx": last_edit_idx,
            "last_verify_idx": last_verify_idx,
            "unverified_edit": unverified_edit,
            "unresolved_failure": unresolved_failure,
            "long_session_audit": long_session_audit,
        }

    @staticmethod
    def build_exit_gate_prompt(
        assessment: dict[str, Any],
        ledger: EvidenceLedger | None = None,
    ) -> str:
        checks: list[str] = []
        if assessment.get("unverified_edit"):
            checks.append(
                "You modified file(s) after your last verification run. Execute the relevant test/verification "
                "command now and confirm exit code 0."
            )
        if assessment.get("unresolved_failure"):
            checks.append(
                "Your latest verification command reported a failure or non-zero exit code. Resolve all remaining "
                "failures before concluding."
            )
        if assessment.get("long_session_audit"):
            checks.append(
                "Before concluding this extended engineering session, perform one edge-case and boundary audit "
                "against all requirements."
            )
        if not checks:
            checks.append("Confirm all tests pass cleanly with zero remaining regressions.")
        body = "Pre-exit verification gate:\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(checks, 1))
        if ledger is not None:
            failing = sorted(t.name for t in ledger.test_matrix.values() if t.status in ("fail", "error"))
            if failing:
                body += "\n\nTracked failing test(s) still open: " + ", ".join(failing[:10])
        body += (
            "\n\nInvoke the appropriate tool to verify/fix if anything remains unverified; "
            "otherwise return your concise final summary."
        )
        return body


# ============================================================================
# Layer 1: ResearchPlanner + Locked-Eval EvolutionRunner
# ============================================================================

class ResearchPlanner:
    """SearchEvo Layer 1: Concise upfront decomposition & hypothesis-tracking scaffold."""

    @staticmethod
    def build_plan_scaffold(
        task_text: str = "",
        *,
        max_hypotheses: int = 3,
        max_steps: int = 5,
    ) -> str:
        """Build a concise, deterministic planning scaffold (safe for KV prefix caching)."""
        lines = [
            "[SearchEvo Planning Discipline]",
            f"1. Decompose the goal into at most {max_steps} concrete steps before editing files.",
            f"2. Track up to {max_hypotheses} explicit falsifiable hypotheses (`H1`, `H2`, ...); mark ruled-out hypotheses so you never retry dead ends.",
            "3. Retrieve targeted line ranges / symbol matches before broad reads; digest failing tests before patching.",
            "4. After every edit, run a focused verification command and confirm clean exit code 0 before concluding.",
            "[/SearchEvo Planning Discipline]",
        ]
        if task_text.strip():
            first_line = _trim_line(task_text.strip().splitlines()[0], 140)
            lines.insert(1, f"Focus: {first_line}")
        return "\n".join(lines)

    @staticmethod
    def extract_hypotheses(text: str) -> list[dict[str, str]]:
        """Parse explicit `H1: ...` / `Hypothesis 1: ...` lines from agent notes."""
        out: list[dict[str, str]] = []
        pat = re.compile(r"^\s*(?:[-*]\s*)?(H\d+|Hypothesis\s+\d+)\s*[:\-]\s*(.+)$", re.IGNORECASE)
        for ln in (text or "").splitlines():
            m = pat.match(ln)
            if not m:
                continue
            hid = m.group(1).strip()
            body = m.group(2).strip()
            low = body.lower()
            if any(k in low for k in ("[ruled out]", "ruled out", "falsified", "rejected", "disproved")):
                status = "ruled_out"
            elif any(k in low for k in ("[confirmed]", "confirmed", "verified", "proven")):
                status = "confirmed"
            else:
                status = "open"
            out.append({"id": hid, "status": status, "text": _trim_line(body, 200)})
        return out


@dataclass(frozen=True)
class EvolutionDecision:
    """Outcome of a single SearchEvo bottom-up locked-eval iteration."""

    candidate_id: str
    layer: str
    gate: str  # ACCEPT | REJECT | INVALIDATE | REVISE
    verdict: str  # retained | revised | discarded
    baseline_score: float
    candidate_score: float
    delta: float
    guard_passed: bool
    reason: str
    sim_record_id: str


class EvolutionRunner:
    """SearchEvo bottom-up locked-eval runner logging every candidate to SIM (`sim/memory.jsonl`).

    Enforces SearchEvo invariants:
      - Bottom-up layer progression (`L4 -> L3 -> L2 -> L1`), strictly 1 primary layer per iteration.
      - Explicit locked `eval_fn` + regression `guard_fn` (Accept / Reject / Invalidate gate).
      - Every iteration (retained, revised, or discarded) is appended to `SIMMemory` with
        OpSec validation and an explicit `regression_guard`.
    """

    LAYER_ORDER: tuple[str, ...] = ("L4", "L3", "L2", "L1")

    def __init__(self, memory: SIMMemory | Path | str | None = None):
        if isinstance(memory, SIMMemory):
            self.memory = memory
        elif memory is not None:
            self.memory = SIMMemory(memory)
        else:
            self.memory = SIMMemory(DEFAULT_MEMORY_PATH)

    def propose_and_evaluate(
        self,
        *,
        candidate_id: str,
        layer: str,
        problem_cluster: str,
        context: dict[str, Any],
        hypothesis: str,
        patch_summary: str,
        predicted_outcome: str,
        eval_fn: Callable[[], float],
        baseline_score: float,
        regression_guard: str,
        guard_fn: Callable[[], bool] | None = None,
        touched_layers: list[str] | tuple[str, ...] | None = None,
        min_delta: float = 0.0,
        allow_revised_on_tie: bool = False,
        check_opsec: bool = True,
    ) -> EvolutionDecision:
        if layer not in VALID_LAYERS:
            raise ValueError(f"SearchEvo layer must be one of {sorted(VALID_LAYERS)}, got {layer!r}")

        # Enforce 1 primary layer per iteration
        extra_layers = sorted({ly for ly in (touched_layers or [layer]) if ly != layer})
        if extra_layers:
            reason = f"Invalidated: multi-layer mutation violated 1-layer-per-iteration rule ({layer} + {extra_layers})"
            rec = SIMRecord(
                id=candidate_id,
                problem_cluster=problem_cluster,
                context=dict(context),
                hypothesis=hypothesis,
                patch_summary=patch_summary,
                predicted_outcome=predicted_outcome,
                observed_outcome=reason,
                verdict="discarded",
                regression_guard=regression_guard,
                layer=layer,
                eval_delta={"baseline": baseline_score, "candidate": None, "delta": None, "gate": "INVALIDATE"},
            )
            self.memory.append(rec, check_opsec=check_opsec)
            return EvolutionDecision(
                candidate_id=candidate_id,
                layer=layer,
                gate="INVALIDATE",
                verdict="discarded",
                baseline_score=baseline_score,
                candidate_score=float("nan"),
                delta=0.0,
                guard_passed=False,
                reason=reason,
                sim_record_id=rec.id,
            )

        guard_ok = True
        guard_err = ""
        if guard_fn is not None:
            try:
                guard_ok = bool(guard_fn())
            except Exception as exc:
                guard_ok = False
                guard_err = str(exc)

        cand_score = float("nan")
        eval_err = ""
        if guard_ok:
            try:
                cand_score = float(eval_fn())
                if not math.isfinite(cand_score):
                    eval_err = f"non-finite eval score: {cand_score}"
            except Exception as exc:
                eval_err = str(exc)

        if not guard_ok or eval_err:
            gate = "INVALIDATE"
            verdict = "discarded"
            delta = 0.0
            reason = (
                f"Invalidated by regression guard ({guard_err or 'guard returned False'})"
                if not guard_ok
                else f"Invalidated by locked eval failure ({eval_err})"
            )
            obs = f"{gate}: {reason} (baseline={baseline_score:.4f})"
        else:
            delta = round(cand_score - baseline_score, 6)
            if delta > min_delta:
                gate = "ACCEPT"
                verdict = "retained"
                reason = f"Accepted: locked eval improved {baseline_score:.4f} -> {cand_score:.4f} ({delta:+.4f})"
            elif allow_revised_on_tie and abs(delta) <= max(min_delta, 1e-9):
                gate = "REVISE"
                verdict = "revised"
                reason = f"Revised: tied locked eval {cand_score:.4f} (delta={delta:+.4f}) with invariant guard passing"
            else:
                gate = "REJECT"
                verdict = "discarded"
                reason = f"Rejected: locked eval {cand_score:.4f} did not beat baseline {baseline_score:.4f} ({delta:+.4f})"
            obs = reason

        rec = SIMRecord(
            id=candidate_id,
            problem_cluster=problem_cluster,
            context=dict(context),
            hypothesis=hypothesis,
            patch_summary=patch_summary,
            predicted_outcome=predicted_outcome,
            observed_outcome=obs,
            verdict=verdict,
            regression_guard=regression_guard,
            layer=layer,
            eval_delta={
                "baseline": baseline_score,
                "candidate": None if math.isnan(cand_score) else cand_score,
                "delta": delta,
                "gate": gate,
                "guard_passed": guard_ok,
            },
        )
        self.memory.append(rec, check_opsec=check_opsec)
        return EvolutionDecision(
            candidate_id=candidate_id,
            layer=layer,
            gate=gate,
            verdict=verdict,
            baseline_score=baseline_score,
            candidate_score=cand_score,
            delta=delta,
            guard_passed=guard_ok,
            reason=reason,
            sim_record_id=rec.id,
        )


# ============================================================================
# Unified Opt-In Harness Facade (for coding agents & vulcan_proxy.py)
# ============================================================================

@dataclass(frozen=True)
class HarnessConfig:
    """Configuration for opt-in SearchEvo 4-layer agent harness (OFF by default)."""

    enable_plan_scaffold: bool = True
    enable_evidence_ledger: bool = True
    enable_thrash_control: bool = True
    enable_verify_before_exit: bool = True
    thrash_window: int = 12
    thrash_repeat_threshold: int = 3
    max_thrash_nudges_per_conv: int = 2
    min_turns_between_nudges: int = 3
    verify_min_turns: int = 8
    verify_long_turns: int = 30
    max_ledger_chars: int = 1_800


def is_searchevo_requested(
    payload: dict[str, Any],
    headers: Any = None,
    *,
    default_enabled: bool = False,
) -> bool:
    """Check explicit opt-in body field or HTTP header for SearchEvo 4-layer harness."""
    body_val = payload.get("searchevo_harness")
    if isinstance(body_val, bool):
        return body_val
    if isinstance(body_val, str):
        low = body_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    if headers is not None:
        hval = headers.get("X-Qwen4-SearchEvo-Harness") or headers.get("x-qwen4-searchevo-harness")
        if hval is not None:
            low = str(hval).strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
    return bool(default_enabled)


class SearchEvoHarness:
    """Thread-safe SearchEvo 4-layer runtime harness for agent proxies and coding sessions."""

    def __init__(self, config: HarnessConfig | None = None):
        self.cfg = config or HarnessConfig()
        self._lock = threading.Lock()
        self._thrash_nudges: dict[str, tuple[int, int]] = {}  # cid -> (count, last_msg_len)
        self.stats = {
            "requests_prepared": 0,
            "plan_scaffolds_attached": 0,
            "thrash_detected": 0,
            "thrash_nudges_injected": 0,
            "exit_gates_triggered": 0,
        }

    def prepare_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        cid: str,
        has_tools: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Apply KV-cache-safe L1 scaffold + L2 thrash control without mutating `messages`."""
        out = [dict(m) if isinstance(m, dict) else m for m in messages]
        meta: dict[str, Any] = {
            "plan_scaffold": False,
            "thrash_detected": False,
            "thrash_nudged": False,
            "thrash_kinds": [],
        }
        with self._lock:
            self.stats["requests_prepared"] += 1

        if not out or not has_tools:
            return out, meta

        # L1: Deterministic prefix scaffold on leading system message (identical on EVERY turn -> 100% KV hit!)
        if self.cfg.enable_plan_scaffold:
            scaffold = ResearchPlanner.build_plan_scaffold()
            if isinstance(out[0], dict) and out[0].get("role") in ("system", "developer"):
                orig_sys = _content_to_text(out[0].get("content"))
                if "[SearchEvo Planning Discipline]" not in orig_sys:
                    out[0]["content"] = f"{orig_sys}\n\n{scaffold}" if orig_sys else scaffold
                    meta["plan_scaffold"] = True
                    with self._lock:
                        self.stats["plan_scaffolds_attached"] += 1
            else:
                out.insert(0, {"role": "system", "content": scaffold})
                meta["plan_scaffold"] = True
                with self._lock:
                    self.stats["plan_scaffolds_attached"] += 1

        # L2: Detect thrash / oscillation; if triggered, append concise nudge to trailing tool message
        # (never modifies earlier prefix, preserving KV cache up to the latest turn!)
        if self.cfg.enable_thrash_control:
            thrash = LoopControl.detect_thrash(
                out,
                window=self.cfg.thrash_window,
                repeat_threshold=self.cfg.thrash_repeat_threshold,
            )
            if thrash["detected"]:
                meta["thrash_detected"] = True
                meta["thrash_kinds"] = list(thrash["kinds"])
                should_inject = False
                with self._lock:
                    self.stats["thrash_detected"] += 1
                    cnt, last_len = self._thrash_nudges.get(cid, (0, -999))
                    if cnt < self.cfg.max_thrash_nudges_per_conv and (len(out) - last_len) >= self.cfg.min_turns_between_nudges * 2:
                        self._thrash_nudges[cid] = (cnt + 1, len(out))
                        self.stats["thrash_nudges_injected"] += 1
                        should_inject = True
                if should_inject and isinstance(out[-1], dict) and out[-1].get("role") == "tool":
                    ledger = EvidenceLedger.from_messages(out) if self.cfg.enable_evidence_ledger else None
                    nudge = LoopControl.build_corrective_nudge(thrash, ledger=ledger)
                    cur_c = _content_to_text(out[-1].get("content"))
                    out[-1]["content"] = f"{cur_c}\n\n{nudge}" if cur_c else nudge
                    meta["thrash_nudged"] = True

        return out, meta

    def assess_exit(self, messages: list[dict[str, Any]]) -> tuple[bool, str, dict[str, Any]]:
        """Evaluate L2 verify-before-exit gate augmented with L3 EvidenceLedger open failures."""
        if not self.cfg.enable_verify_before_exit:
            return False, "", {"should_nudge": False, "reasons": []}
        assessment = LoopControl.assess_exit_gate(
            messages,
            min_tool_turns=self.cfg.verify_min_turns,
            long_session_turns=self.cfg.verify_long_turns,
        )
        if not assessment["should_nudge"]:
            return False, "", assessment
        ledger = EvidenceLedger.from_messages(messages) if self.cfg.enable_evidence_ledger else None
        prompt = LoopControl.build_exit_gate_prompt(assessment, ledger=ledger)
        with self._lock:
            self.stats["exit_gates_triggered"] += 1
        return True, prompt, assessment
