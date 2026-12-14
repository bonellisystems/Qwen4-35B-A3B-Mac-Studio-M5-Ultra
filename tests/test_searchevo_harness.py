#!/usr/bin/env python3
"""Comprehensive unit & E2E tests for SearchEvo 4-Layer Evolvable Agent Harness (L4 -> L1)."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "router"))
sys.path.insert(0, str(ROOT / "scripts"))

import context_compaction as CC  # noqa: E402
import vulcan_proxy as VP  # noqa: E402
from harness.searchevo_harness import (  # noqa: E402
    EvidenceLedger,
    EvolutionRunner,
    HarnessConfig,
    LoopControl,
    ResearchPlanner,
    RetrievalTools,
    SearchEvoHarness,
    is_searchevo_requested,
)
from sim.sim_memory import SIMMemory  # noqa: E402


class TestSearchEvoL4RetrievalTools(unittest.TestCase):
    def test_read_file_slice_bounded_and_numbered(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "sample.py"
            fp.write_text("\n".join(f"line_{i} = {'x' * 50}" for i in range(1, 201)), encoding="utf-8")

            res = RetrievalTools.read_file_slice(fp, start_line=10, end_line=150, max_chars=900)
            self.assertTrue(res["ok"])
            self.assertEqual(res["start_line"], 10)
            self.assertTrue(res["truncated"])
            self.assertLess(res["end_line"], 150)
            self.assertLessEqual(len(res["content"]), 1100)
            self.assertIn("   10: line_10", res["content"])

            missing = RetrievalTools.read_file_slice(Path(td) / "nope.py")
            self.assertFalse(missing["ok"])

    def test_search_symbol_skips_ignored_and_binary_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("target_symbol_xyz = 1\n", encoding="utf-8")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "mod.py").write_text("target_symbol_xyz = 2\n", encoding="utf-8")
            (root / "blob.bin").write_bytes(b"\x00\x01target_symbol_xyz\x00")
            (root / "src").mkdir()
            (root / "src" / "engine.py").write_text(
                "def helper():\n    return 1\n\ndef target_symbol_xyz(a):\n    return a + 1\n",
                encoding="utf-8",
            )

            res = RetrievalTools.search_symbol(root, r"def target_symbol_xyz", extensions=(".py",), max_chars=2000)
            self.assertTrue(res["ok"])
            self.assertEqual(res["match_count"], 1)
            self.assertEqual(res["matches"][0]["file"], "src/engine.py")
            self.assertEqual(res["matches"][0]["line"], 4)
            self.assertIn("src/engine.py:4>", res["content"])

    def test_digest_test_output_compresses_20kb_dump_into_structured_summary(self):
        noise = "\n".join(f"verbose debug log line {i:04d} " + ("z" * 60) for i in range(300))
        raw = repr({
            "exit_code": 1,
            "stdout": (
                noise
                + "\nPASSED tests/test_core.py::test_fast\n"
                + "FAILED tests/test_core.py::test_edge_case - AssertionError: expected 42 got 41\n"
                + "Traceback (most recent call last):\n"
                + '  File "src/core.py", line 88, in compute\n'
                + "    assert out == 42\n"
                + "AssertionError: expected 42 got 41\n"
                + "=== 1 failed, 12 passed in 0.42s ===\n"
            ),
            "stderr": "",
        })
        self.assertGreater(len(raw), 20_000)
        dig = RetrievalTools.digest_test_output(raw, max_chars=2400)
        self.assertEqual(dig["status"], "fail")
        self.assertEqual(dig["exit_code"], 1)
        self.assertEqual(dig["passed_count"], 12)
        self.assertEqual(dig["failed_count"], 1)
        self.assertIn("tests/test_core.py::test_edge_case", dig["failing_tests"])
        self.assertIn("tests/test_core.py::test_fast", dig["passing_tests"])
        self.assertTrue(any("AssertionError" in e for e in dig["error_signatures"]))
        self.assertLessEqual(len(dig["compact_text"]), 2400)
        self.assertIn("test_edge_case", dig["compact_text"])


class TestSearchEvoL3EvidenceLedger(unittest.TestCase):
    def test_ledger_extracts_facts_tests_files_and_ruled_out_deterministically(self):
        msgs = [
            {"role": "system", "content": "Agent"},
            {"role": "user", "content": "Fix parser"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/parser.py","start_line":1,"end_line":40}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "def parse_header(buf):\n    return buf.strip()\n"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"src/parser.py"}'}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "{'exit_code': 0, 'stdout': 'patched src/parser.py'}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd":"pytest tests/test_parser.py"}'}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c3",
                "content": "{'exit_code': 1, 'stdout': 'PASSED tests/test_parser.py::test_ok\\nFAILED tests/test_parser.py::test_empty - ValueError: empty\\n1 failed, 1 passed'}",
            },
        ]
        l1 = EvidenceLedger.from_messages(msgs)
        l2 = EvidenceLedger.from_messages(msgs)
        self.assertEqual(l1.render_block(), l2.render_block())
        self.assertIn("src/parser.py", l1.files_edited)
        self.assertEqual(l1.test_matrix["tests/test_parser.py::test_empty"].status, "fail")
        self.assertEqual(l1.test_matrix["tests/test_parser.py::test_ok"].status, "pass")
        self.assertTrue(l1.ruled_out)
        block = l1.render_block(max_chars=1800)
        self.assertIn("[SEARCHEVO_EVIDENCE_LEDGER]", block)
        self.assertIn("tests/test_parser.py::test_empty", block)
        self.assertIn("ruled_out_attempts:", block)


class TestSearchEvoL2LoopControl(unittest.TestCase):
    def test_detects_identical_repeat_oscillation_and_zero_progress_errors(self):
        # 1. Identical repeated tool call
        rep_msgs = [{"role": "user", "content": "debug"}]
        for i in range(4):
            rep_msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"r{i}", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd":"pytest -k foo"}'}}],
            })
            rep_msgs.append({"role": "tool", "tool_call_id": f"r{i}", "content": "{'exit_code': 1, 'stdout': 'AssertionError: bad foo'}"})
        d_rep = LoopControl.detect_thrash(rep_msgs, repeat_threshold=3)
        self.assertTrue(d_rep["detected"])
        self.assertIn("identical_tool_repeat", d_rep["kinds"])
        self.assertIn("zero_progress_errors", d_rep["kinds"])
        nudge = LoopControl.build_corrective_nudge(d_rep, ledger=EvidenceLedger.from_messages(rep_msgs))
        self.assertIn("[LoopControl Notice]", nudge)
        self.assertIn("[SEARCHEVO_EVIDENCE_LEDGER]", nudge)

        # 2. Alternating A -> B -> A -> B oscillation
        osc_msgs = [{"role": "user", "content": "fix"}]
        seq = [
            ("edit_file", '{"path":"a.py","val":1}'),
            ("edit_file", '{"path":"a.py","val":2}'),
            ("edit_file", '{"path":"a.py","val":1}'),
            ("edit_file", '{"path":"a.py","val":2}'),
        ]
        for i, (fn, args) in enumerate(seq):
            osc_msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"o{i}", "type": "function", "function": {"name": fn, "arguments": args}}],
            })
            osc_msgs.append({"role": "tool", "tool_call_id": f"o{i}", "content": "{'exit_code': 0, 'stdout': 'ok'}"})
        d_osc = LoopControl.detect_thrash(osc_msgs, repeat_threshold=3)
        self.assertTrue(d_osc["detected"])
        self.assertIn("oscillation", d_osc["kinds"])

        # 3. Healthy progressing session -> NOT detected
        ok_msgs = [{"role": "user", "content": "build"}]
        for i in range(4):
            ok_msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"h{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}],
            })
            ok_msgs.append({"role": "tool", "tool_call_id": f"h{i}", "content": "{'exit_code': 0, 'stdout': 'ok'}"})
        self.assertFalse(LoopControl.detect_thrash(ok_msgs)["detected"])


class TestSearchEvoL1PlannerAndEvolutionRunner(unittest.TestCase):
    def test_planner_scaffold_and_hypothesis_parsing(self):
        sc = ResearchPlanner.build_plan_scaffold("Optimize kqueue parser")
        self.assertIn("[SearchEvo Planning Discipline]", sc)
        self.assertIn("Optimize kqueue parser", sc)

        hyps = ResearchPlanner.extract_hypotheses(
            "H1: Off-by-one in slice boundary [confirmed]\n"
            "H2: Socket timeout too short [ruled out]\n"
            "- Hypothesis 3: Check UTF-8 escape alignment\n"
        )
        self.assertEqual(len(hyps), 3)
        self.assertEqual([h["status"] for h in hyps], ["confirmed", "ruled_out", "open"])

    def test_evolution_runner_accept_reject_invalidate_and_sim_logging(self):
        with tempfile.TemporaryDirectory() as td:
            mem = SIMMemory(Path(td) / "memory.jsonl")
            runner = EvolutionRunner(mem)
            ctx = {"model": "Qwen4-35B-A3B", "quant": "PLAIN8", "engine_sha": "8fd077bc", "benchmark": "locked-eval-v1"}

            # 1. ACCEPT (retained)
            d1 = runner.propose_and_evaluate(
                candidate_id="evo-l4-001",
                layer="L4",
                problem_cluster="retrieval_budget",
                context=ctx,
                hypothesis="Structured test digest improves pass rate",
                patch_summary="Added compact traceback digest in L4",
                predicted_outcome="+0.05 pass rate",
                eval_fn=lambda: 0.85,
                baseline_score=0.80,
                guard_fn=lambda: True,
                regression_guard="Keep digest <= 3600 chars",
            )
            self.assertEqual((d1.gate, d1.verdict), ("ACCEPT", "retained"))

            # 2. REJECT (discarded)
            d2 = runner.propose_and_evaluate(
                candidate_id="evo-l3-002",
                layer="L3",
                problem_cluster="evidence_memory",
                context=ctx,
                hypothesis="Drop all facts after 2 turns",
                patch_summary="Aggressive ledger eviction",
                predicted_outcome="Shorter prompts",
                eval_fn=lambda: 0.72,
                baseline_score=0.85,
                guard_fn=lambda: True,
                regression_guard="Keep ledger append-only before watermark",
            )
            self.assertEqual((d2.gate, d2.verdict), ("REJECT", "discarded"))

            # 3. INVALIDATE on regression guard failure (discarded)
            d3 = runner.propose_and_evaluate(
                candidate_id="evo-l2-003",
                layer="L2",
                problem_cluster="loop_control",
                context=ctx,
                hypothesis="Rewrite earlier assistant messages",
                patch_summary="Mutated prefix history",
                predicted_outcome="Lower latency",
                eval_fn=lambda: 0.99,
                baseline_score=0.85,
                guard_fn=lambda: False,
                regression_guard="Never mutate prefix before watermark",
            )
            self.assertEqual((d3.gate, d3.verdict), ("INVALIDATE", "discarded"))
            self.assertFalse(d3.guard_passed)

            # 4. INVALIDATE on multi-layer mutation violation (1 primary layer per iteration!)
            d4 = runner.propose_and_evaluate(
                candidate_id="evo-l1-004",
                layer="L1",
                touched_layers=["L1", "L4"],
                problem_cluster="planning",
                context=ctx,
                hypothesis="Simultaneous L1+L4 edit",
                patch_summary="Mixed edit",
                predicted_outcome="Higher score",
                eval_fn=lambda: 0.95,
                baseline_score=0.85,
                regression_guard="Evolve strictly 1 primary layer per iteration",
            )
            self.assertEqual((d4.gate, d4.verdict), ("INVALIDATE", "discarded"))

            inv = mem.verify_invariants(check_opsec=True)
            self.assertTrue(inv["ok"], inv["issues"])
            self.assertEqual(inv["total_records"], 4)
            self.assertEqual(len(mem.query(verdict="retained")), 1)
            self.assertEqual(len(mem.query(verdict="discarded")), 3)


class TestVulcanProxySearchEvoAndAnswerRoomE2E(unittest.TestCase):
    def test_proxy_opt_in_searchevo_off_by_default_and_on_with_flag(self):
        class _ScriptedUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            seen = []

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                _ScriptedUpstream.seen.append(body)
                # Simulate mid-thought truncation on call 1 when answer_room test sends `trigger_trunc`
                if body.get("max_tokens") == 12000 and len(_ScriptedUpstream.seen) == 1:
                    resp = {
                        "id": "t1",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "", "reasoning_content": "Partial chain of thought..."},
                            "finish_reason": "length",
                        }],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 8000},
                    }
                else:
                    resp = {
                        "id": "t2",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "Clean recovered answer 42."},
                            "finish_reason": "stop",
                        }],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 25},
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class _Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.assertFalse(is_searchevo_requested({"messages": []}))
        self.assertTrue(is_searchevo_requested({"messages": []}, {"X-Qwen4-SearchEvo-Harness": "1"}))

        up = _Srv(("127.0.0.1", 0), _ScriptedUpstream)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()

        # Proxy 1: Default OFF (baseline untouched)
        p_off = _Srv(("127.0.0.1", 0), VP.make_handler(f"http://127.0.0.1:{up_port}", VP.ReasoningCache()))
        # Proxy 2: Opt-in --searchevo-harness + --answer-room 4096
        cache_on = VP.ReasoningCache()
        p_on = _Srv(
            ("127.0.0.1", 0),
            VP.make_handler(
                f"http://127.0.0.1:{up_port}",
                cache_on,
                searchevo_default=True,
                answer_room=4096,
            ),
        )
        threading.Thread(target=p_off.serve_forever, daemon=True).start()
        threading.Thread(target=p_on.serve_forever, daemon=True).start()

        def _post(port: int, payload: dict):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                return r.status, json.loads(r.read().decode("utf-8"))
            finally:
                conn.close()

        try:
            tools = [{"type": "function", "function": {"name": "run_command"}}]
            base_msgs = [
                {"role": "system", "content": "Base sys"},
                {"role": "user", "content": "Fix bug"},
            ]
            # OFF by default -> untouched system prompt & no thinking_token_budget injected
            _ScriptedUpstream.seen.clear()
            st_off, _ = _post(p_off.server_address[1], {"model": "qwen4-35b-a3b", "max_tokens": 10000, "messages": base_msgs, "tools": tools})
            self.assertEqual(st_off, 200)
            self.assertEqual(_ScriptedUpstream.seen[0]["messages"][0]["content"], "Base sys")
            self.assertNotIn("thinking_token_budget", _ScriptedUpstream.seen[0])

            # ON -> L1 scaffold attached, thinking_token_budget = 12000 - 4096 = 7904, and mid-thought truncation recovers!
            _ScriptedUpstream.seen.clear()
            st_on, out_on = _post(p_on.server_address[1], {"model": "qwen4-35b-a3b", "max_tokens": 12000, "messages": base_msgs, "tools": tools})
            self.assertEqual(st_on, 200)
            self.assertEqual(len(_ScriptedUpstream.seen), 2)
            self.assertIn("[SearchEvo Planning Discipline]", _ScriptedUpstream.seen[0]["messages"][0]["content"])
            self.assertEqual(_ScriptedUpstream.seen[0]["thinking_token_budget"], 7904)
            self.assertIn("Considering the limited time by the user", _ScriptedUpstream.seen[1]["messages"][-2]["content"])
            self.assertEqual(out_on["choices"][0]["message"]["content"], "Clean recovered answer 42.")
            self.assertTrue(out_on["qwen4_truncation_recovery"]["recovered"])
            self.assertEqual(cache_on.stats["truncation_recoveries"], 1)
        finally:
            p_off.shutdown(); p_off.server_close()
            p_on.shutdown(); p_on.server_close()
            up.shutdown(); up.server_close()


if __name__ == "__main__":
    unittest.main()
