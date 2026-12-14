#!/usr/bin/env python3
"""Unit & mock-HTTP tests for Mac Studio M5 Ultra Wave 19 Router Upgrades:
  1. Exact SymPy/Python stdlib math & STEM expression sanity verifier + -r5 math repair
  2. <think>-scoped ThinkingLoopGuard (batch + chunk-split streaming + zero false triggers outside <think>)
  3. Zero-Truncation Graceful Thinking-Budget Forcing (answer_room=4096 + official Qwen4 early-stop continuation)
  4. Mac-Studio-Exclusive 512 GiB Co-Resident 40L + 72L Heterogeneous-Depth Ensemble (-best4) + 40L fallback
  5. Smart -auto routing keeping broad-knowledge MCQ on pure d=1 + backwards-compatible aliases (-verify, /ready, /v1/messages)
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "router"))

import m5_intelligence as M5I  # noqa: E402
import qwen4_m5_router as R  # noqa: E402


class TestSymPyPythonMathVerifier(unittest.TestCase):
    def test_modulo_bounds_domain_equation_and_arithmetic_checks(self):
        # 1. Modulo residue bounds check
        p_mod = "Find the remainder when 2^100 is divided by 1000."
        r_mod_bad = M5I.verify_math_candidate(p_mod, r"After computing, the final answer is \boxed{1376}.")
        self.assertTrue(r_mod_bad.ran)
        self.assertEqual(r_mod_bad.passed, 0)
        self.assertTrue(any("modulo-1000" in i for i in r_mod_bad.issues), r_mod_bad.issues)

        r_mod_ok = M5I.verify_math_candidate(p_mod, r"After computing, the final answer is \boxed{376}.")
        self.assertTrue(r_mod_ok.ran)
        self.assertEqual(r_mod_ok.issues, [])

        # 2. Probability domain [0, 1] check (and ignore percentage prompts)
        p_prob = "What is the probability that two fair dice sum to 7?"
        r_prob_bad = M5I.verify_math_candidate(p_prob, r"Therefore \boxed{\frac{7}{6}}.")
        self.assertTrue(r_prob_bad.issues and "probability in [0, 1]" in r_prob_bad.issues[0])
        r_prob_ok = M5I.verify_math_candidate(p_prob, r"Therefore \boxed{\frac{1}{6}}.")
        self.assertEqual(r_prob_ok.issues, [])

        p_pct = "What is the probability as a percentage?"
        self.assertEqual(M5I.verify_math_candidate(p_pct, r"\boxed{50}").issues, [])

        # 3. Single-variable algebraic equation substitution
        p_eq = "Solve for x: 3x + 5 = 20."
        r_eq_bad = M5I.verify_math_candidate(p_eq, r"We obtain \boxed{4}.")
        self.assertTrue(r_eq_bad.ran)
        self.assertTrue(any("Equation substitution failed" in i for i in r_eq_bad.issues), r_eq_bad.issues)

        r_eq_ok = M5I.verify_math_candidate(p_eq, r"We obtain \boxed{5}.")
        self.assertTrue(r_eq_ok.ran)
        self.assertEqual(r_eq_ok.issues, [])

        # Quadratic + fractional root
        p_quad = "Solve for x: 2x^2 - 5x + 3 = 0."
        self.assertEqual(M5I.verify_math_candidate(p_quad, r"\boxed{\frac{3}{2}}").issues, [])
        self.assertTrue(M5I.verify_math_candidate(p_quad, r"\boxed{2}").issues)

        # 4. Inline arithmetic slip detection (and ignores approximations)
        r_arith_bad = M5I.verify_math_candidate(
            "Compute 17 * 23.",
            "Step 1: 17 * 23 = 381.\nFinal Answer: 381",
        )
        self.assertTrue(r_arith_bad.ran)
        self.assertTrue(any("391" in i and "381" in i for i in r_arith_bad.issues), r_arith_bad.issues)

        r_arith_approx = M5I.verify_math_candidate(
            "Approximate 1/3.",
            "Approximately 1 / 3 = 0.333.",
        )
        self.assertEqual(r_arith_approx.issues, [])

    def test_r5_repairs_math_slip_using_verifier(self):
        router = R.M5Qwen4Router(["http://127.0.0.1:18891"])
        backend = router.backends[0]
        req = {
            "model": "qwen4-35b-a3b-r5",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "Solve for x: 3x + 5 = 20."}],
        }
        p1_wrong = {"choices": [{"message": {"content": r"Subtracting gives 3x = 12, so \boxed{4}."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 30}}
        p2_fixed = {"choices": [{"message": {"content": r"Subtracting gives 3x = 15, so \boxed{5}."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 30}}
        seen = []

        def _fake(url, body, timeout=None):
            seen.append(body)
            return 200, json.dumps(p1_wrong if len(seen) == 1 else p2_fixed).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake):
            code, out = R.run_recurrent_loop(router, backend, req, 2)
        self.assertEqual(code, 200)
        self.assertIn(r"\boxed{5}", out["choices"][0]["message"]["content"])
        self.assertTrue(out["qwen4_loop"]["math_verified_repaired"])
        self.assertIn("Equation substitution failed", seen[1]["messages"][-1]["content"])


class TestThinkingLoopGuardAndZeroTruncation(unittest.TestCase):
    def test_loop_guard_strictly_scoped_to_think_tags_and_reasoning(self):
        guard = M5I.ThinkingLoopGuard(ngram_words=8, repeat_threshold=3, min_think_chars=120)

        # 1. Repetitive text OUTSIDE <think> MUST NEVER trigger!
        rep_answer = ("Row item alpha beta gamma delta epsilon zeta eta theta.\n") * 8
        res_out = guard.check_text(reasoning_text="", content_text=rep_answer)
        self.assertFalse(res_out.triggered)
        self.assertEqual(res_out.think_chars_scanned, 0)

        # 2. Repetitive text INSIDE reasoning_content triggers cleanly and preserves clean prefix
        loop_think = (
            "First let us set up the recurrence carefully.\n"
            + ("Wait let me double check whether the sign on term k flips again.\n") * 5
        )
        res_rc = guard.check_text(reasoning_text=loop_think, content_text="")
        self.assertTrue(res_rc.triggered)
        self.assertIn("First let us set up", res_rc.clean_think_prefix)
        self.assertLess(len(res_rc.clean_think_prefix), len(loop_think))

        # 3. Streaming incremental feed across split `<th` + `ink>` and `</th` + `ink>` chunk boundaries!
        guard.reset()
        chunks = [
            "Normal preface ",
            "<th",
            "ink>Step one setup.\n",
            "Checking the same broken boundary condition over and over again.\n",
            "Checking the same broken boundary condition over and over again.\n",
            "Checking the same broken boundary condition over and over again.\n",
            "</th",
            "ink>Final answer.",
        ]
        triggered = False
        for ch in chunks:
            act = guard.feed(content_delta=ch)
            if act.triggered:
                triggered = True
                break
        self.assertTrue(triggered)

        # 4. Streaming repetitive text AFTER </think> MUST NOT trigger!
        guard.reset()
        safe_chunks = [
            "<think>Short clean thought.</think>",
            "Repeated table row one two three four five six seven eight.\n" * 6,
        ]
        for ch in safe_chunks:
            self.assertFalse(guard.feed(content_delta=ch).triggered)

    def test_graceful_thinking_budget_and_early_stop_continuation_recovery(self):
        # 1. Budget reservation (answer_room=4096)
        b = M5I.apply_thinking_budget(
            {"model": "qwen4-35b-a3b", "max_tokens": 16384, "messages": []},
            answer_room=4096,
            force_budget_from_max_tokens=True,
        )
        self.assertEqual(b["thinking_token_budget"], 12288)

        # Disabled thinking -> untouched
        b_no = M5I.apply_thinking_budget(
            {"model": "qwen4-35b-a3b", "max_tokens": 16384, "reasoning_effort": "none", "messages": []},
            answer_room=4096,
            force_budget_from_max_tokens=True,
        )
        self.assertNotIn("thinking_token_budget", b_no)

        # 2. Mid-thought truncation (`finish_reason == "length"`, empty content, non-empty reasoning_content)
        trunc_resp = {
            "id": "r1",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "", "reasoning_content": "We computed sum = 1234."},
                "finish_reason": "length",
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12000},
        }
        cont_resp = {
            "id": "r2",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": r"\boxed{1234}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 200, "completion_tokens": 15},
        }
        seen_cont = []

        def _fake_post(url, body):
            seen_cont.append(body)
            return 200, json.dumps(cont_resp).encode("utf-8"), {}

        fixed, rec, reason = M5I.recover_truncated_thinking(
            _fake_post,
            "http://127.0.0.1:18891",
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Sum?"}]},
            trunc_resp,
            answer_room=4096,
        )
        self.assertTrue(rec)
        self.assertEqual(reason, "truncated_thinking")
        self.assertEqual(fixed["choices"][0]["message"]["content"], r"\boxed{1234}")
        self.assertEqual(fixed["usage"]["completion_tokens"], 12015)
        self.assertEqual(seen_cont[0]["thinking_token_budget"], 0)
        self.assertEqual(seen_cont[0]["max_tokens"], 4096)
        self.assertIn(M5I.QWEN4_EARLY_STOP_CONTINUATION, seen_cont[0]["messages"][-2]["content"])

    def test_streaming_sse_loop_guard_terminates_and_recovers(self):
        class _LoopySSEBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                raw = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    loop_line = "Wait let me re-verify the exact same intermediate step one more time.\n"
                    for i in range(12):
                        ev = {"choices": [{"index": 0, "delta": {"reasoning_content": f"Initial setup.\n" if i == 0 else loop_line}}]}
                        try:
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except OSError:
                            break
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    raw = json.dumps({
                        "id": "rec",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Recovered clean answer!"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        class _Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        b_srv = _Srv(("127.0.0.1", 0), _LoopySSEBackend)
        threading.Thread(target=b_srv.serve_forever, daemon=True).start()
        router = R.M5Qwen4Router([f"http://127.0.0.1:{b_srv.server_address[1]}"], stream_loop_guard=True)
        r_srv = _Srv(("127.0.0.1", 0), R.make_handler(router))
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
            body = json.dumps({"model": "qwen4-35b-a3b", "stream": True, "messages": [{"role": "user", "content": "Think"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", "replace")
            conn.close()
            self.assertEqual(resp.status, 200)
            self.assertIn("Recovered clean answer!", raw)
            self.assertIn("data: [DONE]", raw)
            self.assertGreaterEqual(router.stats["loop_guard_triggers"], 1)
        finally:
            r_srv.shutdown(); r_srv.server_close()
            b_srv.shutdown(); b_srv.server_close()


class TestHeterogeneousDepthEnsembleAndSmartAuto(unittest.TestCase):
    def test_best4_40l_plus_72l_heterogeneous_ensemble_and_graceful_fallback(self):
        # 1. With co-resident --loop-backend (72L) alongside 40L base backend:
        #    -best4 interleaves [40L, 72L, 40L, 72L] trajectories!
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_backend="http://127.0.0.1:18893",
        )
        seen_urls: list[str] = []
        answers = [r"\boxed{91}", r"\boxed{92}", r"\boxed{91}", r"\boxed{91}"]

        def _fake(url, body, timeout=None):
            idx = len(seen_urls)
            seen_urls.append(url)
            resp = {
                "choices": [{"message": {"content": answers[idx]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            }
            return 200, json.dumps(resp).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake):
            code, out = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": "13*7?"}]},
                4,
                "user:13*7?",
            )
        self.assertEqual(code, 200)
        self.assertEqual(out["qwen4_best_of_n"]["mode"], "majority_vote")
        self.assertEqual(out["qwen4_best_of_n"]["consensus"], "num:91")
        self.assertTrue(out["qwen4_best_of_n"]["heterogeneous_ensemble"])
        depths = out["qwen4_best_of_n"]["heterogeneous_depths"]
        self.assertEqual(depths.count("40L"), 2, depths)
        self.assertEqual(depths.count("72L"), 2, depths)
        self.assertTrue(any(":18891/" in u for u in seen_urls))
        self.assertTrue(any(":18893/" in u for u in seen_urls))
        self.assertEqual(router.backends[0].inflight, 0)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

        # 2. 3-then-1 unanimity across heterogeneous depths ([40L, 72L, 40L]) skips 4th call & releases 72L slot!
        seen_u: list[str] = []

        def _fake_unam(url, body, timeout=None):
            seen_u.append(url)
            return 200, json.dumps({"choices": [{"message": {"content": "ANSWER: C"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_unam):
            code_u, out_u = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": "Pick A-D"}]},
                4,
                "user:unam_het",
            )
        self.assertEqual(code_u, 200)
        self.assertEqual(len(seen_u), 3)
        self.assertTrue(out_u["qwen4_best_of_n"]["heterogeneous_ensemble"])
        self.assertEqual(sorted(out_u["qwen4_best_of_n"]["heterogeneous_depths"]), ["40L", "40L", "72L"])
        self.assertEqual(router.backends[0].inflight, 0)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

        # 3. Graceful fallback when no --loop-backend is configured -> pure 40L ensemble, 0 errors
        router_40 = R.M5Qwen4Router(backends=["http://127.0.0.1:18891"])
        with mock.patch.object(R, "_post_json", side_effect=_fake_unam):
            code_fb, out_fb = R.run_best_of_n_consensus(
                router_40,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": "Pick A-D"}]},
                4,
                "user:40only",
            )
        self.assertEqual(code_fb, 200)
        self.assertFalse(out_fb["qwen4_best_of_n"]["heterogeneous_ensemble"])
        self.assertEqual(out_fb["qwen4_best_of_n"]["heterogeneous_depths"], ["40L", "40L", "40L"])

    def test_auto_keeps_broad_knowledge_mcq_on_pure_d1_and_routes_hard_algo_to_72l(self):
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_backend="http://127.0.0.1:18893",
        )
        # Broad-knowledge humanities MCQ -> MUST stay pure d=1 (auto_d1), pool=None
        _, pool_hum, tag_hum = R.apply_auto_routing(
            {
                "model": "qwen4-35b-a3b-auto",
                "messages": [{"role": "user", "content": "Which treaty ended the Thirty Years' War in 1648? (A) Utrecht (B) Westphalia (C) Vienna (D) Versailles"}],
            },
            router,
        )
        self.assertEqual(tag_hum, "auto_d1")
        self.assertIsNone(pool_hum)

        # Hard algorithmic DP prompt -> routes to co-resident 72L loop backend!
        _, pool_algo, tag_algo = R.apply_auto_routing(
            {
                "model": "qwen4-35b-a3b-auto",
                "messages": [{"role": "user", "content": "Solve using dynamic programming and segment tree modulo 1000000007."}],
            },
            router,
        )
        self.assertEqual(tag_algo, "auto_hard_t3")
        self.assertIs(pool_algo, router.loop_t3_backends)

    def test_backwards_compat_verify_ready_and_anthropic_messages(self):
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b-verify"}, None), 2)
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b", "loop_verify": True}, None), 2)
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b"}, {"X-Qwen4-Loop-Verify": "1"}), 2)

        class _AnthropicEcho(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            last_path = ""
            last_headers = {}

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                raw = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                _AnthropicEcho.last_path = self.path
                _AnthropicEcho.last_headers = dict(self.headers.items())
                cl = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(cl)
                raw = json.dumps({"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "hello"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class _Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        b_srv = _Srv(("127.0.0.1", 0), _AnthropicEcho)
        threading.Thread(target=b_srv.serve_forever, daemon=True).start()
        router = R.M5Qwen4Router(backends=[f"http://127.0.0.1:{b_srv.server_address[1]}"])
        r_srv = _Srv(("127.0.0.1", 0), R.make_handler(router))
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
            conn.request("GET", "/ready")
            r_ready = conn.getresponse()
            self.assertEqual(r_ready.status, 200)
            self.assertEqual(json.loads(r_ready.read())["status"], "ok")

            payload = json.dumps({"model": "qwen4-35b-a3b", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn.request(
                "POST",
                "/v1/messages",
                body=payload,
                headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
            )
            r_anth = conn.getresponse()
            j_anth = json.loads(r_anth.read())
            conn.close()
            self.assertEqual(r_anth.status, 200)
            self.assertEqual(j_anth["type"], "message")
            self.assertEqual(_AnthropicEcho.last_path, "/v1/messages")
            self.assertEqual(router.stats["anthropic_requests"], 1)
        finally:
            r_srv.shutdown(); r_srv.server_close()
            b_srv.shutdown(); b_srv.server_close()


if __name__ == "__main__":
    unittest.main()
