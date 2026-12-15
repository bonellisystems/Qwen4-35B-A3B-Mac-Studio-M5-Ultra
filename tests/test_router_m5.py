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

    def test_r5_co_resident_40l_to_72l_escalation_and_zero_latency_clean_pass(self):
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_backend="http://127.0.0.1:18893",
            loop_t3_model="qwen4-loop-72l",
        )
        base_b = router.backends[0]
        prompt = (
            "Write `cube(n)` returning n**3.\n"
            "```python\nassert cube(2) == 8\nassert cube(-3) == -27\n```"
        )
        req = {
            "model": "qwen4-35b-a3b-r5",
            "reasoning_effort": "xhigh",
            "max_tokens": 32768,
            "messages": [{"role": "user", "content": prompt}],
        }
        p_ok = {"choices": [{"message": {"content": "```python\ndef cube(n):\n    return n ** 3\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 20}}
        p_bad = {"choices": [{"message": {"content": "```python\ndef cube(n):\n    return n * 3\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 20}}

        # 1) Clean Attempt 1 stays 100% on fast 40L (zero 72L latency penalty!)
        seen_clean: list[str] = []

        def _fake_clean(url, body, timeout=None):
            seen_clean.append(url)
            return 200, json.dumps(p_ok).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_clean):
            code_c, out_c = R.run_recurrent_loop(router, base_b, req, 2)
        self.assertEqual(code_c, 200)
        self.assertEqual(len(seen_clean), 1)
        self.assertIn(":18891/", seen_clean[0])
        self.assertFalse(out_c["qwen4_loop"]["escalated_72l"])
        self.assertEqual(out_c["qwen4_loop"]["attempt_depths"], ["40L"])
        self.assertEqual(router.stats["r5_72l_escalations"], 0)

        # 2) Failing Attempt 1 escalates Attempt 2 to co-resident 72L and repairs cleanly!
        seen_esc: list[tuple[str, str]] = []

        def _fake_esc(url, body, timeout=None):
            seen_esc.append((url, body.get("model", "")))
            return 200, json.dumps(p_bad if len(seen_esc) == 1 else p_ok).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_esc):
            code_e, out_e = R.run_recurrent_loop(router, base_b, req, 2)
        self.assertEqual(code_e, 200)
        self.assertEqual(len(seen_esc), 2)
        self.assertIn(":18891/", seen_esc[0][0])
        self.assertIn(":18893/", seen_esc[1][0])
        self.assertEqual(seen_esc[1][1], "qwen4-loop-72l")
        self.assertTrue(out_e["qwen4_loop"]["escalated_72l"])
        self.assertTrue(out_e["qwen4_loop"]["code_example_repaired"])
        self.assertEqual(out_e["qwen4_loop"]["attempt_depths"], ["40L", "72L"])
        self.assertEqual(router.stats["r5_72l_escalations"], 1)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

        # 3) Multi-attempt schedule uses [40L, 72L, 72L, 40L, 72L] for depth diversity!
        seen_5: list[str] = []

        def _fake_5(url, body, timeout=None):
            seen_5.append(url)
            return 200, json.dumps(p_ok if len(seen_5) == 5 else p_bad).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_5):
            code_5, out_5 = R.run_recurrent_loop(router, base_b, req, 2)
        self.assertEqual(code_5, 200)
        self.assertEqual(out_5["qwen4_loop"]["attempt_depths"], ["40L", "72L", "72L", "40L", "72L"])
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

        # 4) Graceful fallback to 40L if 72L raises transiently during escalation
        seen_fb: list[str] = []

        def _fake_fb(url, body, timeout=None):
            seen_fb.append(url)
            if ":18893/" in url:
                raise ConnectionError("72L restarting")
            return 200, json.dumps(p_bad if len(seen_fb) == 1 else p_ok).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_fb):
            code_fb, out_fb = R.run_recurrent_loop(router, base_b, req, 2)
        self.assertEqual(code_fb, 200)
        self.assertIn("n ** 3", out_fb["choices"][0]["message"]["content"])
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

    def test_enhanced_draft07_formats_and_general_tool_selection_irrelevance_audit(self):
        router = R.M5Qwen4Router(["http://127.0.0.1:18891"])

        # 1) Single-turn tool dispatch caps global xhigh -> low; multi-turn agent keeps xhigh!
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather_current",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "date": {"type": "string", "format": "date", "description": "Date in YYYY-MM-DD"},
                            "contact": {"type": "string", "format": "email"},
                        },
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather_forecast",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer", "minimum": 1, "maximum": 14},
                        },
                        "required": ["city", "days"],
                    },
                },
            },
        ]
        mod_st, _, tag_st = R.apply_auto_routing(
            {
                "model": "qwen4-35b-a3b-auto",
                "reasoning_effort": "xhigh",
                "messages": [{"role": "user", "content": "Check 5-day forecast for Kyoto"}],
                "tools": tools,
            },
            router,
        )
        self.assertEqual(tag_st, "auto_tools_low")
        self.assertEqual(mod_st["reasoning_effort"], "low")
        self.assertEqual(mod_st["temperature"], 0.0)

        # Multi-turn agentic session (has role="tool") preserves caller's xhigh!
        mod_mt, _, _ = R.apply_auto_routing(
            {
                "model": "qwen4-35b-a3b-auto",
                "reasoning_effort": "xhigh",
                "messages": [
                    {"role": "user", "content": "Debug repo"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather_current", "arguments": '{"city":"Kyoto"}'}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                ],
                "tools": tools,
            },
            router,
        )
        self.assertEqual(mod_mt["reasoning_effort"], "xhigh")

        # 2) Draft-07 format validation catches bad date & email formats
        bad_fmt = [{"id": "c1", "type": "function", "function": {"name": "get_weather_current", "arguments": '{"city":"Kyoto","date":"05/12/2025","contact":"not-an-email"}'}}]
        fmt_errs = R.validate_tool_calls_against_schema(bad_fmt, tools)
        self.assertTrue(any("format 'date'" in e for e in fmt_errs), fmt_errs)
        self.assertTrue(any("format 'email'" in e for e in fmt_errs), fmt_errs)

        # 3) Competing sibling tool check detects get_weather_forecast when user asked for 5-day forecast!
        wrong_sibling = [{"id": "c1", "type": "function", "function": {"name": "get_weather_current", "arguments": '{"city":"Kyoto"}'}}]
        risks_sib, pres_sib, ref_sib = R._detect_tool_call_audit_risks(
            "What is the 5 days weather forecast for Kyoto?", wrong_sibling, tools
        )
        self.assertTrue(any("Alternative tool candidate" in r and "get_weather_forecast" in r for r in risks_sib), risks_sib)
        self.assertTrue(pres_sib)
        self.assertFalse(ref_sib)

        # Audit with allow_tool_switch=True accepts switching to get_weather_forecast!
        orig_resp = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": wrong_sibling}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}
        fixed_tc = [{"id": "c2", "type": "function", "function": {"name": "get_weather_forecast", "arguments": '{"city":"Kyoto","days":5}'}}]
        fixed_resp = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": fixed_tc}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 90, "completion_tokens": 20}}
        with mock.patch.object(R, "_post_json", return_value=(200, json.dumps(fixed_resp).encode(), {})):
            aud_out, changed, _ = R._audit_tool_calls_once(
                router,
                router.backends[0],
                {"model": "qwen4-35b-a3b-auto", "messages": [{"role": "user", "content": "What is the 5 days weather forecast for Kyoto?"}], "tools": tools},
                orig_resp,
                risks_sib,
                preserve_call_count=pres_sib,
                allow_refusal=ref_sib,
                allow_tool_switch=True,
            )
        self.assertTrue(changed)
        self.assertEqual(aud_out["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather_forecast")

        # 4) Fabricated placeholder required string triggers allow_refusal=True (protects irrelevance!)
        irrel_tools = [{
            "type": "function",
            "function": {
                "name": "send_invoice",
                "parameters": {
                    "type": "object",
                    "properties": {"recipient_email": {"type": "string"}, "invoice_id": {"type": "string"}},
                    "required": ["recipient_email", "invoice_id"],
                },
            },
        }]
        fab_call = [{"id": "c1", "type": "function", "function": {"name": "send_invoice", "arguments": '{"recipient_email":"user@example.com","invoice_id":"unknown"}'}}]
        risks_ir, pres_ir, ref_ir = R._detect_tool_call_audit_risks("Tell me a joke about cats.", fab_call, irrel_tools)
        self.assertTrue(ref_ir, risks_ir)
        self.assertFalse(pres_ir)

        # 5) Accidental duplicate identical parallel calls detected (allows dedup without full refusal!)
        dup_calls = [
            {"id": "c1", "type": "function", "function": {"name": "get_weather_current", "arguments": '{"city":"Kyoto"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather_current", "arguments": '{"city":"Kyoto"}'}},
        ]
        risks_dup, pres_dup, ref_dup = R._detect_tool_call_audit_risks("Check current weather in Kyoto", dup_calls, tools)
        self.assertTrue(any("Duplicate identical tool call" in r for r in risks_dup), risks_dup)
        self.assertFalse(pres_dup)
        self.assertFalse(ref_dup)


class TestR5CompetitiveDifferentialStressVerifier(unittest.TestCase):
    def test_r5_differential_oracle_catches_minimal_edge_case_and_escalates_72l(self):
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_backend="http://127.0.0.1:18893",
            loop_t3_model="qwen4-loop-72l",
        )
        base_b = router.backends[0]
        prompt = (
            "Given N and an array of N integers (which may be negative), print the maximum sum "
            "of a non-empty contiguous subarray.\n\n"
            "Sample Input 1:\n"
            "3\n1 2 3\n"
            "Sample Output 1:\n"
            "6\n"
        )
        req = {
            "model": "qwen4-35b-a3b-r5",
            "max_tokens": 8192,  # <16384: verifies <=3-sample stdin_stdout stress gate fires automatically!
            "messages": [{"role": "user", "content": prompt}],
        }
        # Attempt 1 (40L): buggy Kadane (initializes best=0, so fails on all-negative inputs, yet passes sample!)
        p1_buggy = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "import sys\n"
                        "data = list(map(int, sys.stdin.read().split()))\n"
                        "n, arr = data[0], data[1:1+data[0]]\n"
                        "best = 0\n"
                        "cur = 0\n"
                        "for x in arr:\n"
                        "    cur = max(0, cur + x)\n"
                        "    best = max(best, cur)\n"
                        "print(best)\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 60, "completion_tokens": 45},
        }
        # Stress oracle script: valid brute(inp) + 35 small cases with a longer failing case BEFORE minimal N=1 [-5]
        stress_resp = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "import random\n"
                        "def brute(inp):\n"
                        "    vals = list(map(int, inp.split()))\n"
                        "    n, a = vals[0], vals[1:1+vals[0]]\n"
                        "    ans = -10**18\n"
                        "    for i in range(n):\n"
                        "        s = 0\n"
                        "        for j in range(i, n):\n"
                        "            s += a[j]\n"
                        "            if s > ans:\n"
                        "                ans = s\n"
                        "    return str(ans) + '\\n'\n"
                        "def gen_small():\n"
                        "    rng = random.Random(42)\n"
                        "    cases = ['6\\n-9 -8 -7 -6 -5 -4\\n', '3\\n1 2 3\\n', '1\\n-5\\n', '2\\n-3 -2\\n']\n"
                        "    for _ in range(32):\n"
                        "        n = rng.randint(1, 6)\n"
                        "        arr = [rng.randint(-10, 10) for _ in range(n)]\n"
                        "        cases.append(f'{n}\\n' + ' '.join(map(str, arr)) + '\\n')\n"
                        "    return cases\n"
                        "def gen_large():\n"
                        "    return '2000\\n' + ' '.join(['-1'] * 2000) + '\\n'\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 110},
        }
        # Attempt 2 (72L): repaired Kadane starting at arr[0]
        p2_fixed = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "import sys\n"
                        "data = list(map(int, sys.stdin.read().split()))\n"
                        "n, arr = data[0], data[1:1+data[0]]\n"
                        "best = cur = arr[0]\n"
                        "for x in arr[1:]:\n"
                        "    cur = max(x, cur + x)\n"
                        "    best = max(best, cur)\n"
                        "print(best)\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 200, "completion_tokens": 55},
        }

        calls: list[tuple[str, dict]] = []

        def _fake_post(url, body, timeout=None):
            calls.append((url, body))
            idx = len(calls)
            if idx == 1:
                return 200, json.dumps(p1_buggy).encode(), {}
            if idx == 2:
                return 200, json.dumps(stress_resp).encode(), {}
            return 200, json.dumps(p2_fixed).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_post):
            code, out = R.run_recurrent_loop(router, base_b, req, 2)

        self.assertEqual(code, 200)
        # Exactly 3 calls: Attempt 1 (40L), 1 bounded stress synthesis (72L), Attempt 2 repair (72L); cached stress reused!
        self.assertEqual(len(calls), 3)
        self.assertIn(":18891/", calls[0][0])
        self.assertIn(":18893/", calls[1][0])
        self.assertIn(":18893/", calls[2][0])

        # Verify shortest-first minimal counterexample ('1\n-5\n' -> brute='-5', cand='0') was sent to 72L!
        repair_msg = calls[2][1]["messages"][-1]["content"]
        self.assertIn("counterexample", repair_msg.lower())
        self.assertIn("1\\n-5", repair_msg)
        self.assertIn("'-5'", repair_msg)
        self.assertIn("'0'", repair_msg)

        ql = out["qwen4_loop"]
        self.assertTrue(ql["stress_test_checked"])
        self.assertTrue(ql["stress_oracle_verified"])
        self.assertFalse(ql["stress_oracle_discarded"])
        self.assertTrue(ql["stress_counterexample_found"])
        self.assertTrue(ql["stress_test_repaired"])
        self.assertTrue(ql["escalated_72l"])
        self.assertTrue(ql["verified_clean"])
        self.assertEqual(ql["attempt_depths"], ["40L", "72L"])
        self.assertIn("best = cur = arr[0]", out["choices"][0]["message"]["content"])
        self.assertEqual(router.stats["stress_oracle_verified"], 1)
        self.assertEqual(router.stats["stress_counterexamples_caught"], 1)
        self.assertEqual(router.stats["stress_test_repairs"], 1)
        self.assertEqual(router.stats["r5_72l_escalations"], 1)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

    def test_r5_buggy_or_slow_oracle_safely_discarded_preserving_candidate(self):
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_backend="http://127.0.0.1:18893",
            loop_t3_model="qwen4-loop-72l",
        )
        base_b = router.backends[0]
        prompt = (
            "Read two integers a and b and print a + b.\n\n"
            "Sample Input 1:\n"
            "3 4\n"
            "Sample Output 1:\n"
            "7\n"
        )
        req = {
            "model": "qwen4-35b-a3b-r5",
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": prompt}],
        }
        p1_good = {
            "choices": [{
                "message": {"content": "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 30, "completion_tokens": 25},
        }
        # Buggy oracle disagrees on public sample ('3 4' -> returns '999' instead of '7') AND emits garbage input!
        buggy_oracle_resp = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "def brute(inp):\n"
                        "    return '999\\n'\n"
                        "def gen_small():\n"
                        "    return ['0 5\\n', 'not_two_ints\\n']\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 60, "completion_tokens": 40},
        }
        calls: list[str] = []

        def _fake_post(url, body, timeout=None):
            calls.append(url)
            if len(calls) == 1:
                return 200, json.dumps(p1_good).encode(), {}
            return 200, json.dumps(buggy_oracle_resp).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_post):
            code, out = R.run_recurrent_loop(router, base_b, req, 2)

        self.assertEqual(code, 200)
        self.assertEqual(len(calls), 2)  # Attempt 1 + 1 stress call; NO unnecessary repair!
        ql = out["qwen4_loop"]
        self.assertEqual(ql["passes_executed"], 1)
        self.assertFalse(ql["revised"])
        self.assertFalse(ql["escalated_72l"])
        self.assertTrue(ql["verified_clean"])
        self.assertFalse(ql["stress_oracle_verified"])
        self.assertTrue(ql["stress_oracle_discarded"])
        self.assertFalse(ql["stress_counterexample_found"])
        self.assertIn("print(a + b)", out["choices"][0]["message"]["content"])
        self.assertEqual(router.stats["stress_oracle_discarded"], 1)
        self.assertEqual(router.stats["stress_oracle_verified"], 0)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

        # Also verify an infinite-looping / timing-out brute oracle is safely discarded & NEVER blames candidate for TLE!
        hanging_oracle = (
            "def brute(inp):\n"
            "    while True:\n"
            "        pass\n"
            "def gen_small():\n"
            "    return ['1 2\\n']\n"
        )
        cand_code = "import sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n"
        sres = R._run_sandboxed_competitive_stress_detailed(
            cand_code,
            hanging_oracle,
            [("3 4\n", "7\n")],
            is_func_entry=False,
            timeout_s=4.0,
            per_case_timeout_s=1.0,
        )
        self.assertTrue(sres.oracle_discarded)
        self.assertFalse(sres.oracle_verified)
        self.assertFalse(sres.tle_detected)
        self.assertEqual(sres.issues, [])

    def test_r5_tle_stress_detects_quadratic_and_escalates_72l_to_linear(self):
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_backend="http://127.0.0.1:18893",
            loop_t3_model="qwen4-loop-72l",
        )
        base_b = router.backends[0]
        prompt = (
            "Given N (up to 10^5) and N integers, print the maximum pairwise difference max(a_i - a_j).\n\n"
            "Sample Input 1:\n"
            "4\n3 1 9 2\n"
            "Sample Output 1:\n"
            "8\n"
        )
        req = {
            "model": "qwen4-35b-a3b-r5",
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Attempt 1 (40L): O(N^2) nested loop — passes tiny sample & small cases, hits TLE (>1.5s) on large stress!
        p1_quad = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "import sys\n"
                        "vals = list(map(int, sys.stdin.read().split()))\n"
                        "n, a = vals[0], vals[1:1+vals[0]]\n"
                        "ans = 0\n"
                        "for i in range(n):\n"
                        "    for j in range(n):\n"
                        "        d = a[i] - a[j]\n"
                        "        if d > ans:\n"
                        "            ans = d\n"
                        "print(ans)\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 45},
        }
        # Stress script with valid brute + small cases + N=10000 large input (10^8 Python loop -> >1.5s TLE!)
        stress_tle_resp = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "def brute(inp):\n"
                        "    vals = list(map(int, inp.split()))\n"
                        "    a = vals[1:1+vals[0]]\n"
                        "    return str(max(a) - min(a)) + '\\n'\n"
                        "def gen_small():\n"
                        "    return ['1\\n5\\n', '2\\n-3 4\\n', '4\\n3 1 9 2\\n']\n"
                        "def gen_large():\n"
                        "    return '10000\\n' + ' '.join(str(i % 97) for i in range(10000)) + '\\n'\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 90, "completion_tokens": 80},
        }
        # Attempt 2 (72L): O(N) solution -> <0.01s on N=10000!
        p2_linear = {
            "choices": [{
                "message": {
                    "content": (
                        "```python\n"
                        "import sys\n"
                        "vals = list(map(int, sys.stdin.read().split()))\n"
                        "a = vals[1:1+vals[0]]\n"
                        "print(max(a) - min(a))\n"
                        "```"
                    )
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 180, "completion_tokens": 35},
        }

        calls: list[tuple[str, dict]] = []

        def _fake_post(url, body, timeout=None):
            calls.append((url, body))
            idx = len(calls)
            if idx == 1:
                return 200, json.dumps(p1_quad).encode(), {}
            if idx == 2:
                return 200, json.dumps(stress_tle_resp).encode(), {}
            return 200, json.dumps(p2_linear).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_post):
            code, out = R.run_recurrent_loop(router, base_b, req, 2)

        self.assertEqual(code, 200)
        self.assertEqual(len(calls), 3)
        self.assertIn(":18891/", calls[0][0])
        self.assertIn(":18893/", calls[1][0])
        self.assertIn(":18893/", calls[2][0])

        repair_msg = calls[2][1]["messages"][-1]["content"]
        self.assertIn("TLE", repair_msg)

        ql = out["qwen4_loop"]
        self.assertTrue(ql["stress_test_checked"])
        self.assertTrue(ql["stress_oracle_verified"])
        self.assertTrue(ql["stress_tle_detected"])
        self.assertTrue(ql["stress_test_repaired"])
        self.assertTrue(ql["escalated_72l"])
        self.assertTrue(ql["verified_clean"])
        self.assertEqual(ql["attempt_depths"], ["40L", "72L"])
        self.assertIn("max(a) - min(a)", out["choices"][0]["message"]["content"])
        self.assertEqual(router.stats["stress_tle_caught"], 1)
        self.assertEqual(router.stats["stress_test_repairs"], 1)
        self.assertEqual(router.stats["r5_72l_escalations"], 1)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)


class TestTripleDepthCoResidentEnsemble(unittest.TestCase):
    def test_triple_depth_schedule_degradation_health_and_r5_ladder(self):
        # 1) All 3 co-resident tiers healthy: 40L + 56L T=2 + 72L T=3
        router = R.M5Qwen4Router(
            backends=["http://127.0.0.1:18891"],
            loop_t2_backends=["http://127.0.0.1:18892"],
            loop_t3_backends=["http://127.0.0.1:18893"],
            loop_t2_model="qwen4-loop-56l",
            loop_t3_model="qwen4-loop-72l",
        )
        self.assertTrue(router.is_triple_depth_ready())

        # N=3 -> [40L, 56L, 72L]
        b3 = router.select_diverse_backends(3, "user:t3", heterogeneous=True)
        self.assertEqual([b.depth_label for b in b3], ["40L", "56L", "72L"])
        for b in b3:
            router.release_backend(b, True, 1.0)

        # N=4 -> [40L, 72L, 56L, 72L]
        b4 = router.select_diverse_backends(4, "user:t4", heterogeneous=True)
        self.assertEqual([b.depth_label for b in b4], ["40L", "72L", "56L", "72L"])
        for b in b4:
            router.release_backend(b, True, 1.0)

        # 2) End-to-end -best4 3-then-1 unanimous early exit spans all 3 depths [40L, 72L, 56L]!
        seen_urls: list[str] = []

        def _fake_unam(url, body, timeout=None):
            seen_urls.append(url)
            return 200, json.dumps({"choices": [{"message": {"content": "ANSWER: B"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_unam):
            code_u, out_u = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": "Pick A-D"}]},
                4,
                "user:triple_unam",
            )
        self.assertEqual(code_u, 200)
        self.assertEqual(len(seen_urls), 3)
        bn_u = out_u["qwen4_best_of_n"]
        self.assertEqual(bn_u["depth_schedule"], ["40L", "72L", "56L", "72L"])
        self.assertEqual(sorted(bn_u["heterogeneous_depths"]), ["40L", "56L", "72L"])
        self.assertTrue(bn_u["heterogeneous_ensemble"])
        self.assertTrue(bn_u["triple_depth_ensemble"])
        self.assertEqual(router.stats["triple_depth_best_of_n"], 1)
        self.assertEqual(router.backends[0].inflight, 0)
        self.assertEqual(router.loop_t2_backends[0].inflight, 0)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)

        # 3) End-to-end -best4 tie-break uses all 4 slots [40L, 72L, 56L, 72L]
        split_replies = ["ANSWER: A", "ANSWER: C", "ANSWER: C", "ANSWER: C"]
        idx_s = {"i": 0}

        def _fake_split(url, body, timeout=None):
            k = idx_s["i"]
            idx_s["i"] += 1
            return 200, json.dumps({"choices": [{"message": {"content": split_replies[k]}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_split):
            code_s, out_s = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": "Pick A-D"}]},
                4,
                "user:triple_split",
            )
        self.assertEqual(code_s, 200)
        self.assertEqual(out_s["qwen4_best_of_n"]["depth_schedule"], ["40L", "72L", "56L", "72L"])
        self.assertEqual(sorted(out_s["qwen4_best_of_n"]["heterogeneous_depths"]), ["40L", "56L", "72L", "72L"])
        self.assertTrue(out_s["qwen4_best_of_n"]["triple_depth_ensemble"])
        self.assertEqual(router.stats["triple_depth_best_of_n"], 2)

        # 4) /health exposes triple_depth_ready=True when all 3 healthy, False when 56L unhealthy!
        class _Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        r_srv = _Srv(("127.0.0.1", 0), R.make_handler(router))
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_address[1], timeout=5)
            conn.request("GET", "/health")
            h1 = json.loads(conn.getresponse().read())
            self.assertTrue(h1["triple_depth_ready"])
            self.assertTrue(h1["heterogeneous_ready"])

            # Mark 56L unhealthy -> triple_depth_ready becomes False & degrades to [40L, 72L, 40L, 72L]!
            router.loop_t2_backends[0].healthy = False
            conn.request("GET", "/health")
            h2 = json.loads(conn.getresponse().read())
            self.assertFalse(h2["triple_depth_ready"])
            self.assertTrue(h2["heterogeneous_ready"])
            conn.close()
        finally:
            r_srv.shutdown()
            r_srv.server_close()

        b4_t3_only = router.select_diverse_backends(4, "user:deg_t3", heterogeneous=True)
        self.assertEqual([b.depth_label for b in b4_t3_only], ["40L", "72L", "40L", "72L"])
        for b in b4_t3_only:
            router.release_backend(b, True, 1.0)

        # Only 56L healthy -> degrades cleanly to [40L, 56L, 40L, 56L]!
        router.loop_t2_backends[0].healthy = True
        router.loop_t3_backends[0].healthy = False
        b4_t2_only = router.select_diverse_backends(4, "user:deg_t2", heterogeneous=True)
        self.assertEqual([b.depth_label for b in b4_t2_only], ["40L", "56L", "40L", "56L"])
        for b in b4_t2_only:
            router.release_backend(b, True, 1.0)

        # Neither loop tier healthy -> degrades cleanly to 40L-only!
        router.loop_t2_backends[0].healthy = False
        b4_base_only = router.select_diverse_backends(4, "user:deg_40", heterogeneous=True)
        self.assertEqual([b.depth_label for b in b4_base_only], ["40L", "40L", "40L", "40L"])
        for b in b4_base_only:
            router.release_backend(b, True, 1.0)

        # 5) -r5 triple-depth escalation ladder [40L -> 56L -> 72L -> 72L -> 72L]
        router.loop_t2_backends[0].healthy = True
        router.loop_t3_backends[0].healthy = True
        prompt_r5 = "Write `sq(n)` returning n*n.\n```python\nassert sq(4) == 16\nassert sq(-3) == 9\n```"
        req_r5 = {
            "model": "qwen4-35b-a3b-r5",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": prompt_r5}],
        }
        p_bad = {"choices": [{"message": {"content": "```python\ndef sq(n):\n    return n + 1\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}}
        p_ok = {"choices": [{"message": {"content": "```python\ndef sq(n):\n    return n * n\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}}
        r5_urls: list[str] = []

        def _fake_r5(url, body, timeout=None):
            r5_urls.append(url)
            if len(r5_urls) <= 2:
                return 200, json.dumps(p_bad).encode(), {}
            return 200, json.dumps(p_ok).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_r5):
            code_r5, out_r5 = R.run_recurrent_loop(router, router.backends[0], req_r5, 2)
        self.assertEqual(code_r5, 200)
        self.assertEqual(out_r5["qwen4_loop"]["attempt_depths"], ["40L", "56L", "72L"])
        self.assertTrue(out_r5["qwen4_loop"]["escalated_56l"])
        self.assertTrue(out_r5["qwen4_loop"]["escalated_72l"])
        self.assertTrue(out_r5["qwen4_loop"]["verified_clean"])
        self.assertIn(":18891/", r5_urls[0])
        self.assertIn(":18892/", r5_urls[1])
        self.assertIn(":18893/", r5_urls[2])
        self.assertEqual(router.backends[0].inflight, 0)
        self.assertEqual(router.loop_t2_backends[0].inflight, 0)
        self.assertEqual(router.loop_t3_backends[0].inflight, 0)


if __name__ == "__main__":
    unittest.main()
