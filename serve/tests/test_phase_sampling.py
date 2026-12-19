"""Tests for P8-3 phase-aware sampling (thinking_sampling / answer_sampling)."""
import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer

from serve.config import checked_sampling, more_samplers_on
from serve.engine.mock import MockEngine
from serve.engine.process import PHASE_SAMPLING_KEY, ProcessEngine
from serve.handler import make_handler
from serve.models import Dialect
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.util.text import IM_END, ByteTokenizer


class ThinkTokenTokenizer(ByteTokenizer):
    """ByteTokenizer variant with single-token Qwen4 control tags (<think>, </think>, <tool_call>, </tool_call>)."""

    THINK_END_ID = 300
    CONTROLS = {
        "<think>": 299,
        "</think>": 300,
        "<tool_call>": 301,
        "</tool_call>": 302,
        IM_END: 303,
        "<|endoftext|>": 304,
    }
    ID_TO_CTRL = {v: k for k, v in CONTROLS.items()}

    def __init__(self):
        super().__init__()
        self.control_ids = dict(self.CONTROLS)

    def encode(self, text, parse_special=False, **_kwargs):
        if parse_special:
            if text in self.CONTROLS:
                return [self.CONTROLS[text]]
            out = []
            i = 0
            n = len(text)
            while i < n:
                hit = None
                for tag, tid in self.CONTROLS.items():
                    if text.startswith(tag, i):
                        hit = (tag, tid)
                        break
                if hit is not None:
                    out.append(hit[1])
                    i += len(hit[0])
                else:
                    j = i + 1
                    while j < n and not any(text.startswith(t, j) for t in self.CONTROLS):
                        j += 1
                    out.extend(super().encode(text[i:j], parse_special=False))
                    i = j
            return out
        return super().encode(text, parse_special=False)

    def decode(self, ids):
        chunks = []
        buf = []
        for i in ids:
            if i in self.ID_TO_CTRL:
                if buf:
                    chunks.append(super().decode(buf))
                    buf = []
                chunks.append(self.ID_TO_CTRL[i])
            else:
                buf.append(i)
        if buf:
            chunks.append(super().decode(buf))
        return "".join(chunks)


class PlainNoThinkDialect(Dialect):
    name = "plain"
    reasoning_close = ""

    def template(self, source):
        return Qwen4().template(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Qwen4().parser(thinking, tools, stream_tools=stream_tools)


DEFAULTS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.5,
    "penalty_last_n": 64,
}


def make_service(tok=None, dialect=None, reply="thought</think>answer", info=None, more_samplers=False):
    tok = tok or ThinkTokenTokenizer()
    dialect = dialect or Qwen4()
    eng = MockEngine(tok, reply, max_context=4096)
    if info is not None:
        eng.info = dict(info)
    else:
        eng.info = {"context": 4096, "phase_sampling": 1}
    svc = Service(eng, tok, dialect.template(""), dialect=dialect,
                  sampling_defaults=DEFAULTS, more_samplers=more_samplers)
    return svc


class PhaseSamplingUnitTests(unittest.TestCase):
    def test_checked_sampling_valid_overrides(self):
        checked_sampling({"temperature": 1.0, "answer_sampling": {"temperature": 0.0}})
        checked_sampling({
            "thinking_sampling": {"temperature": 0.8, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.2},
            "answer_sampling": {"temperature": 0.2, "top_p": 0.9, "top_k": 20, "min_p": 0.05},
        })
        checked_sampling({"answer_sampling": None, "thinking_sampling": None})

    def test_checked_sampling_rejects_bad_overrides(self):
        for bad in (
            {"answer_sampling": "greedy"},
            {"thinking_sampling": [0.5]},
            {"answer_sampling": {"unknown_param": 1}},
            {"answer_sampling": {"seed": 42}},
            {"answer_sampling": {"temperature": -0.1}},
            {"thinking_sampling": {"top_p": 0.0}},
            {"answer_sampling": {"top_p": 1.2}},
            {"answer_sampling": {"penalty_last_n": 9999}},
            {"thinking_sampling": {"min_p": -0.01}},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    checked_sampling(bad)

    def test_more_samplers_checked_inside_phase_overrides(self):
        self.assertEqual(more_samplers_on({"answer_sampling": {"tfs": 0.9}}), ["tfs"])
        svc = make_service(more_samplers=False)
        with self.assertRaises(ValueError):
            svc.require_more_samplers({"answer_sampling": {"tfs": 0.9}})
        svc_on = make_service(more_samplers=True)
        svc_on.require_more_samplers({"answer_sampling": {"tfs": 0.9}})

    def test_think_end_id_resolution_and_fail_closed(self):
        svc = make_service()
        self.assertEqual(svc.think_end_token_id(), 300)
        self.assertTrue(svc.phase_sampling_supported())
        self.assertTrue(svc.v1_status()["phase_sampling"])
        svc.require_phase_sampling({"answer_sampling": {"temperature": 0.0}})

        # Multi-token tokenizer (ByteTokenizer splits </think> into 8 bytes): fail-closed
        svc_multi = make_service(tok=ByteTokenizer())
        self.assertIsNone(svc_multi.think_end_token_id())
        self.assertFalse(svc_multi.phase_sampling_supported())
        self.assertFalse(svc_multi.v1_status()["phase_sampling"])
        # Default off request is still accepted
        svc_multi.require_phase_sampling({"temperature": 0.7})
        with self.assertRaises(ValueError):
            svc_multi.require_phase_sampling({"answer_sampling": {"temperature": 0.2}})

        # Dialect with empty reasoning_close: fail-closed
        svc_plain = make_service(dialect=PlainNoThinkDialect())
        self.assertIsNone(svc_plain.think_end_token_id())
        with self.assertRaises(ValueError):
            svc_plain.require_phase_sampling({"thinking_sampling": {"temperature": 0.8}})

        # Older engine without phase_sampling=1 in INFO: fail-closed
        svc_old = make_service(info={"context": 4096})
        self.assertFalse(svc_old.phase_sampling_supported())
        with self.assertRaises(ValueError):
            svc_old.require_phase_sampling({"answer_sampling": {"temperature": 0.2}})

    def test_sampling_keys_serialization(self):
        # Default OFF: identical to single sampler, zero phase keys
        k_plain = ProcessEngine.sampling_keys({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42})
        self.assertNotIn("think_end_id=", k_plain)
        self.assertNotIn("phase=", k_plain)
        self.assertNotIn("ans_", k_plain)

        # Phase-aware: sampled thinking -> sampled answer with penalty
        k_both = ProcessEngine.sampling_keys({
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 42,
            PHASE_SAMPLING_KEY: {
                "think_end_id": 300,
                "phase": 1,
                "answer": {
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "top_k": 20,
                    "presence_penalty": 0.5,
                },
            },
        })
        self.assertIn("temperature=1.0", k_both)
        self.assertIn("seed=42", k_both)
        self.assertIn("think_end_id=300 phase=1", k_both)
        self.assertIn("ans_temperature=0.2", k_both)
        self.assertIn("ans_top_p=0.9", k_both)
        self.assertIn("ans_top_k=20", k_both)
        self.assertIn("ans_penalty_present=0.5", k_both)
        self.assertIn("ans_penalty_last_n=64", k_both)
        self.assertNotIn("ans_seed=", k_both)

        # Phase-aware: sampled thinking -> greedy answer (temperature=0 omitted -> C++ default 0.0f greedy)
        k_greedy = ProcessEngine.sampling_keys({
            "temperature": 0.8,
            "top_p": 0.95,
            "top_k": 20,
            PHASE_SAMPLING_KEY: {
                "think_end_id": 300,
                "phase": 1,
                "answer": {"temperature": 0.0, "top_p": 0.95, "top_k": 20},
            },
        })
        self.assertIn("think_end_id=300 phase=1", k_greedy)
        self.assertNotIn("ans_temperature=", k_greedy)

    def test_service_run_thinking_on_and_off(self):
        # thinking=True sends PHASE_SAMPLING_KEY with answer greedy dropping server default penalties
        svc = make_service()
        ids = svc.tok.encode("hi")
        list(svc.run(ids, True, None, 16, {"temperature": 0.8, "answer_sampling": {"temperature": 0.0}}, threading.Event()))
        self.assertEqual(len(svc.engine.requests), 1)
        sent = svc.engine.requests[0][1]
        self.assertEqual(sent["temperature"], 0.8)
        self.assertEqual(sent["presence_penalty"], 0.5)  # server default stays for thinking
        ps = sent.get(PHASE_SAMPLING_KEY)
        self.assertIsInstance(ps, dict)
        self.assertEqual(ps["think_end_id"], 300)
        self.assertEqual(ps["phase"], 1)
        self.assertEqual(ps["answer"]["temperature"], 0.0)
        self.assertNotIn("presence_penalty", ps["answer"])  # greedy answer drops server default penalties

        # thinking=False starts directly in answer phase without PHASE_SAMPLING_KEY
        svc_off = make_service(reply="direct answer")
        list(svc_off.run(ids, False, None, 16,
                         {"temperature": 0.8, "answer_sampling": {"temperature": 0.2, "top_p": 0.9}},
                         threading.Event()))
        sent_off = svc_off.engine.requests[-1][1]
        self.assertNotIn(PHASE_SAMPLING_KEY, sent_off)
        self.assertEqual(sent_off["temperature"], 0.2)
        self.assertEqual(sent_off["top_p"], 0.9)

    def test_service_run_budget_wrap_pass2_uses_answer_sampling(self):
        # Pass 1 hits thinking budget without emitting </think>; Pass 2 must send answer_sampling directly
        svc = make_service(reply="still thinking without closing tag")
        ids = svc.tok.encode("hi")
        list(svc.run(ids, True, None, 40,
                     {"temperature": 0.9, "reasoning_budget_tokens": 5,
                      "answer_sampling": {"temperature": 0.1, "top_p": 0.85}},
                     threading.Event()))
        self.assertGreaterEqual(len(svc.engine.requests), 2)
        pass1 = svc.engine.requests[0][1]
        pass2 = svc.engine.requests[1][1]
        self.assertEqual(pass1["temperature"], 0.9)
        self.assertIn(PHASE_SAMPLING_KEY, pass1)
        self.assertNotIn(PHASE_SAMPLING_KEY, pass2)
        self.assertEqual(pass2["temperature"], 0.1)
        self.assertEqual(pass2["top_p"], 0.85)


class PhaseSamplingHttpTests(unittest.TestCase):
    def _run_http(self, svc, method, path, body=None):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_status_and_validation(self):
        svc = make_service()
        code, st = self._run_http(svc, "GET", "/v1/status")
        self.assertEqual(code, 200)
        self.assertTrue(st.get("phase_sampling"))

        # Bad answer_sampling -> HTTP 400
        code_bad, err_bad = self._run_http(svc, "POST", "/v1/chat/completions", {
            "model": svc.model,
            "messages": [{"role": "user", "content": "hi"}],
            "answer_sampling": {"bogus": 1},
        })
        self.assertEqual(code_bad, 400)
        self.assertIn("unknown", str(err_bad))

        # Valid /v1/chat/completions with answer_sampling -> HTTP 200
        code_ok, res_ok = self._run_http(svc, "POST", "/v1/chat/completions", {
            "model": svc.model,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.8,
            "answer_sampling": {"temperature": 0.0},
            "max_tokens": 16,
        })
        self.assertEqual(code_ok, 200)
        self.assertIn("choices", res_ok)

        # Unsupported dialect (multi-token </think>) -> HTTP 400 on chat and responses
        svc_bad = make_service(tok=ByteTokenizer())
        code_u1, _ = self._run_http(svc_bad, "POST", "/v1/chat/completions", {
            "model": svc_bad.model,
            "messages": [{"role": "user", "content": "hi"}],
            "answer_sampling": {"temperature": 0.2},
        })
        self.assertEqual(code_u1, 400)
        code_u2, _ = self._run_http(svc_bad, "POST", "/v1/responses", {
            "model": svc_bad.model,
            "input": "hi",
            "answer_sampling": {"temperature": 0.2},
        })
        self.assertEqual(code_u2, 400)

    def test_http_integrated_expert_switch_and_phase_sampling(self):
        """P8-2 + P8-3 integrated check: /v1/status advertises both capabilities and phase sampling works after /v1/expert switch."""
        svc = make_service(info={
            "context": 4096,
            "phase_sampling": 1,
            "expert_count": 8,
            "trained_expert_count": 8,
            "expert_norm": "none",
            "expert_switch": 1,
        })
        calls = []

        def fake_expert(k, norm=None):
            calls.append((k, norm))
            eff_norm = "none" if k == 8 else (norm or "token_alpha")
            svc.engine.info["expert_count"] = k
            svc.engine.info["expert_norm"] = eff_norm
            return {
                "status": "ok",
                "expert_count": k,
                "trained_expert_count": 8,
                "expert_norm": eff_norm,
                "cache_cleared": 1,
                "elapsed_ms": 12.5,
            }

        svc.engine.expert = fake_expert

        # 1) /v1/status exposes both P8-2 and P8-3 fields simultaneously
        code, st = self._run_http(svc, "GET", "/v1/status")
        self.assertEqual(code, 200)
        self.assertTrue(st.get("phase_sampling"))
        self.assertTrue(st.get("expert_switch"))
        self.assertEqual(st.get("expert_count"), 8)
        self.assertEqual(st.get("trained_expert_count"), 8)
        self.assertEqual(st.get("expert_norm"), "none")
        self.assertEqual(st.get("allowed_expert_counts"), [4, 6, 8, 12, 16])

        # 2) Dynamic expert switch via POST /v1/expert succeeds and preserves phase_sampling
        code_sw, res_sw = self._run_http(svc, "POST", "/v1/expert", {"expert_count": 6})
        self.assertEqual(code_sw, 200)
        self.assertEqual(res_sw.get("expert_count"), 6)
        self.assertEqual(res_sw.get("expert_norm"), "token_alpha")
        self.assertEqual(calls, [(6, "token_alpha")])

        code_st2, st2 = self._run_http(svc, "GET", "/v1/status")
        self.assertEqual(code_st2, 200)
        self.assertEqual(st2.get("expert_count"), 6)
        self.assertEqual(st2.get("expert_norm"), "token_alpha")
        self.assertTrue(st2.get("phase_sampling"))

        # 3) Phase-aware chat completion immediately after switch sends PHASE_SAMPLING_KEY cleanly
        code_chat, res_chat = self._run_http(svc, "POST", "/v1/chat/completions", {
            "model": svc.model,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.8,
            "answer_sampling": {"temperature": 0.0},
            "max_tokens": 16,
        })
        self.assertEqual(code_chat, 200)
        self.assertIn("choices", res_chat)
        sent = svc.engine.requests[-1][1]
        self.assertEqual(sent.get("temperature"), 0.8)
        ps = sent.get(PHASE_SAMPLING_KEY)
        self.assertIsInstance(ps, dict)
        self.assertEqual(ps.get("think_end_id"), 300)
        self.assertEqual(ps.get("phase"), 1)
        self.assertEqual(ps["answer"]["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
