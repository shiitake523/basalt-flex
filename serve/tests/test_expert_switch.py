"""Unit tests for P8-2 Step 2: idle-only POST /v1/expert, /v1/status fields, busy 409, and exclusion."""
from __future__ import annotations

import json
import queue
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from serve.engine.errors import ModelBusy  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class SwitchableMockEngine(MockEngine):
    """MockEngine implementing the P8-2 idle EXPERT switching contract."""

    def __init__(self, tok, reply="ok", max_context=4096):
        super().__init__(tok, reply, max_context=max_context)
        self.info = {
            "version": "test-p8-2",
            "expert_count": 8,
            "trained_expert_count": 8,
            "expert_norm": "none",
            "expert_switch": 1,
            "expert_slots": 3621,
            "expert_cache_mib": 6113,
            "vram_free_mib": 1400,
        }
        self.asleep = False
        self._alive = True
        self.switch_calls: list[tuple[int, str | None]] = []
        self.fail_next: Exception | None = None
        self.switch_entered = threading.Event()
        self.switch_release = threading.Event()
        self.switch_release.set()
        self.gen_started = threading.Event()
        self.gen_release = threading.Event()
        self.gen_release.set()
        self.seen_k_on_gen: list[int] = []

    def alive(self) -> bool:
        return self._alive

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.seen_k_on_gen.append(self.info["expert_count"])
        self.gen_started.set()
        self.gen_release.wait(timeout=5.0)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def expert(self, expert_count: int, expert_norm: str | None = None, timeout: float = 120.0) -> dict:
        self.switch_calls.append((expert_count, expert_norm))
        self.switch_entered.set()
        self.switch_release.wait(timeout=5.0)
        if self.fail_next is not None:
            exc, self.fail_next = self.fail_next, None
            raise exc
        trained = self.info["trained_expert_count"]
        eff_norm = "none" if expert_count == trained else (expert_norm or "token_alpha")
        if expert_count == self.info["expert_count"] and eff_norm == self.info["expert_norm"]:
            return {
                "status": "noop",
                "expert_count": self.info["expert_count"],
                "trained_expert_count": trained,
                "expert_norm": self.info["expert_norm"],
                "cache_cleared": 0,
                "expert_slots": self.info["expert_slots"],
                "expert_cache_mib": self.info["expert_cache_mib"],
                "vram_free_mib": self.info["vram_free_mib"],
                "elapsed_ms": 0.1,
            }
        self.info["expert_count"] = expert_count
        self.info["expert_norm"] = eff_norm
        return {
            "status": "ok",
            "expert_count": expert_count,
            "trained_expert_count": trained,
            "expert_norm": eff_norm,
            "cache_cleared": 1,
            "expert_slots": self.info["expert_slots"],
            "expert_cache_mib": self.info["expert_cache_mib"],
            "vram_free_mib": self.info["vram_free_mib"],
            "elapsed_ms": 12.3,
        }


class ExpertSwitchTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = SwitchableMockEngine(self.tok, "hello world")
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.answer_room = 0
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self):
        self.engine.gen_release.set()
        self.engine.switch_release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path: str):
        req = urllib.request.Request(self.base + path)
        try:
            with self.opener.open(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def post(self, path: str, body: dict):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_status_fields_and_roundtrip_defaults_and_noop(self):
        code, st = self.get("/v1/status")
        self.assertEqual(code, 200)
        self.assertEqual(st["expert_count"], 8)
        self.assertEqual(st["trained_expert_count"], 8)
        self.assertEqual(st["expert_norm"], "none")
        self.assertIs(st["expert_switching"], False)
        self.assertIsNone(st["expert_error"])
        self.assertIs(st["expert_switch"], True)
        self.assertEqual(st["allowed_expert_counts"], [4, 6, 8, 12, 16])

        # Switch 8 -> 4 with omitted expert_norm -> defaults to token_alpha
        code, body = self.post("/v1/expert", {"expert_count": 4})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["expert_count"], 4)
        self.assertEqual(body["expert_norm"], "token_alpha")
        self.assertEqual(body["cache_cleared"], 1)

        # Same setting again -> noop
        code, body = self.post("/v1/expert", {"expert_count": 4})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "noop")
        self.assertEqual(body["cache_cleared"], 0)

        # Explicit none for k=6
        code, body = self.post("/v1/expert", {"expert_count": 6, "expert_norm": "none"})
        self.assertEqual(code, 200)
        self.assertEqual(body["expert_count"], 6)
        self.assertEqual(body["expert_norm"], "none")

        # Return to trained k=8 -> norm resolves to none
        code, body = self.post("/v1/expert", {"expert_count": 8})
        self.assertEqual(code, 200)
        self.assertEqual(body["expert_count"], 8)
        self.assertEqual(body["expert_norm"], "none")

    def test_validation_rejects_bad_inputs_with_400(self):
        for bad in (
            {},
            {"expert_count": 3},
            {"expert_count": 5},
            {"expert_count": 10},
            {"expert_count": 17},
            {"expert_count": True},
            {"expert_count": "8"},
            {"expert_count": 4, "expert_norm": "invalid"},
            {"expert_count": 4, "unknown_field": 1},
        ):
            code, body = self.post("/v1/expert", bad)
            self.assertEqual(code, 400, f"expected 400 for {bad!r}, got {code}: {body}")
            self.assertEqual(self.engine.info["expert_count"], 8)

    def test_busy_generation_returns_409_and_keeps_expert_count(self):
        self.engine.gen_started.clear()
        self.engine.gen_release.clear()
        gen_result = {}

        def run_gen():
            gen_result["res"] = self.post(
                "/v1/chat/completions",
                {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )

        t = threading.Thread(target=run_gen, daemon=True)
        t.start()
        self.assertTrue(self.engine.gen_started.wait(timeout=3.0))

        code, body = self.post("/v1/expert", {"expert_count": 4})
        self.assertEqual(code, 409)
        self.assertEqual(body["error"]["type"], "busy")
        self.assertEqual(self.engine.info["expert_count"], 8)

        self.engine.gen_release.set()
        t.join(timeout=5.0)
        self.assertEqual(gen_result["res"][0], 200)
        self.assertEqual(self.engine.info["expert_count"], 8)

    def test_loading_unloaded_asleep_return_409(self):
        self.svc.loading = True
        code, body = self.post("/v1/expert", {"expert_count": 4})
        self.assertEqual(code, 409)
        self.assertEqual(body["error"]["type"], "busy")
        self.svc.loading = False

        self.engine.asleep = True
        code, body = self.post("/v1/expert", {"expert_count": 4})
        self.assertEqual(code, 409)
        self.assertEqual(body["error"]["type"], "busy")
        self.engine.asleep = False

        self.engine._alive = False
        code, body = self.post("/v1/expert", {"expert_count": 4})
        self.assertEqual(code, 409)
        self.assertEqual(body["error"]["type"], "busy")

    def test_switch_blocks_new_generation_until_complete_and_rejects_concurrent_switch(self):
        self.engine.switch_entered.clear()
        self.engine.switch_release.clear()
        sw_res = {}
        gen_res = {}

        def do_switch():
            sw_res["res"] = self.post("/v1/expert", {"expert_count": 12})

        def do_gen():
            gen_res["res"] = self.post(
                "/v1/chat/completions",
                {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
            )

        t_sw = threading.Thread(target=do_switch, daemon=True)
        t_sw.start()
        self.assertTrue(self.engine.switch_entered.wait(timeout=3.0))

        # Status shows switching=True and concurrent /v1/expert returns 409
        _, st = self.get("/v1/status")
        self.assertIs(st["expert_switching"], True)
        code_dup, body_dup = self.post("/v1/expert", {"expert_count": 6})
        self.assertEqual(code_dup, 409)
        self.assertEqual(body_dup["error"]["type"], "busy")

        # New generation started during switch must wait until switch finishes (runs with k=12)
        t_gen = threading.Thread(target=do_gen, daemon=True)
        t_gen.start()
        time.sleep(0.15)
        self.assertFalse(self.engine.gen_started.is_set())

        self.engine.switch_release.set()
        t_sw.join(timeout=5.0)
        t_gen.join(timeout=5.0)
        self.assertEqual(sw_res["res"][0], 200)
        self.assertEqual(gen_res["res"][0], 200)
        self.assertEqual(self.engine.seen_k_on_gen[-1], 12)

    def test_engine_error_records_expert_error_and_clears_on_success(self):
        self.engine.fail_next = ValueError("out of vram (rolled back)")
        code, body = self.post("/v1/expert", {"expert_count": 16})
        self.assertEqual(code, 400)
        self.assertIn("rolled back", body["error"]["message"])
        _, st = self.get("/v1/status")
        self.assertIn("rolled back", st["expert_error"])
        self.assertEqual(st["expert_count"], 8)

        # Subsequent valid switch clears expert_error
        code, _ = self.post("/v1/expert", {"expert_count": 6})
        self.assertEqual(code, 200)
        _, st = self.get("/v1/status")
        self.assertIsNone(st["expert_error"])
        self.assertEqual(st["expert_count"], 6)


class ProcessEngineExpertProtocolTests(unittest.TestCase):
    def _make_fake_process_engine(self, reply_line: str) -> ProcessEngine:
        eng = object.__new__(ProcessEngine)
        eng.info = {"expert_count": 8, "trained_expert_count": 8, "expert_norm": "none", "expert_switch": 1}
        eng.lines = queue.Queue()
        eng.lines.put(reply_line)
        eng.sent = []
        eng.alive = lambda: True
        eng._send = lambda cmd: eng.sent.append(cmd)
        eng._retire = lambda why: None
        return eng

    def test_ok_updates_info(self):
        eng = self._make_fake_process_engine(
            "EXPERT status=ok expert_count=6 trained_expert_count=8 expert_norm=token_alpha "
            "cache_cleared=1 expert_slots=3621 expert_cache_mib=6113 vram_free_mib=1412 verify_buf_mib=114.7 elapsed_ms=34.2"
        )
        out = eng.expert(6, "token_alpha")
        self.assertEqual(eng.sent, ["EXPERT 6 token_alpha"])
        self.assertEqual(out["status"], "ok")
        self.assertEqual(eng.info["expert_count"], 6)
        self.assertEqual(eng.info["expert_norm"], "token_alpha")
        self.assertEqual(eng.info["expert_slots"], 3621)
        self.assertEqual(eng.info["expert_cache_mib"], 6113)
        self.assertEqual(eng.info["vram_free_mib"], 1412)

    def test_busy_raises_model_busy(self):
        eng = self._make_fake_process_engine("EXPERT status=error error=busy")
        with self.assertRaises(ModelBusy):
            eng.expert(4, "token_alpha")

    def test_error_raises_value_error(self):
        eng = self._make_fake_process_engine("EXPERT status=error error=unsupported_expert_count")
        with self.assertRaises(ValueError):
            eng.expert(5, "token_alpha")


if __name__ == "__main__":
    unittest.main()
