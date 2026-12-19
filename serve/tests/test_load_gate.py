"""Loads only through a supervisor (server option autoload: false, P7-N2-3B): a generation request on an unloaded
model is 503 before anything is allocated (no engine start), POST /load needs the supervisor's token (missing,
malformed, forged, expired, used or older: 403), concurrent loads start the engine once, and autoload on (the
default) is the release's behaviour."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import load_gate
from serve.config import build_parser
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.load_gate import LoadGate, LoadRefused, TokenRefused, make_token
from serve.router import Router
from serve.service import Service
from serve.tests.test_loading import GatedEngine
from serve.tests.test_sleep_control import ControlledEngine
from serve.util.text import ByteTokenizer
from unittest import mock

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
KEY = bytes(range(32))


class Tokens(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000.0
        self.gate = LoadGate(False, KEY, clock=lambda: self.now)

    def token(self, seq, ttl=30, key=KEY):
        return make_token(key, seq, self.now + ttl)

    def test_valid_tokens_grow(self):
        self.assertEqual(self.gate.accept(self.token(1)), 1)
        self.assertEqual(self.gate.accept(self.token(5)), 5)

    def test_refusals(self):
        self.gate.accept(self.token(10))
        non_ascii_hmac = "\u00e9" * 64
        cases = {
            "missing": None, "empty": "", "malformed": "abc", "two parts": "1.2",
            "forged": self.token(11, key=b"x" * 32), "bad hex": f"12.{int(self.now) + 30}.zz",
            "expired": self.token(13, ttl=-1), "too long": self.token(14, ttl=load_gate.MAX_LIFETIME_S + 60),
            "reused": self.token(10), "older": self.token(9),
            "non-ascii seq": f"1\u00b2.{int(self.now) + 30}.{'0' * 64}",
            "non-ascii exp": f"15.{int(self.now) + 30}\u00b2.{'0' * 64}",
            "non-ascii hmac": f"15.{int(self.now) + 30}.{non_ascii_hmac}",
        }
        for what, tok in cases.items():
            with self.subTest(what), self.assertRaises(TokenRefused):
                self.gate.accept(tok)
        self.assertEqual(self.gate.accept(self.token(11)), 11)   # a refusal used nothing up

    def test_no_key_refuses_every_token(self):
        gate = LoadGate(False, None)
        with self.assertRaises(TokenRefused):
            gate.accept(make_token(KEY, 1, time.time() + 30))

    def test_autoload_on_needs_no_token(self):
        gate = LoadGate(True, None)
        self.assertEqual(gate.accept(None), 0)
        gate.check()                                     # never refuses

    def test_check_outside_and_inside_an_authorized_load(self):
        with self.assertRaises(LoadRefused):
            self.gate.check()
        with self.gate.authorized():
            self.gate.check()
        with self.assertRaises(LoadRefused):             # the authorization ends with the load
            self.gate.check()
        seen = []
        with self.gate.authorized():                     # per thread: another thread is not authorized
            t = threading.Thread(target=lambda: seen.append(self._refused()))
            t.start()
            t.join()
        self.assertEqual(seen, [True])

    def _refused(self):
        try:
            self.gate.check()
            return False
        except LoadRefused:
            return True

    def test_key_from_env(self):
        self.assertEqual(load_gate.key_from_env({load_gate.KEY_ENV: KEY.hex()}), KEY)
        self.assertIsNone(load_gate.key_from_env({}))
        self.assertIsNone(load_gate.key_from_env({load_gate.KEY_ENV: "zz"}))
        self.assertIsNone(load_gate.key_from_env({load_gate.KEY_ENV: "00" * 8}))   # too short

    def test_config_option(self):
        from serve.tests.test_config import parse
        ap = build_parser()
        self.assertTrue(ap.parse_args([]).autoload)
        self.assertFalse(ap.parse_args(["--no-autoload"]).autoload)
        self.assertFalse(parse([], {"server": {"autoload": False}})[0].autoload)   # the config file's path
        self.assertTrue(parse([], {"server": {"autoload": True}})[0].autoload)
        self.assertFalse(parse(["--no-autoload"])[0].autoload)


class Http(unittest.TestCase):
    AUTOLOAD = False

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = GatedEngine(tok)
        self.engine.go.set()                             # a load that starts finishes at once
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.load_gate = LoadGate(self.AUTOLOAD, KEY)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.seq = 0

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def token(self, seq=None, ttl=30):
        if seq is None:
            self.seq += 1
            seq = self.seq
        return {load_gate.TOKEN_HEADER: make_token(KEY, seq, time.time() + ttl)}

    def chat(self):
        return self.post("/v1/chat/completions", {"model": "basalt", "max_tokens": 8,
                                                  "messages": [{"role": "user", "content": "hi"}]})

    def test_generation_request_is_503_and_starts_nothing(self):
        code, body = self.chat()
        self.assertEqual(code, 503, body)
        self.assertIn("supervisor", body["error"]["message"])
        self.assertEqual(self.engine.restarts, 0)
        self.assertFalse(self.engine.entered.is_set())   # the engine start was never entered
        self.assertEqual(self.svc.load_gate.refused, 1)

    def test_load_without_or_with_a_bad_token_is_403(self):
        for headers in ({}, {load_gate.TOKEN_HEADER: "nope"},
                        {load_gate.TOKEN_HEADER: make_token(b"k" * 32, 1, time.time() + 30)},
                        self.token(ttl=-5)):
            for path in ("/load", "/v1/load"):
                with self.subTest(path=path, headers=headers):
                    self.assertEqual(self.post(path, {}, headers)[0], 403)
        self.assertEqual(self.engine.restarts, 0)

    def test_load_with_a_token_then_reuse_is_403(self):
        tok = self.token()
        code, body = self.post("/load", {}, tok)
        self.assertEqual((code, body.get("status")), (200, "loaded"))
        self.assertEqual(self.engine.restarts, 1)
        self.assertEqual(self.chat()[0], 200)            # loaded: requests are served
        self.post("/unload", {})
        self.assertEqual(self.post("/load", {}, tok)[0], 403)        # the same token again
        self.assertEqual(self.post("/v1/load", {}, self.token(seq=0))[0], 403)   # an older one
        self.assertEqual(self.post("/v1/load", {}, self.token())[0], 200)        # a new one
        self.assertEqual(self.engine.restarts, 2)

    def test_concurrent_loads_start_the_engine_once(self):
        self.engine.go.clear()
        tokens = [self.token() for _ in range(4)]
        codes = []
        ts = [threading.Thread(target=lambda h=h: codes.append(self.post("/load", {}, h)[0])) for h in tokens]
        for t in ts:
            t.start()
        self.assertTrue(self.engine.entered.wait(5))
        time.sleep(0.2)
        self.engine.go.set()
        for t in ts:
            t.join(15)
        self.assertEqual(self.engine.restarts, 1)
        self.assertTrue(all(c in (200, 403) for c in codes), codes)   # an older token arriving late is 403
        self.assertIn(200, codes)

    def test_status_reports_the_gate(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=5) as r:
            st = json.loads(r.read())
        self.assertEqual(st["load_gate"]["autoload"], False)
        self.assertTrue(st["load_gate"]["token_required"])


class HttpAutoloadOn(Http):
    """autoload on: the release's behaviour, tokens ignored."""
    AUTOLOAD = True

    def test_generation_request_is_503_and_starts_nothing(self):
        self.assertEqual(self.chat()[0], 200)            # the request loads the model (lazy)
        self.assertEqual(self.engine.restarts, 1)

    def test_load_without_or_with_a_bad_token_is_403(self):
        self.assertEqual(self.post("/load", {})[0], 200)
        self.assertEqual(self.engine.restarts, 1)

    def test_load_with_a_token_then_reuse_is_403(self):
        tok = self.token()
        self.assertEqual(self.post("/load", {}, tok)[0], 200)
        self.post("/unload", {})
        self.assertEqual(self.post("/load", {}, tok)[0], 200)   # no token is checked
        self.assertEqual(self.engine.restarts, 2)

    def test_concurrent_loads_start_the_engine_once(self):
        self.engine.go.clear()
        codes = []
        ts = [threading.Thread(target=lambda: codes.append(self.post("/load", {})[0])) for _ in range(3)]
        for t in ts:
            t.start()
        self.assertTrue(self.engine.entered.wait(5))
        self.engine.go.set()
        for t in ts:
            t.join(15)
        self.assertEqual((self.engine.restarts, codes), (1, [200, 200, 200]))

    def test_status_reports_the_gate(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=5) as r:
            self.assertTrue(json.loads(r.read())["load_gate"]["autoload"])


class MultiModelLoadGate(unittest.TestCase):
    """H3: multi-model swap under --no-autoload must not unload the running model without a token,
    and authorized POST /load and POST /v1/load must succeed across the Router worker thread."""

    def setUp(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(TEMPLATE)
        self.gate = LoadGate(False, KEY)
        self.eng_a = GatedEngine(tok)
        self.eng_b = GatedEngine(tok)
        self.eng_a.go.set()
        self.eng_b.go.set()
        self.svc_a = Service(self.eng_a, tok, tpl, model_name="A")
        self.svc_b = Service(self.eng_b, tok, tpl, model_name="B")
        self.svc_a.load_gate = self.gate
        self.svc_b.load_gate = self.gate
        self.router = Router([self.svc_a, self.svc_b])
        self.httpd = serve(self.router, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.seq = 0

    def tearDown(self):
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def token(self):
        self.seq += 1
        return {load_gate.TOKEN_HEADER: make_token(KEY, self.seq, time.time() + 30)}

    def chat(self, model):
        return self.post("/v1/chat/completions", {"model": model, "max_tokens": 8,
                                                  "messages": [{"role": "user", "content": "hi"}]})

    def test_unauthenticated_swap_refused_without_unloading_running_model_and_authorized_swap_succeeds(self):
        # 1. Load model A via POST /load with valid supervisor token (through Router worker)
        code, body = self.post("/load", {}, self.token())
        self.assertEqual((code, body.get("status")), (200, "loaded"), body)
        self.assertIs(self.router.current, self.svc_a)
        self.assertTrue(self.svc_a.loaded())
        self.assertEqual(self.chat("A")[0], 200)

        # 2. Unauthenticated chat targeting model B must return 503 and NOT unload A
        code_b, body_b = self.chat("B")
        self.assertEqual(code_b, 503, body_b)
        self.assertIs(self.router.current, self.svc_a)
        self.assertTrue(self.svc_a.loaded())
        self.assertEqual(self.eng_b.restarts, 0)
        # Model A continues serving uninterrupted without re-loading
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.eng_a.restarts, 1)

        # 3. Valid supervisor token on POST /v1/load {"model": "B"} succeeds across Router worker
        code_load_b, body_load_b = self.post("/v1/load", {"model": "B"}, self.token())
        self.assertEqual((code_load_b, body_load_b.get("status")), (200, "loaded"), body_load_b)
        self.assertIs(self.router.current, self.svc_b)
        self.assertTrue(self.svc_b.loaded())
        self.assertEqual(self.chat("B")[0], 200)


class WakeWithNoAutoload(unittest.TestCase):
    """M8: POST /wake must wake a live asleep process even under --no-autoload,
    while refusing a cold reload if the process died."""

    def setUp(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(TEMPLATE)
        self.eng = ControlledEngine(tok)
        self.svc = Service(self.eng, tok, tpl)
        self.svc.load_gate = LoadGate(False, KEY)
        self.ram = mock.patch.object(self.svc, "_sleep_fits", return_value=None)
        self.ram.start()
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.ram.stop()

    def post(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps({} if body is None else body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_wake_live_asleep_process_succeeds_and_dead_process_refused(self):
        self.assertEqual(self.post("/sleep"), (200, {"status": "asleep"}))
        self.assertTrue(self.eng.asleep)
        # Live asleep process wakes without a supervisor load token
        self.assertEqual(self.post("/wake"), (200, {"status": "awake"}))
        self.assertFalse(self.eng.asleep)
        self.assertEqual(self.eng.wakes, 1)

        # Put to sleep again, then simulate engine death before /wake -> cold load must be refused (503)
        self.assertEqual(self.post("/sleep"), (200, {"status": "asleep"}))
        self.eng.up = False
        code, body = self.post("/wake")
        self.assertEqual(code, 503, body)
        self.assertEqual(self.eng.starts, 0)

    def test_non_ascii_token_over_http_returns_403(self):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=5)
        try:
            # HTTP headers are latin-1 encoded; '\u00b2' (superscript 2) and '\u00e9' are valid latin-1, non-ASCII
            bad_hmac = "\u00e9" * 64
            conn.request("POST", "/load", body=b"{}", headers={
                "Content-Type": "application/json",
                load_gate.TOKEN_HEADER: f"1\u00b2.{int(time.time()) + 30}.{bad_hmac}",
            })
            resp = conn.getresponse()
            self.assertEqual(resp.status, 403)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
