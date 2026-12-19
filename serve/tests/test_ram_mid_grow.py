"""CPU-only manual growth: mock engine pipes, JSON configuration and a loopback HTTP server."""
import http.client
import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve.config import build_parser, load_config_file
from serve.engine.ram_grow import RAM_WORDS_KEYS, WIDTHS, GrowLedger, ordinary, reserve_mib
from serve.tests.test_concurrency import Slots
from serve.tests.test_ram_mid import _engine, _Proc

INFO = dict(ram_mid=1, ram_elastic=1, ram_mid_grow=1, continuous=1, batch_slots=1, spec=1)
ACTIVE = dict(request_epoch=7, slot_epoch=11)
BODY = dict(engine_id="4242.3", delta_mib=64, **ACTIVE)
RESULT = dict(status="applied", id=1, **ACTIVE, delta_mib=64, before_resident=100, resident=4100, before_dynamic=0,
              dynamic=4000, before_physical=100, physical=2097252, before_gen=2, places_gen=3,
              added_bytes=4000, alloc_bytes=2097152, ram_changes=9, token_index=4, enter_ns=2,
              published_ns=3, post_check_ns=4, loaded_experts=1)


def setup(engine):
    engine.info = dict(INFO)
    ledger = engine.grow_ledger = GrowLedger()
    ledger.route(engine, engine.proc, "RAM_GROW_ACTIVE", ACTIVE)
    return ledger


class Ledger(unittest.TestCase):
    def setUp(self):
        self.e = _engine()
        self.g = setup(self.e)
        self.s = SimpleNamespace(engine=self.e, ram_queued=None, vram_queued=None,
                                 status={"busy": True, "queued": 0}, live_reqs={})

    def ask(self, **overrides):
        return self.g.ask(self.s, {**BODY, **overrides}, timeout=0)["status"]

    def test_json_raw_zero_shared_and_override(self):
        for shared, own in [({"spec": 0}, {}), ({"spec": 1}, {"spec": 0})]:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "settings.json"
                p.write_text(json.dumps(dict(version=2, engine={**shared, "exp": "ram_mid_grow=1"},
                                             models=[dict(model="unused.basalt", **own)])), encoding="utf-8")
                entry = load_config_file(str(p), build_parser()).models[0]
                flags = entry.shared_words + entry.own_words
                self.assertEqual(flags.count("--spec"), 1)
                self.assertEqual(flags[flags.index("--spec") + 1], "0")
                self.assertIn("ram_mid_grow=1", flags)

    def test_stale_idle_spec_and_old_capability(self):
        for change in [dict(engine_id="4242.2"), dict(request_epoch=8), dict(slot_epoch=12)]:
            self.assertEqual(self.ask(**change), "stale")
        for key in INFO:
            self.e.info.pop(key)
            self.assertEqual(self.ask(), "unsupported")
            self.e.info[key] = 1
        self.e.info["spec"] = 8
        self.assertEqual(self.ask(), "unsupported")
        self.e.info["spec"] = 1
        self.g.route(self.e, self.e.proc, "BDONE", {})
        self.assertEqual(self.ask(), "stale")
        self.assertEqual(self.e.proc.stdin.lines, [])

    def test_other_active_or_waiting_request(self):
        self.s.status["queued"] = 1
        self.assertEqual(self.ask(), "busy")
        self.s.status["queued"] = 0
        self.s.live_reqs = {1: (), 2: ()}
        self.assertEqual(self.ask(), "busy")
        self.assertEqual(self.e.proc.stdin.lines, [])

    def test_timeout_late_reply_wrong_proc_partial_and_replay(self):
        self.assertEqual(self.ask(), "unknown")
        self.assertEqual(self.e.proc.stdin.lines, ["RAM_MID_GROW 1 7 11 64\n"])
        self.assertEqual(self.ask(), "busy")
        for proc, change in [(_Proc(4242), {}), (self.e.proc, dict(id=2)), (self.e.proc, dict(slot_epoch=5)),
                             (self.e.proc, dict(resident=100)), (self.e.proc, dict(places_gen=2)),
                             (self.e.proc, dict(post_check_ns=1)), (self.e.proc, dict(alloc_bytes=4000))]:
            self.g.route(self.e, proc, "RAM_MID_GROW", {**RESULT, **change})
            self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 386)
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", RESULT)
        self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 0)
        self.assertEqual(self.e.info["ram_changes"], 9)
        self.assertEqual(self.ask(), "unknown")
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", RESULT)
        self.assertEqual(self.ask(), "busy")
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", dict(id=2, **ACTIVE, delta_mib=64, status="refused",
                                                              reason="cancelled"))
        self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 0)

    def test_eof_quarantine_and_ordinary_exclusion(self):
        with ordinary(self.e) as allowed:
            self.assertTrue(allowed)
            self.assertEqual(self.ask(), "busy")
        for key in ("ram_queued", "vram_queued"):
            setattr(self.s, key, {})
            self.assertEqual(self.ask(), "busy")
            setattr(self.s, key, None)
        self.assertEqual(self.ask(), "unknown")
        self.g.route(self.e, self.e.proc, "EOF", {})
        self.e.proc = _Proc(4243)
        with ordinary(self.e) as allowed:
            self.assertFalse(allowed)
        with ordinary(self.e, urgent=True) as allowed:
            self.assertTrue(allowed)
        self.assertEqual(self.g.state(self.e)["last_grow"]["reason"], "child_exit")
        self.assertEqual(self.ask(), "busy")

    def test_widths_reserve_and_explicit_line(self):
        self.assertEqual([reserve_mib(w) for w in WIDTHS], [386, 452, 584])
        for w in WIDTHS:
            self.e.proc.stdin.lines.clear()
            self.assertEqual(self.ask(delta_mib=w), "unknown")
            self.assertEqual(self.e.proc.stdin.lines, [f"RAM_MID_GROW {self.g.seq} 7 11 {w}\n"])
            self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], reserve_mib(w))
            # a reply for another width, or beyond the asked width, never settles the reservation
            unit = 2 << 20
            big = dict(RESULT, id=self.g.seq, delta_mib=w, added_bytes=(w << 20) + 1,
                       alloc_bytes=(w << 20) + unit, resident=100 + (w << 20) + 1, dynamic=(w << 20) + 1,
                       physical=100 + (w << 20) + unit)
            for wrong in (dict(RESULT, id=self.g.seq, delta_mib=w * 2), big):
                self.g.route(self.e, self.e.proc, "RAM_MID_GROW", wrong)
                self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], reserve_mib(w))
            self.g.route(self.e, self.e.proc, "RAM_MID_GROW", dict(RESULT, id=self.g.seq, delta_mib=w))
            self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 0)
        for bad in (0, 32, 63, 65, 96, 192, 255, 257, 512, 4096):
            with self.assertRaises(ValueError):
                self.ask(delta_mib=bad)

    def test_status_keeps_only_ram_words_keys(self):
        self.e.info["ram_dynamic_mib"] = 0
        self.assertEqual(self.ask(), "unknown")
        noise = {f"{a}{i}": 5 for a in ("ram_at", "dxgi_at", "dxgi_free", "nvml_at", "commit_at", "host_free",
                                       "commit_free", "commit_limit", "nvml_free", "decided_at") for i in range(4)}
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", dict(RESULT, ram_dynamic_mib=62, ram_regions=1, **noise))
        self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 0)
        self.assertEqual((self.e.info["ram_dynamic_mib"], self.e.info["ram_regions"]), (62, 1))
        self.assertFalse(set(noise) & set(self.e.info))
        self.assertFalse({k for k in self.e.info if k[-1:].isdigit()})

    def test_ram_words_keys_match_engine_format(self):
        import re
        root = Path(__file__).resolve().parents[2]
        text = (root / "src" / "models" / "qwen4exp" / "serve" / "memory.cpp").read_text(encoding="utf-8")
        body = text[text.index("std::string QfnEngine::ram_words()"):]
        body = body[:body.index("\n}\n") if "\n}\n" in body else body.index("\r\n}\r\n")]
        printed = {k for k in re.findall(r"([a-z_]+)=%", body) if k.startswith(("ram_", "dxgi_"))}
        printed |= set(re.findall(r'"(ram_cache_reclaim)="', body))
        self.assertEqual(printed, set(RAM_WORDS_KEYS))

    def test_pump_routes_only_tokens_to_slot(self):
        e = self.e
        self.assertEqual(self.ask(), "unknown")
        e.log, e.lines, e.slot_q, e.trace_q, e.prompt_q = None, queue.Queue(), [queue.Queue()], queue.Queue(), queue.Queue()
        e.slot_ends = 0
        e.proc.stdout = ["RAM_GROW_ACTIVE request_epoch=7 slot_epoch=11\n", "BT 0 123\n",
                         "RAM_MID_GROW " + " ".join(f"{k}={v}" for k, v in RESULT.items()) + "\n", "BDONE 0 1 stop 12\n"]
        e._pump()
        self.assertEqual(self.g.last["status"], "applied")
        self.assertEqual(self.g.state(e)["grow_reserved_mib"], 0)
        self.assertIsNone(e.lines.get_nowait())
        self.assertEqual([x.split()[0] for x in list(e.slot_q[0].queue) if x], ["BT", "BDONE"])


class Http(Slots):
    N = 1

    def setUp(self):
        with patch("serve.router.Router.start_telemetry"):
            self.start({"test": "x"})
        self.engine.proc = _Proc(4242)
        self.engine.wlock = threading.Lock()
        self.engine.engine_id = lambda: BODY["engine_id"]
        self.svc.api_key = "test-local"
        self.g = setup(self.engine)

    def call(self, body=BODY, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            c.request("POST", "/v1/ram/grow", json.dumps(body), {"Content-Type": "application/json",
                      "Authorization": "Bearer test-local", **(headers or {})})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_access_and_bad_body(self):
        self.assertEqual(self.call(headers={"Authorization": "wrong"})[0], 401)
        self.assertEqual(self.call(headers={"X-Forwarded-For": "localhost"})[0], 403)
        for change in [dict(delta_mib=63), dict(delta_mib=64.0), dict(delta_mib=96), dict(delta_mib=512),
                       dict(delta_mib=0), dict(slot_epoch=True), dict(extra=0)]:
            self.assertEqual(self.call({**BODY, **change})[0], 400)
        self.assertEqual(self.call({**BODY, "request_epoch": 10})[0], 409)
        self.svc.api_key = ""
        self.assertEqual(self.call()[0], 403)

    def test_http_busy_shrink_and_terminal(self):
        seen = threading.Event()
        self.engine._send = lambda line, target: seen.set()
        self.engine.ram = lambda *args: self.fail("ordinary resize during grow")
        self.engine.ram_mid = lambda *args: dict(status="ok", steps=[])
        self.svc.status["busy"] = True
        result = []
        t = threading.Thread(target=lambda: result.append(self.call()), daemon=True)
        t.start()
        try:
            self.assertTrue(seen.wait(2))
            self.assertEqual(self.call(), (409, {"status": "busy"}))
            self.assertEqual(self.svc.ram(6000)["status"], "busy")
            self.assertEqual(self.svc.vram(1024)["status"], "busy")
            self.assertEqual(self.svc.ram(0, mid_decode=True)["status"], "ok")
        finally:
            self.g.route(self.engine, self.engine.proc, "RAM_MID_GROW", dict(id=1, **ACTIVE, delta_mib=64,
                                                                           status="refused", reason="cancelled"))
            t.join(3)
        self.assertEqual(result[0][0], 409)
        self.assertEqual(self.svc.ram_state()["last_grow"]["reason"], "cancelled")

    def test_http_success(self):
        self.svc.status["busy"] = True
        self.engine._send = lambda line, target: self.g.route(self.engine, target[0], "RAM_MID_GROW", RESULT)
        self.assertTrue(self.svc.ram_state()["mid_decode_grow"])
        code, out = self.call()
        self.assertEqual((code, out["added_bytes"]), (200, 4000))
