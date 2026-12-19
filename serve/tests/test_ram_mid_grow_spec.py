"""P8-1 D-1: the decode growth under DFlash2 (INFO ram_mid_grow_spec=1): capability, widths, ledger and HTTP (CPU only)."""
import http.client
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.engine.process import info_facts
from serve.engine.ram_grow import SPEC_WIDTHS, WIDTHS, GrowLedger, capable, capable_spec, reserve_mib, widths
from serve.tests.test_concurrency import Slots
from serve.tests.test_ram_mid import _engine, _Proc
from serve.tests.test_ram_mid_grow import ACTIVE, BODY, INFO, RESULT

# what the engine prints with --spec 8 --dflash2 ... --exp ram_mid_grow=1,ram_grow_bg=1,ram_mid_grow_spec=1 (one slot)
SPEC_INFO = dict(ram_mid=1, ram_elastic=1, ram_mid_grow_spec=1, continuous=1, batch_slots=1, spec=8, lookup=0)


def setup(engine, info):
    engine.info = dict(info)
    ledger = engine.grow_ledger = GrowLedger()
    ledger.route(engine, engine.proc, "RAM_GROW_ACTIVE", ACTIVE)
    return ledger


class Capability(unittest.TestCase):
    def setUp(self):
        self.e = _engine()

    def test_engine_info_line_parses_to_the_capability(self):
        self.e.info = info_facts("INFO kv=q8 spec=8 mtp_max=0 lookup=0 ram_elastic=1 ram_mid=1 ram_mid_grow_spec=1 "
                                 "continuous=1 batch_slots=1")
        self.assertTrue(capable_spec(self.e))
        self.assertFalse(capable(self.e))
        self.assertEqual(widths(self.e), SPEC_WIDTHS)

    def test_spec_zero_unchanged(self):
        self.e.info = dict(INFO)
        self.assertTrue(capable(self.e))
        self.assertFalse(capable_spec(self.e))
        self.assertEqual(widths(self.e), WIDTHS)

    def test_every_word_and_type_is_required(self):
        for key in SPEC_INFO:
            info = dict(SPEC_INFO)
            info.pop(key)
            self.e.info = info
            self.assertFalse(capable_spec(self.e), key)
        for key, bad in [("ram_mid_grow_spec", 0), ("ram_mid_grow_spec", True), ("ram_mid_grow_spec", "1"),
                         ("batch_slots", 2), ("continuous", 0), ("ram_mid", 0), ("ram_elastic", 0),
                         ("spec", 1), ("spec", 0), ("spec", 17), ("spec", 8.0), ("spec", "8"),
                         ("spec", 2), ("spec", 4), ("spec", 7), ("spec", 9), ("spec", 16), ("spec", True),
                         ("lookup", 1), ("lookup", 4), ("lookup", False), ("ram_mid_grow", 1), ("ram_mid_grow", "0")]:
            self.e.info = {**SPEC_INFO, key: bad}
            self.assertFalse(capable_spec(self.e), (key, bad))
            self.assertEqual(widths(self.e), () if key != "ram_mid_grow" or bad != 1 else ())
        self.e.info = dict(SPEC_INFO)
        self.e.engine_id = lambda: None
        self.assertFalse(capable_spec(self.e))

    def test_both_words_never_capable_twice(self):
        # spec=0's word with a drafter's window: neither (spec=0 asks spec=1, DFlash2 asks no ram_mid_grow)
        self.e.info = {**SPEC_INFO, "ram_mid_grow": 1}
        self.assertFalse(capable(self.e))
        self.assertFalse(capable_spec(self.e))


class Ledger(unittest.TestCase):
    def setUp(self):
        self.e = _engine()
        self.g = setup(self.e, SPEC_INFO)
        self.s = SimpleNamespace(engine=self.e, ram_queued=None, vram_queued=None,
                                 status={"busy": True, "queued": 0}, live_reqs={})

    def ask(self, **overrides):
        return self.g.ask(self.s, {**BODY, **overrides}, timeout=0)

    def test_state_keeps_spec_zero_word_and_names_its_own(self):
        st = self.g.state(self.e)
        self.assertIs(st["mid_decode_grow"], False)           # a spec=0 supervisor sees no growth
        self.assertIs(st["mid_decode_grow_spec"], True)
        self.assertEqual(st["grow_widths_mib"], [64])
        self.assertEqual((st["request_epoch"], st["slot_epoch"]), (7, 11))
        self.e.info = dict(INFO)
        st = self.g.state(self.e)
        self.assertEqual((st["mid_decode_grow"], st["mid_decode_grow_spec"], st["grow_widths_mib"]),
                         (True, False, [64, 128, 256]))
        self.e.info = {}
        st = self.g.state(self.e)
        self.assertEqual((st["mid_decode_grow"], st["mid_decode_grow_spec"], st["request_epoch"]), (False, False, None))

    def test_only_64_is_sent(self):
        for w in (128, 256):
            self.assertEqual(self.ask(delta_mib=w), {"status": "unsupported", "reason": "width"})
            self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 0)
        self.assertEqual(self.e.proc.stdin.lines, [])
        self.assertEqual(self.ask()["status"], "unknown")      # sent: no reply within timeout=0
        self.assertEqual(self.e.proc.stdin.lines, ["RAM_MID_GROW 1 7 11 64\n"])
        self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], reserve_mib(64))
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", RESULT)
        self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 0)
        self.assertEqual(self.g.state(self.e)["last_grow"]["status"], "applied")

    def test_mode_b_publication_keeps_its_words(self):
        """C-4: mode B (--exp ram_grow_bg=2) changes nothing here: the same capability word, 64 MiB only, the same
        publication evidence; its own words (mode=B, the boundary's register_ns and alias_ns, prep_register_ns=0)
        reach last_grow (so /v1/status tells A from B), never the engine's INFO facts."""
        self.assertEqual(self.ask()["status"], "unknown")
        line = "RAM_MID_GROW bg=1 mode=B prep_register_ns=0 prep_alias_ns=0 register_ns=812345 alias_ns=4567"
        words = info_facts(line)
        self.assertEqual(words["mode"], "B")
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", {**RESULT, **words})
        last = self.g.state(self.e)["last_grow"]
        self.assertEqual((last["status"], last["bg"], last["mode"], last["prep_register_ns"], last["register_ns"],
                          last["alias_ns"]), ("applied", 1, "B", 0, 812345, 4567))
        self.assertFalse(any(k in self.e.info for k in ("mode", "bg", "register_ns", "alias_ns", "prep_register_ns")))
        self.assertTrue(capable_spec(self.e))
        self.assertEqual(widths(self.e), SPEC_WIDTHS)

    def test_stale_generation_engine_and_lost_capability(self):
        for change in [dict(engine_id="4242.2"), dict(request_epoch=8), dict(slot_epoch=12)]:
            self.assertEqual(self.ask(**change)["status"], "stale")
        self.e.info["ram_mid_grow_spec"] = 0
        self.assertEqual(self.ask()["status"], "unsupported")
        self.e.info["ram_mid_grow_spec"] = 1
        self.e.info["lookup"] = 2
        self.assertEqual(self.ask()["status"], "unsupported")
        self.e.info["lookup"] = 0
        self.g.route(self.e, self.e.proc, "BDONE", {})
        self.assertEqual(self.ask()["status"], "stale")
        self.assertEqual(self.e.proc.stdin.lines, [])

    def test_partial_evidence_keeps_the_reservation_and_eof_settles_it(self):
        self.assertEqual(self.ask()["status"], "unknown")
        for change in [dict(places_gen=2), dict(resident=100), dict(post_check_ns=1), dict(slot_epoch=5)]:
            self.g.route(self.e, self.e.proc, "RAM_MID_GROW", {**RESULT, **change})
            self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 386)
        self.assertEqual(self.ask()["status"], "busy")          # the reservation stands: one at a time
        self.g.route(self.e, self.e.proc, "EOF", {})
        self.assertEqual(self.g.state(self.e)["last_grow"]["reason"], "child_exit")


class Http(Slots):
    N = 1

    def setUp(self):
        with patch("serve.router.Router.start_telemetry"):
            self.start({"test": "x"})
        self.engine.proc = _Proc(4242)
        self.engine.wlock = threading.Lock()
        self.engine.engine_id = lambda: BODY["engine_id"]
        self.svc.api_key = "test-local"
        self.g = setup(self.engine, SPEC_INFO)

    def call(self, body=BODY):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            c.request("POST", "/v1/ram/grow", json.dumps(body), {"Content-Type": "application/json",
                      "Authorization": "Bearer test-local"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_status_width_and_success(self):
        self.svc.status["busy"] = True
        st = self.svc.ram_state()
        self.assertEqual((st["mid_decode_grow"], st["mid_decode_grow_spec"], st["grow_widths_mib"]),
                         (False, True, [64]))
        sent = []
        self.engine._send = lambda line, target: (sent.append(line),
                                                  self.g.route(self.engine, target[0], "RAM_MID_GROW", RESULT))
        self.assertEqual(self.call({**BODY, "delta_mib": 128}), (409, {"status": "unsupported", "reason": "width"}))
        self.assertEqual(sent, [])
        code, out = self.call()
        self.assertEqual((code, out["added_bytes"], sent), (200, 4000, ["RAM_MID_GROW 1 7 11 64"]))
        self.assertEqual(self.svc.ram_state()["last_grow"]["status"], "applied")


if __name__ == "__main__":
    unittest.main()
