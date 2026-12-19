"""P7-N2-3D: POST /v1/vram with `evict` (auto, ram, ssd), `margin_mib`, `ram_budget_mib` (RAM -> SSD first, in the same
gap) and `engine_id`; the engine command words; the refusals that stay 400."""
import http.client
import json
import unittest

from serve.engine.process import ProcessEngine
from serve.tests.test_concurrency import Slots


class Command(unittest.TestCase):
    """The VRAM and RAM command lines ProcessEngine writes."""

    def engine(self):
        e = ProcessEngine.__new__(ProcessEngine)
        sent = []
        e._vram_command = lambda command, timeout: sent.append(command) or {"reserve_mib": 1}
        e.sent = sent
        return e

    def test_vram_words(self):
        e = self.engine()
        e.vram(4096)
        e.vram(None)
        e.vram(4096, evict="ssd")
        e.vram(2048, evict="auto", margin_mib=512)
        e.vram(None, evict="ram")
        self.assertEqual(e.sent, ["VRAM 4096", "VRAM", "VRAM 4096 evict=ssd", "VRAM 2048 evict=auto margin=512",
                                  "VRAM evict=ram"])


class Http(Slots):
    N = 2

    def setUp(self):
        self.start({"slow": "x" * 80}, delay=0.02)
        self.engine.info = {"ram_elastic": 1, "ram_mid": 1, "vram_evict": 1}
        self.eid = "100.1"
        self.engine.engine_id = lambda: self.eid
        self.calls = []                          # ("ram", budget, shrink_only) / ("vram", reserve, evict, margin)
        self.vram_error = None
        self.ram_error = None

        def vram(reserve_mib, evict=None, margin_mib=None):
            self.calls.append(("vram", reserve_mib, evict, margin_mib, self.eid))
            if self.vram_error:
                raise ValueError(self.vram_error)
            to = "ssd" if evict == "ssd" else "ram"
            return {"reserve_mib": reserve_mib, "vram_free_mib": 9000, "expert_slots": 10, "evict": to,
                    "evict_mode": evict or "auto"}
        self.engine.vram = vram

        def ram(budget, shrink_only=False):
            self.calls.append(("ram", budget, shrink_only, self.eid))
            if self.ram_error:
                raise ValueError(self.ram_error)
            return {"status": "ok", "operation": "shrink", "before_mib": 4000, "actual_mib": budget,
                    "released_mib": 4000 - budget, "total_ms": 20.0, "ram_pending_free_mib": 0, "ram_stranded_mib": 0}
        self.engine.ram = ram

    def vram(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            c.request("POST", "/v1/vram", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def decoding(self):
        ts, _ = self.run_all([lambda: self.chat("slow")])
        self.wait_for(lambda: self.engine.busy == 1, "a request decodes")
        return ts[0]

    def test_plain_reserve_is_as_before(self):
        status, body = self.vram({"reserve_mib": 4096})
        self.assertEqual((status, body["status"]), (200, "ok"))
        self.assertEqual(self.calls, [("vram", 4096, None, None, self.eid)])   # no evict word: the engine's default

    def test_evict_and_margin_reach_the_engine(self):
        status, body = self.vram({"reserve_mib": 6144, "evict": "ssd"})
        self.assertEqual((status, body["evict"]), (200, "ssd"))
        status, body = self.vram({"reserve_mib": 6144, "evict": "auto", "margin_mib": 2048})
        self.assertEqual(status, 200)
        status, body = self.vram({"reserve_mib": 6144, "evict": "lean"})
        self.assertEqual(status, 200)
        self.assertEqual(self.calls, [("vram", 6144, "ssd", None, self.eid), ("vram", 6144, "auto", 2048, self.eid),
                                      ("vram", 6144, "lean", None, self.eid)])

    def test_ram_first_then_the_ssd_in_one_gap(self):
        """The RAM tier shrinks first (shrink only), then the VRAM gives its experts to the SSD - never into the RAM
        the first step freed."""
        status, body = self.vram({"reserve_mib": 6144, "ram_budget_mib": 2361})
        self.assertEqual(status, 200)
        self.assertEqual(self.calls, [("ram", 2361, True, self.eid), ("vram", 6144, "ssd", None, self.eid)])
        self.assertEqual(body["ram_first"]["actual_mib"], 2361)
        self.assertEqual(body["evict"], "ssd")

    def test_ram_first_is_refused_with_another_evict(self):
        for ev in ("ram", "lean", "auto"):
            status, body = self.vram({"reserve_mib": 6144, "ram_budget_mib": 2361, "evict": ev})
            self.assertEqual(status, 400, ev)
            self.assertIn("ssd", body["error"]["message"])
        self.assertEqual(self.calls, [])

    def test_a_refused_ram_step_leaves_the_vram_alone(self):
        self.ram_error = "RAM shrinks only (the tier is 2000 MiB)"
        status, body = self.vram({"reserve_mib": 6144, "ram_budget_mib": 3000})
        self.assertEqual(status, 400)
        self.assertEqual([c[0] for c in self.calls], ["ram"])

    def test_queued_while_busy_keeps_the_choice(self):
        t = self.decoding()
        status, body = self.vram({"reserve_mib": 6144, "ram_budget_mib": 2361})
        self.assertEqual((status, body["status"]), (202, "pending"))
        pending = self.get("/v1/status")["vram"]["pending"]
        self.assertEqual((pending["evict"], pending["ram_budget_mib"]), ("ssd", 2361))
        t.join(15)
        self.wait_for(lambda: len(self.calls) == 2, "applied at the gap")
        self.assertEqual([c[:3] for c in self.calls], [("ram", 2361, True), ("vram", 6144, "ssd")])

    def test_the_ram_refusal_stays_400_with_evict_ram(self):
        self.vram_error = ("VRAM: the experts the cache gives back need 4673 MiB of RAM, and 3220 MiB are free above "
                           "the RAM floor (512 MiB kept) (nothing changed)")
        status, body = self.vram({"reserve_mib": 8192, "evict": "ram"})
        self.assertEqual(status, 400)
        self.assertIn("nothing changed", body["error"]["message"])

    def test_bad_bodies(self):
        for bad in ({"reserve_mib": 100, "evict": "disk"}, {"reserve_mib": 100, "evict": True},
                    {"reserve_mib": 100, "margin_mib": -1}, {"reserve_mib": 100, "margin_mib": "1"},
                    {"reserve_mib": 100, "ram_budget_mib": -5}, {"reserve_mib": 100, "ram_budget_mib": False},
                    {"reserve_mib": 100, "engine_id": 7}, {"reserve_mib": 100, "engine_id": ""},
                    {"reserve_mib": 100, "evict_mode": "ssd"}, {"reserve_mib": -1}):
            self.assertEqual(self.vram(bad)[0], 400, bad)
        self.assertEqual(self.calls, [])

    def test_stale_engine_is_409_and_nothing_sent(self):
        status, body = self.vram({"reserve_mib": 6144, "evict": "ssd", "engine_id": "99.1"})
        self.assertEqual(status, 409)
        self.assertEqual(body["error"]["type"], "stale_engine")
        self.assertEqual(self.calls, [])

    def test_queued_change_is_dropped_when_the_engine_was_replaced(self):
        t = self.decoding()
        status, _ = self.vram({"reserve_mib": 6144, "evict": "ssd", "engine_id": self.eid})
        self.assertEqual(status, 202)
        self.eid = "200.2"                       # an unload and load replaced the engine before the gap
        t.join(15)
        self.wait_for(lambda: self.get("/v1/status")["vram"]["pending"] is None, "the queued job ended")
        self.assertEqual(self.calls, [])         # never applied to the successor
        self.assertIn("200.2", self.get("/v1/status")["vram"]["error"])

    def test_an_engine_without_the_choice_refuses_it(self):
        self.engine.info = {"ram_elastic": 1}
        status, body = self.vram({"reserve_mib": 6144, "evict": "ssd"})
        self.assertEqual(status, 400)
        self.assertIn("vram_evict", body["error"]["message"])
        self.assertEqual(self.vram({"reserve_mib": 6144})[0], 200)   # the plain reserve still works

    def test_status_reports_the_capability(self):
        self.assertTrue(self.get("/v1/status")["vram"]["evict"])


if __name__ == "__main__":
    unittest.main()
