"""P7-N2-4: the /v1/vram fixes the autonomous coordination rests on - a change meant for one engine process is
refused (409) when no engine runs (it never becomes the next load's reserve, queued ones included), `homes_only`
hands the RAM homes back without resizing the expert cache or touching the reserve, a refused VRAM step after the
RAM step reports what the RAM step changed, and a VRAM reply refreshes the RAM tier's figures in the status."""
import queue
import unittest

from serve.engine.process import ProcessEngine
from serve.tests.test_vram_evict import Http


class Coordination(Http):

    def setUp(self):
        super().setUp()
        self.alive = True
        self.engine.alive = lambda: self.alive

        def vram(reserve_mib, evict=None, margin_mib=None, homes_only=False):
            self.calls.append(("homes",) if homes_only else ("vram", reserve_mib, evict, margin_mib, self.eid))
            if self.vram_error:
                raise ValueError(self.vram_error)
            return {"reserve_mib": reserve_mib, "vram_free_mib": 9000, "expert_slots": 10, "expert_cache_mib": 4096,
                    "evict": "ssd" if evict == "ssd" else "ram", "homes_only": int(homes_only)}
        self.engine.vram = vram

    # 2. engine_id with no engine running
    def test_engine_id_with_no_engine_is_409_and_the_reserve_unchanged(self):
        self.svc.vram_reserve = 2048
        self.alive = False
        status, body = self.vram({"reserve_mib": 6144, "evict": "ssd", "engine_id": self.eid})
        self.assertEqual((status, body["error"]["type"]), (409, "stale_engine"))
        self.assertIn("no engine runs now", body["error"]["message"])
        self.assertEqual(self.svc.vram_reserve, 2048)          # never the next load's reserve
        self.assertEqual(self.calls, [])

    def test_without_engine_id_an_unloaded_engine_keeps_it_for_the_load(self):
        self.alive = False
        status, body = self.vram({"reserve_mib": 6144})
        self.assertEqual((status, body["status"]), (200, "not loaded"))
        self.assertEqual(self.svc.vram_reserve, 6144)          # as before: the machine's reserve

    def test_a_queued_change_is_dropped_when_the_engine_ended_before_the_gap(self):
        self.svc.vram_reserve = 2048
        t = self.decoding()
        status, _ = self.vram({"reserve_mib": 6144, "evict": "ssd", "engine_id": self.eid})
        self.assertEqual(status, 202)
        self.alive = False                                     # the engine ended (unloaded) before the gap
        t.join(15)
        self.wait_for(lambda: self.get("/v1/status")["vram"]["pending"] is None, "the queued job ended")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.svc.vram_reserve, 2048)
        self.assertIn("no engine runs now", self.get("/v1/status")["vram"]["error"])

    # 3. homes only: no resize, the reserve untouched
    def test_homes_only_resizes_nothing_and_keeps_the_reserve(self):
        self.svc.vram_reserve = 3072
        status, body = self.vram({"homes_only": True})
        self.assertEqual((status, body["homes_only"]), (200, 1))
        self.assertEqual(self.calls, [("homes",)])
        self.assertEqual(self.svc.vram_reserve, 3072)

    def test_homes_only_queued_while_busy(self):
        self.svc.vram_reserve = 3072
        t = self.decoding()
        status, body = self.vram({"homes_only": True, "engine_id": self.eid})
        self.assertEqual((status, body["status"]), (202, "pending"))
        self.assertTrue(self.get("/v1/status")["vram"]["pending"]["homes_only"])
        t.join(15)
        self.wait_for(lambda: self.calls == [("homes",)], "applied at the gap")
        self.assertEqual(self.svc.vram_reserve, 3072)

    def test_homes_only_refusals(self):
        for bad in ({"homes_only": True, "reserve_mib": 4096}, {"homes_only": True, "evict": "ssd"},
                    {"homes_only": True, "margin_mib": 0}, {"homes_only": True, "ram_budget_mib": 100},
                    {"homes_only": 1}, {"homes_only": "yes"}):
            self.assertEqual(self.vram(bad)[0], 400, bad)
        self.engine.info = {"ram_elastic": 1}                  # no vram_evict: no homes to speak of
        self.assertEqual(self.vram({"homes_only": True})[0], 400)
        self.engine.info = {"ram_elastic": 1, "vram_evict": 1}
        self.alive = False
        self.assertEqual(self.vram({"homes_only": True})[0], 400)
        self.assertEqual(self.vram({"homes_only": True, "engine_id": self.eid})[0], 409)
        self.assertEqual(self.calls, [])

    # 4. a refused VRAM step after the RAM step: what the RAM step did is reported
    def test_partial_change_reports_the_ram_step(self):
        self.vram_error = "VRAM: refilling the cache failed"
        status, body = self.vram({"reserve_mib": 6144, "ram_budget_mib": 2361})
        self.assertEqual(status, 400)
        err = body["error"]
        self.assertTrue(err["partial"])
        self.assertEqual((err["ram_first"]["actual_mib"], err["ram_first"]["released_mib"]), (2361, 4000 - 2361))
        self.assertIn("stays so", err["message"])
        self.assertEqual([c[0] for c in self.calls], ["ram", "vram"])

    def test_partial_change_queued_shows_in_the_status(self):
        self.vram_error = "VRAM: refilling the cache failed"
        t = self.decoding()
        self.assertEqual(self.vram({"reserve_mib": 6144, "ram_budget_mib": 2361})[0], 202)
        t.join(15)
        self.wait_for(lambda: self.get("/v1/status")["vram"]["partial"] is not None, "the partial change recorded")
        st = self.get("/v1/status")["vram"]
        self.assertEqual(st["partial"]["actual_mib"], 2361)
        self.assertIn("RAM tier was shrunk first", st["error"])
        self.vram_error = None                                  # a later success clears it
        self.assertEqual(self.vram({"reserve_mib": 6144})[0], 200)
        self.assertEqual(self.get("/v1/status")["vram"]["partial"], None)

    def test_a_refused_vram_step_without_a_ram_step_is_a_plain_400(self):
        self.vram_error = "VRAM: the experts the cache gives back need 4673 MiB of RAM (nothing changed)"
        status, body = self.vram({"reserve_mib": 6144, "evict": "ram"})
        self.assertEqual(status, 400)
        self.assertNotIn("partial", body["error"])

    def test_a_change_for_one_engine_leaves_other_models_reserves(self):
        # the single-model router has no other model; the reserve of the shown one changes only once applied
        self.svc.vram_reserve = 2048
        status, _ = self.vram({"reserve_mib": 6144, "engine_id": "99.1"})
        self.assertEqual(status, 409)
        self.assertEqual(self.svc.vram_reserve, 2048)


class VramLine(unittest.TestCase):
    """ProcessEngine reads the VRAM line: the words, and the RAM tier's figures into the status (P7-N2-4)."""

    def engine(self, line):
        e = ProcessEngine.__new__(ProcessEngine)
        e.alive = lambda: True
        e.sent = []
        e._send = e.sent.append
        e.lines = queue.Queue()
        e.lines.put(line)
        e.info = {"ram_vram_home_mib": 4404, "ram_pending_free_mib": 0}
        return e

    def test_homes_word(self):
        e = self.engine("VRAM reserve_mib=1536 homes_only=1 vram_ms=0.3")
        out = e.vram(None, homes_only=True)
        self.assertEqual(e.sent, ["VRAM homes"])
        self.assertEqual(out["homes_only"], 1)

    def test_the_ram_figures_refresh_the_status(self):
        e = self.engine("VRAM reserve_mib=1536 ram_homes_mib=2046 homes_only=1 vram_ms=321.5 ram_resident_mib=4407 "
                        "ram_vram_home_mib=0 ram_dynamic_mib=2046 ram_pending_free_mib=1284 ram_stranded_mib=0 "
                        "ram_async_free_max_ms=12.5 dxgi_allowance_mib=9725 vram_evict=1")
        e.vram(None, homes_only=True)
        self.assertEqual(e.info["ram_vram_home_mib"], 0)        # not the reply's ram_homes_mib (dynamic included)
        self.assertEqual(e.info["ram_pending_free_mib"], 1284)
        self.assertEqual(e.info["ram_async_free_max_ms"], 12.5)
        self.assertEqual(e.info["dxgi_allowance_mib"], 9725)
        self.assertNotIn("ram_homes_mib", e.info)

    def test_an_engine_without_the_figures_leaves_them(self):
        e = self.engine("VRAM reserve_mib=1536 expert_slots=3040 vram_free_mib=1300")
        e.vram(1536)
        self.assertEqual(e.info["ram_vram_home_mib"], 4404)


if __name__ == "__main__":
    unittest.main()
