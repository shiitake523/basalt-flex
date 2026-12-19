"""POST /v1/ram (P7-N2-3B): the RAM tier of the experts grown or shrunk between requests.  Idle: applied at once.
While requests decode: queued (202) and applied at the first gap, the newest one wins, new requests wait; with
`if_idle` refused at once (409) and never queued.  A bad body is 400 (unknown fields too).  An engine that does not
report ram_elastic=1 (the official release) is refused before anything is sent.  The engine's RAM reply line is
parsed into /v1/status."""
import http.client
import json
import unittest

from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine
from serve.tests.test_concurrency import Slots


class RamQueue(Slots):
    N = 2

    def setUp(self):
        self.seen = []                                   # the budgets the engine was told, in order
        self.start({"slow": "x" * 60}, delay=0.02)
        self.engine.info = {"ram_elastic": 1}

        def ram(budget_mib):
            if self.engine.busy:
                raise ValueError("RAM: not while batch slots are decoding")
            self.seen.append(budget_mib)
            self.runs_at_apply = len(self.engine.requests)
            op = "query" if budget_mib is None else "expand"
            return {"status": "ok", "operation": op, "actual_mib": budget_mib or 0, "ram_fixed_mib": 100,
                    "ram_dynamic_mib": 0, "ram_stranded_mib": 0}
        self.engine.ram = ram

    def ram(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            c.request("POST", "/v1/ram", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def decoding(self):
        ts, _ = self.run_all([lambda: self.chat("slow")])
        self.wait_for(lambda: self.engine.busy == 1, "a request decodes")
        return ts[0]

    def test_idle_applies_at_once(self):
        status, body = self.ram({"resident_budget_mib": 4096})
        self.assertEqual((status, body["status"], body["operation"]), (200, "ok", "expand"))
        self.assertEqual(self.seen, [4096])
        state = self.get("/v1/status")["ram"]
        self.assertTrue(state["elastic"])
        self.assertIsNone(state["pending"])
        self.assertEqual(state["applied"]["resident_budget_mib"], 4096)

    def test_null_is_a_query(self):
        status, body = self.ram({"resident_budget_mib": None})
        self.assertEqual((status, body["operation"]), (200, "query"))
        self.assertEqual(self.seen, [None])
        self.assertIsNone(self.get("/v1/status")["ram"]["applied"])   # a query changes nothing

    def test_bad_bodies_are_400_and_send_nothing(self):
        for bad in ({}, {"resident_budget_mib": "big"}, {"resident_budget_mib": -1}, {"resident_budget_mib": True},
                    {"resident_budget_mib": 1.5}, {"resident_budget_mib": 1024, "extra": 1},
                    {"budget_mib": 1024}, {"resident_budget_mib": 1024, "if_idle": "yes"},
                    {"resident_budget_mib": 1 << 41}):
            self.assertEqual(self.ram(bad)[0], 400, bad)
        self.assertEqual(self.seen, [])

    def test_bad_body_is_400_even_when_busy(self):
        t = self.decoding()
        self.assertEqual(self.ram({"resident_budget_mib": 1, "x": 2})[0], 400)
        self.assertIsNone(self.get("/v1/status")["ram"]["pending"])
        t.join(15)

    def test_busy_is_queued_then_applied_at_the_gap(self):
        t = self.decoding()
        status, body = self.ram({"resident_budget_mib": 2048})
        self.assertEqual((status, body["status"], body["resident_budget_mib"]), (202, "pending", 2048))
        self.assertEqual(self.seen, [])
        t.join(15)
        self.wait_for(lambda: self.seen == [2048], "applied once the request ended")

    def test_if_idle_while_busy_is_409_and_not_queued(self):
        t = self.decoding()
        status, body = self.ram({"resident_budget_mib": 2048, "if_idle": True})
        self.assertEqual((status, body["status"]), (409, "busy"))
        self.assertIsNone(self.get("/v1/status")["ram"]["pending"])
        t.join(15)
        self.assertEqual(self.seen, [])                  # never applied later either

    def test_if_idle_when_idle_applies(self):
        status, body = self.ram({"resident_budget_mib": 512, "if_idle": True})
        self.assertEqual((status, body["status"]), (200, "ok"))
        self.assertEqual(self.seen, [512])

    def test_mapped_reclaim_is_capability_gated_and_never_queued(self):
        self.engine.engine_id = lambda: "321.1"
        state = self.get("/v1/status")["ram"]
        req = {"resident_budget_mib": None, "if_idle": True, "engine_id": state["engine_id"],
               "reclaim_cache_mib": 1200}
        self.assertFalse(state["cache_reclaim"])
        self.assertEqual(self.ram(req)[0], 400)
        self.engine.info["ram_cache_reclaim"] = 1
        self.assertTrue(self.get("/v1/status")["ram"]["cache_reclaim"])
        for invalid in ({"if_idle": False}, {"mid_decode": True}, {"resident_budget_mib": 1200},
                        {"reclaim_cache_mib": 4097}, {"engine_id": None}):
            self.assertEqual(self.ram({**req, **invalid})[0], 400)
        self.assertEqual(self.ram({**req, "engine_id": "stale"})[0], 409)
        t = self.decoding()
        self.assertEqual(self.ram(req)[0], 409)
        self.assertIsNone(self.get("/v1/status")["ram"]["pending"])
        t.join(15)
        self.assertEqual(self.seen, [])

        def offer(budget, *, timeout, reclaim_cache_mib):
            self.assertIsNone(budget)
            self.assertEqual(timeout, 4.0)
            self.seen.append(reclaim_cache_mib)
            return {"status": "ok", "operation": "reclaim", "offered_bytes": 4096}

        self.engine.ram = offer
        status, out = self.ram(req)
        self.assertEqual((status, out["operation"], out["offered_bytes"]), (200, "reclaim", 4096))
        self.assertEqual(self.seen, [1200])
        self.assertIsNone(self.get("/v1/status")["ram"]["applied"])

    def test_requests_arriving_meanwhile_wait_for_the_resize(self):
        first = self.decoding()
        self.assertEqual(self.ram({"resident_budget_mib": 2048})[0], 202)
        order = []
        ts, _ = self.run_all([lambda: (self.chat("slow"), order.append("second"))])
        self.wait_for(lambda: self.seen == [2048], "applied once the first request ended")
        first.join(15)
        ts[0].join(20)
        self.assertEqual(order, ["second"])
        self.assertLess(self.runs_at_apply, len(self.engine.requests))

    def test_engine_without_the_capability_is_refused(self):
        self.engine.info["ram_elastic"] = 0              # e.g. the official release: no RAM command at all
        status, body = self.ram({"resident_budget_mib": 2048})
        self.assertEqual(status, 400)
        self.assertIn("ram_elastic", body["error"]["message"])
        self.assertEqual(self.seen, [])

    def test_engine_refusal_is_400_and_recorded(self):
        def refuse(_budget):
            raise ValueError("RAM: the resident expert copy is not active")
        self.engine.ram = refuse
        status, body = self.ram({"resident_budget_mib": 2048})
        self.assertEqual(status, 400)
        self.assertEqual(self.svc.ram_state()["error"], "RAM: the resident expert copy is not active")

    def test_engine_death_is_503(self):
        def died(_budget):
            raise EngineDied("the engine ended")
        self.engine.ram = died
        self.assertEqual(self.ram({"resident_budget_mib": 2048})[0], 503)


class RamLine(unittest.TestCase):
    def test_parse(self):
        out = ProcessEngine.parse_ram_line(
            "RAM status=ok operation=expand requested_mib=4096 actual_mib=4090 clamped=1 stop=dxgi:_12_MiB "
            "read_ms=31.5 ram_stranded_mib=0 dxgi_allowance_mib=-1")
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["actual_mib"], 4090)
        self.assertEqual(out["clamped"], 1)
        self.assertEqual(out["read_ms"], 31.5)
        self.assertEqual(out["stop"], "dxgi:_12_MiB")
        self.assertEqual(out["dxgi_allowance_mib"], -1)


if __name__ == "__main__":
    unittest.main()
