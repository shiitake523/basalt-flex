"""RAM_MID (P7-N2-3C): the RAM tier of the experts shrunk while a request decodes, at its decode window ends.

ProcessEngine.ram_mid: the line goes to the engine process the call saw (never a successor), with a ticket; the pump
hands each `RAM_MID` answer to the call of its ticket (a stepped shrink's `status=step` lines are progress, the final
one ends the call); an answer for another ticket or another process is dropped; the process ending is EngineDied; an
engine_id for another process is StaleEngine with nothing sent; no answer in time is TimeoutError, the waiter gone.

POST /v1/ram with mid_decode: applied at once beside a decoding request (never queued, the request is not waited
for), refused for growth by the engine (400), bad bodies 400, an engine_id of another engine 409 (also for a change
queued before an unload and load replaced the engine: its job is dropped as stale, never applied to the successor),
/v1/status carries ram.mid_decode and ram.engine_id."""
import http.client
import json
import queue
import threading
import time
import unittest

from serve.engine.errors import EngineDied, StaleEngine
from serve.engine.process import ProcessEngine
from serve.tests.test_concurrency import Slots


class _Pipe:
    def __init__(self):
        self.lines = []
        self.closed = False

    def write(self, text):
        if self.closed:
            raise OSError("closed")
        self.lines.append(text)

    def flush(self):
        pass


class _Proc:
    def __init__(self, pid):
        self.pid = pid
        self.stdin = _Pipe()

    def poll(self):
        return None


def _engine(pid=4242, gen=3):
    e = ProcessEngine.__new__(ProcessEngine)
    e.proc = _Proc(pid)
    e.gen = gen
    e.wlock = threading.Lock()
    e.slot_cv = threading.Condition()
    e.ram_mid_lock = threading.Lock()
    e.ram_mid_seq = 0
    e.ram_mid_waiters = {}
    e.info = {}
    e.ended = False
    e.alive = lambda: True
    return e


class Process(unittest.TestCase):
    def call(self, e, *a, **kw):
        box = {}

        def run():
            try:
                box["out"] = e.ram_mid(*a, **kw)
            except Exception as exc:   # noqa: BLE001 - the test reads it
                box["err"] = exc
        t = threading.Thread(target=run)
        t.start()
        return t, box

    def sent(self, e, n=1, timeout=5.0):
        end = time.monotonic() + timeout
        while len(e.proc.stdin.lines) < n and time.monotonic() < end:
            time.sleep(0.005)
        return e.proc.stdin.lines

    def test_engine_id(self):
        e = _engine()
        self.assertEqual(e.engine_id(), "4242.3")
        e.alive = lambda: False
        self.assertIsNone(e.engine_id())

    def test_steps_then_final(self):
        e = _engine()
        steps = []
        t, box = self.call(e, 2361, 256, "4242.3", on_step=steps.append)
        lines = self.sent(e)
        self.assertEqual(lines, ["RAM_MID 2361 step=256 id=1\n"])
        proc = e.proc
        e._route_ram_mid(proc, "RAM_MID status=step id=1 boundary=1 pause_ms=12.5 actual_mib=4400 released_mib=256")
        e._route_ram_mid(proc, "RAM_MID status=step id=9 boundary=1 actual_mib=1")     # another ticket: dropped
        e._route_ram_mid(_Proc(1), "RAM_MID status=ok id=1 actual_mib=1")             # another process: dropped
        e._route_ram_mid(proc, "RAM_MID status=ok id=1 boundaries=2 decode_boundaries=2 pause_max_ms=13.0 "
                               "actual_mib=2361 released_total_mib=512 ram_dynamic_mib=0")
        t.join(5)
        out = box["out"]
        self.assertEqual((out["status"], out["actual_mib"], out["boundaries"]), ("ok", 2361, 2))
        self.assertEqual(len(out["steps"]), 1)
        self.assertEqual(steps[0]["pause_ms"], 12.5)
        self.assertEqual(out["engine_id"], "4242.3")
        self.assertEqual(e.info["ram_dynamic_mib"], 0)                   # the figures reach the status
        self.assertEqual(e.ram_mid_waiters, {})

    def test_superseded_is_returned_and_error_raised(self):
        e = _engine()
        t1, b1 = self.call(e, 3000)
        self.sent(e, 1)
        t2, b2 = self.call(e, 2400)
        self.sent(e, 2)
        e._route_ram_mid(e.proc, "RAM_MID status=superseded id=1 by=2")
        e._route_ram_mid(e.proc, "RAM_MID status=error id=2 mid_decode=1 error=RAM_MID_shrinks_only")
        t1.join(5)
        t2.join(5)
        self.assertEqual(b1["out"]["status"], "superseded")
        self.assertIsInstance(b2["err"], ValueError)
        self.assertIn("shrinks only", str(b2["err"]))
        self.assertEqual(e.ram_mid_waiters, {})

    def test_stale_engine_id_sends_nothing(self):
        e = _engine()
        with self.assertRaises(StaleEngine):
            e.ram_mid(1000, 0, "4242.2")                                 # an earlier start of the same pid
        with self.assertRaises(StaleEngine):
            e.ram_mid(1000, 0, "777.3")
        self.assertEqual(e.proc.stdin.lines, [])
        self.assertEqual(e.ram_mid_waiters, {})

    def test_engine_end_is_engine_died(self):
        e = _engine()
        t, box = self.call(e, 1000)
        self.sent(e)
        e._end_ram_mid(_Proc(1))                                          # another process ending: nothing
        time.sleep(0.05)
        self.assertTrue(t.is_alive())
        e._end_ram_mid(e.proc)
        t.join(5)
        self.assertIsInstance(box["err"], EngineDied)

    def test_sent_to_the_process_it_saw(self):
        e = _engine()
        old = e.proc
        t, box = self.call(e, 1000)
        self.sent(e)
        e.proc = _Proc(5151)                                              # a successor started meanwhile
        e._route_ram_mid(e.proc, "RAM_MID status=ok id=1 actual_mib=1000")   # its answers never end this call
        time.sleep(0.05)
        self.assertTrue(t.is_alive())
        self.assertEqual(e.proc.stdin.lines, [])
        e._end_ram_mid(old)
        t.join(5)
        self.assertIsInstance(box["err"], EngineDied)

    def test_dead_pipe_is_engine_died(self):
        e = _engine()
        e.proc.stdin.closed = True
        e._died = lambda: EngineDied("gone")
        with self.assertRaises(EngineDied):
            e.ram_mid(1000)
        self.assertEqual(e.ram_mid_waiters, {})

    def test_timeout_leaves_no_waiter(self):
        e = _engine()
        with self.assertRaises(TimeoutError):
            e.ram_mid(1000, timeout=0.1)
        self.assertEqual(e.ram_mid_waiters, {})
        e._route_ram_mid(e.proc, "RAM_MID status=ok id=1 actual_mib=1000")   # late: dropped, no error
        self.assertEqual(e.ram_mid_seq, 1)

    def test_tickets_grow(self):
        e = _engine()
        for n in (1, 2, 3):
            t, _ = self.call(e, 100 * n)
            self.sent(e, n)
            e._route_ram_mid(e.proc, f"RAM_MID status=ok id={n} actual_mib={100 * n}")
            t.join(5)
        self.assertEqual([l.split()[-1] for l in e.proc.stdin.lines], ["id=1", "id=2", "id=3"])


class Http(Slots):
    N = 2

    def setUp(self):
        self.start({"slow": "x" * 80}, delay=0.02)
        self.engine.info = {"ram_elastic": 1, "ram_mid": 1}
        self.eid = "100.1"
        self.engine.engine_id = lambda: self.eid
        self.mid_calls, self.ram_calls = [], []

        def ram_mid(budget, step=0, engine_id=None, timeout=120.0, on_step=None):
            self.mid_calls.append((budget, step, engine_id, self.engine.busy))
            if budget > 5000:
                raise ValueError("RAM_MID shrinks only (the tier is 5000 MiB); grow between requests with RAM")
            return {"status": "ok", "actual_mib": budget, "boundaries": 2 if step else 1,
                    "decode_boundaries": 1 if self.engine.busy else 0, "steps": [], "engine_id": self.eid}
        self.engine.ram_mid = ram_mid

        def ram(budget):
            self.ram_calls.append((budget, self.eid))
            return {"status": "ok", "operation": "shrink", "actual_mib": budget}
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

    def test_mid_decode_beside_a_decoding_request(self):
        t = self.decoding()
        status, body = self.ram({"resident_budget_mib": 2361, "mid_decode": True, "step_mib": 256,
                                 "engine_id": self.eid})
        self.assertEqual((status, body["status"], body["actual_mib"]), (200, "ok", 2361))
        self.assertTrue(body["request_running"])
        self.assertEqual(self.mid_calls, [(2361, 256, self.eid, 1)])    # sent while the request decoded
        self.assertIsNone(self.get("/v1/status")["ram"]["pending"])     # never queued
        self.assertTrue(t.is_alive())                                    # the request was not waited for
        t.join(15)
        self.assertEqual(self.ram_calls, [])

    def test_mid_decode_idle(self):
        status, body = self.ram({"resident_budget_mib": 3000, "mid_decode": True})
        self.assertEqual((status, body["status"]), (200, "ok"))
        self.assertFalse(body["request_running"])
        self.assertEqual(self.mid_calls[0][:3], (3000, 0, self.eid))
        self.assertTrue(self.get("/v1/status")["ram"]["applied"]["mid_decode"])

    def test_growth_is_refused_by_the_engine(self):
        status, body = self.ram({"resident_budget_mib": 9000, "mid_decode": True})
        self.assertEqual(status, 400)
        self.assertIn("shrinks only", body["error"]["message"])

    def test_bad_bodies(self):
        for bad in ({"resident_budget_mib": 100, "mid_decode": "yes"},
                    {"resident_budget_mib": 100, "step_mib": 256},                    # step without mid_decode
                    {"resident_budget_mib": 100, "mid_decode": True, "step_mib": -1},
                    {"resident_budget_mib": 100, "mid_decode": True, "step_mib": True},
                    {"resident_budget_mib": 100, "mid_decode": True, "engine_id": 5},
                    {"resident_budget_mib": 100, "mid_decode": True, "engine_id": ""},
                    {"resident_budget_mib": None, "mid_decode": True},               # a shrink needs a size
                    {"resident_budget_mib": 100, "mid": True}):
            self.assertEqual(self.ram(bad)[0], 400, bad)
        self.assertEqual(self.mid_calls, [])

    def test_stale_engine_id_is_409_and_nothing_sent(self):
        for body in ({"resident_budget_mib": 100, "mid_decode": True, "engine_id": "99.1"},
                     {"resident_budget_mib": 100, "engine_id": "99.1"}):
            status, out = self.ram(body)
            self.assertEqual(status, 409, body)
            self.assertEqual(out["error"]["type"], "stale_engine")
        self.assertEqual((self.mid_calls, self.ram_calls), ([], []))

    def test_queued_change_is_dropped_when_the_engine_was_replaced(self):
        t = self.decoding()
        status, body = self.ram({"resident_budget_mib": 2048})
        self.assertEqual(status, 202)
        self.eid = "200.2"                       # an unload and load replaced the engine before the gap
        t.join(15)
        self.wait_for(lambda: self.get("/v1/status")["ram"]["pending"] is None, "the queued job ended")
        self.assertEqual(self.ram_calls, [])     # never applied to the successor

    def test_status_reports_capability_and_engine(self):
        st = self.get("/v1/status")["ram"]
        self.assertTrue(st["mid_decode"])
        self.assertEqual(st["engine_id"], self.eid)

    def test_engine_without_ram_mid_is_refused(self):
        self.engine.info["ram_mid"] = 0          # an N2-3B engine: no RAM_MID
        status, body = self.ram({"resident_budget_mib": 100, "mid_decode": True})
        self.assertEqual(status, 400)
        self.assertIn("ram_mid", body["error"]["message"])
        self.assertEqual(self.mid_calls, [])

    def test_engine_death_and_timeout(self):
        def died(*a, **k):
            raise EngineDied("the engine ended")
        self.engine.ram_mid = died
        self.assertEqual(self.ram({"resident_budget_mib": 100, "mid_decode": True})[0], 503)

        def slow(*a, **k):
            raise TimeoutError("the engine did not finish the RAM_MID shrink in time")
        self.engine.ram_mid = slow
        self.assertEqual(self.ram({"resident_budget_mib": 100, "mid_decode": True})[0], 504)


if __name__ == "__main__":
    unittest.main()
