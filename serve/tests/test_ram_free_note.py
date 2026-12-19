"""RAM_FREE (P8-1): the end of the engine's deferred RAM frees, told without a later command.

A shrink hands its regions' frees to a worker thread; the engine's main thread writes one `RAM_FREE` line once the
last one ended (or a free failed), between windows and between requests.  The pump applies it to `info` (what
/v1/status reports) on its own thread, never waiting for the engine: only for the engine process that wrote it (its
pid, the process the pump reads), and only when it is no older than the last reading set from that process (its
reading number ram_free_seq, and its queued count ram_free_queued: a later shrink's frees are a newer generation).
A reply read before the line and handled after it never puts the free figures back.  A failed free (stranded) and
frees still in flight (pending) stay as the engine reported them, so a supervisor keeps holding growth."""
import queue
import threading
import time
import unittest

from serve.engine.process import ProcessEngine, ram_free_verdict


class _Pipe:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)

    def flush(self):
        pass


class _Proc:
    def __init__(self, pid, out=()):
        self.pid = pid
        self.stdin = _Pipe()
        self.stdout = iter(out)

    def poll(self):
        return None


def _engine(pid=4242):
    e = ProcessEngine.__new__(ProcessEngine)
    e.proc = _Proc(pid)
    e.gen = 1
    e.wlock = threading.Lock()
    e.slot_cv = threading.Condition()
    e.ctl = threading.Lock()
    e.ram_mid_lock = threading.Lock()
    e.ram_mid_seq = 0
    e.ram_mid_waiters = {}
    e.info = {}
    e.ended = False
    e.alive = lambda: True
    return e


def _shrink_reply(seq=5, queued=8, done=0, pending=1660, physical=3765):
    """The free figures of a RAM_MID shrink's reply: the frees just queued, none finished."""
    return {"ram_pending_free_mib": pending, "ram_physical_mib": physical, "ram_stranded_mib": 0,
            "ram_stranded_regions": 0, "ram_async_frees": done, "ram_free_queued": queued, "ram_free_done": done,
            "ram_free_failed": 0, "ram_free_seq": seq, "ram_dynamic_mib": 0, "ram_regions": 0}


def _free_line(pid=4242, seq=9, queued=8, done=8, failed=0, pending=0, physical=2105, stranded=0, regions=0):
    return (f"RAM_FREE pid={pid} ram_free_queued={queued} ram_free_done={done} ram_free_failed={failed} "
            f"ram_free_seq={seq} ram_pending_free_mib={pending} ram_physical_mib={physical} "
            f"ram_stranded_mib={stranded} ram_stranded_regions={regions} ram_async_frees={done - failed} "
            f"ram_async_free_max_ms=1089.4 free_last_queued_ns=100 free_last_done_ns=200 note_ns=300 note_us=41.5")


class RamFree(unittest.TestCase):
    def test_delayed_end_reaches_the_status(self):
        e = _engine()
        self.assertTrue(e.ram_info_update(None, _shrink_reply()))
        self.assertEqual(e.info["ram_pending_free_mib"], 1660)        # in flight: held
        e._ram_free(e.proc, _free_line())
        self.assertEqual((e.info["ram_pending_free_mib"], e.info["ram_physical_mib"]), (0, 2105))
        self.assertEqual((e.info["ram_free_done"], e.info["ram_free_seq"], e.info["ram_free_notes"]), (8, 9, 1))
        self.assertEqual(e.info["ram_async_free_max_ms"], 1089.4)
        self.assertEqual([(n["applied"], n["why"]) for n in e.ram_free_notes], [(True, None)])

    def test_an_older_reply_never_puts_the_frees_back(self):
        e = _engine()
        e.ram_info_update(None, _shrink_reply(seq=5))
        e._ram_free(e.proc, _free_line(seq=9))
        # a growth's reply read before the line (seq 7: frees still in flight then), handled after it
        older = dict(_shrink_reply(seq=7, pending=1660, physical=3829), ram_dynamic_mib=64, ram_regions=1)
        self.assertFalse(e.ram_info_update(None, older))
        self.assertEqual((e.info["ram_pending_free_mib"], e.info["ram_physical_mib"], e.info["ram_free_seq"]),
                         (0, 2105, 9))
        self.assertEqual((e.info["ram_dynamic_mib"], e.info["ram_regions"]), (64, 1))   # its other figures are set
        newer = dict(_shrink_reply(seq=12, queued=8, done=8, pending=0, physical=2169), ram_dynamic_mib=64)
        self.assertTrue(e.ram_info_update(None, newer))
        self.assertEqual((e.info["ram_physical_mib"], e.info["ram_free_seq"]), (2169, 12))

    def test_a_failed_free_stays_held(self):
        e = _engine()
        e.ram_info_update(None, _shrink_reply(seq=5, queued=2, pending=128))
        e._ram_free(e.proc, _free_line(seq=6, queued=2, done=1, failed=1, pending=64, physical=3700, stranded=64,
                                       regions=1))
        self.assertEqual((e.info["ram_stranded_mib"], e.info["ram_stranded_regions"]), (64, 1))   # stranded: held
        self.assertEqual(e.info["ram_pending_free_mib"], 64)                                       # in flight: held
        e._ram_free(e.proc, _free_line(seq=8, queued=2, done=2, failed=1, pending=0, physical=3636, stranded=64,
                                       regions=1))
        self.assertEqual((e.info["ram_pending_free_mib"], e.info["ram_stranded_mib"]), (0, 64))   # still held

    def test_another_engine_or_generation_is_dropped(self):
        e = _engine()
        e.ram_info_update(None, _shrink_reply(seq=12, queued=10, pending=256))
        before = dict(e.info)
        e._ram_free(e.proc, _free_line(pid=999, seq=13, queued=10, done=10))          # another process's pid
        e._ram_free(e.proc, _free_line(seq=11, queued=8, done=8))                     # an earlier shrink's frees
        e._ram_free(e.proc, _free_line(seq=11, queued=10, done=10))                   # read before the reply
        e._ram_free(e.proc, "RAM_FREE pid=4242 ram_free_seq=x")                       # no counts
        old = e.proc
        e.proc = _Proc(4343)                                                          # the engine was replaced
        e._ram_free(old, _free_line(seq=20, queued=10, done=10))
        e.proc = old
        self.assertEqual({k: e.info[k] for k in before}, before)
        self.assertEqual([n["why"] for n in e.ram_free_notes], ["engine", "generation", "older", "malformed"])
        self.assertEqual((e.info.get("ram_free_notes"), e.info["ram_free_notes_dropped"]), (None, 4))
        self.assertEqual(ram_free_verdict({"pid": 4242, "ram_free_queued": 10, "ram_free_done": 10,
                                           "ram_free_failed": 0, "ram_free_seq": 13, "ram_pending_free_mib": 0,
                                           "ram_physical_mib": 2000, "ram_stranded_mib": 0}, 4242,
                                          {"ram_free_seq": 12, "ram_free_queued": 10}), None)

    def test_a_restarted_engine_counts_again(self):
        e = _engine()
        e.ram_info_update(None, _shrink_reply(seq=40, queued=30))
        e.proc = _Proc(5151)                       # a successor: its counts start again
        e._ram_free(e.proc, _free_line(pid=5151, seq=2, queued=1, done=1, physical=1900))
        self.assertEqual((e.info["ram_pending_free_mib"], e.info["ram_physical_mib"], e.info["ram_free_seq"]),
                         (0, 1900, 2))

    def test_the_pump_never_waits_and_keeps_the_reply_lines(self):
        out = ["T 11\n", _free_line(pid=777) + "\n", "T 12\n", "INFO ram_free_seq=3 ram_pending_free_mib=1660\n",
               "DONE 2\n"]
        all_read, end = threading.Event(), threading.Event()

        def stdout():                     # the engine's lines, then a pipe that stays open until the test ends it
            yield from out
            all_read.set()
            end.wait(5)

        e = _engine(777)
        e.proc = _Proc(777, stdout())
        e.lines, e.log, e.slot_q, e.prompt_q, e.trace_q = queue.Queue(), None, [], queue.Queue(), queue.Queue()
        e.ram_info_update(None, _shrink_reply(seq=5))
        th = threading.Thread(target=e._pump)
        # a request holds every lock of its own (the control, the slots, the RAM_MID tickets) while the pump reads
        with e.ctl, e.slot_cv, e.ram_mid_lock:
            t0 = time.perf_counter()
            th.start()
            self.assertTrue(all_read.wait(2))
            took = time.perf_counter() - t0
            self.assertEqual(e.info["ram_pending_free_mib"], 0)         # applied while the request held its locks
            self.assertEqual(e.info["ram_free_seq"], 9)                 # the older INFO reading set no free figure
        self.assertLess(took, 1.0)
        end.set()
        th.join(2)
        self.assertFalse(th.is_alive())
        got = []
        while True:
            x = e.lines.get(timeout=1)
            if x is None:
                break
            got.append(x.strip())
        self.assertEqual(got, ["T 11", "T 12", "DONE 2"])              # the request's lines, in order, nothing else

    def test_ram_free_is_quick(self):
        e = _engine()
        e.ram_info_update(None, _shrink_reply(seq=1))
        t0 = time.perf_counter()
        for i in range(2000):
            e._ram_free(e.proc, _free_line(seq=2 + i))
        per = (time.perf_counter() - t0) / 2000
        self.assertLess(per, 0.002)
        self.assertEqual(len(e.ram_free_notes), 64)                     # the last ones only



class _SwapPipe(_Pipe):
    """A pipe whose write is the moment the engine is restarted: the command reached the old process, its reply is
    read after the new one runs."""
    def __init__(self, engine, successor):
        super().__init__()
        self.engine, self.successor = engine, successor

    def write(self, text):
        super().write(text)
        self.engine.proc = self.successor
        self.engine.info = {"ram_free_seq": 3, "ram_pending_free_mib": 0, "ram_physical_mib": 1900,
                            "ram_dynamic_mib": 0, "vram_free_mib": 900}


def _old_reply(prefix):
    return (f"{prefix} status=ok id=1 ram_free_seq=50 ram_free_queued=9 ram_free_done=1 ram_free_failed=0 "
            f"ram_pending_free_mib=1660 ram_physical_mib=3765 ram_resident_mib=2105 ram_dynamic_mib=64 "
            f"vram_free_mib=100 expert_slots=7")


class SentTo(unittest.TestCase):
    """P8-1: a RAM_MID, RAM or VRAM reply sets the figures of the process the command was sent to only."""
    NEW = {"ram_free_seq": 3, "ram_pending_free_mib": 0, "ram_physical_mib": 1900, "ram_dynamic_mib": 0,
           "vram_free_mib": 900}

    def _restarting(self):
        e = _engine(4242)
        old, new = e.proc, _Proc(5151)
        old.stdin = _SwapPipe(e, new)
        return e, old, new

    def test_a_late_ram_mid_reply_never_sets_the_new_engine(self):
        e, old, new = self._restarting()
        got = {}
        th = threading.Thread(target=lambda: got.update(e.ram_mid(2105)))
        th.start()
        for _ in range(200):                                # the ask reached the old process, which was replaced
            if e.proc is new:
                break
            time.sleep(0.01)
        self.assertIs(e.proc, new)
        e._route_ram_mid(old, _old_reply("RAM_MID"))       # the old process's answer, read after the restart
        th.join(5)
        self.assertEqual(got.get("status"), "ok")
        self.assertEqual(e.info, self.NEW)                  # the new engine's figures and reading number stay
        self.assertEqual(e.ram_stale_replies, 1)
        self.assertIsNone(e.ram_free_mark)

    def test_a_late_ram_reply_never_sets_the_new_engine(self):
        e, old, new = self._restarting()
        e.lines = queue.Queue()
        e.lines.put(_old_reply("RAM"))
        out = e.ram(None)
        self.assertEqual(out["ram_free_seq"], 50)           # the caller still gets the reply it asked for
        self.assertEqual(e.info, self.NEW)
        self.assertEqual(e.ram_stale_replies, 1)

    def test_a_late_vram_reply_never_sets_the_new_engine(self):
        e, old, new = self._restarting()
        e.lines = queue.Queue()
        e.lines.put(_old_reply("VRAM"))
        e._vram_command("VRAM 1536", 5)
        self.assertEqual(e.info, self.NEW)
        self.assertEqual(e.ram_stale_replies, 1)

    def test_the_process_it_was_sent_to_is_set(self):
        e = _engine(4242)
        e.lines = queue.Queue()
        e.lines.put(_old_reply("RAM"))
        e.ram(None)
        self.assertEqual((e.info["ram_free_seq"], e.info["ram_pending_free_mib"], e.info["ram"]["ram_free_seq"]),
                         (50, 1660, 50))
        self.assertEqual(getattr(e, "ram_stale_replies", 0), 0)
        self.assertEqual(e.proc.stdin.lines, ["RAM\n"])
        # the send is kept with its time and process, before the write (a run compares RAM_FREE's time with it)
        self.assertEqual([(c["word"], c["pid"]) for c in e.ram_commands], [("RAM", 4242)])
        self.assertEqual(e.ram_commands_sent, 1)
        t0 = e.ram_commands[0]["t"]
        e._send("STOP")                                     # not a memory command: not kept
        e._send("RAM_MID 2105 id=3")
        self.assertEqual([c["word"] for c in e.ram_commands], ["RAM", "RAM_MID"])
        self.assertGreaterEqual(e.ram_commands[1]["t"], t0)
        e._ram_free(e.proc, _free_line(seq=60, queued=9, done=9))
        self.assertEqual((e.ram_free_notes[-1]["pid"], e.ram_free_notes[-1]["applied"]), (4242, True))


class Restart(unittest.TestCase):
    """P8-1: a restarted engine takes over none of its predecessor's free figures nor RAM_FREE line counts."""
    def test_the_counts_stay_behind(self):
        class Fresh(ProcessEngine):
            def __init__(self, *spawn):                     # what ProcessEngine.__init__ does to these, for a new process
                self.proc = _Proc(5151)
                self.info = {"version": "new", "ram_physical_mib": 1900}
                self.ram_free_notes, self.ram_free_mark = [], None
                self.ended = False

        e = _engine(4242)
        e.__class__ = Fresh
        e.spawn, e.close = ("basalt", []), lambda: None
        e.ram_info_update(None, _shrink_reply(seq=40, queued=30))
        e._ram_free(e.proc, _free_line(seq=41, queued=30, done=30))
        e._ram_free(e.proc, _free_line(seq=7, queued=30, done=30))          # dropped: older
        e.info.update(version="old", ram_elastic=1, ram_free_notes_dropped=1)
        self.assertEqual((e.info["ram_free_notes"], e.info["ram_free_notes_dropped"]), (1, 1))
        e.restart(tries=1)
        self.assertEqual(e.proc.pid, 5151)
        for k in ("ram_free_notes", "ram_free_notes_dropped", "ram_free_seq", "ram_free_queued", "ram_free_done",
                  "ram_free_failed", "ram_pending_free_mib", "ram_stranded_mib", "ram_async_frees"):
            self.assertNotIn(k, e.info, k)
        self.assertEqual((e.info["version"], e.info["ram_physical_mib"], e.info["ram_elastic"]), ("new", 1900, 1))
        self.assertEqual((e.ram_free_notes, e.ram_free_mark), ([], None))
        e._ram_free(e.proc, _free_line(pid=5151, seq=1, queued=1, done=1, physical=1964))   # its first line counts
        self.assertEqual((e.info["ram_free_notes"], e.info.get("ram_free_notes_dropped")), (1, None))
        self.assertEqual(e.info["ram_physical_mib"], 1964)

    def test_ram_reply_atomic_across_proc_swap_and_lock_preserved(self):
        """P8-1: _ram_reply checks proc and writes RAM figures + companion fields under one persistent lock."""
        e = _engine(4242)
        e.ram_info_lock = threading.Lock()
        lock0 = e._ram_lock()
        old = e.proc
        new = _Proc(5151)

        # Simulate ProcessEngine.__init__ keeping ram_info_lock across restart()
        class _ReInit(ProcessEngine):
            pass

        e.__class__ = _ReInit
        # Holding lock0 blocks a late _ram_reply until the swap under lock0 finishes
        entered = threading.Event()
        done = threading.Event()
        res = {}

        def late_vram():
            entered.set()
            res["ok"] = e._ram_reply(
                old,
                {"ram_free_seq": 50, "ram_pending_free_mib": 1660, "ram_physical_mib": 3765},
                extra={"vram": {"vram_free_mib": 100}, "vram_free_mib": 100, "expert_slots": 7},
            )
            done.set()

        with lock0:
            th = threading.Thread(target=late_vram)
            th.start()
            self.assertTrue(entered.wait(2.0))
            time.sleep(0.05)
            self.assertFalse(done.is_set())          # serialized on the same lock
            e.proc = new
            e.info = dict(SentTo.NEW, vram={"vram_free_mib": 900}, expert_slots=99)
        th.join(5.0)
        self.assertTrue(done.is_set())
        self.assertFalse(res["ok"])                  # rejected as stale, never returns True
        self.assertEqual(e.ram_stale_replies, 1)
        self.assertEqual(e.info["vram_free_mib"], 900)
        self.assertEqual(e.info["expert_slots"], 99)
        self.assertEqual(e.info["vram"], {"vram_free_mib": 900})
        self.assertEqual(e.info["ram_pending_free_mib"], 0)
        self.assertIsNone(e.ram_free_mark)

        # Late RAM and RAM_MID replies for the old process also return False and leave companion fields untouched
        self.assertFalse(e._ram_reply(
            old,
            {"ram_free_seq": 51, "ram_pending_free_mib": 64, "ram_resident_mib": 2169},
            extra={"ram": {"ram_free_seq": 51}, "ram_experts_mib": 2169},
        ))
        self.assertEqual(e.ram_stale_replies, 2)
        self.assertNotIn("ram", e.info)
        self.assertNotIn("ram_experts_mib", e.info)

        # ProcessEngine.__init__(lazy=True) preserves the existing ram_info_lock object across restart()
        e.info["ram_free_seq"] = 3
        ProcessEngine.__init__(e, "basalt", [], lazy=True)
        self.assertIs(e._ram_lock(), lock0)

        # Same process with an older ram_free_seq: does not rewind RAM_FREE_FIGURES, still applies companion fields
        e.proc = new
        e.ram_info_update(new, _shrink_reply(seq=10, queued=8, done=8, pending=0, physical=2105))
        self.assertTrue(e._ram_reply(
            new,
            {"ram_free_seq": 7, "ram_pending_free_mib": 1660, "ram_physical_mib": 3765, "ram_dynamic_mib": 64},
            extra={"vram": {"vram_free_mib": 1400}, "vram_free_mib": 1400, "expert_slots": 88},
        ))
        self.assertEqual((e.info["ram_free_seq"], e.info["ram_pending_free_mib"], e.info["ram_physical_mib"]),
                         (10, 0, 2105))
        self.assertEqual((e.info["ram_dynamic_mib"], e.info["vram_free_mib"], e.info["expert_slots"]),
                         (64, 1400, 88))


if __name__ == "__main__":
    unittest.main()
