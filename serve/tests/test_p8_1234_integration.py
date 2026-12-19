"""Integration unit tests for P8-1 + P8-2..4 (p8-1234-integrated):
  1. EXPERT switch vs RAM_MID_GROW mutual exclusion (HTTP & GrowLedger / Service).
  2. info_words() simultaneous output (ram_mid_grow, ram_mid_grow_spec, expert_count, expert_norm) parsed by info_facts().
  3. PROTOCOL_LINES recognition of "EXPERT " and ProcessEngine.expert() PID ownership + persistent _ram_lock() contract.
"""
from __future__ import annotations

import io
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

from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import PROTOCOL_LINES, ProcessEngine, info_facts, log_unparsed  # noqa: E402
from serve.engine.ram_grow import GrowLedger, capable_spec, widths  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class _Pipe:
    def __init__(self):
        self.lines: list[str] = []

    def write(self, text: str):
        self.lines.append(text)

    def flush(self):
        pass


class _Proc:
    def __init__(self, pid: int):
        self.pid = pid
        self.stdin = _Pipe()

    def poll(self):
        return None


class _SwapOnWritePipe(_Pipe):
    """Simulates an engine restart right as the command is written to the old child."""

    def __init__(self, engine: ProcessEngine, successor: _Proc, new_info: dict):
        super().__init__()
        self.engine = engine
        self.successor = successor
        self.new_info = new_info

    def write(self, text: str):
        super().write(text)
        with self.engine._ram_lock():
            self.engine.proc = self.successor
            self.engine.info = dict(self.new_info)


def _make_process_engine(pid: int = 4242) -> ProcessEngine:
    e = ProcessEngine.__new__(ProcessEngine)
    e.proc = _Proc(pid)
    e.gen = 1
    e.wlock = threading.Lock()
    e.slot_cv = threading.Condition()
    e.ram_info_lock = threading.Lock()
    e.lines = queue.Queue()
    e.info = {
        "expert_count": 8,
        "trained_expert_count": 8,
        "expert_norm": "none",
        "expert_switch": 1,
        "expert_slots": 3621,
        "expert_cache_mib": 6113,
        "vram_free_mib": 1536,
    }
    e.ended = False
    e.alive = lambda: True
    e._retire = lambda why: None
    return e


class TestInfoWordsAndProtocol(unittest.TestCase):
    def test_info_facts_parses_combined_p8_1_and_p8_234_words(self):
        line = (
            "INFO quant=NVFP4 gpus=0000:01:00.0 "
            "kv=int8 kv_resident=0 expert_slots=3621 expert_cache_mib=6113 "
            "expert_slots_primary=3621 expert_cache_primary_mib=6113 "
            "expert_count=6 trained_expert_count=8 expert_norm=token_alpha expert_switch=1 "
            "spec=8 mtp_max=0 lookup=0 vram_free_mib=1540 cvec=off arena_mib=1024 "
            "pool_workers=19 pcie_frac=0.50 conversation_cache_mib=0 conversation_cache_slots=0 "
            "conversation_cache_min_free_mib=0 conversation_cache_min_tokens=0 tail_role_token=-1 "
            "vram_elastic=1 ram_experts_mib=1024 "
            "ram_elastic=1 ram_mid=1 ram_resident_mib=1024 ram_fixed_mib=1024 ram_dynamic_mib=0 "
            "ram_vram_home_mib=0 ram_stranded_mib=0 ram_stranded_regions=0 ram_physical_mib=1024 "
            "ram_min_mib=1024 ram_max_mib=8192 ram_pinned_mib=1024 ram_ssd_mib=9000 "
            "ram_ssd_experts=5000 ram_regions=0 ram_changes=0 ram_step_mib=256 "
            "dxgi_known=1 dxgi_budget_mib=16000 dxgi_usage_mib=2000 dxgi_allowance_mib=14000 "
            "ram_pending_free_mib=0 ram_async_frees=0 ram_async_free_max_ms=0.0 "
            "ram_deferred_free=1 vram_evict=1 ram_free_queued=0 ram_free_done=0 "
            "ram_free_failed=0 ram_free_seq=1 ram_cache_reclaim=1 "
            "ram_mid_grow=1 ram_mid_grow_spec=1  pf_warm_mode=off"
        )
        facts = info_facts(line)
        self.assertEqual(facts["expert_count"], 6)
        self.assertEqual(facts["trained_expert_count"], 8)
        self.assertEqual(facts["expert_norm"], "token_alpha")
        self.assertEqual(facts["expert_switch"], 1)
        self.assertEqual(facts["ram_mid_grow"], 1)
        self.assertEqual(facts["ram_mid_grow_spec"], 1)
        self.assertEqual(facts["ram_cache_reclaim"], 1)
        self.assertEqual(facts["ram_elastic"], 1)
        self.assertEqual(facts["ram_mid"], 1)
        self.assertEqual(facts["vram_elastic"], 1)
        self.assertEqual(facts["pf_warm_mode"], "off")

    def test_info_facts_with_bg_driver_words_and_dflash2_capability(self):
        line = (
            "INFO continuous=1 batch_slots=1 spec=8 lookup=0 "
            "expert_count=6 trained_expert_count=8 expert_norm=token_alpha expert_switch=1 "
            "ram_elastic=1 ram_mid=1 ram_cache_reclaim=1 "
            "ram_bg_state=ready ram_bg_mode=B ram_bg_width_mib=64 ram_bg_dropped=- "
            "ram_bg_ledger_broken=0 ram_mid_grow_spec=1  pf_warm_mode=off"
        )
        facts = info_facts(line)
        self.assertEqual(facts["expert_count"], 6)
        self.assertEqual(facts["expert_norm"], "token_alpha")
        self.assertEqual(facts["ram_mid_grow_spec"], 1)
        self.assertEqual(facts["ram_bg_mode"], "B")
        self.assertNotIn("ram_mid_grow", facts)

        eng = _make_process_engine(7001)
        eng.info = facts
        self.assertTrue(capable_spec(eng))
        self.assertEqual(widths(eng), (64,))

    def test_protocol_lines_recognizes_expert_prefix(self):
        self.assertIn("EXPERT ", PROTOCOL_LINES)
        buf = io.StringIO()
        log_unparsed("EXPERT status=ok expert_count=6 trained_expert_count=8 expert_norm=token_alpha\n", buf)
        self.assertEqual(buf.getvalue(), "")


class TestExpertProcessOwnershipAndLock(unittest.TestCase):
    def test_late_expert_reply_from_old_process_does_not_overwrite_new_engine(self):
        e = _make_process_engine(4242)
        old = e.proc
        new = _Proc(5151)
        new_info = {
            "expert_count": 8,
            "trained_expert_count": 8,
            "expert_norm": "none",
            "expert_switch": 1,
            "expert_slots": 4000,
            "expert_cache_mib": 6800,
            "vram_free_mib": 1600,
        }
        old.stdin = _SwapOnWritePipe(e, new, new_info)
        e.lines.put(
            "EXPERT status=ok expert_count=4 trained_expert_count=8 expert_norm=token_alpha "
            "cache_cleared=1 expert_slots=3500 expert_cache_mib=5900 vram_free_mib=1200 elapsed_ms=11.0\n"
        )
        out = e.expert(4, "token_alpha")
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["expert_count"], 4)
        self.assertEqual(e.info, new_info)
        self.assertEqual(e.ram_stale_replies, 1)

    def test_same_process_expert_reply_updates_info_under_persistent_ram_lock(self):
        e = _make_process_engine(4242)
        e.lines.put(
            "EXPERT status=ok expert_count=6 trained_expert_count=8 expert_norm=token_alpha "
            "cache_cleared=1 expert_slots=3600 expert_cache_mib=6100 vram_free_mib=1500 elapsed_ms=9.5\n"
        )
        done = threading.Event()
        result: dict = {}

        def run_expert():
            result["out"] = e.expert(6, "token_alpha")
            done.set()

        # Holding the persistent _ram_lock() must block the info write until released.
        with e._ram_lock():
            t = threading.Thread(target=run_expert, daemon=True)
            t.start()
            time.sleep(0.05)
            self.assertFalse(done.is_set())
            self.assertEqual(e.info["expert_count"], 8)
        self.assertTrue(done.wait(timeout=3.0))
        self.assertEqual(result["out"]["status"], "ok")
        self.assertEqual(e.info["expert_count"], 6)
        self.assertEqual(e.info["expert_norm"], "token_alpha")
        self.assertEqual(e.info["expert_slots"], 3600)
        self.assertEqual(e.info["vram_free_mib"], 1500)
        self.assertEqual(e.ram_stale_replies, 0)


class _IntegratedMockEngine(MockEngine):
    """MockEngine exposing both EXPERT switching and GrowLedger."""

    def __init__(self, tok):
        super().__init__(tok, "ok", max_context=4096)
        self.proc = _Proc(8888)
        self.gen = 1
        self.wlock = threading.Lock()
        self.grow_ledger = GrowLedger()
        self.info = {
            "version": "test-p8-1234",
            "continuous": 1,
            "batch_slots": 1,
            "spec": 8,
            "lookup": 0,
            "ram_elastic": 1,
            "ram_mid": 1,
            "ram_mid_grow_spec": 1,
            "expert_count": 8,
            "trained_expert_count": 8,
            "expert_norm": "none",
            "expert_switch": 1,
            "expert_slots": 3621,
            "expert_cache_mib": 6113,
            "vram_free_mib": 1536,
        }
        self.asleep = False
        self.sent: list[str] = []
        self.switch_entered = threading.Event()
        self.switch_release = threading.Event()
        self.switch_release.set()

    def alive(self) -> bool:
        return True

    def engine_id(self) -> str:
        return f"{self.proc.pid}.{self.gen}"

    def _send(self, text: str, *, target=None):
        self.sent.append(text)

    def expert(self, expert_count: int, expert_norm: str | None = None, timeout: float = 120.0) -> dict:
        self.switch_entered.set()
        self.switch_release.wait(timeout=5.0)
        eff_norm = "none" if expert_count == 8 else (expert_norm or "token_alpha")
        self.info["expert_count"] = expert_count
        self.info["expert_norm"] = eff_norm
        return {
            "status": "ok",
            "expert_count": expert_count,
            "trained_expert_count": 8,
            "expert_norm": eff_norm,
            "cache_cleared": 1,
            "expert_slots": 3621,
            "expert_cache_mib": 6113,
            "vram_free_mib": 1536,
            "elapsed_ms": 5.0,
        }


class TestExpertRamMidGrowExclusion(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = _IntegratedMockEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.answer_room = 0
        self.svc.api_key = "test-secret"
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self):
        self.engine.switch_release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path: str, body: dict):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.svc.api_key}",
            },
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_expert_rejected_with_409_while_ram_mid_grow_pending(self):
        waiter: queue.Queue = queue.Queue()
        ticket = {"id": 1, "engine_id": self.engine.engine_id(), "request_epoch": 1, "slot_epoch": 1, "delta_mib": 64}
        with self.engine.grow_ledger.lock:
            self.engine.grow_ledger.pending = (self.engine.proc, ticket, waiter)
        try:
            code, body = self.post("/v1/expert", {"expert_count": 6})
            self.assertEqual(code, 409)
            self.assertEqual(body["error"]["type"], "busy")
            self.assertEqual(self.engine.info["expert_count"], 8)
        finally:
            with self.engine.grow_ledger.lock:
                self.engine.grow_ledger.pending = None

    def test_ram_mid_grow_rejected_with_409_while_expert_switch_running(self):
        self.engine.switch_entered.clear()
        self.engine.switch_release.clear()
        sw_res: dict = {}

        def do_switch():
            sw_res["res"] = self.post("/v1/expert", {"expert_count": 6})

        t = threading.Thread(target=do_switch, daemon=True)
        t.start()
        self.assertTrue(self.engine.switch_entered.wait(timeout=3.0))

        self.engine.grow_ledger.route(self.engine, self.engine.proc, "RAM_GROW_ACTIVE",
                                      {"request_epoch": 2, "slot_epoch": 3})
        code, body = self.post("/v1/ram/grow", {
            "engine_id": self.engine.engine_id(),
            "request_epoch": 2,
            "slot_epoch": 3,
            "delta_mib": 64,
        })
        self.assertEqual(code, 409)
        self.assertEqual(body["status"], "busy")
        self.assertEqual(self.engine.sent, [])

        self.engine.switch_release.set()
        t.join(timeout=5.0)
        self.assertEqual(sw_res["res"][0], 200)
        self.assertEqual(self.engine.info["expert_count"], 6)


if __name__ == "__main__":
    unittest.main()
