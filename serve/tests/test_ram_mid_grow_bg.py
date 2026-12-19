"""P8-1 B-2: the supervisor's side of a background decode growth (--exp ram_grow_bg=1/2), CPU only.

The engine keeps the ticket latched over several boundaries and answers once (RAM_MID_GROW applied or refused); its
refusals now carry the background reasons and words (drop_*, ledger_*, prep_*).  The reservation must come back for
every one of them, the last growth must say why, and none of the line's own words may leak into the status figures.
"""
import unittest
from types import SimpleNamespace

from serve.engine.ram_grow import RAM_WORDS_KEYS, GrowLedger
from serve.tests.test_ram_mid import _engine
from serve.tests.test_ram_mid_grow import ACTIVE, BODY, RESULT, setup

BG_WORDS = dict(bg=1, mode="A", prep_state="cancelled", planned=37, drop_why="ram_priority", drop_join_ns=540000,
                drop_total_ns=2100000, drop_unregister_ns=300000, drop_free_ns=900000, drop_released=1,
                ledger_ram_reserved=404750336, ledger_ram_returned=404750336, ledger_balanced=1,
                ledger_dxgi_transferred=0, unpub_hits=0, skipped_gpu=3, unused_bytes=1486848)

REASONS = ("cancelled", "expired", "stale_or_unsafe", "ram_priority", "vram_priority", "hold_expired",
           "superseded", "not_quiet", "registration_budget", "read_open", "short_read", "allocation",
           "layout_changed", "all_moved", "publish_budget", "admission_budget", "allocation_budget", "not_ready")


class BackgroundRefusals(unittest.TestCase):
    def setUp(self):
        self.e = _engine()
        self.g = setup(self.e)
        self.s = SimpleNamespace(engine=self.e, ram_queued=None, vram_queued=None,
                                 status={"busy": True, "queued": 0}, live_reqs={})

    def ask(self, **overrides):
        return self.g.ask(self.s, {**BODY, **overrides}, timeout=0)["status"]

    def test_every_background_refusal_gives_the_reservation_back(self):
        for reason in REASONS:
            self.assertEqual(self.ask(), "unknown", reason)
            self.assertEqual(self.g.state(self.e)["grow_reserved_mib"], 386)
            self.g.route(self.e, self.e.proc, "RAM_MID_GROW",
                         dict(id=self.g.seq, **ACTIVE, delta_mib=64, status="refused", reason=reason, **BG_WORDS))
            st = self.g.state(self.e)
            self.assertEqual(st["grow_reserved_mib"], 0, reason)
            self.assertEqual(st["last_grow"]["status"], "refused", reason)
            self.assertEqual(st["last_grow"]["reason"], reason)
            # the background words are the engine log's, never the status figures
            self.assertFalse({k for k in self.e.info if k.startswith(("drop_", "ledger_", "prep_", "unpub_"))})

    def test_background_publication_settles_like_stage_a(self):
        self.assertEqual(self.ask(), "unknown")
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW", {**RESULT, **BG_WORDS, "prep_state": "ready",
                                                          "ledger_ram_transferred": 67108864})
        st = self.g.state(self.e)
        self.assertEqual(st["grow_reserved_mib"], 0)
        self.assertEqual(st["last_grow"]["status"], "applied")
        self.assertFalse({k for k in self.e.info if k.startswith(("drop_", "ledger_", "prep_", "unpub_", "bg"))})

    def test_a_held_preparation_blocks_ordinary_resizes_only(self):
        from serve.engine.ram_grow import ordinary
        self.assertEqual(self.ask(), "unknown")   # latched: the engine prepares in the background
        with ordinary(self.e) as allowed:
            self.assertFalse(allowed)               # a between-requests resize waits for the answer
        with ordinary(self.e, urgent=True) as allowed:
            self.assertTrue(allowed)                # a mid-decode RAM change goes first (the engine drops it)
        self.g.route(self.e, self.e.proc, "RAM_MID_GROW",
                     dict(id=self.g.seq, **ACTIVE, delta_mib=64, status="refused", reason="ram_priority", **BG_WORDS))
        with ordinary(self.e) as allowed:
            self.assertTrue(allowed)

    def test_ram_words_keys_unchanged(self):
        self.assertFalse({k for k in RAM_WORDS_KEYS if k.startswith("ram_bg_")})
        self.assertIsInstance(GrowLedger(), GrowLedger)


if __name__ == "__main__":
    unittest.main()
