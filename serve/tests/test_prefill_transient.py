"""P7-N2-4R-2A: the prompt path's transient memory in /v1/status (vram.prefill_transient) from the engine's INFO pf_*
words, and the INFO line's parsing."""
from serve.engine.process import info_facts
from serve.tests.test_concurrency import Slots

PF_LINE = ("INFO pf_buffers_mib=3410 pf_loaned=1 pf_own_mib=0 pf_required_new_mib=0 pf_warm_floor_mib=1792 "
           "pf_warm_handle_est_mib=128 pf_warm_planned_mib=1167 pf_warm_inflight_mib=0 pf_warm_max_admitted_mib=0 "
           "pf_warm_queued=0 pf_warm_running=0 pf_warm_done=1 pf_warm_skipped=2 pf_warm_failed=0 pf_warm_aborted=0 "
           "pf_warm_unreleased_mib=0 pf_warm_release_failed=0 pf_warm_fatal=0\n")


class Status(Slots):
    N = 1

    def setUp(self):
        self.start({"x": "x"})

    def test_engine_words_reach_the_status(self):
        self.engine.info = {"vram_evict": 1, **info_facts(PF_LINE)}
        t = self.get("/v1/status")["vram"]["prefill_transient"]
        self.assertEqual(t["warm_floor_mib"], 1792)
        self.assertEqual(t["buffers_mib"], 3410)
        self.assertEqual((t["loaned"], t["required_new_mib"], t["warm_skipped"]), (1, 0, 2))
        self.assertNotIn("pf_warm_floor_mib", t)

    def test_an_engine_that_does_not_say_shows_none(self):
        self.engine.info = {"vram_evict": 1}
        self.assertIsNone(self.get("/v1/status")["vram"]["prefill_transient"])

    def test_a_later_line_replaces_the_figures(self):
        self.engine.info = {"vram_evict": 1, **info_facts(PF_LINE)}
        self.engine.info.update(info_facts(PF_LINE.replace("pf_warm_inflight_mib=0", "pf_warm_inflight_mib=1167")))
        self.assertEqual(self.get("/v1/status")["vram"]["prefill_transient"]["warm_inflight_mib"], 1167)

    def test_the_line_parses_as_integers(self):
        f = info_facts(PF_LINE)
        self.assertTrue(all(k.startswith("pf_") and isinstance(v, int) for k, v in f.items()))
        self.assertEqual(len(f), 18)
        self.assertEqual(f["pf_warm_fatal"], 0)
        self.assertEqual(f["pf_warm_unreleased_mib"], 0)
