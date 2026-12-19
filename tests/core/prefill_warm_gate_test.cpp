// tests/core/prefill_warm_gate_test.cpp - P7-N2-4R-2A: the prompt path's warm gate (warm_gate.hpp) with no GPU: a warm's
// size, the sub-batch row counts of a prompt, the admission on the CUDA and NVML readings (fail-closed where a reading is
// missing, the smaller one wins, the floor and the other transient memory count), the floor, the per-row-count states
// (once, a skipped one again only when the free memory grew, a failed or aborted one never, a drain's cancel) and the
// status words.
#include "basalt/models/qwen4exp/prefill/warm_gate.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::prefill::warm;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

constexpr int64_t E = 2560, HD = 10240;   // Qwen4-35B-A3B's PLE widths (ple_n_embd, ple_hc_dim)

void sizes() {
    // N2-4R-1's figures: 21,760 rows 1,038.25 MiB, 15,956 rows ~783 MiB, 16,372 rows ~802 MiB of buffers
    const Need a = ple_need(21760, E, HD);
    CHECK(a.buffers == 10240ull * 2560 * 2 + 21760ull * 2560 * 2 + 21760ull * 10240 * 4 + 32 * kMiB);
    CHECK(a.buffers / kMiB == 1038);
    CHECK(a.handle == kHandleEstimate && a.total() == a.buffers + kHandleEstimate);
    CHECK(ple_need(15956, E, HD).buffers / kMiB == 783);
    CHECK(ple_need(16372, E, HD).buffers / kMiB == 801);
    CHECK(ple_need(0, E, HD).total() == 0 && ple_need(-5, E, HD).total() == 0 && ple_need(64, 0, HD).total() == 0);
    CHECK(ple_need(64, 256, 128).buffers == 256ull * 256 * 2 + 64ull * 256 * 2 + 64ull * 256 * 4 + 32 * kMiB);   // E > HD
}

void rows() {
    // 59,476 tokens in chunks of 21,760: the sub-batches the regression's stopped runs warmed
    CHECK((sub_batch_rows({21760, 21760, 15956}, 1 << 20) == std::vector<int64_t>{21760, 15956}));
    CHECK((sub_batch_rows({16384, 16372}, 1 << 20) == std::vector<int64_t>{16384, 16372}));
    // a region smaller than the chunk: the full sub-batch and each chunk's rest, each once
    CHECK((sub_batch_rows({21760, 21760, 15956}, 8000) == std::vector<int64_t>{8000, 5760, 7956}));
    CHECK((sub_batch_rows({4096, 4096}, 4096) == std::vector<int64_t>{4096}));
    CHECK(sub_batch_rows({100, 0, -1}, 0).empty());   // no region: nothing (the old code divided by zero there)
    CHECK((sub_batch_rows({0, 300}, 256) == std::vector<int64_t>{256, 44}));
}

Reading rd(bool cuda_ok, uint64_t cuda_mib, bool nvml_ok, uint64_t nvml_mib, bool required) {
    Reading r;
    r.cuda_ok = cuda_ok;
    r.cuda_free = cuda_mib * kMiB;
    r.nvml_ok = nvml_ok;
    r.nvml_free = nvml_mib * kMiB;
    r.nvml_required = required;
    return r;
}

void admission() {
    const uint64_t floor = floor_bytes(1536, 1536);   // 1,792 MiB
    CHECK(floor == 1792 * kMiB);
    const uint64_t need = ple_need(21760, E, HD).total();   // ~1,166 MiB
    // the regression's case: 1,349 MiB free, a 21,760-row warm: refused (it took the card to 197 MiB)
    Decision d = admit(rd(true, 1349, true, 1349, true), need, 0, floor);
    CHECK(!d.admit && d.why == Why::short_of_room && d.usable == 1349 * kMiB);
    // an idle card with room: admitted
    d = admit(rd(true, 11000, true, 11000, true), need, 0, floor);
    CHECK(d.admit && d.why == Why::admit);
    // exactly enough, and one byte short
    const uint64_t exact = (need + floor) / kMiB + 1;
    CHECK(admit(rd(true, exact, true, exact, true), need, 0, floor).admit);
    Reading r = rd(true, 0, true, 0, true);
    r.cuda_free = r.nvml_free = need + floor;
    CHECK(admit(r, need, 0, floor).admit);
    r.nvml_free -= 1;
    CHECK(!admit(r, need, 0, floor).admit);
    // the smaller reading wins: a per-process budget that overreports (WDDM) does not admit
    d = admit(rd(true, 11000, true, 1400, true), need, 0, floor);
    CHECK(!d.admit && d.usable == 1400 * kMiB);
    d = admit(rd(true, 1400, true, 11000, true), need, 0, floor);
    CHECK(!d.admit && d.usable == 1400 * kMiB);
    // fail closed: no CUDA reading; no NVML reading where the driver pages
    d = admit(rd(false, 0, true, 11000, true), need, 0, floor);
    CHECK(!d.admit && d.why == Why::no_cuda_reading);
    d = admit(rd(true, 11000, false, 0, true), need, 0, floor);
    CHECK(!d.admit && d.why == Why::no_nvml_reading);
    // a driver that does not page: the CUDA reading alone is the card's
    CHECK(admit(rd(true, 11000, false, 0, false), need, 0, floor).admit);
    // other transient memory out counts
    CHECK(admit(rd(true, 3000, true, 3000, true), need, 0, floor).admit);
    CHECK(!admit(rd(true, 3000, true, 3000, true), need, 100 * kMiB, floor).admit);
    // an overflowing want is refused, not wrapped
    CHECK(!admit(rd(true, 11000, true, 11000, true), ~0ull - 10, 0, floor).admit);
    // the floor: the larger reserve of the start's and the last change's, and the margin
    CHECK(floor_bytes(1536, 2048) == 2048 * kMiB + kMargin);
    CHECK(floor_bytes(1536, 0) == 1536 * kMiB + kMargin);
    CHECK(floor_bytes(-5, -1) == kMargin);
    CHECK(std::string(why_name(Why::no_nvml_reading)) == "no_nvml_reading");
}

// usable_of: the same rule admit() decides by (0 when a reading that counts is missing)
void usable() {
    CHECK(usable_of(rd(true, 1400, true, 1600, true)) == 1400 * kMiB);
    CHECK(usable_of(rd(true, 1600, true, 1400, true)) == 1400 * kMiB);
    CHECK(usable_of(rd(true, 11000, false, 0, true)) == 0);      // NVML required and missing
    CHECK(usable_of(rd(false, 0, true, 11000, true)) == 0);      // no CUDA reading
    CHECK(usable_of(rd(true, 11000, false, 0, false)) == 11000 * kMiB);
    for (const Reading& r : {rd(true, 1400, true, 1600, true), rd(true, 11000, false, 0, true), rd(false, 0, true, 9, false)})
        CHECK(admit(r, 1, 0, 0).usable == usable_of(r));
    // a skip recorded with no NVML reading is planned again only once the readings come back and grow
    Table t;
    t.set(0, 7, State::skipped, usable_of(rd(true, 11000, false, 0, true)));
    CHECK(!t.plan(0, 7, usable_of(rd(true, 11000, false, 0, true))));
    CHECK(t.plan(0, 7, usable_of(rd(true, 11000, true, 11000, true))));
}

// a warm's release: a failed step is not a clean release; memory whose release failed is counted as still held
void release() {
    Release r;
    CHECK(r.clean());
    CHECK(unreleased_bytes(r, true, 300 * kMiB, true) == 0);
    r.sync_ok = false;
    CHECK(!r.clean() && unreleased_bytes(r, true, 300 * kMiB, true) == 0);   // synchronization alone: memory back
    r = Release{};
    r.free_ok = false;
    CHECK(!r.clean() && unreleased_bytes(r, true, 300 * kMiB, true) == 300 * kMiB);
    CHECK(unreleased_bytes(r, false, 300 * kMiB, true) == 0);                // no buffers were made
    r.handle_ok = false;
    CHECK(unreleased_bytes(r, true, 300 * kMiB, true) == 300 * kMiB + kHandleEstimate);
    CHECK(unreleased_bytes(r, true, 300 * kMiB, false) == 300 * kMiB);
    r = Release{};
    r.stream_ok = false;
    CHECK(!r.clean() && unreleased_bytes(r, true, 300 * kMiB, true) == 0);
}

// a fatal CUDA error (the context lost) apart from the rest; what stops the warms for the process
void fatal_and_disabled() {
    for (const int c : {700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 214, 220, 226, 721, 810, 911}) CHECK(fatal_cuda(c));
    // not fatal: no memory (2), an invalid value (1), not ready (600), launch out of resources (701), unknown (999), 0
    for (const int c : {0, 1, 2, 600, 701, 999}) CHECK(!fatal_cuda(c));
    CHECK(!warms_disabled(0, 0, 0));
    CHECK(warms_disabled(1, 0, 0));            // a synchronization or a stream that failed, nothing left held
    CHECK(warms_disabled(0, 34 * kMiB, 0));    // memory left held
    CHECK(warms_disabled(0, 0, 700));          // a fatal CUDA error
    Snapshot s;
    s.fatal = 700;
    CHECK(info_words(s).find("pf_warm_fatal=700") != std::string::npos);
}

void states() {
    Table t;
    CHECK(t.get(0, 100) == State::none);
    CHECK(t.plan(0, 100, 1000 * kMiB));          // first meeting: queued
    CHECK(t.get(0, 100) == State::queued);
    CHECK(!t.plan(0, 100, 9000 * kMiB));         // queued: not again
    t.set(0, 100, State::running);
    CHECK(!t.plan(0, 100, 9000 * kMiB));
    t.set(0, 100, State::done);
    CHECK(!t.plan(0, 100, 9000 * kMiB));         // done: once per process
    CHECK(t.plan(1, 100, 0));                    // per device
    // skipped: again only when the usable free memory grew by the margin since
    t.set(0, 200, State::skipped, 1349 * kMiB);
    CHECK(!t.plan(0, 200, 1349 * kMiB));
    CHECK(!t.plan(0, 200, 1349 * kMiB + kMargin - 1));
    CHECK(t.plan(0, 200, 1349 * kMiB + kMargin));
    CHECK(t.get(0, 200) == State::queued);
    // failed and aborted: never again in the process
    t.set(0, 300, State::failed);
    t.set(0, 400, State::aborted);
    CHECK(!t.plan(0, 300, 1ull << 40) && !t.plan(0, 400, 1ull << 40));
    // a drain's cancel: the queued ones go back to none (planned again later); the others keep their state
    const Table::Counts c0 = t.counts();
    CHECK(c0.queued == 2 && c0.done == 1 && c0.failed == 1 && c0.aborted == 1 && c0.running == 0 && c0.skipped == 0);
    CHECK(t.cancel_queued() == 2);
    CHECK(t.get(0, 200) == State::none && t.get(1, 100) == State::none && t.get(0, 100) == State::done);
    CHECK(t.plan(0, 200, 0));
    CHECK(std::string(state_name(State::aborted)) == "aborted");
}

void words() {
    Snapshot s;
    s.buffers = 3410 * kMiB;
    s.loaned = true;
    s.own = 0;
    s.floor = floor_bytes(1536, 1536);
    s.planned = ple_need(21760, E, HD).total();
    s.inflight = 0;
    s.counts.skipped = 2;
    s.counts.done = 1;
    const std::string w = info_words(s);
    CHECK(w.find("pf_buffers_mib=3410 ") != std::string::npos);
    CHECK(w.find("pf_loaned=1 ") != std::string::npos);
    CHECK(w.find("pf_required_new_mib=0 ") != std::string::npos);
    CHECK(w.find("pf_warm_floor_mib=1792 ") != std::string::npos);
    CHECK(w.find("pf_warm_planned_mib=1167 ") != std::string::npos);   // 1,038.25 + 128, rounded up
    CHECK(w.find("pf_warm_skipped=2 ") != std::string::npos && w.find("pf_warm_done=1 ") != std::string::npos);
    int n = 0;
    for (size_t i = 0; (i = w.find("pf_", i)) != std::string::npos; ++i) ++n;
    CHECK(n == 18);
    CHECK(w.find("pf_warm_fatal=0") != std::string::npos);
    CHECK(w.find("pf_warm_unreleased_mib=0 ") != std::string::npos);
    CHECK(w.find("pf_warm_release_failed=0 ") != std::string::npos);
    CHECK(w.size() >= 15 && w.compare(w.size() - 15, 15, "pf_warm_fatal=0") == 0);
    // memory a failed release left held: in flight and apart
    s.unreleased = s.inflight = 34 * kMiB;
    s.release_failed = 1;
    const std::string wl = info_words(s);
    CHECK(wl.find("pf_warm_inflight_mib=34 ") != std::string::npos && wl.find("pf_warm_unreleased_mib=34 ") != std::string::npos);
    CHECK(wl.find("pf_warm_release_failed=1") != std::string::npos);
    s.unreleased = s.inflight = 0;
    s.release_failed = 0;
    CHECK(w.find('\n') == std::string::npos);
    // its own memory: the required new memory is what the prompt holds
    s.loaned = false;
    s.own = 1400 * kMiB;
    CHECK(info_words(s).find("pf_required_new_mib=1400 ") != std::string::npos);
}

}  // namespace

int main() {
    sizes();
    rows();
    admission();
    states();
    usable();
    release();
    fatal_and_disabled();
    words();
    if (g_fail) {
        std::printf("prefill_warm_gate_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_warm_gate_test: ok\n");
    return 0;
}
