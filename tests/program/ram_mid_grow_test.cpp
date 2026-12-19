#include "ram_mid.hpp"
#include "ram_mid_grow.hpp"
#include "basalt/core/grow_caps.hpp"
#include "basalt/core/free_note.hpp"
#include <cstdio>
#include <string>
#include <thread>

using namespace basalt::program::serve;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    GrowAsk a;
    for (auto bad : {"", "-1 1 2 64", "1 0 2 64", "1 2 3 64 extra", "1 2 3", "1 2", "18446744073709551616 2 3 64",
                     "1 2 3 0", "1 2 3 63", "1 2 3 65", "1 2 3 96", "1 2 3 192", "1 2 3 512", "1 2 3 -64", "1 2 3 64.0",
                     "1 2 3 0064x"})
        CHECK(!parse_grow(bad, a));
    for (uint64_t w : {64, 128, 256}) {
        GrowAsk b;
        CHECK(parse_grow("1 2 3 " + std::to_string(w), b) && b.delta_mib == w && b.matches(2, 3));
    }
    CHECK(parse_grow("1 2 3 64", a) && a.matches(2, 3) && !a.matches(2, 4) && !a.matches(3, 3));
    {
        GrowAsk odd = a;
        odd.delta_mib = 96;
        CHECK(!odd.matches(2, 3));
    }
    std::puts("explicit width 64/128/256 only, every other width and the 3-word form refused");
    CHECK(a.expired(100));
    a.received = basalt::core::grow_time_ns();
    CHECK(!a.expired(a.received) && !a.expired(a.received + GrowAsk::max_age_ns));
    CHECK(a.expired(a.received - 1) && a.expired(a.received + GrowAsk::max_age_ns + 1));
    CHECK((GrowBoundary{1, 1, false, false, false, true, 1, 2}.safe()));
    for (const auto& w : std::vector<GrowBoundary>{
             {0, 0, false, false, false, true, 1, 2}, {2, 1, false, false, false, true, 1, 2},
             {1, 0, false, false, false, true, 1, 2}, {1, 1, true, false, false, true, 1, 2},
             {1, 1, false, true, false, true, 1, 2}, {1, 1, false, false, true, true, 1, 2},
             {1, 1, false, false, false, false, 1, 2}, {1, 1, false, false, false, true, 0, 2},
             {1, 1, false, false, false, true, 2, 2}})
        CHECK(!w.safe());
    {   // P8-1 D-1: the DFlash2 window and drafts (--exp ram_mid_grow_spec=1)
        //            spec  solo  draft sfx    fin    cold   windows
        CHECK((GrowSpecWindow{true, true, true, false, false, false, 2}.emitted_ok()));
        for (const auto& w : std::vector<GrowSpecWindow>{
                 {false, true, true, false, false, false, 2},   // no DFlash2 capability (spec=0, MTP, suffix, ...)
                 {true, false, true, false, false, false, 2},   // not a lone slot
                 {true, true, false, false, false, false, 2},   // a window that did not draft
                 {true, true, true, true, false, false, 2},     // the suffix drafter's proposal
                 {true, true, true, false, true, false, 2},     // the request's last window
                 {true, true, true, false, false, true, 2},     // a cold window
                 {true, true, true, false, false, false, 1}})   // the request's first window
            CHECK(!w.emitted_ok());
        int asked = 0;
        const auto yes = [&] { ++asked; return true; };
        const auto no = [&] { ++asked; return false; };
        CHECK((GrowDrafts{0, false, false}.host_only(no)) && asked == 0);   // spec=0: no drafts, nothing asked
        CHECK((GrowDrafts{0, false, true}.host_only(no)) && asked == 0);
        // P8-1 D-2: DFlash2 with no drafts left still asks its window's read-back and the engine's settle
        CHECK(!(GrowDrafts{0, true, false}.host_only(yes)) && asked == 0);
        CHECK(!(GrowDrafts{0, true, true}.host_only(no)) && asked == 1);
        CHECK((GrowDrafts{0, true, true}.host_only(yes)) && asked == 2);
        asked = 0;
        CHECK(!(GrowDrafts{3, false, true}.host_only(yes)) && asked == 0);  // drafts without the capability (MTP...)
        CHECK(!(GrowDrafts{3, true, false}.host_only(yes)) && asked == 0);  // drafts not read back in this round
        CHECK(!(GrowDrafts{3, true, true}.host_only(no)) && asked == 1);    // the engine did not settle them
        CHECK((GrowDrafts{3, true, true}.host_only(yes)) && asked == 2);
        {   // P8-1 D-2: the mark in a batch round's order - emit (not drafted yet), draft_batch, end (drafting known)
            const GrowSpecWindow at_emit{true, true, false, false, false, false, 30};   // run3's window at its emit
            const GrowSpecWindow at_end{true, true, true, false, false, false, 30};     // the same after draft_batch
            CHECK(!GrowMark::at_emit(true, true) && !GrowMark::at_emit(true, false));   // DFlash2: never at the emit
            CHECK(!GrowMark::at_end(at_emit, true, true, true));                         // (D-1's judgement point)
            CHECK(GrowMark::at_end(at_end, true, true, true));
            CHECK(!GrowMark::at_end(at_end, false, true, true));   // the tokens not written
            CHECK(!GrowMark::at_end(at_end, true, false, true));   // an empty line (grammar's dead end)
            CHECK(!GrowMark::at_end(at_end, true, true, false));   // drafts not read back (draft_end, sfx, fin)
            // spec=0's rule: only without the capability, and only at the emit
            CHECK(GrowMark::at_emit(false, true) && !GrowMark::at_emit(false, false));
            const GrowSpecWindow plain{false, true, false, false, false, false, 30};
            CHECK(!GrowMark::at_end(plain, true, true, true));
            // exclusive: no window of either kind passes both steps' rules
            for (int spec = 0; spec < 2; ++spec)
                for (int drafting = 0; drafting < 2; ++drafting) {
                    const GrowSpecWindow w{spec == 1, true, drafting == 1, false, false, false, 30};
                    CHECK(!(GrowMark::at_emit(w.spec, true) && GrowMark::at_end(w, true, true, true)));
                }
        }
        std::puts("DFlash2 boundary: a lone drafting window read back and settled only; spec=0's rule unchanged");
    }
    {   // P8-1 D-1: the DFlash2 capability (QfnEngine::decode_grow_spec_enabled reads GrowSpecCaps)
        using basalt::core::GrowSpecCaps;
        GrowSpecCaps ok;
        ok.mid_grow = ok.mid_grow_spec = ok.grow_bg = 1;
        ok.serve = ok.dflash2 = true;
        ok.batch = 1;
        ok.spec = 8;
        ok.cards = 1;
        ok.own_source = ok.elastic = ok.complement = true;
        CHECK(ok.enabled() && ok.bg_mode() == 1);
        GrowSpecCaps ok_b = ok;   // C-4: mode B (the publishing boundary registers) as asked
        ok_b.grow_bg = 2;
        CHECK(ok_b.enabled() && ok_b.bg_mode() == 2);
        CHECK(GrowSpecCaps{}.bg_mode() == 0 && !GrowSpecCaps{}.enabled());   // off by default
        const std::vector<std::pair<const char*, void (*)(GrowSpecCaps&)>> breaks = {
            {"no ram_mid_grow", [](GrowSpecCaps& c) { c.mid_grow = 0; }},
            {"no ram_mid_grow_spec (default off)", [](GrowSpecCaps& c) { c.mid_grow_spec = 0; }},
            {"ram_mid_grow_spec=2", [](GrowSpecCaps& c) { c.mid_grow_spec = 2; }},
            {"synchronous growth (ram_grow_bg=0)", [](GrowSpecCaps& c) { c.grow_bg = 0; }},
            {"ram_grow_bg=3", [](GrowSpecCaps& c) { c.grow_bg = 3; }},
            {"ram_grow_bg=-1", [](GrowSpecCaps& c) { c.grow_bg = -1; }},
            {"ram_grow_bg=1.5", [](GrowSpecCaps& c) { c.grow_bg = 1.5; }},
            {"not serve", [](GrowSpecCaps& c) { c.serve = false; }},
            {"no DFlash2 (spec=0's own rule)", [](GrowSpecCaps& c) { c.dflash2 = false; }},
            {"MTP", [](GrowSpecCaps& c) { c.mtp = true; }},
            {"suffix drafter", [](GrowSpecCaps& c) { c.suffix = true; }},
            {"two slots", [](GrowSpecCaps& c) { c.batch = 2; }},
            {"spec=0 (no window)", [](GrowSpecCaps& c) { c.spec = 0; }},
            {"spec=1", [](GrowSpecCaps& c) { c.spec = 1; }},
            {"spec=4", [](GrowSpecCaps& c) { c.spec = 4; }},
            {"spec=7", [](GrowSpecCaps& c) { c.spec = 7; }},
            {"spec=10 (suffix's widened window)", [](GrowSpecCaps& c) { c.spec = 10; }},
            {"spec=16", [](GrowSpecCaps& c) { c.spec = 16; }},
            {"no slot", [](GrowSpecCaps& c) { c.batch = 0; }},
            {"two cards", [](GrowSpecCaps& c) { c.cards = 2; }},
            {"multi-GPU", [](GrowSpecCaps& c) { c.multi_gpu = true; }},
            {"pipeline", [](GrowSpecCaps& c) { c.pipeline = true; }},
            {"peer", [](GrowSpecCaps& c) { c.peer = true; }},
            {"expert peers", [](GrowSpecCaps& c) { c.xpeers = true; }},
            {"another expert source", [](GrowSpecCaps& c) { c.own_source = false; }},
            {"RAM tier not elastic", [](GrowSpecCaps& c) { c.elastic = false; }},
            {"complement not ready", [](GrowSpecCaps& c) { c.complement = false; }},
            {"dense model", [](GrowSpecCaps& c) { c.dense = true; }},
            {"growth fault latched", [](GrowSpecCaps& c) { c.fault = true; }},
        };
        for (const GrowSpecCaps& base : {ok, ok_b}) {   // every broken fact refuses mode A and mode B alike
            for (const auto& [why, f] : breaks) {
                GrowSpecCaps c = base;
                f(c);
                if (c.enabled() || c.bg_mode() != 0) {
                    std::fprintf(stderr, "FAIL capability held (mode %d) with: %s\n", (int) base.grow_bg, why);
                    return 1;
                }
            }
        }
        CHECK(GrowSpecCaps::width_ok(64));
        for (uint64_t w : {0, 32, 63, 65, 128, 256, 512}) CHECK(!GrowSpecCaps::width_ok(w));
        std::printf("DFlash2 capability: %zu broken facts refused in modes A and B; ram_grow_bg 1 -> A, 2 -> B, "
                    "0 and others refused; 64 MiB only\n", breaks.size());

        // P3: startup warning helper for partial / inconsistent RAM_MID_GROW flags
        using basalt::core::grow_config_warning;
        // All flags 0 -> silent
        {
            GrowSpecCaps silent = ok;
            silent.mid_grow = silent.mid_grow_spec = silent.grow_bg = 0;
            CHECK(grow_config_warning(silent, false, false, false).empty());
        }
        // DFlash2 spec=8 Mode A & Mode B active -> silent
        CHECK(grow_config_warning(ok, false, false, false).empty());
        CHECK(grow_config_warning(ok_b, false, false, false).empty());
        // spec=0 decode_grow active -> silent
        {
            GrowSpecCaps spec0 = ok;
            spec0.mid_grow = 1;
            spec0.mid_grow_spec = 0;
            spec0.grow_bg = 0;
            spec0.dflash2 = false;
            spec0.spec = 1;
            CHECK(grow_config_warning(spec0, true, true, true).empty());
            for (int mode : {1, 2}) {
                spec0.grow_bg = mode;
                CHECK(grow_config_warning(spec0, true, true, true).empty());
                CHECK(basalt::core::plain_growth_mode(spec0.grow_bg) == mode);
            }
            spec0.mid_grow_spec = 1;
            CHECK(grow_config_warning(spec0, true, true, true).find("ignores ram_mid_grow_spec") != std::string::npos);
            spec0.mid_grow_spec = 0;
            spec0.grow_bg = 3;
            const auto msg = grow_config_warning(spec0, true, true, true);
            CHECK(msg.find("invalid ram_grow_bg") != std::string::npos && msg.find("disabled") == std::string::npos);
            for (double bad : {1.5, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1e100}) {
                spec0.grow_bg = bad;
                CHECK(basalt::core::plain_growth_mode(bad) == 0);
                const auto warning = grow_config_warning(spec0, true, true, true);
                CHECK(warning.find("invalid ram_grow_bg") != std::string::npos);
                if (bad == 1.5) CHECK(warning.find("ram_grow_bg=1.5") != std::string::npos);
                if (std::isnan(bad)) CHECK(warning.find("nan") != std::string::npos);
                auto invalid = ok;
                invalid.mid_grow = bad;
                CHECK(grow_config_warning(invalid, false, false, false).find("invalid ram_mid_grow ") != std::string::npos);
                invalid = ok;
                invalid.mid_grow_spec = bad;
                CHECK(grow_config_warning(invalid, false, false, false).find("invalid ram_mid_grow_spec") != std::string::npos);
            }
        }
        // ram_mid_grow_spec=1 alone (missing ram_mid_grow=1 and ram_grow_bg=1|2) -> warns
        {
            GrowSpecCaps partial = ok;
            partial.mid_grow = 0;
            partial.grow_bg = 0;
            const std::string w = grow_config_warning(partial, false, false, false);
            CHECK(!w.empty());
            CHECK(w.find("missing ram_mid_grow=1") != std::string::npos);
            CHECK(w.find("requires ram_grow_bg=1|2") != std::string::npos);
        }
        // Missing ram_grow_bg=1|2 under DFlash2 -> warns
        {
            GrowSpecCaps no_bg = ok;
            no_bg.grow_bg = 0;
            const std::string w = grow_config_warning(no_bg, false, false, false);
            CHECK(!w.empty() && w.find("requires ram_grow_bg=1|2") != std::string::npos);
        }
        // DFlash2 active with ram_mid_grow=1,ram_grow_bg=2 but missing ram_mid_grow_spec=1 -> warns
        {
            GrowSpecCaps no_spec_flag = ok_b;
            no_spec_flag.mid_grow_spec = 0;
            const std::string w = grow_config_warning(no_spec_flag, false, false, false);
            CHECK(!w.empty() && w.find("missing ram_mid_grow_spec=1") != std::string::npos);
        }
        // spec != 8 -> warns
        {
            GrowSpecCaps bad_spec = ok_b;
            bad_spec.spec = 4;
            const std::string w = grow_config_warning(bad_spec, false, false, false);
            CHECK(!w.empty() && w.find("requires --spec 8") != std::string::npos);
        }
        // suffix=1 -> warns
        {
            GrowSpecCaps sfx = ok_b;
            sfx.suffix = true;
            const std::string w = grow_config_warning(sfx, false, false, false);
            CHECK(!w.empty() && w.find("requires --suffix-draft 0") != std::string::npos);
        }
        // batch != 1 -> warns
        {
            GrowSpecCaps b2 = ok_b;
            b2.batch = 2;
            const std::string w = grow_config_warning(b2, false, false, false);
            CHECK(!w.empty() && w.find("requires --max-running 1") != std::string::npos);
        }
        // ram_grow_bg=2 alone without DFlash2 -> warns
        {
            GrowSpecCaps bg_only = ok_b;
            bg_only.mid_grow = 0;
            bg_only.mid_grow_spec = 0;
            bg_only.dflash2 = false;
            bg_only.spec = 1;
            const std::string w = grow_config_warning(bg_only, false, true, true);
            CHECK(!w.empty() && w.find("missing ram_mid_grow=1") != std::string::npos);
        }
        std::puts("P3 grow_config_warning: silent when all-0 or active, explicit diagnostics on every partial/mismatch");
    }
    GrowLatch latch;
    RamMidLatch shrink;
    int publications = 0;
    auto publish = [&] { ++publications; };
    auto valid = [&] { return !shrink.pending(); };
    for (auto control : {"STOP", "BSTOP 0", "QUIT", "EXPERT", "EXPERT 6 token_alpha", "EOF"}) {
        CHECK(latch.latch(a) && !latch.latch(a));
        if (std::string_view(control) == "EOF") latch.cancel();
        else latch.on_control(control);
        CHECK(!latch.commit(1, valid, publish));
        latch.finish();
    }
    // Concurrent EXPERT control line while commit is in flight cannot observe half a publication.
    {
        GrowLatch expert_race;
        CHECK(expert_race.latch(a));
        std::atomic<bool> epub{false}, esent{false}, efin{false};
        std::thread expert_ctl([&] {
            while (!epub.load()) std::this_thread::yield();
            esent.store(true);
            expert_race.on_control("EXPERT 6 token_alpha");
            efin.store(true);
        });
        bool eoverlap = false;
        const bool ewon = expert_race.commit(1, valid, [&] {
            epub.store(true);
            while (!esent.load()) std::this_thread::yield();
            eoverlap = efin.load();
        });
        expert_ctl.join();
        CHECK(ewon && !eoverlap && efin.load());
    }
    // Once the short commit section starts, a concurrent STOP cannot observe half a publication.
    GrowLatch race;
    CHECK(race.latch(a));
    std::atomic<bool> publishing{false}, stopping{false}, finished{false};
    std::thread stop([&] {
        while (!publishing.load()) std::this_thread::yield();
        stopping.store(true);
        race.cancel();
        finished.store(true);
    });
    bool overlap = false;
    const bool won = race.commit(1, valid, [&] {
        publishing.store(true);
        while (!stopping.load()) std::this_thread::yield();
        overlap = finished.load();
    });
    stop.join();
    CHECK(won && !overlap && finished.load());
    std::puts("STOP, BSTOP, QUIT, EOF before publication and STOP concurrent with commit OK");
    CHECK(latch.latch(a));
    std::thread reader([&] { latch.cancel(); shrink.latch({20, 1, 7}); });
    reader.join();
    CHECK(shrink.pending() && !latch.commit(1, valid, publish) && publications == 0);
    latch.finish();
    CHECK(latch.latch(a) && !latch.commit(1, valid, publish));  // shrink already pending
    bool exp = false;
    int clock_calls = 0;
    CHECK(!latch.commit(1, [] { return true; }, publish, &exp, [&] { ++clock_calls; return a.received + GrowAsk::max_age_ns + 1; }) && exp && clock_calls == 1);
    exp = false;
    CHECK(!latch.commit(2, [] { return true; }, publish, &exp) && !exp);
    CHECK(latch.commit(1, [] { return true; }, publish, &exp, [&] { ++clock_calls; return a.received + GrowAsk::max_age_ns; }) && !exp && clock_calls == 2);
    latch.cancel();
    CHECK(!latch.commit(1, [] { return true; }, publish) && publications == 1);
    latch.finish();
    CHECK(!latch.pending());
    std::puts("boundary, stale epochs, duplicate, cancel, shrink priority and single commit OK");

    constexpr int64_t now = 200000000;
    constexpr uint64_t mb = 1ull << 20;
    basalt::core::GrowSample s{now, now, now, now, 1024 * mb, 6530 * mb, 6018 * mb, 32768 * mb, 320 * mb};
    CHECK(s.allows(now, true, false));
    for (auto at : {&s.nvml_at, &s.ram_at, &s.commit_at, &s.dxgi_at}) {
        for (int64_t t : {0, 99999999, 200000001}) {
            *at = t;
            CHECK(!s.allows(now, true, false));
        }
        *at = 100000000;
        CHECK(s.allows(now, true, false));
        *at = now;
    }
    for (auto v : {&s.nvml, &s.ram, &s.commit, &s.dxgi}) {
        --*v;
        CHECK(!s.allows(now, true, false));
        ++*v;
    }
    s.dxgi = 256 * mb;
    s.ram -= 386 * mb;
    s.commit -= 386 * mb;
    CHECK(s.allows(now, false, true) && !s.allows(now, false, false));
    std::puts("NVML, RAM, commit, DXGI independent timestamps, 100ms inclusive, budgets and no double charge OK");

    // A-6: the reserve and the DXGI need follow the width; each floor is exact to the byte
    CHECK(basalt::core::grow_reserve_bytes(64 * mb) == 386 * mb);
    CHECK(basalt::core::grow_reserve_bytes(128 * mb) == 452 * mb);
    CHECK(basalt::core::grow_reserve_bytes(256 * mb) == 584 * mb);
    for (uint64_t w : {64, 128, 256}) {
        const uint64_t r = basalt::core::grow_reserve_bytes(w * mb);
        CHECK(r >= w * mb + (w * mb) / 36 + 256 * mb + 128 * 1024 + 64 * mb);
        CHECK(r - (w * mb + (w * mb + 35) / 36 + 256 * mb + 128 * 1024 + 64 * mb) < mb);
        const uint64_t limit = 32768 * mb, guard = 1536 * mb;
        basalt::core::GrowSample x{now, now, now, now, 1024 * mb, 6144 * mb + r, guard + 4096 * mb + r, limit,
                                   w * mb + 256 * mb};
        CHECK(x.allows(now, true, false, w * mb));
        for (auto v : {&x.nvml, &x.ram, &x.commit, &x.dxgi}) {
            --*v;
            CHECK(!x.allows(now, true, false, w * mb));
            ++*v;
        }
        // the narrower width passes with the wider floors minus one; the wider width never passes the narrower floors
        if (w > 64) {
            basalt::core::GrowSample y = x;
            y.ram -= r - basalt::core::grow_reserve_bytes((w / 2) * mb);
            CHECK(!y.allows(now, true, false, w * mb) && y.allows(now, true, false, (w / 2) * mb));
        }
        // registered: the reserve is no longer charged and only the 256 MiB DXGI margin is kept
        basalt::core::GrowSample z = x;
        z.ram = 6144 * mb;
        z.commit = guard + 4096 * mb;
        z.dxgi = 256 * mb;
        CHECK(z.allows(now, false, true, w * mb) && !z.allows(now, false, false, w * mb));
        // before registration (Register phase): the allocation plus the DXGI margin
        z.dxgi = w * mb + 256 * mb;
        CHECK(z.allows(now, false, false, w * mb));
        --z.dxgi;
        CHECK(!z.allows(now, false, false, w * mb));
        std::printf("width=%llu reserve_mib=%llu floors exact\n", (unsigned long long) w,
                    (unsigned long long) (r / mb));
    }
    {   // P8-1 RAM_FREE: the RAM tier (the walk of every layer and expert) is read only for a line that is due
        using basalt::core::FreeNoteMark;
        using basalt::core::FreeProgress;
        struct Read {
            int64_t free_done = 0, free_failed = 0;
        };
        FreeNoteMark m;
        int reads = 0;
        FreeProgress now;
        Read out;
        const auto look = [&](int64_t done, int64_t failed, uint64_t pending) {
            now = FreeProgress{done, failed, pending};
            return basalt::core::free_note_look(now, m, [&] {
                ++reads;
                return Read{now.done, now.failed};
            }, out);
        };
        const uint64_t r64 = 64ull << 20;
        // three regions queued, the windows pass while none or some ended: the counters only
        CHECK(!look(0, 0, 3 * r64) && !look(0, 0, 3 * r64) && !look(1, 0, 2 * r64) && !look(1, 0, 2 * r64));
        CHECK(!look(2, 0, r64) && !look(2, 0, r64) && reads == 0);
        CHECK(look(3, 0, 0) && reads == 1 && m.done == 3 && m.failed == 0);          // the last one ended: one read
        for (int i = 0; i < 100; ++i) CHECK(!look(3, 0, 0));                         // nothing new: no read
        CHECK(reads == 1);
        // three more: one fails while the others run (told at once), then the last ends
        CHECK(!look(3, 0, 3 * r64) && !look(4, 0, 2 * r64) && reads == 1);
        CHECK(look(5, 1, r64) && reads == 2 && m.failed == 1);
        CHECK(!look(5, 1, r64) && !look(5, 1, r64) && reads == 2);                    // the failure told once
        CHECK(look(6, 1, 0) && reads == 3);
        // a second failure with one in flight is told; none ended: nothing
        CHECK(!look(6, 1, 2 * r64) && look(7, 2, r64) && reads == 4 && !look(7, 2, r64) && reads == 4);
        CHECK(look(8, 2, 0) && reads == 5 && !look(8, 2, 0) && reads == 5);
        // the due rule alone
        CHECK(!basalt::core::free_note_due({0, 0, 0}, {}) && basalt::core::free_note_due({1, 0, 0}, {}));
        CHECK(!basalt::core::free_note_due({1, 0, 1}, {}) && basalt::core::free_note_due({1, 1, 1}, {}));
        std::puts("RAM_FREE look: partial frees read the counters only, the tier read once per line (end or failure)");
    }
    return 0;
}
