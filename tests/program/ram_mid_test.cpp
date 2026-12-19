// tests/program/ram_mid_test.cpp - RAM_MID (ram_mid.hpp): the line's forms and refusals, the latch between the reader
// and the command thread (a newer ask supersedes one not finished, its answer owed once; a bad line keeps the pending
// ask; settle of a replaced ask changes nothing; the flag clears only when nothing is owed), concurrent latches from
// another thread, the done rule of a stepped shrink (target, clamp, nothing given back), and the reply's words.
#include "ram_mid.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

void parse_forms() {
    RamMidAsk a;
    std::string err;
    CHECK(parse_ram_mid("RAM_MID 2361", a, err) && a.budget_mib == 2361 && a.step_mib == 0 && a.id == 0);
    CHECK(parse_ram_mid("RAM_MID 0 step=256 id=7", a, err) && a.budget_mib == 0 && a.step_mib == 256 && a.id == 7);
    CHECK(parse_ram_mid("RAM_MID 100 id=9 step=512", a, err) && a.id == 9 && a.step_mib == 512);
    CHECK(parse_ram_mid("RAM_MID  300   id=3", a, err) && a.budget_mib == 300 && a.id == 3);   // extra spaces
    const char* bad[] = {"RAM_MID", "RAM_MID -5", "RAM_MID x", "RAM_MID 10 step=-1", "RAM_MID 10 foo=1",
                         "RAM_MID 10 step=", "RAM_MID step=256 10", "RAM_MID 10 id=1 extra", "RAM 10",
                         "RAM_MID 99999999999999999999"};
    for (const char* b : bad) {
        CHECK(!parse_ram_mid(b, a, err));
        CHECK(!err.empty());
    }
    CHECK(!parse_ram_mid("RAM_MID x id=12", a, err) && a.id == 12);   // a refusal still names its ask
}

void latch_take_settle() {
    RamMidLatch L;
    CHECK(!L.pending());
    RamMidLatch::Take t = L.take();
    CHECK(!t.has && t.superseded.empty() && t.bad.empty() && !L.pending());

    RamMidAsk a;
    a.budget_mib = 1000;
    a.step_mib = 256;
    a.id = 1;
    L.latch(a);
    CHECK(L.pending());
    t = L.take();
    CHECK(t.has && t.ask.id == 1 && t.ask.budget_mib == 1000 && t.prog.boundaries == 0);
    CHECK(L.pending());   // still latched until settled
    RamMidProgress p;
    p.boundaries = 1;
    p.released_mib = 256;
    L.settle(t.seq, false, p);   // a step: kept with its progress
    CHECK(L.pending());
    t = L.take();
    CHECK(t.has && t.prog.boundaries == 1 && t.prog.released_mib == 256);
    L.settle(t.seq, true, p);
    CHECK(!L.pending());
    t = L.take();
    CHECK(!t.has);

    // a newer ask replaces one not finished: the older is answered superseded once, the newer starts afresh
    a.id = 2;
    L.latch(a);
    t = L.take();
    const uint64_t seq2 = t.seq;
    a.id = 3;
    a.budget_mib = 500;
    L.latch(a);
    CHECK(!L.settle(seq2, false, p));   // the older's settle after the newer came: changes nothing
    t = L.take();
    CHECK(t.superseded.size() == 1 && t.superseded[0].first == 2 && t.superseded[0].second == 3);
    CHECK(t.has && t.ask.id == 3 && t.ask.budget_mib == 500 && t.prog.boundaries == 0);
    CHECK(!L.settle(seq2, true, p));   // stale: ask 3 stays pending
    CHECK(L.pending());
    RamMidLatch::Take t2 = L.take();
    CHECK(t2.superseded.empty() && t2.has && t2.ask.id == 3);   // the superseded answer was owed once
    L.settle(t2.seq, true, p);
    CHECK(!L.pending());

    // a bad line: answered as an error, the pending ask stays
    a.id = 4;
    L.latch(a);
    L.latch_bad(5, "expected");
    t = L.take();
    CHECK(t.bad.size() == 1 && t.bad[0].first == 5 && t.has && t.ask.id == 4);
    L.settle(t.seq, true, p);
    CHECK(!L.pending());
    L.latch_bad(6, "expected");   // a bad line alone: pending until its answer is taken
    CHECK(L.pending());
    t = L.take();
    CHECK(t.bad.size() == 1 && !t.has && !L.pending());

    // done while a superseded answer is owed: the flag stays until it is taken
    a.id = 7;
    L.latch(a);
    t = L.take();
    a.id = 8;
    L.latch(a);
    t = L.take();   // owes 7's superseded answer, applies 8
    CHECK(t.superseded.size() == 1 && t.ask.id == 8);
    L.settle(t.seq, true, p);
    CHECK(!L.pending());
}

void concurrent_latches() {
    RamMidLatch L;
    constexpr int N = 2000;
    std::thread reader([&] {
        for (int i = 1; i <= N; ++i) {
            RamMidAsk a;
            a.id = (uint64_t) i;
            a.budget_mib = i;
            L.latch(a);
        }
    });
    // the command thread meanwhile: every id is answered exactly once, superseded or applied and settled
    std::vector<int> answered(N + 1, 0);
    int done = 0;
    while (done < N) {
        if (!L.pending()) {
            std::this_thread::yield();
            continue;
        }
        RamMidLatch::Take t = L.take();
        for (const auto& s : t.superseded) {
            ++answered[(size_t) s.first];
            ++done;
        }
        if (t.has && L.settle(t.seq, true, RamMidProgress{})) {   // still the newest: its final answer is this one
            ++answered[(size_t) t.ask.id];
            ++done;
        }
    }
    reader.join();
    int twice = 0, never = 0;
    for (int i = 1; i <= N; ++i) {
        twice += answered[(size_t) i] > 1;
        never += answered[(size_t) i] == 0;
    }
    CHECK(twice == 0);
    CHECK(never == 0);
    CHECK(!L.pending());
}

void done_rule_and_words() {
    const std::string r1 = "RAM status=ok operation=shrink requested_mib=2105 actual_mib=2105 before_mib=2361 released_mib=256 "
                           "clamped=0 stop=- elapsed_ms=20.0 ram_elastic=1\n";
    CHECK(!ram_mid_done(r1, 1000));            // above the budget, gave back: another step
    CHECK(ram_mid_done(r1, 2105));             // reached
    CHECK(ram_mid_done(r1, 2200));             // below the budget
    const std::string floor = "RAM status=ok operation=shrink actual_mib=2361 before_mib=2361 released_mib=0 clamped=1 stop=floor\n";
    CHECK(ram_mid_done(floor, 0));             // the floor: never loop
    const std::string nothing = "RAM status=ok operation=noop actual_mib=3000 released_mib=0 clamped=0\n";
    CHECK(ram_mid_done(nothing, 100));         // nothing given back: never loop
    CHECK(ram_mid_done("RAM status=ok\n", 5)); // unreadable: done (never loop)
    int64_t v = 0;
    CHECK(ram_reply_int(r1, "released_mib", v) && v == 256);
    CHECK(ram_reply_int(r1, "before_mib", v) && v == 2361);
    CHECK(!ram_reply_int(r1, "missing_mib", v));
    CHECK(ram_reply_int(r1, "requested_mib", v) && v == 2105);   // not confused with a key it ends
    CHECK(ram_reply_words(r1).rfind("operation=shrink", 0) == 0);
    CHECK(ram_reply_words(r1).back() == '1');
    CHECK(ram_mid_word("a b=c\nd") == "a_b_c_d");
    CHECK(ram_mid_word("") == "failed");
}

}  // namespace

int main() {
    parse_forms();
    latch_take_settle();
    concurrent_latches();
    done_rule_and_words();
    if (g_fail == 0) std::printf("ram_mid_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
