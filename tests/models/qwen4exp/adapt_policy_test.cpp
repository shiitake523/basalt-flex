#include <limits>
// tests/models/qwen4exp/adapt_policy_test.cpp - CPU unit tests for P8-4 adaptive expert policy helpers.
#include "models/qwen4exp/serve/adapt_policy.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using basalt::models::qwen4exp::serve::AdaptPolicyConfig;
using basalt::models::qwen4exp::serve::seed_usage_with_policy;
using basalt::models::qwen4exp::serve::tier_aware_allow_once;
using basalt::models::qwen4exp::serve::tier_aware_candidate_ok;
using basalt::models::qwen4exp::serve::tier_aware_filter_swaps;
using basalt::models::qwen4exp::serve::tier_aware_pair_ok;
using basalt::models::qwen4exp::serve::tier_aware_pair_swaps;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    } else {
        std::printf("ok   %s\n", msg);
    }
}

struct FakeSwap {
    float gain;
    int32_t layer;
    int32_t in;
    int32_t out;
    int32_t lout;
};

struct FakeEnt {
    float u;
    float raw_u;
    int32_t rank;
    int32_t layer;
    int32_t e;
    bool on_ram;
    bool on_peer;
};

void test_default_on_and_legacy_fallback_parity() {
    AdaptPolicyConfig def;
    check(def.tier_aware && def.ssd_swaps_cap == 48 && !def.prompt_seed,
          "default AdaptPolicyConfig enables tier_aware=true, ssd_swaps_cap=48, prompt_seed=false");

    AdaptPolicyConfig cfg;
    cfg.tier_aware = false;  // explicit escape hatch (--exp adapt_tier_aware=0)
    float sc = 0.0f;
    check(!tier_aware_candidate_ok(1.49f, false, false, 10.0f, cfg, sc), "legacy fallback rejects u < 1.5");
    check(tier_aware_candidate_ok(1.5f, false, false, 10.0f, cfg, sc) && std::fabs(sc - 1.5f) < 1e-6f,
          "legacy fallback accepts SSD u == 1.5 with raw score");
    check(tier_aware_candidate_ok(2.0f, true, false, 10.0f, cfg, sc) && std::fabs(sc - 2.0f) < 1e-6f,
          "legacy fallback does not add RAM bonus");
    check(tier_aware_candidate_ok(12.0f, false, true, 10.0f, cfg, sc) && std::fabs(sc - 2.0f) < 1e-6f,
          "legacy fallback subtracts peer promote_margin");
    check(tier_aware_pair_ok(2.0f, 2.0f, 0.5f, false, false, cfg), "legacy fallback accepts SSD pair at gain 1.5");
    check(tier_aware_allow_once(false, cfg), "legacy fallback allows SSD in rank_once");
}

void test_tier_aware_hysteresis_and_ram_priority() {
    AdaptPolicyConfig cfg;
    cfg.tier_aware = true;
    float sc = 0.0f;

    // RAM candidate gets bonus and stays at low 1.5 threshold
    check(tier_aware_candidate_ok(1.5f, true, false, 10.0f, cfg, sc) && std::fabs(sc - 2.25f) < 1e-6f,
          "tier_aware accepts RAM candidate at 1.5 with +0.75 bonus");

    // SSD candidate requires >= 3.0 usage and >= 2.5 raw gain
    check(!tier_aware_candidate_ok(2.9f, false, false, 10.0f, cfg, sc),
          "tier_aware rejects SSD candidate below 3.0");
    check(tier_aware_candidate_ok(3.0f, false, false, 10.0f, cfg, sc) && std::fabs(sc - 3.0f) < 1e-6f,
          "tier_aware accepts SSD candidate at 3.0 with raw score");
    check(!tier_aware_pair_ok(3.0f, 3.0f, 0.6f, false, false, cfg),
          "tier_aware rejects SSD swap when raw gain (2.4) < 2.5");
    check(tier_aware_pair_ok(3.0f, 3.0f, 0.5f, false, false, cfg),
          "tier_aware accepts SSD swap when raw gain (2.5) >= 2.5");
    check(tier_aware_pair_ok(2.25f, 1.5f, 0.75f, true, false, cfg),
          "tier_aware accepts RAM swap when boosted score gain >= 1.5");

    // rank_once blocks SSD thrashing while allowing RAM-resident promotion
    check(!tier_aware_allow_once(false, cfg), "tier_aware blocks SSD in rank_once");
    check(tier_aware_allow_once(true, cfg), "tier_aware allows RAM in rank_once");
}

void test_ssd_cap_filter_preserves_ram_behind_ssd() {
    std::vector<FakeSwap> swaps;
    // 5 SSD swaps followed by 4 RAM swaps; total_cap=6, ssd_cap=2 -> expects 2 SSD + 4 RAM = 6
    for (int i = 0; i < 5; ++i) swaps.push_back({10.0f - (float) i, 0, i, 100 + i, 0});
    for (int i = 0; i < 4; ++i) swaps.push_back({4.0f - 0.1f * (float) i, 1, 10 + i, 200 + i, 1});

    tier_aware_filter_swaps(
        swaps, [](int32_t l, int32_t) { return l == 1; }, /*total_cap=*/6, /*ssd_cap=*/2);

    check(swaps.size() == 6, "filter keeps total_cap=6 swaps (2 SSD + 4 RAM)");
    int ssd_cnt = 0, ram_cnt = 0;
    for (const auto& s : swaps) {
        if (s.layer == 0) ++ssd_cnt;
        else ++ram_cnt;
    }
    check(ssd_cnt == 2 && ram_cnt == 4, "filter caps SSD swaps at 2 and fills rest with RAM swaps");

    // Boundary: total_cap == 0 clears cleanly
    tier_aware_filter_swaps(swaps, [](int32_t, int32_t) { return true; }, 0, 2);
    check(swaps.empty(), "filter with total_cap=0 empties swaps");
}

void test_prompt_seed_legacy_vs_expanded() {
    const int64_t n_layers = 4, n_expert = 64;
    const size_t N = (size_t) (n_layers * n_expert);
    std::vector<uint32_t> hist(N, 0);
    std::vector<int32_t> host_res(N, -1);
    // 100 distinct missing experts routed in the prompt
    for (size_t i = 0; i < 100; ++i) hist[i] = (uint32_t) (200 - i);
    // Mark expert 99 as resident in GPU (always seeded) and expert 80 as on RAM
    host_res[99] = 0;

    std::vector<float> u_legacy(N, 10.0f);
    AdaptPolicyConfig cfg_off;
    seed_usage_with_policy(
        u_legacy, hist, 64, host_res, n_expert,
        [](int64_t, int64_t) { return false; },
        [](int64_t l, int64_t e) { return l * n_expert + e == 80; },
        cfg_off);

    int legacy_seeded = 0;
    for (size_t i = 0; i < 99; ++i)
        if (u_legacy[i] > 3.5f) ++legacy_seeded;
    check(legacy_seeded == 32, "legacy prompt seed caps non-resident seeding at 32");
    check(std::fabs(u_legacy[200] - 3.0f) < 1e-5f, "legacy prompt seed decays stale usage by 0.30");

    std::vector<float> u_exp(N, 10.0f);
    AdaptPolicyConfig cfg_on;
    cfg_on.prompt_seed = true;
    cfg_on.prompt_seed_top = 60;
    cfg_on.prompt_seed_keep = 0.20f;
    cfg_on.prompt_seed_ram_weight = 1.5f;  // boosts index 80 (hist=120 -> 180) into top-60!
    seed_usage_with_policy(
        u_exp, hist, 64, host_res, n_expert,
        [](int64_t, int64_t) { return false; },
        [](int64_t l, int64_t e) { return l * n_expert + e == 80; },
        cfg_on);

    int exp_seeded = 0;
    for (size_t i = 0; i < 99; ++i)
        if (u_exp[i] > 2.5f) ++exp_seeded;
    check(exp_seeded == 60, "prompt_seed expands non-resident seeding to configured top-K (60)");
    check(u_exp[80] > 100.0f, "prompt_seed prioritizes RAM-resident expert into top-K");
    check(std::fabs(u_exp[200] - 2.0f) < 1e-5f, "prompt_seed decays stale usage by 0.20");
    check(u_exp[99] > 100.0f, "resident GPU expert is always seeded");

    // Guard against invalid tokens=0
    std::vector<float> u_zero = u_exp;
    seed_usage_with_policy(
        u_zero, hist, 0, host_res, n_expert,
        [](int64_t, int64_t) { return false; },
        [](int64_t, int64_t) { return false; },
        cfg_on);
    check(u_zero == u_exp, "prompt_seed ignores tokens<=0 safely");
}

}  // namespace

void test_two_pointer_victim_preservation() {
    // Sorted candidates (descending score u):
    //   cand[0]: SSD expert (raw_u=3.0, score=3.0) -> against vict[0]=0.8, gain=2.2 < 2.5 (rejected by hysteresis)
    //   cand[1]: RAM expert (raw_u=2.0, score=2.75) -> against vict[0]=0.8, gain=1.95 >= 1.5 (MUST pair with vict[0]!)
    //   cand[2]: SSD expert (raw_u=4.0? no, descending u so e.g. RAM raw_u=1.6, score=2.35) -> against vict[1]=1.2, gain=1.15 < 1.5 (stop)
    std::vector<FakeEnt> cand = {
        {3.00f, 3.00f, 10, 0, 11, false, false},
        {2.75f, 2.00f, 20, 1, 22, true, false},
        {2.35f, 1.60f, 30, 2, 33, true, false},
    };
    std::vector<FakeEnt> vict = {
        {0.80f, 0.80f, 500, 3, 101, false, false},
        {1.20f, 1.20f, 400, 4, 102, false, false},
        {1.50f, 1.50f, 300, 5, 103, false, false},
    };

    AdaptPolicyConfig cfg_on;
    cfg_on.tier_aware = true;
    std::vector<FakeSwap> sw_on;
    tier_aware_pair_swaps(cand, vict, std::min(cand.size(), vict.size()), cfg_on, sw_on);
    check(sw_on.size() == 1, "two-pointer tier_aware skips SSD and pairs RAM candidate with coldest victim");
    check(sw_on.size() == 1 && sw_on[0].layer == 1 && sw_on[0].in == 22 && sw_on[0].lout == 3 && sw_on[0].out == 101,
          "two-pointer tier_aware preserves vict[0] (layer 3, e=101) for cand[1] (RAM layer 1, e=22)");

    // Legacy tier_aware=false: 1-to-1 scan with early break
    std::vector<FakeEnt> cand_legacy = {
        {2.00f, 2.00f, 10, 0, 11, false, false},
        {1.90f, 1.90f, 20, 1, 22, false, false},
    };
    std::vector<FakeEnt> vict_legacy = {
        {0.80f, 0.80f, 500, 3, 101, false, false},  // 2.0 - 0.8 = 1.2 < 1.5 -> break immediately
        {0.10f, 0.10f, 400, 4, 102, false, false},
    };
    AdaptPolicyConfig cfg_off;
    cfg_off.tier_aware = false;
    std::vector<FakeSwap> sw_off;
    tier_aware_pair_swaps(cand_legacy, vict_legacy, 2, cfg_off, sw_off);
    check(sw_off.empty(), "legacy tier_aware=false keeps 1-to-1 scan with immediate break");
}

void test_ram_grow_guard_auto_and_ssd_only_mask() {
    AdaptPolicyConfig cfg_on;
    cfg_on.tier_aware = true;
    cfg_on.ssd_swaps_cap = 48;

    // Explicit 0 keeps 0 (legacy parity)
    auto p0 = resolve_ram_grow_guard_swaps(true, 0.0, cfg_on);
    check(p0.want == 0 && !p0.is_auto, "explicit guard_swaps=0 stays disabled (auto=0)");

    // Explicit 640 keeps 640
    auto p640 = resolve_ram_grow_guard_swaps(true, 640.0, cfg_on);
    check(p640.want == 640 && !p640.is_auto, "explicit guard_swaps=640 stays 640 (auto=0)");

    // Explicit out-of-range clamps to 0 (legacy parity)
    auto pbad = resolve_ram_grow_guard_swaps(true, 5000.0, cfg_on);
    check(pbad.want == 0 && !pbad.is_auto, "explicit guard_swaps > 4096 resolves to 0");

    // Omitted with tier_aware=1 auto-defaults to ssd_swaps_cap * 2 (96)
    auto pauto = resolve_ram_grow_guard_swaps(false, 0.0, cfg_on);
    check(pauto.want == 96 && pauto.is_auto, "omitted guard_swaps under tier_aware=1 auto-defaults to 96");

    // Omitted with large ssd_swaps_cap clamps at 4096
    AdaptPolicyConfig cfg_big = cfg_on;
    cfg_big.ssd_swaps_cap = 3000;
    auto pbig = resolve_ram_grow_guard_swaps(false, 0.0, cfg_big);
    check(pbig.want == 4096 && pbig.is_auto, "omitted guard_swaps clamps ssd_cap*2 at 4096");

    // Omitted with tier_aware=0 stays 0
    AdaptPolicyConfig cfg_off = cfg_on;
    cfg_off.tier_aware = false;
    auto poff = resolve_ram_grow_guard_swaps(false, 0.0, cfg_off);
    check(poff.want == 0 && !poff.is_auto, "omitted guard_swaps under tier_aware=0 stays 0");

    // SSD-only guard mask: skips RAM-resident candidates and deduplicates SSD candidates
    std::vector<FakeSwap> swaps = {
        {5.0f, 0, 1, 10, 0},   // RAM (skip)
        {4.8f, 0, 2, 11, 0},   // SSD (#1 guarded)
        {4.5f, 0, 3, 12, 0},   // RAM (skip)
        {4.2f, 0, 2, 13, 0},   // SSD duplicate (already guarded)
        {4.0f, 1, 4, 14, 1},   // SSD (#2 guarded)
        {3.8f, 1, 5, 15, 1},   // SSD (beyond want=2)
    };
    auto is_ram = [](int32_t l, int32_t e) { return l == 0 && (e == 1 || e == 3); };
    std::vector<uint8_t> guard;
    size_t guarded = 0, skipped_ram = 0;
    basalt::models::qwen4exp::serve::build_ram_grow_guard_mask(swaps, 2, 8, {2, true}, is_ram, guard, guarded, skipped_ram);
    check(guarded == 2, "SSD-only mask guards exactly want=2 distinct SSD experts");
    check(skipped_ram == 2, "SSD-only mask skips 2 RAM-resident candidates without consuming budget");
    check(guard[0 * 8 + 1] == 0 && guard[0 * 8 + 3] == 0, "RAM-resident candidates are not marked in guard mask");
    check(guard[0 * 8 + 2] == 1 && guard[1 * 8 + 4] == 1, "top 2 SSD candidates are marked in guard mask");
    check(guard[1 * 8 + 5] == 0, "3rd SSD candidate beyond want=2 is not marked");

    using namespace basalt::models::qwen4exp::serve;
    build_ram_grow_guard_mask(swaps, 2, 8, {4, false}, is_ram, guard, guarded, skipped_ram);
    check(guarded == 4 && !skipped_ram && guard[1] && guard[2] && guard[3] && guard[12] && !guard[13],
          "explicit budget counts RAM and skips duplicates");
    for (double v : {1.5, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1e100}) {
        const auto bad = resolve_ram_grow_guard_swaps(true, v, cfg_on);
        check(!bad.is_auto && !bad.want, "invalid explicit guard never enables auto");
    }
    size_t retries = 0;
    std::vector<size_t> attempts;
    auto scarce = [&](RamGrowGuardPlan budget, size_t& count, uint64_t& bytes) {
        attempts.push_back(budget.want);
        build_ram_grow_guard_mask(swaps, 2, 8, budget, is_ram, guard, count, skipped_ram);
        bytes = (3 - count) * 6;
        return bytes != 0;
    };
    check(plan_with_ram_guard({4, true}, 64, retries, scarce) && retries == 3 &&
          attempts == std::vector<size_t>({4, 2, 1, 0}), "empty then too small: halve through zero");
    check(plan_with_ram_guard({4, true}, 24, retries, scarce) && retries == 1, "stop exactly at quarter width");
    check(!plan_with_ram_guard({3, false}, 64, retries, scarce) && !retries, "explicit failure never retries");
    check(plan_with_ram_guard({2, false}, 64, retries, scarce) && !retries, "explicit short plan never retries");
    check(!plan_with_ram_guard({0, true}, 64, retries, [](auto, size_t&, uint64_t&) { return false; }) && !retries,
          "unguarded failure terminates");
}

int main() {
    test_default_on_and_legacy_fallback_parity();
    test_tier_aware_hysteresis_and_ram_priority();
    test_two_pointer_victim_preservation();
    test_ssd_cap_filter_preserves_ram_behind_ssd();
    test_prompt_seed_legacy_vs_expanded();
    test_ram_grow_guard_auto_and_ssd_only_mask();
    std::printf("\n%d failure(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
