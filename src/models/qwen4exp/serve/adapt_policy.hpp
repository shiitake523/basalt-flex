// src/models/qwen4exp/serve/adapt_policy.hpp - CUDA-free adaptive expert tier policy helpers (P8-4).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

struct AdaptPolicyConfig {
    // --exp adapt_tier_aware=1 (default ON since P8-4 Step 2; --exp adapt_tier_aware=0 reverts to legacy):
    // Differentiate RAM-resident (pinned, zero SSD I/O, victim preserved in RAM) vs SSD-backed
    // (pageable H2D, physical SSD read, victim dropped to SSD) swap candidates with hysteresis
    // and a per-round SSD promotion cap to avoid thrashing and CPU/IO bandwidth contention.
    bool tier_aware = true;
    float ram_cand_bonus = 0.75f;
    float ssd_min_usage = 3.0f;
    float ssd_min_gain = 2.5f;
    size_t ssd_swaps_cap = 48;

    // --exp adapt_prompt_seed=1 (default OFF; opt-in):
    // Expand prompt-routing seed coverage (32 -> 160), decay stale topic usage faster (0.30 -> 0.20),
    // weight RAM-resident prompt hits slightly higher, and trigger the first adaptation round
    // immediately on the next decode window instead of waiting for ba_win % adapt_every == 0.
    bool prompt_seed = false;
    size_t prompt_seed_top = 160;
    float prompt_seed_keep = 0.20f;
    float prompt_seed_ram_weight = 1.25f;
};

// Candidate filter and score for across-layer ranking.
// When cfg.tier_aware is false, preserves exact legacy behavior (u >= 1.5, peer penalized by promote_margin).
inline bool tier_aware_candidate_ok(float usage, bool on_ram, bool on_peer, float promote_margin,
                                    const AdaptPolicyConfig& cfg, float& score_out) {
    if (!cfg.tier_aware) {
        if (usage < 1.5f) return false;
        score_out = on_peer ? usage - promote_margin : usage;
        return true;
    }
    if (on_peer) {
        if (usage < 1.5f) return false;
        score_out = usage - promote_margin;
        return true;
    }
    if (on_ram) {
        if (usage < 1.5f) return false;
        score_out = usage + cfg.ram_cand_bonus;
        return true;
    }
    // SSD-backed candidate: require higher sustained usage to prevent 1-2 hit thrashing.
    if (usage < cfg.ssd_min_usage) return false;
    score_out = usage;
    return true;
}

// Pairwise gain check between candidate and victim.
// When cfg.tier_aware is false, preserves exact legacy threshold (cand_score >= vict_usage + 1.5).
inline bool tier_aware_pair_ok(float cand_score, float cand_raw_usage, float vict_usage,
                               bool on_ram, bool on_peer, const AdaptPolicyConfig& cfg) {
    if (!cfg.tier_aware) return cand_score >= vict_usage + 1.5f;
    if (on_ram || on_peer) return cand_score >= vict_usage + 1.5f;
    return cand_raw_usage >= vict_usage + cfg.ssd_min_gain;
}

// Pair sorted candidates (descending by score `u`) against sorted victims (ascending by `u`).
// When cfg.tier_aware is false, preserves exact 1-to-1 scan with early break.
// When cfg.tier_aware is true, uses independent two-pointer matching so skipping an SSD candidate
// that fails hysteresis does NOT consume the coldest victim, preserving it for later RAM candidates.
template <class Ent, class Swap>
inline void tier_aware_pair_swaps(const std::vector<Ent>& cand, const std::vector<Ent>& vict,
                                  size_t nc, const AdaptPolicyConfig& cfg, std::vector<Swap>& swaps) {
    const size_t n_cand = cand.size();
    const size_t n_vict = std::min(nc, vict.size());
    if (!cfg.tier_aware) {
        const size_t lim = std::min(n_cand, n_vict);
        for (size_t i = 0; i < lim; ++i) {
            if (!tier_aware_pair_ok(cand[i].u, cand[i].raw_u, vict[i].u, cand[i].on_ram, cand[i].on_peer, cfg)) break;
            swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
        }
        return;
    }
    size_t vi = 0;
    for (size_t ci = 0; ci < n_cand && vi < n_vict; ++ci) {
        // Since cand is descending by score `u` and minimum gain for any tier is 1.5f
        // (SSD raw_u == u requires ssd_min_gain >= 1.5f), no later candidate can beat vict[vi].
        if (cand[ci].u < vict[vi].u + 1.5f) break;
        if (!tier_aware_pair_ok(cand[ci].u, cand[ci].raw_u, vict[vi].u, cand[ci].on_ram, cand[ci].on_peer, cfg))
            continue;
        swaps.push_back({cand[ci].u - vict[vi].u, cand[ci].layer, cand[ci].e, vict[vi].e, vict[vi].layer});
        ++vi;
    }
}

// Whether rank_once (1-hit opportunistic fill) may promote this candidate.
// When cfg.tier_aware is true, only RAM-resident experts qualify (never SSD thrashing on a single hit).
inline bool tier_aware_allow_once(bool on_ram, const AdaptPolicyConfig& cfg) {
    if (!cfg.tier_aware) return true;
    return on_ram;
}

// Apply total cap and per-round SSD promotion cap while preserving priority order and allowing
// RAM/peer swaps behind skipped SSD swaps to fill the remaining budget.
template <class Swap, class IsFastFn>
inline void tier_aware_filter_swaps(std::vector<Swap>& swaps, IsFastFn&& is_ram_or_peer,
                                    size_t total_cap, size_t ssd_cap) {
    if (total_cap == 0) {
        swaps.clear();
        return;
    }
    std::vector<Swap> out;
    out.reserve(std::min(swaps.size(), total_cap));
    size_t ssd_used = 0;
    for (const Swap& s : swaps) {
        if (out.size() >= total_cap) break;
        const bool fast = is_ram_or_peer(s.layer, s.in);
        if (!fast) {
            if (ssd_used >= ssd_cap) continue;
            ++ssd_used;
        }
        out.push_back(s);
    }
    swaps.swap(out);
}

// Prompt-routing usage seeder supporting both legacy (cfg.prompt_seed == false) and P8-4 expanded seeding.
template <class OnPeerFn, class OnRamFn>
inline void seed_usage_with_policy(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                                   const std::vector<int32_t>& host_res, int64_t n_expert,
                                   OnPeerFn&& on_peer, OnRamFn&& on_ram, const AdaptPolicyConfig& cfg) {
    constexpr double kSeedTokens = 64.0;
    constexpr float kSeedPeerWeight = 0.35f;
    const float keep = cfg.prompt_seed ? cfg.prompt_seed_keep : 0.3f;
    const size_t top_k = cfg.prompt_seed ? cfg.prompt_seed_top : 32u;
    const float ram_w = cfg.prompt_seed ? cfg.prompt_seed_ram_weight : 1.0f;

    if (tokens <= 0 || n_expert <= 0 || usage.empty() || hist.size() != usage.size() || host_res.size() != usage.size())
        return;

    std::vector<uint8_t> allow(hist.size(), 1);
    std::vector<std::pair<float, size_t>> rank;
    for (size_t i = 0; i < hist.size(); ++i) {
        if (hist[i] == 0 || host_res[i] >= 0) continue;
        allow[i] = 0;
        const int64_t l = (int64_t) i / n_expert;
        const int64_t e = (int64_t) i % n_expert;
        float w = 1.0f;
        if (on_peer(l, e)) w = kSeedPeerWeight;
        else if (ram_w != 1.0f && on_ram(l, e)) w = ram_w;
        rank.emplace_back((float) hist[i] * w, i);
    }
    const size_t k = std::min(rank.size(), top_k);
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) k, rank.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t j = 0; j < k; ++j) allow[rank[j].second] = 1;
    const float scale = (float) (kSeedTokens / (double) tokens);
    for (size_t i = 0; i < hist.size(); ++i)
        usage[i] = usage[i] * keep + (allow[i] ? scale * (float) hist[i] : 0.0f);
}

// P2: Decide how many top SSD-promotion candidates to exclude from RAM_MID_GROW background planning.
// Explicit `--exp ram_grow_bg_guard_swaps=N` (including 0) keeps exact legacy behavior.
// When omitted under `adapt_tier_aware=1`, automatically guards `min(4096, ssd_swaps_cap * 2)` SSD candidates.
struct RamGrowGuardPlan {
    size_t want = 0;
    bool is_auto = false;
};

inline RamGrowGuardPlan resolve_ram_grow_guard_swaps(bool flag_set, double flag_val, const AdaptPolicyConfig& cfg) {
    if (flag_set) {
        const bool valid = std::isfinite(flag_val) && flag_val >= 1 && flag_val <= 4096 && std::trunc(flag_val) == flag_val;
        const size_t w = valid ? (size_t) flag_val : 0;
        return {w, false};
    }
    if (cfg.tier_aware && cfg.ssd_swaps_cap > 0) {
        const size_t doubled = cfg.ssd_swaps_cap > 2048 ? 4096 : cfg.ssd_swaps_cap * 2;
        return {doubled, true};
    }
    return {0, false};
}

// Explicit budgets count the original ranking, including RAM. Only auto skips RAM.
template <class Swap, class IsOnRamFn>
inline void build_ram_grow_guard_mask(const std::vector<Swap>& swaps, size_t n_layers, size_t n_expert, RamGrowGuardPlan budget,
                                      IsOnRamFn&& is_on_ram, std::vector<uint8_t>& guard, size_t& guarded,
                                      size_t& skipped_ram) {
    const size_t n = n_layers * n_expert;
    const size_t want = budget.want;
    guard.assign(want ? n : 0, 0);
    guarded = 0;
    skipped_ram = 0;
    if (want == 0 || n == 0) return;
    for (const Swap& s : swaps) {
        if (guarded >= want) break;
        if (s.layer < 0 || s.in < 0) continue;
        const size_t layer = (size_t) s.layer;
        const size_t ex = (size_t) s.in;
        if (layer >= n_layers || ex >= n_expert) continue;
        if (budget.is_auto && is_on_ram(s.layer, s.in)) {
            ++skipped_ram;
            continue;
        }
        const size_t i = layer * n_expert + ex;
        if (!guard[i]) {
            guard[i] = 1;
            ++guarded;
        }
    }
}

// Reuse the same ranking. A retry only changes the exclusion mask, never the publication checks.
template <class Attempt>
inline bool plan_with_ram_guard(RamGrowGuardPlan budget, uint64_t width, size_t& retries, Attempt attempt) {
    retries = 0;
    for (;;) {
        size_t guarded = 0;
        uint64_t bytes = 0;
        const bool ok = attempt(budget, guarded, bytes);
        if (!budget.is_auto || !budget.want || !guarded || (ok && bytes >= width / 4)) return ok;
        budget.want /= 2;
        ++retries;
    }
}

}  // namespace basalt::models::qwen4exp::serve
