// src/program/serve/phase_sampling.hpp - phase-aware sampling state and window-boundary truncation (P8-3).
//
// Keeps thinking-phase and answer-phase SamplerParams per request / batch slot and enforces exact boundary
// semantics across speculative (DFlash2) windows and grammar masks:
//   * When disabled (think_end_id < 0), every hook is a zero-cost no-op.
//   * While in_thinking == true, sampling uses thinking_sp.
//   * If an accepted window contains think_end_id at row k (in [e0..a]), uncommitted draft rows k+1..a drawn
//     under thinking_sp are truncated BEFORE grammar scanning and BEFORE KV/GDN/DFlash2 commit, so the grammar
//     automaton and device state advance only through </think>.
//   * Once </think> is committed, in_thinking transitions to false and the next window runs under answer_sp.
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::program::serve {

struct RawSamplingFields {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;
    float tfs = 0.0f;
    float typical = 0.0f;
    float top_a = 0.0f;
    float xtc_prob = 0.0f;
    float xtc_thresh = 0.1f;
    float dyna_low = 0.0f;
    float dyna_high = 0.0f;
    float dyna_exp = 1.0f;
    float smooth_factor = 0.0f;
    float smooth_curve = 1.0f;
};

inline const char* validate_sampling_fields(const RawSamplingFields& f, int penalty_window_cap, bool more_samplers) {
    if (!std::isfinite(f.temperature) || f.temperature < 0.0f) return "temperature: a number >= 0";
    if (!(f.top_p > 0.0f && f.top_p <= 1.0f)) return "top_p: 0 < top_p <= 1";
    if (f.top_k < -1) return "top_k: an integer >= 0 (0 or -1 = off)";
    if (!(f.min_p >= 0.0f && f.min_p <= 1.0f)) return "min_p: 0 <= min_p <= 1";
    if (f.penalty_last_n < 0 || f.penalty_last_n > penalty_window_cap)
        return "penalty_last_n: 0 to the engine's penalty window (4096)";
    if (!std::isfinite(f.penalty_repeat) || f.penalty_repeat <= 0.0f) return "penalty_repeat: a number > 0";
    if (!std::isfinite(f.penalty_freq) || !std::isfinite(f.penalty_present))
        return "penalty_freq, penalty_present: numbers";
    if (!std::isfinite(f.tfs) || f.tfs < 0.0f || f.tfs > 1.0f) return "tfs: 0 <= tfs <= 1 (0 or 1 = off)";
    if (!std::isfinite(f.typical) || f.typical < 0.0f || f.typical > 1.0f)
        return "typ: 0 <= typical <= 1 (0 or 1 = off)";
    if (!std::isfinite(f.top_a) || f.top_a < 0.0f || f.top_a > 1.0f) return "top_a: 0 <= top_a <= 1";
    if (!std::isfinite(f.xtc_prob) || f.xtc_prob < 0.0f || f.xtc_prob > 1.0f)
        return "xtc_p: 0 <= xtc_p <= 1";
    if (!std::isfinite(f.xtc_thresh) || f.xtc_thresh < 0.0f || f.xtc_thresh > 0.5f)
        return "xtc_t: 0 <= xtc_t <= 0.5";
    if (!std::isfinite(f.dyna_low) || !std::isfinite(f.dyna_high) || f.dyna_low < 0.0f || f.dyna_high < 0.0f)
        return "dyna_lo, dyna_hi: numbers >= 0";
    if (!std::isfinite(f.dyna_exp) || f.dyna_exp < 0.0f) return "dyna_exp: a number >= 0";
    if (!std::isfinite(f.smooth_factor) || f.smooth_factor < 0.0f) return "sm_f: a number >= 0";
    if (!std::isfinite(f.smooth_curve)) return "sm_c: a number";
    const bool any_list_filter =
        (f.tfs > 0.0f && f.tfs < 1.0f) || (f.typical > 0.0f && f.typical < 1.0f) ||
        f.top_a > 0.0f || f.xtc_prob > 0.0f;
    const bool any_temp_mod = (f.dyna_low != f.dyna_high) || f.smooth_factor > 0.0f;
    if (!more_samplers && (any_list_filter || any_temp_mod))
        return "tfs, typ, top_a, xtc_p, dyna_*, sm_f: start the engine with --more-samplers on";
    if (any_list_filter && (f.top_k <= 0 || f.top_k > basalt::kernels::kSamplerNarrowMax))
        return "tfs, typ, top_a, xtc_p: the list filters need top_k 1..64";
    if (any_temp_mod && (f.top_k <= 0 || f.top_k > basalt::kernels::kSamplerNarrowMax))
        return "dyna_lo/dyna_hi, sm_f: the dynamic temperature needs top_k 1..64";
    return nullptr;
}

inline basalt::kernels::SamplerParams build_sampler_params(const RawSamplingFields& f, uint64_t seed, bool draw_drafts) {
    basalt::kernels::SamplerParams sp;
    sp.greedy = f.temperature <= 0.0f;
    sp.temperature = f.temperature;
    sp.top_p = f.top_p;
    sp.top_k = f.top_k;
    sp.seed = seed;
    sp.draw_drafts = draw_drafts;
    sp.min_p = f.min_p;
    sp.penalty_last_n = f.penalty_last_n;
    sp.penalty_repeat = f.penalty_repeat;
    sp.penalty_freq = f.penalty_freq;
    sp.penalty_present = f.penalty_present;
    sp.tfs_z = f.tfs;
    sp.typical_p = f.typical;
    sp.top_a = f.top_a;
    sp.xtc_prob = f.xtc_prob;
    sp.xtc_thresh = f.xtc_thresh;
    sp.dyna_low = f.dyna_low;
    sp.dyna_high = f.dyna_high;
    sp.dyna_exp = f.dyna_exp;
    sp.smooth_factor = f.smooth_factor;
    sp.smooth_curve = f.smooth_curve;
    sp.counter = 0;
    return sp;
}

struct PhaseSamplingState {
    bool enabled = false;
    int32_t think_end_id = -1;
    bool in_thinking = false;
    bool switched = false;
    int64_t switch_token_index = -1;
    int64_t truncated_drafts = 0;
    basalt::kernels::SamplerParams thinking_sp{};
    basalt::kernels::SamplerParams answer_sp{};

    const basalt::kernels::SamplerParams& active() const {
        return (enabled && !in_thinking) ? answer_sp : thinking_sp;
    }

    int active_penalty_last_n() const {
        const basalt::kernels::SamplerParams& sp = active();
        const bool any_pen =
            (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        return (any_pen && sp.penalty_last_n > 0) ? sp.penalty_last_n : 0;
    }

    static bool sp_needs_wide(const basalt::kernels::SamplerParams& sp, int n_vocab) {
        return !sp.greedy && sp.temperature > 0.0f &&
               basalt::kernels::sampler_list_len(sp.top_k, n_vocab) > basalt::kernels::kSamplerNarrowMax;
    }

    bool needs_wide_sampler(int n_vocab) const {
        if (sp_needs_wide(active(), n_vocab)) return true;
        if (enabled && in_thinking && sp_needs_wide(answer_sp, n_vocab)) return true;
        return false;
    }

    // Truncate accepted rows [from..a] at the first think_end_id BEFORE grammar scanning so the grammar
    // automaton never advances past </think> on uncommitted tokens drawn under thinking_sp.
    // Returns the number of rows discarded from `a`.
    int clip_before_grammar(const int32_t* out, int from, int& a) const {
        if (!enabled || !in_thinking || out == nullptr || a < from) return 0;
        for (int k = from; k <= a; ++k) {
            if (out[k] == think_end_id) {
                const int discarded = a - k;
                a = k;
                return discarded;
            }
        }
        return 0;
    }

    bool is_boundary_token(int32_t tok) const {
        return enabled && in_thinking && tok == think_end_id;
    }

    // Commit-time transition check over the final emitted slice [e0..emit_last] (after grammar scan/redraw
    // and bounded by max_new/EOS). Transitions in_thinking -> false once think_end_id is confirmed.
    // Returns true if the phase switched on this window.
    bool commit_window(const int32_t* out, int e0, int emit_last, int64_t produced_so_far, int discarded_this_window) {
        if (!enabled || !in_thinking || out == nullptr || emit_last < e0) return false;
        for (int k = e0; k <= emit_last; ++k) {
            if (out[k] == think_end_id) {
                in_thinking = false;
                switched = true;
                switch_token_index = produced_so_far + (k - e0);
                truncated_drafts += discarded_this_window;
                return true;
            }
        }
        return false;
    }
};

}  // namespace basalt::program::serve
