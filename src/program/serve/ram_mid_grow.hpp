#pragma once

#include "basalt/core/ram_grow.hpp"

#include <charconv>
#include <mutex>
#include <string_view>

namespace basalt::program::serve {

struct GrowAsk {
    static constexpr int64_t max_age_ns = 30000000000LL;
    uint64_t ticket{}, request{}, slot{}, delta_mib{};
    int64_t received{};
    bool matches(uint64_t r, uint64_t s) const {
        return ticket && request && slot && basalt::core::grow_width_ok(delta_mib) && request == r && slot == s;
    }
    bool expired(int64_t now, int64_t limit_ns = max_age_ns) const {
        return received <= 0 || now < received || now - received > limit_ns;
    }
};

inline bool parse_grow(std::string_view words, GrowAsk& ask) {
    auto take = [&](uint64_t& v, bool last) {
        const auto* end = words.data() + words.size();
        const auto parsed = std::from_chars(words.data(), end, v);
        if (parsed.ec != std::errc{} || !v) return false;
        if (last) return parsed.ptr == end;
        if (parsed.ptr == end || *parsed.ptr != ' ') return false;
        words.remove_prefix((size_t) (parsed.ptr - words.data()) + 1);
        return true;
    };
    // <ticket> <request_epoch> <slot_epoch> <delta_mib>: the width is explicit, 64, 128 or 256 MiB only
    return take(ask.ticket, false) && take(ask.request, false) && take(ask.slot, false) &&
           take(ask.delta_mib, true) && basalt::core::grow_width_ok(ask.delta_mib);
}

// P8-1 D-1 (--exp ram_mid_grow_spec=1): the window a DFlash2 growth may follow.  spec=0's boundary asks a steady
// one-row window of no drafts; under DFlash2 every window verifies drafts, so it asks a lone slot's drafting window
// that is not the suffix drafter's, not the request's last and not a cold one, after the request's first window.
struct GrowSpecWindow {
    bool spec, solo, drafting, from_sfx, fin, cold;
    int64_t windows;
    bool emitted_ok() const { return spec && windows > 1 && solo && drafting && !from_sfx && !fin && !cold; }
};

// P8-1 D-2: a window's growth mark (BSlot::grow_emitted) in two steps, in the order both batch paths take them: at
// its emit (the tokens went out) spec=0's rule only; at its end (draft_end read the next drafts back, the drafting
// window known) DFlash2's only.  A batch round emits before it drafts (batch_round: slot_window_emit, draft_batch,
// slot_window_end), so a DFlash2 window judged at the emit never drafted yet: D-2 run3's refusal.  The two never both
// hold: with the capability on, spec=0's rule is not asked.
struct GrowMark {
    static bool at_emit(bool spec, bool plain) { return !spec && plain; }
    static bool at_end(const GrowSpecWindow& w, bool emitted, bool line, bool read_back) {
        return w.spec && emitted && line && read_back && w.emitted_ok();
    }
};

// The drafts a round leaves for the next window: none (spec=0's rule), or - DFlash2 only, with drafts or none -
// read back on this round's own window (`window_ok`: slot_window_end set it) and then `settled` (the engine's check:
// the round's drafts were read back on its solo window, its commit landed, its stream is idle without an error).
// `settled` is asked last and only then: it waits for the commit.  (P8-1 D-2: n == 0 no longer passes DFlash2 by
// itself; a window that drafted none still runs the verifier's commit.)
struct GrowDrafts {
    int n;
    bool spec, window_ok;
    template <class Settled> bool host_only(Settled&& settled) const {
        return spec ? window_ok && settled() : n == 0;
    }
};

struct GrowBoundary {
    size_t active, ready;
    bool reading, stopping, pipeline, emitted;
    int64_t produced, limit;
    bool safe() const {
        return active == 1 && ready == 1 && !reading && !stopping && !pipeline &&
               emitted && produced > 0 && produced < limit;
    }
};

class GrowLatch {
    std::mutex mu_;
    GrowAsk ask_{};
    bool cancelled_ = false, committed_ = false;
    std::atomic<bool> pending_{false};
public:
    bool pending() const { return pending_.load(std::memory_order_acquire); }
    bool latch(GrowAsk a) {
        std::lock_guard<std::mutex> lock(mu_);
        if (ask_.ticket) return false;
        ask_ = a;
        cancelled_ = committed_ = false;
        pending_.store(true, std::memory_order_release);
        return true;
    }
    void on_control(std::string_view line) {
        if (line == "STOP" || line == "QUIT" || line.substr(0, 6) == "BSTOP " ||
            line == "EXPERT" || line.substr(0, 7) == "EXPERT ")
            cancel();
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!committed_) cancelled_ = true;
    }
    GrowAsk snapshot(bool& cancelled) {
        std::lock_guard<std::mutex> lock(mu_);
        cancelled = cancelled_;
        return ask_;
    }
    template<class Check, class Publish, class Clock = int64_t (*)()>
    bool commit(uint64_t ticket, Check check, Publish publish,
                bool* expired_out = nullptr,
                Clock clock = basalt::core::grow_time_ns,
                int64_t limit_ns = GrowAsk::max_age_ns) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ticket || ask_.ticket != ticket || cancelled_ || committed_) return false;
        if (ask_.expired(clock(), limit_ns)) {
            if (expired_out) *expired_out = true;
            return false;
        }
        if (!check()) return false;
        publish();
        committed_ = true;
        return true;
    }
    void finish() {
        std::lock_guard<std::mutex> lock(mu_);
        ask_ = {};
        pending_.store(false, std::memory_order_release);
    }
};

}  // namespace basalt::program::serve
