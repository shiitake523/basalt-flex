// src/models/qwen4exp/serve/adapt_ops.hpp - fail-closed helpers for adaptive tier DMA and rollback.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

enum class AdaptEventPoll { Ready, Pending, Failed };

struct AdaptFailLatch {
    bool failed = false;
    int last_error = 0;   // 0 == cudaSuccess

    bool ok() const { return !failed && last_error == 0; }

    void latch(int err) {
        failed = true;
        if (last_error == 0) last_error = err != 0 ? err : -1;
    }

    bool check_call(int err) {
        if (err != 0) {
            latch(err);
            return false;
        }
        return !failed;
    }

    AdaptEventPoll poll_event(int q, int not_ready_code) {
        if (failed) return AdaptEventPoll::Failed;
        if (q == 0) return AdaptEventPoll::Ready;
        if (q == not_ready_code) return AdaptEventPoll::Pending;
        latch(q);
        return AdaptEventPoll::Failed;
    }
};

// Synchronizes the adaptive stream before returning exchange spare slots.
// If synchronization fails, in-flight D2H DMAs may still target those host buffers,
// so no spare slot is returned to the pool (fail-closed) and false is returned.
template <class Item, class SyncFn, class ReturnFn>
bool rollback_spares_fail_closed(std::vector<Item>& items, SyncFn&& sync_stream, ReturnFn&& return_spare) {
    if (items.empty()) return true;
    const bool synced = sync_stream();
    if (synced) {
        for (const Item& x : items)
            if (x.xchg) return_spare(x.lout, x.off);
    }
    items.clear();
    return synced;
}

// Generic resident spare swap planner/executor with fail-closed rollback on copy/wait/land errors.
// On wait failure, spare buffers are intentionally not returned so an in-flight DMA cannot corrupt reused memory.
template <class Source, class Swap, class CopyBack, class Wait, class LogErr>
bool resident_spare_swaps_checked(Source& src, const std::vector<int32_t>& host_res, int64_t n_expert,
                                  std::vector<Swap>& swaps, CopyBack&& copy_back, Wait&& wait,
                                  std::vector<std::pair<int32_t, int32_t>>& released, LogErr&& log_err) {
    if (!src.complement_ready() || swaps.empty()) return true;
    const size_t rel0 = released.size();
    struct Home { int32_t layer, out; uint64_t off; };
    std::vector<Home> homes;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        uint64_t off = 0;
        uint8_t* dst = src.spare_take(s.layer, off);
        if (dst == nullptr) continue;
        if (!copy_back(s.layer, slot, dst)) {
            log_err("copy_back", s.layer, slot);
            if (wait()) {
                src.spare_return(s.layer, off);
                for (const Home& h : homes) src.spare_return(h.layer, h.off);
            }
            released.resize(rel0);
            return false;
        }
        homes.push_back({s.layer, s.out, off});
        released.emplace_back(s.layer, s.in);
        kept.push_back(s);
    }
    if (!homes.empty()) {
        if (!wait()) {
            log_err("wait", -1, -1);
            // Do not return spares when wait failed: DMA may still be writing into them.
            released.resize(rel0);
            return false;
        }
        for (size_t hi = 0; hi < homes.size(); ++hi) {
            const Home& h = homes[hi];
            if (!src.spare_land(h.layer, h.out, h.off)) {
                log_err("land", h.layer, h.out);
                for (size_t hj = hi; hj < homes.size(); ++hj) src.spare_return(homes[hj].layer, homes[hj].off);
                released.resize(rel0);
                return false;
            }
        }
    }
    swaps.swap(kept);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
