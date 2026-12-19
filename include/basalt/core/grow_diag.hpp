#pragma once
// P8-1 A-6 diagnostics for a manual decode growth (--exp ram_grow_diag=1, off by default).  Counts the routed
// entries of the experts a growth placed, and whether the address each one was served from lies inside the region
// that growth published.  Kept apart from the performance runs: nothing here is read when `on` is false.

#include "basalt/core/expert_source.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// CRC-32 (IEEE 802.3, reflected 0xEDB88320), the value zlib.crc32 gives, so a harness checks it independently.
inline uint32_t grow_crc32(const uint8_t* p, size_t n, uint32_t crc = 0) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

/// P8-1 B-2: the range of a region being prepared in the background (allocated, maybe registered, not published).
/// The worker stores it (mode A) or the engine does; the dispatch reads it.  Stores and loads are atomic: the end is
/// written last and read first, so a reader that sees an end sees its start.  `hits` counts routed entries served
/// from inside it (0 is the contract: nothing reads an unpublished region); `checked` the entries looked at.
struct UnpubRange {
    std::atomic<uintptr_t> h0{0}, h1{0}, d0{0}, d1{0};
    std::atomic<uint64_t> hits{0}, checked{0};
    void set_host(uintptr_t a, uintptr_t b) {
        h1.store(0, std::memory_order_release);
        h0.store(a, std::memory_order_release);
        h1.store(b, std::memory_order_release);
    }
    void set_device(uintptr_t a, uintptr_t b) {
        d1.store(0, std::memory_order_release);
        d0.store(a, std::memory_order_release);
        d1.store(b, std::memory_order_release);
    }
    void clear() {
        h1.store(0, std::memory_order_release);
        d1.store(0, std::memory_order_release);
        h0.store(0, std::memory_order_release);
        d0.store(0, std::memory_order_release);
    }
    bool active() const {
        return h1.load(std::memory_order_acquire) != 0 || d1.load(std::memory_order_acquire) != 0;
    }
    bool inside(uintptr_t p, bool device) const {
        const uintptr_t e = (device ? d1 : h1).load(std::memory_order_acquire);
        const uintptr_t s = (device ? d0 : h0).load(std::memory_order_acquire);
        return e != 0 && p >= s && p < e;
    }
    void reset_counts() {
        hits.store(0, std::memory_order_relaxed);
        checked.store(0, std::memory_order_relaxed);
    }
};

/// Every (layer, expert) whose RAM place or device alias lies inside [h0, h1) / [d0, d1): the places that point into
/// a range.  0 for an unpublished region (a full scan, diagnostics only).
inline int64_t grow_diag_places_in(const ExpertSource& src, int64_t layers, int64_t experts, uintptr_t h0,
                                   uintptr_t h1, uintptr_t d0, uintptr_t d1) {
    int64_t n = 0;
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e) {
            const uintptr_t h = (uintptr_t) src.resident_blob(l, e);
            const uintptr_t d = (uintptr_t) src.device_alias(l, e);
            if ((h1 && h >= h0 && h < h1) || (d1 && d >= d0 && d < d1)) ++n;
        }
    return n;
}

struct GrowDiag {
    struct Range {
        uintptr_t host0 = 0, host1 = 0, dev0 = 0, dev1 = 0;
        uint64_t ticket = 0;
        bool live = true;
    };
    bool on = false;
    int64_t n_expert = 0;
    UnpubRange unpub;                 ///< B-2: the region being prepared now (none: inactive)
    std::vector<uint8_t> tracked;     ///< per (layer, expert): placed by a diagnosed growth
    std::vector<int32_t> range_of;    ///< per (layer, expert): the index of its range (-1: none)
    std::vector<Range> ranges;
    // per (layer, expert), cumulative since the diagnostics started: routed entries and the tier that served them
    std::vector<uint64_t> routed, vram, bus, cpu, bus_region, cpu_region, stale;

    void start(int64_t layers, int64_t experts) {
        if (on) return;
        const size_t n = (size_t) (layers * experts);
        n_expert = experts;
        tracked.assign(n, 0);
        range_of.assign(n, -1);
        for (auto* v : {&routed, &vram, &bus, &cpu, &bus_region, &cpu_region, &stale}) v->assign(n, 0);
        on = true;
    }
    int find(uintptr_t p, bool device) const {
        for (size_t r = 0; r < ranges.size(); ++r) {
            const Range& g = ranges[r];
            if (device ? (p >= g.dev0 && p < g.dev1) : (p >= g.host0 && p < g.host1)) return (int) r;
        }
        return -1;
    }
    /// One layer's routed entries and their final tiers (-1 CPU, 0 VRAM cache, 1 PCIe through the alias, 2 peer).
    void count(int64_t layer, const int32_t* ids, const int32_t* kind, int64_t n, const ExpertSource* src) {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) continue;
            const size_t idx = (size_t) layer * (size_t) n_expert + (size_t) e;
            if (idx >= routed.size()) continue;
            ++routed[idx];
            if (kind[i] == 0) ++vram[idx];
            else if (kind[i] == 1) ++bus[idx];
            else if (kind[i] < 0) ++cpu[idx];
            if (src == nullptr || kind[i] == 0 || kind[i] == 2) continue;
            const bool watch = unpub.active();
            if (!tracked[idx] && !watch) continue;
            const bool device = kind[i] == 1;
            const uintptr_t p = device ? (uintptr_t) src->device_alias(layer, e) : (uintptr_t) src->resident_blob(layer, e);
            if (watch) {
                unpub.checked.fetch_add(1, std::memory_order_relaxed);
                if (p && unpub.inside(p, device)) unpub.hits.fetch_add(1, std::memory_order_relaxed);
            }
            if (!tracked[idx]) continue;
            const int r = p ? find(p, device) : -1;
            if (r < 0) continue;
            if (!ranges[(size_t) r].live) ++stale[idx];
            else if (device) ++bus_region[idx];
            else ++cpu_region[idx];
        }
    }
};

/// The process's one instance (the dispatch and the engine share it; a single command thread uses it).
inline GrowDiag& grow_diag() {
    static GrowDiag d;
    return d;
}

}  // namespace basalt::core
