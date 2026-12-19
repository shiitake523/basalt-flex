#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <functional>

namespace basalt::core {

inline int64_t grow_time_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

using GrowCommit = std::function<bool(const std::function<void()>&)>;

// The only widths a manual decode growth takes (MiB). Anything else is refused before it reaches the engine.
inline bool grow_width_ok(uint64_t mib) { return mib == 64 || mib == 128 || mib == 256; }

constexpr uint64_t kGrowMiB = 1ull << 20;
constexpr uint64_t kGrowUnit = 2ull << 20;                          // the dynamic region's allocation unit
constexpr uint64_t kGrowLoaderBound = 256 * kGrowMiB + 128 * 1024;  // 8 workers x 2 slots x (16 MiB + 8 KiB)
constexpr uint64_t kGrowMargin = 64 * kGrowMiB;                     // file cache and metadata kept free on top

// What one growth of `width` bytes holds while it runs, besides what it already took: its allocation (the width
// rounded up to 2 MiB), the driver's page tracking for it (1/36, the supervisor's figure), the loader's raw staging
// bound and a fixed margin; rounded up to a MiB. 64 MiB: 386 MiB, 128 MiB: 452 MiB, 256 MiB: 584 MiB.
inline uint64_t grow_reserve_bytes(uint64_t width) {
    const uint64_t alloc = (width + kGrowUnit - 1) / kGrowUnit * kGrowUnit;
    const uint64_t raw = alloc + (alloc + 35) / 36 + kGrowLoaderBound + kGrowMargin;
    return (raw + kGrowMiB - 1) / kGrowMiB * kGrowMiB;
}

struct GrowSample {
    int64_t nvml_at{}, ram_at{}, commit_at{}, dxgi_at{};
    uint64_t nvml{}, ram{}, commit{}, limit{}, dxgi{};
    int64_t decided_at{};   ///< the time the admission decision read these values (allows())
    bool fresh(int64_t now) const {
        auto recent = [now](int64_t at) { return at > 0 && at <= now && now - at <= 100000000; };
        return recent(nvml_at) && recent(ram_at) && recent(commit_at) && recent(dxgi_at);
    }
    /// `width`: the growth's size in bytes (its reserve and its DXGI need follow from it).
    bool allows(int64_t now, bool allocating, bool registered, uint64_t width = 64ull << 20) const {
        constexpr uint64_t mib = 1ull << 20;
        // The read pool is gone before registration. Do not charge already consumed pages twice.
        const uint64_t reserve = allocating ? grow_reserve_bytes(width) : 0;
        const uint64_t alloc = (width + kGrowUnit - 1) / kGrowUnit * kGrowUnit;
        const uint64_t guard = limit / 25 > 1536 * mib ? limit / 25 : 1536 * mib;
        return fresh(now) && limit && commit <= limit && nvml >= 1024 * mib &&
               ram >= 6144 * mib + reserve && commit >= guard + 4096 * mib + reserve &&
               dxgi >= (registered ? 256 * mib : alloc + 256 * mib);
    }
};

// A failed synchronization leaves the lifetime of every DMA target unknown.
// No stack unwinding, process exit handlers, or subsequent dispatch is safe.
struct GrowFault {
    std::atomic<bool> latched{false};
    void require(bool ok, const char* stage, int code = 0) {
        if (ok) return;
        std::fprintf(stderr, "RAM_GROW_FAULT stage=%s code=%d\n", stage, code);
        std::fflush(stderr);
        retire();
    }
    [[noreturn]] void retire() {
        latched.store(true, std::memory_order_release);
        std::_Exit(86);
    }
};

}  // namespace basalt::core
