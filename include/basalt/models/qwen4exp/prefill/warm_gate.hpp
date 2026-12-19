// include/basalt/models/qwen4exp/prefill/warm_gate.hpp - when the prompt path may warm a cuBLAS kernel, and what it
// holds while it does (P7-N2-4R-2A).
//
// `Gemm::warm_ple_products` loads the kernel cuBLAS picks for a new row count by running the PLE products once on memory
// of its own.  That memory (W, X, Y and a workspace: about 1 GiB at a 21,760-row sub-batch) and the warm's cuBLAS handle
// were taken beside a running prompt, outside every reserve test, several row counts at once: the free VRAM of an
// --vram-elastic server fell from 1.35 GiB to 0.2 GiB within 0.1 s of a 59.5K-token prompt's start (P7-N2-4R-1).  The
// warm is optional - without it the first launch at that row count loads the kernel itself - so it now runs only when
// what it takes fits above the reserve, one at a time.  This header is the part without CUDA: the sizes, the admission
// test on the free-memory readings, the per-row-count states and the status words; gemm.cu runs the warms on it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill::warm {

constexpr uint64_t kMiB = 1ull << 20;
/// What a warm's own cuBLAS handle, stream and the kernel module its first products load take beside its buffers:
/// counted before the handle exists (the trace measures it: the free memory before and after the handle).  N2-4R-1
/// measured 1,152 MiB gone for a 1,038 MiB buffer.
constexpr uint64_t kHandleEstimate = 128 * kMiB;
/// What stays free above the reserve while a warm holds its memory (the reserve itself is the engine's line for every
/// other allocation and for the apps beside it).
constexpr uint64_t kMargin = 256 * kMiB;
/// The cuBLAS workspace a warm binds (the prompt path's GEMM_WS).
constexpr uint64_t kWorkspace = 32 * kMiB;

/// The memory a warm of the PLE products at `rows` rows takes: W [max(HD, E), E] BF16, X [rows, E] BF16, Y [rows,
/// max(HD, E)] FP32 and the workspace (`buffers`), and its handle (`handle`, the estimate).
struct Need {
    uint64_t buffers = 0, handle = 0;
    uint64_t total() const { return buffers + handle; }
};
inline Need ple_need(int64_t rows, int64_t E, int64_t HD) {
    Need n;
    if (rows <= 0 || E <= 0 || HD <= 0) return n;
    const uint64_t wide = (uint64_t) std::max(HD, E);
    n.buffers = wide * (uint64_t) E * 2 + (uint64_t) rows * (uint64_t) E * 2 + (uint64_t) rows * wide * 4 + kWorkspace;
    n.handle = kHandleEstimate;
    return n;
}

/// The row counts a prompt's PLE products run at: per chunk its sub-batches of at most `sb_max` rows, the full one and
/// the chunk's shorter rest; each count once, in the order met.
inline std::vector<int64_t> sub_batch_rows(const std::vector<int64_t>& chunk_lens, int64_t sb_max) {
    std::vector<int64_t> out;
    if (sb_max <= 0) return out;
    for (const int64_t cl : chunk_lens) {
        if (cl <= 0) continue;
        const int64_t sb = std::min(cl, sb_max);
        for (const int64_t r : {sb, cl % sb})
            if (r > 0 && std::find(out.begin(), out.end(), r) == out.end()) out.push_back(r);
    }
    return out;
}

/// The free-memory readings a decision rests on.  Under a paging (WDDM) driver cudaMemGetInfo is a per-process budget
/// that can overreport when other processes hold VRAM, so NVML's reading of the card is required there too; both count,
/// the smaller wins.
struct Reading {
    bool cuda_ok = false;
    uint64_t cuda_free = 0;
    bool nvml_ok = false;
    uint64_t nvml_free = 0;
    bool nvml_required = false;
};

enum class Why { admit, no_cuda_reading, no_nvml_reading, short_of_room };
inline const char* why_name(Why w) {
    switch (w) {
    case Why::admit: return "admit";
    case Why::no_cuda_reading: return "no_cuda_reading";
    case Why::no_nvml_reading: return "no_nvml_reading";
    case Why::short_of_room: return "short_of_room";
    }
    return "?";
}

/// The free memory a decision may count on: the smaller of the readings that count, 0 when one of them is missing (no
/// CUDA reading, or no NVML reading where one is required) - the same rule admit() decides by.
inline uint64_t usable_of(const Reading& r) {
    if (!r.cuda_ok || (r.nvml_required && !r.nvml_ok)) return 0;
    return r.nvml_ok ? std::min(r.cuda_free, r.nvml_free) : r.cuda_free;
}

struct Decision {
    bool admit = false;
    Why why = Why::short_of_room;
    uint64_t usable = 0;   // the smaller of the readings that count (0 when one is missing)
    uint64_t need = 0, others = 0, floor = 0;
};

/// A warm of `need` bytes may start when the usable free memory holds it, the other transient memory already out
/// (`others`, held but not yet in the readings' past) and the floor (the reserve and the margin) together.  Fails
/// closed: no CUDA reading, or no NVML reading where one is required, admits nothing.
inline Decision admit(const Reading& r, uint64_t need, uint64_t others, uint64_t floor) {
    Decision d;
    d.need = need;
    d.others = others;
    d.floor = floor;
    if (!r.cuda_ok) { d.why = Why::no_cuda_reading; return d; }
    if (r.nvml_required && !r.nvml_ok) { d.why = Why::no_nvml_reading; return d; }
    d.usable = usable_of(r);
    const uint64_t want = need + others + floor;
    d.admit = want >= need && d.usable >= want;   // (want < need: an overflow, refused)
    d.why = d.admit ? Why::admit : Why::short_of_room;
    return d;
}

/// The floor a warm leaves free: the reserve the engine keeps (the larger of the one it started with and the one the
/// last VRAM change set) and the margin.
inline uint64_t floor_bytes(int64_t start_reserve_mib, int64_t live_reserve_mib) {
    const int64_t r = std::max<int64_t>(0, std::max(start_reserve_mib, live_reserve_mib));
    return (uint64_t) r * kMiB + kMargin;
}

enum class State { none, queued, running, done, skipped, failed, aborted };
inline const char* state_name(State s) {
    switch (s) {
    case State::none: return "none";
    case State::queued: return "queued";
    case State::running: return "running";
    case State::done: return "done";
    case State::skipped: return "skipped";
    case State::failed: return "failed";
    case State::aborted: return "aborted";
    }
    return "?";
}

/// One state per (device, row count) for the process.  A count is warmed once; a failed or aborted warm is not tried
/// again; a skipped one (no room) is tried again only when the usable free memory has grown by `improve` since it was
/// skipped - not at every prompt.  Not thread-safe: the caller holds its lock.
class Table {
public:
    /// A prompt meets `rows`: true when a warm is to be queued for it now (it is then `queued`).
    bool plan(int dev, int64_t rows, uint64_t usable_now, uint64_t improve = kMargin) {
        E& e = m_[{dev, rows}];
        if (e.s == State::none || (e.s == State::skipped && usable_now >= e.usable_at + improve)) {
            e.s = State::queued;
            return true;
        }
        return false;
    }
    void set(int dev, int64_t rows, State s, uint64_t usable_at = 0) {
        E& e = m_[{dev, rows}];
        e.s = s;
        if (s == State::skipped) e.usable_at = usable_at;
    }
    State get(int dev, int64_t rows) const {
        const auto it = m_.find({dev, rows});
        return it == m_.end() ? State::none : it->second.s;
    }
    /// The queued warms that never started go back to `none` (a drain cancels them; a later prompt plans them again).
    int cancel_queued() {
        int n = 0;
        for (auto& [k, e] : m_)
            if (e.s == State::queued) { e.s = State::none; ++n; }
        return n;
    }
    struct Counts { int queued = 0, running = 0, done = 0, skipped = 0, failed = 0, aborted = 0; };
    Counts counts() const {
        Counts c;
        for (const auto& [k, e] : m_) {
            switch (e.s) {
            case State::queued: ++c.queued; break;
            case State::running: ++c.running; break;
            case State::done: ++c.done; break;
            case State::skipped: ++c.skipped; break;
            case State::failed: ++c.failed; break;
            case State::aborted: ++c.aborted; break;
            default: break;
            }
        }
        return c;
    }

private:
    struct E { State s = State::none; uint64_t usable_at = 0; };
    std::map<std::pair<int, int64_t>, E> m_;
};

/// How a warm's release went (P7-N2-4R-2A S3): the stream's last synchronization, the buffers' cudaFree, the handle's
/// cublasDestroy, the stream's destruction.  A part that was never made counts as released.
struct Release {
    bool sync_ok = true, free_ok = true, handle_ok = true, stream_ok = true;
    bool clean() const { return sync_ok && free_ok && handle_ok && stream_ok; }
};
/// What a release left held: the buffers when their cudaFree failed, the handle's estimate when its destruction failed.
/// Such memory is not counted as back: it stays in the in-flight figure, and the process runs no more warms.
inline uint64_t unreleased_bytes(const Release& r, bool had_buffers, uint64_t buffers, bool had_handle) {
    return (had_buffers && !r.free_ok ? buffers : 0) + (had_handle && !r.handle_ok ? kHandleEstimate : 0);
}

/// CUDA errors after which the process's context cannot be used again: those CUDA 13's driver_types.h documents as
/// leaving "the process in an inconsistent state" that must be "terminated and relaunched" (226, 700, 702, 710,
/// 714-719, 721, 810, 911), with the uncorrectable ECC and NVLink errors (214, 220) and a destroyed context (709).
/// gemm.cu checks the numbers against cudaError_t when it compiles.  A warm that meets one stops the warms and the
/// engine (Gemm::exit_if_ple_warm_fatal) - unlike a skip or an abort for want of room, which stop nothing.
inline constexpr int kFatalCuda[] = {214, 220, 226, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911};
inline bool fatal_cuda(int code) {
    for (const int c : kFatalCuda)
        if (c == code) return true;
    return false;
}

/// No more warms in the process: after a failed release (memory left held, or a synchronization or a stream that did
/// not end cleanly) or a fatal CUDA error.
inline bool warms_disabled(int release_failed, uint64_t unreleased, int fatal_code) {
    return release_failed > 0 || unreleased > 0 || fatal_code != 0;
}

/// Test-only fault points (Gemm::set_ple_warm_fault): the step that reports a failure instead of running (`fatal`:
/// the products' synchronization reports cudaErrorIllegalAddress - nothing is launched out of bounds).  `none`
/// outside the tests.
enum class Fault { none, set_device, setup, first_gemm, free, stream_destroy, fatal };

/// The prompt path's transient memory as /v1/status shows it (INFO pf_* words), three kinds apart:
///   required  the prompt's buffers: `buffers` bytes laid out, in lent cache slots (`loaned`: no new memory) or in
///             `own` bytes of memory of its own, which the engine allocates only above its reserve and its headroom
///   optional  the warms: `floor` is what they leave free (they never take the card below it), `planned` the largest
///             one the last prompt planned, `max_admitted` the largest ever started
///   inflight  what a running warm holds now, and what a failed release left held (`unreleased`, also apart, with
///             `release_failed` the warms whose release failed: after one the process runs no more warms)
struct Snapshot {
    uint64_t buffers = 0, own = 0;
    bool loaned = false;
    uint64_t floor = 0, planned = 0, inflight = 0, max_admitted = 0, unreleased = 0;
    int release_failed = 0, fatal = 0;   // fatal: the fatal CUDA error's number (0: none)
    Table::Counts counts;
};
inline std::string info_words(const Snapshot& s) {
    char b[640];
    const auto mib = [](uint64_t x) { return (long long) ((x + kMiB - 1) / kMiB); };
    std::snprintf(b, sizeof b,
                  "pf_buffers_mib=%lld pf_loaned=%d pf_own_mib=%lld pf_required_new_mib=%lld pf_warm_floor_mib=%lld "
                  "pf_warm_handle_est_mib=%lld pf_warm_planned_mib=%lld pf_warm_inflight_mib=%lld "
                  "pf_warm_max_admitted_mib=%lld pf_warm_queued=%d pf_warm_running=%d pf_warm_done=%d pf_warm_skipped=%d "
                  "pf_warm_failed=%d pf_warm_aborted=%d pf_warm_unreleased_mib=%lld pf_warm_release_failed=%d "
                  "pf_warm_fatal=%d",
                  mib(s.buffers), s.loaned ? 1 : 0, mib(s.own), mib(s.loaned ? 0 : s.own), mib(s.floor),
                  mib(kHandleEstimate), mib(s.planned), mib(s.inflight), mib(s.max_admitted), s.counts.queued,
                  s.counts.running, s.counts.done, s.counts.skipped, s.counts.failed, s.counts.aborted, mib(s.unreleased), s.release_failed, s.fatal);
    return b;
}

}  // namespace basalt::prefill::warm
