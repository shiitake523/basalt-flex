#pragma once
// P8-1 B-1: the background preparation of one decode growth (off by default: --exp ram_grow_bg=1 or 2).
//
// One growth's region is allocated, read and (mode A) registered on a worker thread of its own while decode goes
// on; a later safe boundary publishes it (FileExpertSource::grow_publish).  The worker never touches the live
// placement: it owns a region no lookup holds, and gives it to the engine thread only after it has stopped
// (join).  No read is ever in flight on a region the engine frees.
//
// Threads (P8-1 B-2): what the worker writes (the region, its timings, its pace, its reason) is read only after
// join() (result() / region() return nothing before).  While it runs, the engine sees the atomic state and the
// ledgers (a mutex), nothing else.

#include "basalt/core/expert_source.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// One preparation's ledger of one resource: `reserved == consumed + unconsumed + quarantined + returned +
/// transferred` at every point.  `reserved` is fixed when it opens; amounts only move between the parts:
///   unconsumed -> consumed      an allocation or a registration, when it happened
///   consumed   -> returned      an unregistration or a free that succeeded
///   consumed   -> quarantined   a give-back that failed (held until the process retires)
///   consumed   -> transferred   the publication: the region is the live placement's from then on (ledger 2)
///   unconsumed -> returned      the end of the preparation (close)
/// A preparation that is not published never transfers, so for it the four-part form holds as written in B-1.  A
/// closed ledger has nothing consumed or unconsumed left.  Every move refuses (false) what it cannot do; it never
/// clamps.
struct PrepLedger {
    uint64_t reserved = 0, consumed = 0, unconsumed = 0, quarantined = 0, returned = 0, transferred = 0;
    bool opened = false, closed = false;
    bool balanced() const {
        return consumed + unconsumed + quarantined + returned + transferred == reserved &&
               (!closed || (unconsumed == 0 && consumed == 0));
    }
    bool open(uint64_t r) {
        if (opened) return false;
        opened = true;
        reserved = unconsumed = r;
        return true;
    }
    bool consume(uint64_t n) {
        if (!opened || closed || n > unconsumed) return false;
        unconsumed -= n;
        consumed += n;
        return true;
    }
    bool give_back(uint64_t n) {
        if (!opened || n > consumed) return false;
        consumed -= n;
        returned += n;
        return true;
    }
    bool quarantine(uint64_t n) {
        if (!opened || n > consumed) return false;
        consumed -= n;
        quarantined += n;
        return true;
    }
    bool transfer() {
        if (!opened || closed) return false;
        transferred += consumed;
        consumed = 0;
        return true;
    }
    /// The end of the preparation: what was never consumed is returned.  Refused while anything is still consumed
    /// (a region not given back, not quarantined and not published).
    bool close() {
        if (!opened || closed || consumed != 0) return false;
        returned += unconsumed;
        unconsumed = 0;
        closed = true;
        return true;
    }
};

/// The three ledgers of one preparation (RAM, commit, DXGI), safe to read from any thread while the worker moves
/// them.  The allocation takes RAM and commit together (one move under the lock), the registration takes DXGI.
/// A move that fails marks them broken (sticky): the engine treats that as a fault (fail closed).
class PrepLedgers {
public:
    struct Snapshot {
        PrepLedger ram, commit, dxgi;
        bool broken = false;
        bool balanced() const { return !broken && ram.balanced() && commit.balanced() && dxgi.balanced(); }
    };
    bool open(uint64_t ram, uint64_t commit, uint64_t dxgi);
    bool take_alloc(uint64_t n);
    bool take_register(uint64_t n);
    bool give_back_alloc(uint64_t n);
    bool quarantine_alloc(uint64_t n);
    bool give_back_register(uint64_t n);
    bool quarantine_register(uint64_t n);
    bool transfer();
    bool close();
    Snapshot snapshot() const;
    bool broken() const;
    /// Tests: the next move fails as if the books disagreed.
    void break_next_for_test() { std::lock_guard<std::mutex> l(m_); fail_next_ = true; }

private:
    bool done(bool ok);
    mutable std::mutex m_;
    PrepLedger ram_, commit_, dxgi_;
    bool broken_ = false, fail_next_ = false;
};

/// The read's pace: a pause after every `chunk` bytes read (B-0a: sleep_for(gap_us)), then, on top, a bandwidth
/// cap on the elapsed time (the bytes read so far cannot be ahead of `cap_bps`).  The cap holds the rate when the
/// timer resolution is raised and the 2 ms sleep no longer stretches to ~10 ms (BASALT_P8_1_STAGE_B_PLAN_JA.md §5.1).
/// The cap's wait ends at once on a cancellation (B-2); the gap's sleep is the B-0a one, as selected.
struct PaceParams {
    uint64_t chunk = 16ull << 20;
    uint32_t gap_us = 2000;
    uint64_t cap_bps = 1ull << 30;   ///< 0: no cap
};

struct PaceStats {
    uint64_t bytes = 0, items = 0, direct = 0, bounced = 0, pieces = 0, chunks = 0;
    int64_t io_ns = 0, sleep_ns = 0, cap_ns = 0, wall_ns = 0;
    int64_t chunk_io_max_ns = 0, sleep_min_ns = 0, sleep_max_ns = 0, interval_max_ns = 0;
};

/// What one preparation reads: each item `bytes` at file offset `file` into the region at `at`.
struct PrepItem {
    uint64_t file = 0, bytes = 0, at = 0;
};

enum class PrepState : int { Idle, Running, Ready, Failed, Cancelled, Fatal };
const char* prep_state_name(PrepState s);

struct PrepJob {
    std::string path;               ///< the model file (opened unbuffered by the worker; never a buffered fallback)
    std::vector<PrepItem> items;
    uint64_t region_bytes = 0;      ///< the region's size (its allocation is this rounded up to 2 MiB)
    bool register_here = false;     ///< mode A: the worker registers the region and takes its device alias
    int device = -1;                ///< the CUDA device the worker selects first of all (-1: none, tests)
    PaceParams pace;
    /// The ledgers' reservations (opened by start): RAM and commit (the width's reserve), DXGI (the allocation)
    uint64_t reserve_ram = 0, reserve_commit = 0, reserve_dxgi = 0;
    /// Mode A, on the worker right before the registration (after the device is selected): a fresh admission
    /// sample (false: no registration)
    std::function<bool()> admit_register;
    /// Called with the region's host range once allocated and its device range once aliased (the worker in mode
    /// A, the engine in mode B): the diagnostics' unpublished range.  Thread-safe stores only.
    std::function<void(const detail::HomeRegion&)> on_region;
    /// Tests only: replaces the file read of one piece (false: the read failed); may throw (a fault)
    std::function<bool(uint8_t* dst, uint64_t off, uint64_t n)> read_hook;
    /// Tests only: called after each piece (a slow drive, a cancellation at a known point)
    std::function<void(uint64_t piece)> after_piece;
};

/// What the worker did: valid once it has been joined.
struct PrepResult {
    std::string reason;
    PaceStats pace;
    int64_t alloc_ns = 0, read_ns = 0, admit_ns = 0, register_ns = 0, alias_ns = 0, ready_ns = 0;
    int64_t read_begin_ns = 0, read_end_ns = 0, device_ns = 0;
    /// F-2 timing (steady clock, absolute): the worker's first instruction, the region's allocation and the file's
    /// open as they began (0: not reached)
    int64_t worker_first_ns = 0, alloc_begin_ns = 0, open_begin_ns = 0;
    bool registered_here = false;
};

/// F-2: what the engine thread saw around the worker thread's construction in GrowPrep::start (light readings only:
/// the steady clock, the process's page-fault count and working set, the thread's CPU times; no page walk).
/// faults are the whole process's (every thread's); kernel/user are the engine thread's own, -1 where unknown.
struct PrepStartProbe {
    int64_t thread_begin_ns = 0, thread_end_ns = 0;
    unsigned long long faults_before = 0, faults_after = 0;
    unsigned long long ws_mib_before = 0, ws_mib_after = 0, avail_mib_before = 0, avail_mib_after = 0;
    int64_t kernel_ns_before = -1, kernel_ns_after = -1, user_ns_before = -1, user_ns_after = -1;
};

/// What GrowPrep::release() did.  Refused*: nothing was done and the region was not read at all (before join it is
/// the worker's; a Fatal preparation's is never given back here).  Stranded*: a CUDA failure left it held (the
/// caller latches the fault).
enum class PrepRelease : uint8_t { Released, RefusedNotJoined, RefusedFatal, StrandedRegistered, StrandedUnregistered };
const char* prep_release_name(PrepRelease r);

/// The worker of one preparation.  start() once; state() at any time; cancel() asks it to stop at the next piece
/// (and ends a bandwidth wait at once); join() waits for it.  After join() the region (when any) is the caller's:
/// publish it (published()), or give it back (release()).  A Fatal preparation's region is never given back here:
/// the caller retires the process (the stage A contract), and neither release() nor the destructor touches it.
class GrowPrep {
public:
    GrowPrep() = default;
    GrowPrep(const GrowPrep&) = delete;
    GrowPrep& operator=(const GrowPrep&) = delete;
    ~GrowPrep();

    bool start(PrepJob job, std::string& err);
    PrepState state() const { return state_.load(std::memory_order_acquire); }
    bool running() const { return state() == PrepState::Running; }
    void cancel();
    bool cancelled() const { return cancel_.load(std::memory_order_acquire); }
    void join();
    bool joined() const { return !thread_.joinable(); }
    int64_t started_ns = 0;   ///< set by start (the engine thread)
    PrepStartProbe probe;     ///< F-2: set by start (the engine thread) around the thread's construction

    /// After join(): what the worker did (an empty result before).
    const PrepResult& result() const;
    /// After join(): the region (nullptr before).  Its arena is null when none is held.
    detail::HomeRegion* region();
    PrepLedgers& ledgers() { return ledgers_; }
    const PrepLedgers& ledgers() const { return ledgers_; }

    /// Mode B, on the engine thread after join() of a Ready, unregistered region: the registration and the alias
    /// the worker makes in mode A (the same ledger moves).  Ready, or Fatal (register, alias, ledger).
    PrepState register_now();
    /// After a publication took the region (grow_publish cleared its arena): its consumption moves to the live
    /// placement (transferred).  False: the books disagreed.
    bool published();
    /// Gives the region back on the calling thread (after join), moving the ledgers with each step: Released, or
    /// a stranded state (a CUDA failure: the caller latches the fault).  RefusedNotJoined before join (the region is
    /// not read: the worker may be writing it), RefusedFatal for a Fatal preparation (nothing touched).  `ms`
    /// (optional): unregistration and free times.
    PrepRelease release(double* ms = nullptr);
    /// The end of the preparation's books (after a publication or a give-back): false when anything is still
    /// consumed or a move failed.
    bool close_ledgers() { return ledgers_.close() && !ledgers_.broken(); }

private:
    void run();
    bool read_all();
    PrepState do_register();
    void finish(PrepState s, const char* why);

    PrepJob job_;
    std::thread thread_;
    std::atomic<PrepState> state_{PrepState::Idle};
    std::atomic<bool> cancel_{false};
    std::mutex wait_mu_;
    std::condition_variable wait_cv_;
    PrepLedgers ledgers_;
    // the worker's until join(), the engine thread's after
    detail::HomeRegion region_{};
    PrepResult res_{};
    bool alloc_held_ = false, dxgi_held_ = false;
};

}  // namespace basalt::core
