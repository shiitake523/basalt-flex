#pragma once
// P8-1 B-2: the background decode growth's state machine, apart from the engine so the CPU tests drive it whole
// (start, the boundaries while it prepares, the publication, every way out) with the engine's parts as hooks.
//
// One RAM_MID_GROW ticket spans several boundaries:
//   start     a safe boundary: the stage A drain (no device sync), the plan, a fresh sample, the worker started
//   preparing the worker runs: the boundary does nothing (the ticket stays latched)
//   waiting   ready, but the boundary is not safe (or a test delay runs): at most kHoldNs, then dropped
//   publish   the first safe boundary after it is ready: drain (device sync), mode B registers, a fresh sample, each
//             planned expert checked again, the rest published; the ledgers move to the live placement
// Every way out of a held preparation is drop(): cancel, join (no read in flight from here), a Fatal one retires
// the process (never given back), the others are given back (unregister, free) with the ledgers, which must close
// balanced; anything else is a fault (fail closed).  The engine thread calls everything here; the worker only
// touches what GrowPrep says.

#include "basalt/core/expert_source.hpp"
#include "basalt/core/grow_diag.hpp"
#include "basalt/core/ram_grow.hpp"
#include "basalt/core/ram_grow_bg.hpp"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace basalt::core {

/// Thrown by the driver after a fault hook that returned (tests): nothing after a fault goes on.
struct GrowBgFault : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GrowBgHooks {
    using Phase = FileExpertSource::GrowStep::Phase;
    /// A fresh admission sample (the stage A observation).  Called on the engine thread, and in mode A once on the
    /// worker (the registration's): it reads only its arguments and the process's own counters.
    std::function<bool(GrowSample&, Phase, uint64_t width, uint64_t reserve_bytes, uint64_t homes_reserve)> observe;
    /// The stage A drain of a boundary; `t`: joined, settled, applied, drained, synced, idle, checked.
    std::function<void(bool device_sync, int64_t (&t)[7])> drain;
    std::function<bool(int32_t, int32_t)> on_gpu;
    /// FileExpertSource::grow_plan with the engine's usage and ranking.
    std::function<bool(FileExpertSource::GrowPlan&, uint64_t width, std::string& why)> plan;
    /// After a publication: the engine's follow-ups and the diagnostics' reply ("" when off).
    std::function<void(const FileExpertSource::GrowStep&, std::string& diag, int64_t& diag_ns)> published;
    /// Production: logs and retires the process (never returns).  Tests may return: the driver then throws.
    std::function<void(const char* what)> fault;
    /// One raw log line (RAM_GROW_BG_DROP).
    std::function<void(const std::string&)> log;
    /// The RAM tier's figures (appended to a publication's reply).
    std::function<std::string()> ram_words;
    /// Diagnostics (--exp ram_grow_diag=1): the unpublished range to fill (nullptr: off), and a scan of every
    /// place pointing into a range.
    UnpubRange* unpub = nullptr;
    std::function<int64_t(uintptr_t h0, uintptr_t h1, uintptr_t d0, uintptr_t d1)> scan;
    int device = -1;   ///< mode A: the CUDA device the worker selects first (-1: none)
};

struct GrowBgParams {
    PaceParams pace;
    int64_t hold_ns = 2000000000LL;   ///< a ready region waits at most this long for a safe boundary
    int64_t publish_delay_ns = 0;     ///< tests (--exp ram_grow_bg_publish_delay_ms): a ready region waits this long
    /// P8-1 C-1 (--exp ram_grow_bg_min_use_pct, off: 0): at the publication, a region whose experts still to place
    /// (kept_bytes) fill less than this share of the plan's bytes (per mille) is refused ("low_use") and given back.
    uint32_t min_use_permille = 0;
};

class GrowBgDriver {
public:
    static constexpr int64_t kHoldNs = 2000000000LL;
    GrowBgDriver(FileExpertSource& src, GrowBgHooks hooks) : src_(src), h_(std::move(hooks)) {}
    GrowBgDriver(const GrowBgDriver&) = delete;
    GrowBgDriver& operator=(const GrowBgDriver&) = delete;
    /// A preparation still held is dropped ("destroyed"): a Fatal one faults.
    ~GrowBgDriver();

    /// One boundary of ticket `ticket`: 0 (started, preparing or waiting: the ticket stays latched), 1 (published),
    /// -1 (refused or dropped).  `cancel`: the ticket ends here (`reply` names the cause on the way in).
    /// `mode`: 1 (A, the worker registers) or 2 (B, the publishing boundary registers).  `can_start`: the engine's
    /// own conditions for a new preparation.  `reply` gets the line's words.
    int step(uint64_t ticket, uint64_t width, int mode, const GrowBgParams& p, const GrowCommit& commit,
             std::string& reply, bool cancel, bool safe, bool can_start);
    /// The one way out for a held preparation outside its ticket's boundaries (a RAM or VRAM command's priority,
    /// an unload, the engine's end): cancel, join, give back.  The next boundary of its ticket reports it.
    void drop(const char* why);
    bool active() const { return static_cast<bool>(g_); }
    bool faulted() const { return faulted_; }
    /// The held preparation's state and ledgers (ram_bg_* words, MiB), "" when none: safe while the worker runs.
    std::string words() const;

    struct DropInfo {
        std::string why, state_before, state;
        int64_t enter_ns = 0, joined_ns = 0, done_ns = 0;
        double release_ms[2]{};
        bool released = true;
    };
    /// The last drop (tests and the reply).
    const DropInfo& last_drop() const { return last_drop_; }
    /// Tests: the held preparation (nullptr when none).
    GrowPrep* prep_for_test() { return g_ ? &g_->prep : nullptr; }

private:
    struct State {
        uint64_t ticket = 0, width = 0, reserve_bytes = 0, homes_reserve = 0, alloc = 0;
        int mode = 0;
        FileExpertSource::GrowPlan plan;
        GrowPrep prep;
        GrowSample samples[4];   ///< [1] is the worker's in mode A until join
        std::string dropped;
        int64_t start_enter = 0, start_exit = 0, start_pause_ns = 0, ready_seen_ns = 0, boundaries = 0;
        uint64_t start_places_gen = 0, start_layout_gen = 0;
        PaceParams pace;
        int64_t scans = 0, scan_hits = 0;   ///< diagnostics: full place scans while unpublished, places found inside
    };
    [[noreturn]] void die(const char* what);
    std::string drop_words(const DropInfo& d) const;
    std::string prep_words(State& g) const;
    void scan_unpublished(State& g);

    FileExpertSource& src_;
    GrowBgHooks h_;
    std::unique_ptr<State> g_;
    DropInfo last_drop_;
    bool faulted_ = false;
};

/// The ledger words of a snapshot (`<prefix>_<axis>_<part>=<bytes>`), for the lines that carry them.
std::string prep_ledger_words(const char* prefix, const PrepLedgers::Snapshot& s);

}  // namespace basalt::core
