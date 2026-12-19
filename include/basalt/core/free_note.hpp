#pragma once

#include <cstdint>

namespace basalt::core {

/// P8-1: the deferred RAM frees' progress from the free worker's counters alone: a few integers read under its lock,
/// no walk of the layers and experts (FileExpertSource::free_progress).  `done` counts the regions finished (freed
/// or failed), `failed` the failed ones, `pending` the bytes still in flight.
struct FreeProgress {
    int64_t done = 0, failed = 0;
    uint64_t pending = 0;
};

/// The worker's finished and failed counts at the last RAM_FREE line.
struct FreeNoteMark {
    int64_t done = 0, failed = 0;
};

/// Whether a RAM_FREE line is due: a free ended since the last line, and either none is left in flight or a free
/// failed since then.  Nothing else reads the RAM tier (its walk of every layer and expert), so a partial free costs
/// a window the counters only.
inline bool free_note_due(const FreeProgress& p, const FreeNoteMark& m) {
    if (p.done == m.done) return false;
    if (p.pending > 0 && p.failed == m.failed) return false;   // more in flight, none failed since: wait for the last
    return true;
}

/// One look between windows or requests: `read()` (the RAM tier's figures, with free_done and free_failed) runs only
/// when a line is due, then the mark moves to what it read.  Returns whether a line is due (`out` set).
template <class Stats, class Read>
bool free_note_look(const FreeProgress& p, FreeNoteMark& m, Read&& read, Stats& out) {
    if (!free_note_due(p, m)) return false;
    out = read();
    m.done = out.free_done;
    m.failed = out.free_failed;
    return true;
}

}  // namespace basalt::core
