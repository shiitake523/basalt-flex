#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core {

// P8-1 D-1: the decode growth under DFlash2 (--exp ram_mid_grow_spec=1, off by default), as plain facts: the engine
// (QfnEngine::decode_grow_spec_enabled) and the CPU tests read the same rule.  spec=0's own rule
// (QfnEngine::decode_grow_enabled) is not here and not changed: it asks no drafter (!df_on), this one asks DFlash2, so
// the two never hold together.  Mode A (ram_grow_bg=1: the worker registers) or mode B (ram_grow_bg=2: the publishing
// boundary registers, after the GPU is quiet; the worker makes no CUDA call), never the synchronous growth (0) nor
// any other value; one slot on one GPU, never with MTP, the suffix drafter, a pipeline or a peer, 64 MiB only.
struct GrowSpecCaps {
    double mid_grow = 0, mid_grow_spec = 0, grow_bg = 0;   // --exp ram_mid_grow, ram_mid_grow_spec, ram_grow_bg
    bool serve = false, dflash2 = false, mtp = false, suffix = false;
    int batch = 0;                                          // the slots (o.batch)
    int spec = 0;                                           // the window's rows (o.spec): 8 only (P8-1 D-2)
    size_t cards = 0;
    bool multi_gpu = false, pipeline = false, peer = false, xpeers = false;
    bool own_source = false, elastic = false, complement = false, dense = false, fault = false;

    bool enabled() const {
        return mid_grow == 1 && mid_grow_spec == 1 && (grow_bg == 1 || grow_bg == 2) && serve && dflash2 &&
               spec == 8 && !mtp && !suffix && batch == 1 && cards == 1 && !multi_gpu && !pipeline && !peer &&
               !xpeers && own_source && elastic && complement && !dense && !fault;
    }
    // the background mode it runs: A (1) or B (2), as asked; 0 when off
    int bg_mode() const { return enabled() ? (int) grow_bg : 0; }
    static bool width_ok(uint64_t mib) { return mib == 64; }
};

}  // namespace basalt::core
