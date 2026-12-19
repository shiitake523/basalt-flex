#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <sstream>
#include <limits>
#include <string>
#include <vector>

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

inline bool valid_grow_flag(double value, int maximum) {
    return std::isfinite(value) && value >= 0 && value <= maximum && std::trunc(value) == value;
}

inline int plain_growth_mode(double value) {
    return valid_grow_flag(value, 2) ? (int) value : 0;
}

// P3: Diagnose partial or inconsistent `--exp ram_mid_grow*` / `ram_grow_bg` startup flags without altering
// `GrowSpecCaps::enabled()` or `decode_grow_enabled()`. Returns empty string when all growth flags are 0 or
// when the selected path accepts all supplied flags.
inline std::string grow_config_warning(const GrowSpecCaps& c, bool decode_grow_on, bool explicit_spec_zero,
                                       bool no_spec) {
    if (c.mid_grow == 0 && c.mid_grow_spec == 0 && c.grow_bg == 0) return {};
    if (c.enabled()) return {};
    std::vector<std::string> reasons;
    if (!valid_grow_flag(c.mid_grow, 1)) reasons.emplace_back("invalid ram_mid_grow (expected 0|1)");
    if (!valid_grow_flag(c.mid_grow_spec, 1)) reasons.emplace_back("invalid ram_mid_grow_spec (expected 0|1)");
    if (!valid_grow_flag(c.grow_bg, 2)) reasons.emplace_back("invalid ram_grow_bg (expected 0|1|2)");
    if (decode_grow_on && c.mid_grow_spec != 0) reasons.emplace_back("--spec 0 ignores ram_mid_grow_spec");
    if (decode_grow_on && reasons.empty()) return {};

    const bool want_spec = c.mid_grow_spec != 0 || c.dflash2;
    if (!decode_grow_on && want_spec) {
        if (c.mid_grow != 1) reasons.emplace_back("missing ram_mid_grow=1");
        if (c.mid_grow_spec != 1) reasons.emplace_back("missing ram_mid_grow_spec=1");
        if (c.grow_bg != 1 && c.grow_bg != 2) reasons.emplace_back("requires ram_grow_bg=1|2");
        if (!c.dflash2) reasons.emplace_back("requires --drafter dflash2");
        if (c.spec != 8) reasons.emplace_back("requires --spec 8");
        if (c.mtp) reasons.emplace_back("incompatible with MTP");
        if (c.suffix) reasons.emplace_back("requires --suffix-draft 0");
    } else if (!decode_grow_on) {
        if (c.mid_grow != 1) reasons.emplace_back("missing ram_mid_grow=1");
        if (!explicit_spec_zero || !no_spec || c.spec != 1) reasons.emplace_back("requires --spec 0 (no drafter)");
        if (c.mtp) reasons.emplace_back("incompatible with MTP");
        if (c.suffix) reasons.emplace_back("requires --suffix-draft 0");
    }
    if (c.batch != 1) reasons.emplace_back("requires --max-running 1");
    if (c.cards != 1 || c.multi_gpu || c.pipeline || c.peer || c.xpeers)
        reasons.emplace_back("requires single GPU without multi-GPU/pipeline/peer");
    if (!c.serve || !c.own_source || !c.elastic || !c.complement || c.dense)
        reasons.emplace_back("requires --serve with elastic resident-experts MoE");
    if (c.fault) reasons.emplace_back("growth fault latched");
    std::ostringstream flags;
    flags.precision(std::numeric_limits<double>::max_digits10);
    flags << "RAM_MID_GROW flags specified (ram_mid_grow=" << c.mid_grow
          << ", ram_mid_grow_spec=" << c.mid_grow_spec << ", ram_grow_bg=" << c.grow_bg
          << (decode_grow_on ? ") with ignored options" : ") but decode growth is disabled");
    std::string out = flags.str();
    if (!reasons.empty()) {
        out += ": ";
        for (size_t i = 0; i < reasons.size(); ++i) {
            if (i > 0) out += "; ";
            out += reasons[i];
        }
    }
    return out;
}

}  // namespace basalt::core
