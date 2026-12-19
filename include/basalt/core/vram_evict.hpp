// include/basalt/core/vram_evict.hpp - where the experts a VRAM shrink gives up go (P7-N2-3D).
//
// The resident RAM mode keeps a RAM copy only of the experts no GPU slot holds, so an expert in a slot the shrink
// takes away has no copy anywhere but its slot and the model file.  The official engine copies each into a RAM home
// (GPU -> RAM) and refuses the shrink when the RAM cannot take them - and not only the experts that leave the GPU: the
// slots the prompt loan will overwrite (the loan moves down with the cache) get RAM copies too, so a prompt never
// reads the file.  Measured (P7-N2-3D): a 0.5 GiB shrink needed 4.4 GiB of homes, nearly all for the loan.
// The other ways: `lean` gives homes only to the experts that leave the GPU (the loan's are read from the file by the
// prompts that overwrite them), `ssd` gives none - nothing is copied or written, the experts are read from the model
// file again like the SSD remainder (the slots hold the file's bytes unchanged).  This picks one, from readings taken
// after the deferred frees landed.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::core {

enum class VramEvict {
    Auto,   ///< ram when it keeps the margins, else lean when that does, else ssd
    Ram,    ///< GPU -> RAM for every expert given up (the official behaviour, with the commit and DXGI checks); refused
            ///< when it does not fit
    Lean,   ///< GPU -> RAM for the experts that leave the GPU only; the prompt loan's are read from the file; refused
            ///< when even that does not fit
    Ssd,    ///< GPU -> SSD: no RAM home, the experts are read from the model file
};

inline const char* vram_evict_name(VramEvict m) {
    return m == VramEvict::Ram ? "ram" : m == VramEvict::Lean ? "lean" : m == VramEvict::Ssd ? "ssd" : "auto";
}

inline bool parse_vram_evict(const std::string& s, VramEvict& m) {
    if (s == "auto") m = VramEvict::Auto;
    else if (s == "ram") m = VramEvict::Ram;
    else if (s == "lean") m = VramEvict::Lean;
    else if (s == "ssd") m = VramEvict::Ssd;
    else return false;
    return true;
}

/// The readings the choice is made on (bytes).  P7-N2-4: a reading that is not `known` fails closed - no RAM home is
/// taken (ram and lean refused, auto goes to the SSD when the file is mapped); the SSD way needs none of them.
struct VramEvictInputs {
    uint64_t need = 0;              ///< the experts the shrink gives up that have no RAM copy (leaving and loan)
    uint64_t need_leaving = 0;      ///< of them, those whose slot goes (not the loan's, which stay on the GPU)
    bool ram_known = false;
    uint64_t ram_budget = 0;        ///< platform::ram_budget: available (pinnable) RAM above ram-reserve
    uint64_t homes_reserve = 0;     ///< what the homes keep free above that (FileExpertSource::homes_reserve)
    bool commit_known = false;
    uint64_t commit_avail = 0, commit_limit = 0;   ///< the OS commit charge left and its limit (RAM plus page file)
    bool pinned = false;            ///< the homes would be page-locked and registered (they count in DXGI non-local)
    bool dxgi_known = false;
    uint64_t dxgi_allowance = 0;    ///< host_pin_budget: what this process may still register
    uint64_t margin = 0;            ///< kept free above each of the three after the move
    bool file_ok = false;           ///< the experts can be read from the model file (the SSD way is open)
};

struct VramEvictChoice {
    bool to_ram = false;   ///< give RAM homes: to every expert given up, or (`leaving_only`) to those leaving the GPU
    bool leaving_only = false;
    bool refuse = false;   ///< nothing changes; `reason` says why
    std::string reason;    ///< one word: none, fits, asked, ram, commit, dxgi, no_file (the shortage that decided), or
                           ///< ram_unknown, commit_unknown, dxgi_unknown (a reading that could not be taken)
};

/// The commit charge a move must leave: the supervisor's guard stops the engine below max(1.5 GiB, 4 % of the limit).
inline uint64_t vram_commit_floor(uint64_t limit) { return std::max<uint64_t>(1536ull << 20, limit / 25); }

/// The first of the RAM, the commit charge and the DXGI allowance that `need` bytes of homes would leave short of
/// its margin ("" when none).  A reading that could not be taken counts as short (`<name>_unknown`): RAM homes are
/// never taken on a guess (P7-N2-4).  The DXGI allowance counts only for page-locked homes.
inline std::string vram_evict_short_of(const VramEvictInputs& in, uint64_t need) {
    if (!in.ram_known) return "ram_unknown";
    if (in.ram_budget < need || in.ram_budget - need < in.homes_reserve + in.margin) return "ram";
    if (!in.commit_known) return "commit_unknown";
    if (in.commit_avail < need || in.commit_avail - need < vram_commit_floor(in.commit_limit) + in.margin)
        return "commit";
    if (in.pinned && !in.dxgi_known) return "dxgi_unknown";
    if (in.pinned && (in.dxgi_allowance < need || in.dxgi_allowance - need < in.margin)) return "dxgi";
    return "";
}

inline VramEvictChoice choose_vram_evict(VramEvict mode, const VramEvictInputs& in) {
    VramEvictChoice c;
    if (in.need == 0) {
        c.to_ram = true;   // nothing to move: the shrink goes on as it is
        c.reason = "none";
        return c;
    }
    if (mode == VramEvict::Ssd) {
        if (in.file_ok) c.reason = "asked";
        else {
            c.refuse = true;
            c.reason = "no_file";
        }
        return c;
    }
    if (mode == VramEvict::Ram || mode == VramEvict::Auto) {
        const std::string s = vram_evict_short_of(in, in.need);
        if (s.empty()) {
            c.to_ram = true;
            c.reason = "fits";
            return c;
        }
        c.reason = s;
        if (mode == VramEvict::Ram) {
            c.refuse = true;
            return c;
        }
    }
    // lean (asked, or auto with the whole set short): homes for the experts leaving the GPU only
    if (!in.file_ok) {   // the loan's experts would have no copy at all
        c.refuse = true;
        if (c.reason.empty()) c.reason = "no_file";
        return c;
    }
    const std::string s = vram_evict_short_of(in, in.need_leaving);
    if (s.empty()) {
        c.to_ram = true;
        c.leaving_only = true;
        if (c.reason.empty()) c.reason = "fits";
        return c;
    }
    c.reason = s;
    if (mode == VramEvict::Lean) c.refuse = true;
    return c;   // auto: ssd
}

}  // namespace basalt::core
