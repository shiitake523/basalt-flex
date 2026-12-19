// tests/core/vram_evict_test.cpp - where a VRAM shrink's given-up experts go (P7-N2-3D, CPU only).
#include "basalt/core/vram_evict.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace basalt::core;

namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

constexpr uint64_t M = 1ull << 20;

VramEvictInputs plenty(uint64_t need, uint64_t leaving = ~0ull) {
    VramEvictInputs in;
    in.need = need;
    in.need_leaving = leaving == ~0ull ? need : leaving;
    in.ram_known = true;
    in.ram_budget = 20000 * M;
    in.homes_reserve = 512 * M;
    in.commit_known = true;
    in.commit_avail = 30000 * M;
    in.commit_limit = 50000 * M;
    in.pinned = true;
    in.dxgi_known = true;
    in.dxgi_allowance = 8000 * M;
    in.margin = 1024 * M;
    in.file_ok = true;
    return in;
}

int run() {
    // names
    VramEvict m{};
    require(parse_vram_evict("auto", m) && m == VramEvict::Auto, "auto");
    require(parse_vram_evict("ram", m) && m == VramEvict::Ram, "ram");
    require(parse_vram_evict("ssd", m) && m == VramEvict::Ssd, "ssd");
    require(parse_vram_evict("lean", m) && m == VramEvict::Lean && std::string(vram_evict_name(m)) == "lean", "lean");
    require(!parse_vram_evict("SSD", m) && !parse_vram_evict("", m) && !parse_vram_evict("disk", m), "bad names");
    require(std::string(vram_evict_name(VramEvict::Ssd)) == "ssd", "name back");
    // nothing to move: on as it is, whatever the mode
    for (VramEvict mode : {VramEvict::Auto, VramEvict::Ram, VramEvict::Lean, VramEvict::Ssd}) {
        VramEvictInputs in = plenty(0);
        in.ram_budget = 0;
        const VramEvictChoice c = choose_vram_evict(mode, in);
        require(c.to_ram && !c.refuse && c.reason == "none", "nothing to move");
    }
    // room everywhere: auto and ram take RAM homes, ssd still goes to the file
    {
        const VramEvictInputs in = plenty(2048 * M);
        VramEvictChoice c = choose_vram_evict(VramEvict::Auto, in);
        require(c.to_ram && !c.refuse && c.reason == "fits", "auto fits");
        c = choose_vram_evict(VramEvict::Ram, in);
        require(c.to_ram && !c.leaving_only && !c.refuse, "ram fits");
        c = choose_vram_evict(VramEvict::Lean, in);
        require(c.to_ram && c.leaving_only && !c.refuse, "lean asked: the leaving ones only");
        c = choose_vram_evict(VramEvict::Ssd, in);
        require(!c.to_ram && !c.refuse && c.reason == "asked", "ssd asked");
    }
    // the RAM short (the P7-N2-1 case: need 4,673, 3,220 free above the floor), the leaving ones alone fit: lean
    {
        VramEvictInputs in = plenty(4673 * M, 521 * M);
        in.ram_budget = 3220 * M;
        VramEvictChoice c = choose_vram_evict(VramEvict::Auto, in);
        require(c.to_ram && c.leaving_only && !c.refuse && c.reason == "ram", "auto: lean");
        c = choose_vram_evict(VramEvict::Ram, in);
        require(!c.to_ram && c.refuse && c.reason == "ram", "ram: refused as before");
        c = choose_vram_evict(VramEvict::Lean, in);
        require(c.to_ram && c.leaving_only, "lean fits");
        // not even the leaving ones fit: auto goes to the file, lean is refused
        in.need_leaving = 3000 * M;
        c = choose_vram_evict(VramEvict::Auto, in);
        require(!c.to_ram && !c.refuse && c.reason == "ram", "auto: the file");
        c = choose_vram_evict(VramEvict::Lean, in);
        require(c.refuse && c.reason == "ram", "lean refused");
        in.file_ok = false;
        c = choose_vram_evict(VramEvict::Auto, in);
        require(c.refuse && c.reason == "ram", "auto with no file: refused");
        c = choose_vram_evict(VramEvict::Ssd, in);
        require(c.refuse && c.reason == "no_file", "ssd with no file: refused");
        in.need_leaving = 100 * M;
        c = choose_vram_evict(VramEvict::Lean, in);
        require(c.refuse && c.reason == "no_file", "lean with no file: refused (the loan's would have no copy)");
    }
    // the margin and the homes reserve count: exactly at the edge fits, one MiB short does not
    {
        VramEvictInputs in = plenty(1000 * M);
        in.ram_budget = 1000 * M + 512 * M + 1024 * M;
        VramEvictChoice c = choose_vram_evict(VramEvict::Auto, in);
        require(c.to_ram && !c.leaving_only, "at the edge");
        in.ram_budget -= M;
        c = choose_vram_evict(VramEvict::Auto, in);
        require(!c.to_ram && c.reason == "ram", "one MiB short");
    }
    // the commit charge: the floor is max(1.5 GiB, 4 % of the limit) plus the margin
    {
        require(vram_commit_floor(10000 * M) == 1536 * M, "floor small limit");
        require(vram_commit_floor(100000 * M) == 4000 * M, "floor 4 %");
        VramEvictInputs in = plenty(1000 * M);
        in.commit_avail = 1000 * M + 2000 * M + 1024 * M;   // limit 50,000: floor 2,000
        require(choose_vram_evict(VramEvict::Auto, in).to_ram, "commit at the edge");
        in.commit_avail -= M;
        VramEvictChoice c = choose_vram_evict(VramEvict::Auto, in);   // the leaving ones are the same set here
        require(!c.to_ram && !c.refuse && c.reason == "commit", "commit short: the file");
        c = choose_vram_evict(VramEvict::Ram, in);
        require(c.refuse && c.reason == "commit", "commit short: ram refused");
        in.commit_avail = 10 * M;   // less than the need itself: no wrap-around
        require(choose_vram_evict(VramEvict::Auto, in).reason == "commit", "commit below the need");
    }
    // the DXGI allowance: only for page-locked homes
    {
        VramEvictInputs in = plenty(3000 * M);
        in.dxgi_allowance = 3500 * M;   // 500 left < the 1,024 margin
        VramEvictChoice c = choose_vram_evict(VramEvict::Auto, in);
        require(!c.to_ram && c.reason == "dxgi", "dxgi short");
        in.pinned = false;              // plain malloc homes do not count there
        c = choose_vram_evict(VramEvict::Auto, in);
        require(c.to_ram, "unpinned homes skip dxgi");
        in.pinned = true;
        in.dxgi_known = false;          // P7-N2-4: no reading, no page-locked home (fail closed); the SSD way stays open
        VramEvictChoice d = choose_vram_evict(VramEvict::Auto, in);
        require(!d.to_ram && !d.refuse && d.reason == "dxgi_unknown", "dxgi unknown: auto goes to the file");
        require(choose_vram_evict(VramEvict::Ram, in).refuse, "dxgi unknown: ram refused");
        in.pinned = false;
        require(choose_vram_evict(VramEvict::Ram, in).to_ram, "dxgi unknown, unpinned homes: not needed");
    }
    // P7-N2-4: a reading that could not be taken fails closed - no RAM home on a guess, the SSD way stays open
    {
        VramEvictInputs in = plenty(4000 * M, 500 * M);
        in.ram_known = false;
        VramEvictChoice c = choose_vram_evict(VramEvict::Ram, in);
        require(c.refuse && c.reason == "ram_unknown", "ram unknown: ram refused");
        c = choose_vram_evict(VramEvict::Lean, in);
        require(c.refuse && c.reason == "ram_unknown", "ram unknown: lean refused (even the leaving ones)");
        c = choose_vram_evict(VramEvict::Auto, in);
        require(!c.to_ram && !c.refuse && c.reason == "ram_unknown", "ram unknown: auto goes to the file");
        c = choose_vram_evict(VramEvict::Ssd, in);
        require(!c.to_ram && !c.refuse && c.reason == "asked", "ram unknown: ssd needs no reading");
        in.file_ok = false;
        require(choose_vram_evict(VramEvict::Auto, in).refuse, "ram unknown, no file: auto refused");
        in = plenty(4000 * M);
        in.commit_known = false;
        c = choose_vram_evict(VramEvict::Auto, in);
        require(!c.to_ram && c.reason == "commit_unknown", "commit unknown: auto goes to the file");
        require(choose_vram_evict(VramEvict::Ram, in).refuse, "commit unknown: ram refused");
        // nothing to move needs no reading at all
        in.ram_known = false;
        require(choose_vram_evict(VramEvict::Ram, plenty(0)).to_ram, "nothing to move");
        // a growth's release rule: an unknown reading counts as short (the homes go back)
        require(vram_evict_short_of(in, 0) == "ram_unknown", "growth: unknown counts as short");
    }
    // the first shortage named is the RAM's, then the commit's, then the DXGI's
    {
        VramEvictInputs in = plenty(4000 * M);
        in.ram_budget = 100 * M;
        in.commit_avail = 100 * M;
        in.dxgi_allowance = 100 * M;
        require(choose_vram_evict(VramEvict::Auto, in).reason == "ram", "ram first");
        in.ram_budget = 20000 * M;
        require(choose_vram_evict(VramEvict::Auto, in).reason == "commit", "commit second");
    }
    // a growth under auto keeps the prompt loan's homes only while nothing is under its margin (need 0)
    {
        VramEvictInputs in = plenty(0);
        require(vram_evict_short_of(in, 0).empty(), "growth: room, the loan's homes kept");
        in.ram_budget = 512 * M + 1024 * M;          // exactly the homes reserve and the margin
        require(vram_evict_short_of(in, 0).empty(), "growth: at the edge, kept");
        in.ram_budget -= M;
        require(vram_evict_short_of(in, 0) == "ram", "growth: the RAM short, released");
        in.ram_budget = 20000 * M;
        in.dxgi_allowance = 1000 * M;                // under the margin
        require(vram_evict_short_of(in, 0) == "dxgi", "growth: the DXGI short, released");
    }
    std::puts("vram_evict_test: OK");
    return 0;
}

}  // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vram_evict_test: FAILED: %s\n", e.what());
        return 1;
    }
}
