// The dynamic RAM region's five states (P7-N2-3B): live / draining / stranded_registered / stranded_unregistered /
// released.  Fake host calls (no CUDA) inject a failure at each step - registration, the device pointer, the
// unregistration, the free - and the test checks that no step is ever done twice (no double unregister, no double
// free), that memory that may still be registered is never freed, and that a held region is always counted.
#include "basalt/core/expert_source.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

using namespace basalt::core;
using namespace basalt::core::detail;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct Fake {
    int allocs = 0, frees = 0, registers = 0, unregisters = 0, devptrs = 0;
    bool fail_register = false, fail_devptr = false, fail_unregister = false, fail_free = false;
    std::map<void*, bool> live;         // allocation -> registered now
} f;

void* fake_alloc(uint64_t bytes) {
    require(bytes % (2ull << 20) == 0, "allocations are rounded to 2 MiB");
    void* p = std::malloc(64);   // the bytes are never touched here
    ++f.allocs;
    f.live[p] = false;
    return p;
}
bool fake_free(void* p) {
    require(f.live.count(p) == 1, "free of memory that is not allocated (double free)");
    require(!f.live[p], "free of memory that is still registered");
    if (f.fail_free) return false;
    ++f.frees;
    f.live.erase(p);
    std::free(p);
    return true;
}
bool fake_register(void* p, uint64_t) {
    require(f.live.count(p) == 1 && !f.live[p], "registration of unallocated or registered memory");
    if (f.fail_register) return false;
    ++f.registers;
    f.live[p] = true;
    return true;
}
bool fake_devptr(void* p, const uint8_t** d) {
    require(f.live.count(p) == 1 && f.live[p], "device pointer of unregistered memory");
    ++f.devptrs;
    if (f.fail_devptr) { *d = nullptr; return false; }
    *d = (const uint8_t*) p + 1;
    return true;
}
bool fake_unregister(void* p) {
    require(f.live.count(p) == 1 && f.live[p], "unregistration of memory that is not registered (double unregister)");
    if (f.fail_unregister) return false;
    ++f.unregisters;
    f.live[p] = false;
    return true;
}

const DynHostOps kFake{fake_alloc, fake_free, fake_register, fake_devptr, fake_unregister, nullptr};

void reset() {
    require(f.live.empty(), "a previous case leaked an allocation");
    f = Fake{};
}

void run() {
    set_dyn_host_ops(&kFake);
    std::string err;

    // 1. the normal path: create (draining until published), pin, release
    {
        reset();
        HomeRegion r;
        require(dyn_region_create(3ull << 20, r), "create");
        require(r.dynamic && r.state == DynState::Draining && r.bytes == (3ull << 20) && r.alloc_bytes == (4ull << 20),
                "created region: draining, 3 MiB used of a 4 MiB allocation");
        require(dyn_region_held(r) == (4ull << 20), "a held region counts its whole allocation");
        require(dyn_region_pin(r, err) && r.registered && r.pinned && r.device != nullptr, "pin");
        r.state = DynState::Live;
        double ms[2] = {0, 0};
        require(dyn_region_release(r, ms) == DynState::Released && r.arena == nullptr && !r.registered, "release");
        require(dyn_region_held(r) == 0, "a released region holds nothing");
        require(dyn_region_release(r) == DynState::Released, "a second release is a no-op");
        require(f.allocs == 1 && f.frees == 1 && f.registers == 1 && f.unregisters == 1, "each call exactly once");
    }
    // 2. registration refused: nothing to unregister, the free follows
    {
        reset();
        HomeRegion r;
        require(dyn_region_create(1, r), "create");
        f.fail_register = true;
        require(!dyn_region_pin(r, err) && !r.registered && r.state == DynState::Draining, "a refused registration");
        require(dyn_region_release(r) == DynState::Released, "release after a refused registration");
        require(f.unregisters == 0 && f.frees == 1, "no unregistration of what was never registered");
    }
    // 3. the device pointer fails: unregistered at once, then freed
    {
        reset();
        HomeRegion r;
        require(dyn_region_create(5ull << 20, r), "create");
        f.fail_devptr = true;
        require(!dyn_region_pin(r, err) && !r.registered && r.device == nullptr, "device pointer failure unregisters");
        require(f.registers == 1 && f.unregisters == 1, "registered once, unregistered once");
        require(dyn_region_release(r) == DynState::Released && f.unregisters == 1 && f.frees == 1,
                "the release frees without a second unregistration");
    }
    // 4. the device pointer fails and so does the unregistration: stranded registered, never freed while registered
    {
        reset();
        HomeRegion r;
        require(dyn_region_create(2ull << 20, r), "create");
        f.fail_devptr = f.fail_unregister = true;
        require(!dyn_region_pin(r, err) && r.registered && r.state == DynState::StrandedRegistered, "stranded registered");
        require(dyn_region_held(r) == (2ull << 20), "a stranded region is counted");
        require(dyn_region_release(r) == DynState::StrandedRegistered && f.frees == 0, "still registered: not freed");
        f.fail_unregister = false;
        require(dyn_region_release(r) == DynState::Released && f.unregisters == 1 && f.frees == 1, "the retry releases");
    }
    // 5. the unregistration fails at release
    {
        reset();
        HomeRegion r;
        require(dyn_region_create(1ull << 20, r) && dyn_region_pin(r, err), "create + pin");
        r.state = DynState::Live;
        f.fail_unregister = true;
        require(dyn_region_release(r) == DynState::StrandedRegistered && r.registered && r.arena != nullptr,
                "stranded registered at release");
        require(r.device == nullptr && !r.pinned, "a stranded region is not readable any more");
        f.fail_unregister = false;
        require(dyn_region_release(r) == DynState::Released && f.unregisters == 1 && f.frees == 1, "retry");
    }
    // 6. the free fails: stranded unregistered; the retry frees without unregistering again
    {
        reset();
        HomeRegion r;
        require(dyn_region_create(1ull << 20, r) && dyn_region_pin(r, err), "create + pin");
        r.state = DynState::Live;
        f.fail_free = true;
        require(dyn_region_release(r) == DynState::StrandedUnregistered && !r.registered && r.arena != nullptr,
                "stranded unregistered");
        require(dyn_region_held(r) == (2ull << 20), "counted while held");
        require(dyn_region_release(r) == DynState::StrandedUnregistered && f.unregisters == 1, "no second unregister");
        f.fail_free = false;
        require(dyn_region_release(r) == DynState::Released && f.unregisters == 1 && f.frees == 1, "the retry frees");
    }
    // 7. a failed allocation leaves nothing
    {
        reset();
        HomeRegion r;
        require(!dyn_region_create(0, r) && r.arena == nullptr && f.allocs == 0, "an empty region is refused");
    }
    // 8. the state names the reports use
    require(std::string(dyn_state_name(DynState::Live)) == "live" &&
                std::string(dyn_state_name(DynState::Draining)) == "draining" &&
                std::string(dyn_state_name(DynState::StrandedRegistered)) == "stranded_registered" &&
                std::string(dyn_state_name(DynState::StrandedUnregistered)) == "stranded_unregistered" &&
                std::string(dyn_state_name(DynState::Released)) == "released",
            "state names");
    reset();
    set_dyn_host_ops(nullptr);
    // 9. a stepped shrink's target now (RAM_MID, P7-N2-3C): never more than the step below the tier, never above it
    const uint64_t M = 1ull << 20;
    require(FileExpertSource::ram_step_target(4000 * M, 1000 * M, 256 * M) == 3744 * M, "a step below the tier");
    require(FileExpertSource::ram_step_target(4000 * M, 3900 * M, 256 * M) == 3900 * M, "a target within one step");
    require(FileExpertSource::ram_step_target(4000 * M, 3744 * M, 256 * M) == 3744 * M, "a target exactly one step down");
    require(FileExpertSource::ram_step_target(4000 * M, 1000 * M, 0) == 1000 * M, "no step: the target as asked");
    require(FileExpertSource::ram_step_target(4000 * M, 5000 * M, 256 * M) == 5000 * M, "a target above: as asked");
    require(FileExpertSource::ram_step_target(4000 * M, 4000 * M, 256 * M) == 4000 * M, "the tier itself");
}

}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dyn_region_state_test: FAILED: %s\n", e.what());
        return 1;
    }
    std::puts("dyn_region_state_test: OK");
    return 0;
}
