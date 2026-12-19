// P7-N2-3B: the RAM tier grows and shrinks between requests by dynamic regions (2 MiB-aligned alloc_aligned +
// cudaHostRegister(Portable | Mapped)) beside the copy the load made, which is never given back.  A synthetic expert
// file, a small GPU cache and a resident copy of part of the rest (--resident-budget): expand by steps (hottest
// first), shrink (coldest region first, never below the load's copy), the places' invariants after every change, every
// expert's bytes against the file and the device aliases; then failures injected at each step of an expansion (the
// registration, the device pointer, a read) and of a give-back (the unregistration, the free): a failed step is undone
// whole, a region that cannot be given back is kept apart and counted, and retried.  Needs a CUDA device (77 without).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-ram-dynamic-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void require_alias_maps(const void* alias, const uint8_t* host, size_t bytes, const std::string& what) {
    require(alias != nullptr, what + ": no device alias");
    std::vector<uint8_t> via(bytes);
    require(cudaMemcpy(via.data(), alias, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, what + ": copy through the alias");
    require(std::memcmp(via.data(), host, bytes) == 0, what + ": the alias maps the host bytes");
}

// the real host calls, wrapped: counted, and failing on request
detail::DynHostOps g_real;
struct Inject {
    int fail_register_at = -1, fail_devptr_at = -1, fail_read_at = -1;   // the n-th call fails (0-based), -1 never
    bool fail_unregister = false, fail_free = false;
    int free_delay_ms = 0;   // P8-1: a slow free (the worker's), to see the frees in flight
    int registers = 0, devptrs = 0, reads = 0;
    int allocs = 0, frees = 0, unregister_calls = 0;
    std::map<void*, int> live;   // allocation -> 0 allocated, 1 registered
} g;

void* w_alloc(uint64_t b) {
    void* p = g_real.alloc(b);
    if (p != nullptr) { ++g.allocs; g.live[p] = 0; }
    return p;
}
bool w_free(void* p) {
    require(g.live.count(p) == 1, "free of memory not allocated (double free)");
    require(g.live[p] == 0, "free of registered memory");
    if (g.free_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(g.free_delay_ms));
    if (g.fail_free) return false;
    ++g.frees;
    g.live.erase(p);
    return g_real.free(p);
}
bool w_register(void* p, uint64_t b) {
    require(g.live.count(p) == 1 && g.live[p] == 0, "registration of unallocated or registered memory");
    if (g.registers++ == g.fail_register_at) return false;
    const bool ok = g_real.host_register(p, b);
    if (ok) g.live[p] = 1;
    return ok;
}
bool w_devptr(void* p, const uint8_t** d) {
    if (g.devptrs++ == g.fail_devptr_at) { *d = nullptr; return false; }
    return g_real.device_pointer(p, d);
}
bool w_unregister(void* p) {
    require(g.live.count(p) == 1 && g.live[p] == 1, "unregistration of unregistered memory (double unregister)");
    ++g.unregister_calls;
    if (g.fail_unregister) return false;
    const bool ok = g_real.host_unregister(p);
    if (ok) g.live[p] = 0;
    return ok;
}
bool w_after_read(const uint8_t*, uint64_t) { return g.reads++ != g.fail_read_at; }

const detail::DynHostOps kWrapped{w_alloc, w_free, w_register, w_devptr, w_unregister, w_after_read};

int run() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::puts("file_expert_ram_dynamic_test: no CUDA device: skipped");
        return 77;
    }
    constexpr int64_t layers = 2, experts = 128, held = 20;   // the GPU cache holds experts [0, held) of each layer
    TempDirectory dir;
    basalt::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes, layer_bytes = blob * experts;
    std::ostringstream text;
    for (int64_t l = 0; l < layers; ++l)
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << (uint64_t) l * layer_bytes << ' '
             << blob << '\n';
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        std::vector<char> b((size_t) blob);
        for (int64_t i = 0; i < layers * experts; ++i) {
            for (size_t k = 0; k < b.size(); ++k) b[k] = (char) (i * 37 + (int64_t) k * 11 + 3);
            out.write(b.data(), (std::streamsize) b.size());
        }
        require((bool) out, "could not write the synthetic experts");
    }
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);

    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (layers * held), (int64_t) blob), layers, experts, err), err);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) blob), "cache fill " + err);
        }
    auto on_gpu = [&](int32_t, int32_t e) { return e < held; };
    // the profile: a lower expert index is hotter
    std::vector<std::pair<int32_t, int32_t>> rank;
    std::vector<int32_t> prof_rank((size_t) (layers * experts), 1 << 30);
    for (int64_t e = 0, k = 0; e < experts; ++e)
        for (int64_t l = 0; l < layers; ++l, ++k) {
            rank.emplace_back((int32_t) l, (int32_t) e);
            prof_rank[(size_t) (l * experts + e)] = (int32_t) k;
        }
    // the load's copy: 40 experts (the budget path), the rest on the file
    const uint64_t page = 4096, stride = (blob + page - 1) / page * page;
    LoadPlan reads;
    require(src.plan_cache_complement(reads, cache, err, true, {}, -1, 0, stride * 40, &rank), err);
    Loader loader;
    require(loader.run(reads, err), err);
    require(src.finish_complement(loader.unbuffered(), err), err);
    if (!src.complement_pinned()) {
        std::puts("the driver did not register the copy: skipped");
        return 77;
    }
    const uint64_t region = stride * 24;   // 24 experts a step
    src.set_ram_elastic(true, region);
    g_real = detail::ops();
    detail::set_dyn_host_ops(&kWrapped);

    auto check = [&](const std::string& phase) {
        std::string why;
        require(src.check_places(why), phase + ": " + why);
        const auto st = src.ram_stats(on_gpu);
        require(st.resident_bytes == st.fixed_bytes + st.dynamic_bytes + st.vram_home_bytes, phase + ": resident adds up");
        require(st.physical_bytes >= st.resident_bytes + st.stranded_bytes, phase + ": physical never below resident");
        require((int64_t) g.live.size() == st.regions + st.stranded_regions, phase + ": every allocation is a region");
        for (int64_t l = 0; l < layers; ++l)
            for (int64_t e = held; e < experts; ++e) {
                const uint8_t* p = src.blob(l, e);
                require(p != nullptr && src.equals_file(l, e, p), phase + ": expert bytes");
                if (src.has_resident(l, e) && src.pinned(l, e))
                    require_alias_maps(src.device_alias(l, e), p, (size_t) blob, phase + ": alias");
            }
        return st;
    };
    const auto st0 = check("loaded");
    require(st0.dynamic_bytes == 0 && st0.ssd_experts > 0 && st0.fixed_bytes > 0, "the load's copy leaves experts on the file");
    const uint64_t fixed = st0.fixed_bytes;

    // 1. a step: hottest first (usage, then the profile's rank)
    std::vector<float> usage((size_t) (layers * experts), 0.0f);
    usage[(size_t) (1 * experts + experts - 1)] = 50.0f;
    uint64_t gen = src.places_generation();
    FileExpertSource::RamAdjustResult r;
    require(src.expand_ram_experts(fixed + region, &usage, &prof_rank, on_gpu, nullptr, r, err), err);
    require(!r.clamped, "a step that reaches its target is not clamped");
    require(r.operation == "expand" && r.steps == 1 && r.added_bytes == region && r.loaded_experts == 24,
            "one step of 24 experts");
    require(src.places_generation() > gen && src.has_resident(1, experts - 1), "the used expert came first");
    auto st = check("one step");
    require(st.dynamic_bytes == region && st.regions == 1 && st.physical_bytes >= fixed + (2ull << 20), "one region");

    // 2. stepwise to the whole of it
    require(src.expand_ram_experts(st0.max_bytes, &usage, &prof_rank, on_gpu, nullptr, r, err), err);
    st = check("all");
    require(st.ssd_experts == 0 && st.regions >= 3 && !r.clamped, "every expert in RAM after the stepwise growth");
    // a target that falls inside an expert: reached as near as whole experts go, not clamped
    require(src.shrink_ram_experts(fixed, nullptr, r, err), err);
    require(src.expand_ram_experts(fixed + region + stride / 2, nullptr, &prof_rank, on_gpu, nullptr, r, err), err);
    require(r.steps == 1 && r.added_bytes == region && !r.clamped && r.stop_reason == "within one expert of the target",
            "a remainder of less than one expert is not a clamp");
    require(src.expand_ram_experts(st0.max_bytes, &usage, &prof_rank, on_gpu, nullptr, r, err), err);
    st = check("all again");

    // 3. half back: coldest regions first, never past the target
    gen = src.places_generation();
    const uint64_t half = fixed + st.dynamic_bytes / 2;
    require(src.shrink_ram_experts(half, &usage, r, err), err);
    require(r.operation == "shrink" && r.after_bytes <= half && r.released_bytes > 0, "half shrink");
    require(src.places_generation() > gen && src.has_resident(1, experts - 1), "the used expert's region stays");
    check("half");

    // 4. to 0: clamped at the load's copy, never below it
    require(src.shrink_ram_experts(0, nullptr, r, err), err);
    require(r.clamped && r.stop_reason == "floor" && r.after_bytes == fixed, "the floor is the load's copy");
    st = check("floor");
    require(st.dynamic_bytes == 0 && st.regions == 0 && st.fixed_bytes == fixed && g.live.empty(), "nothing dynamic left");
    require(g.allocs == g.frees, "every allocation freed");

    // 5. a registration refused at the second step: the first stays, the second is undone whole
    g = Inject{};
    g.fail_register_at = 1;
    require(src.expand_ram_experts(fixed + 3 * region, nullptr, &prof_rank, on_gpu, nullptr, r, err), "a later step's failure is not an error: " + err);
    require(r.steps == 1 && r.failed_steps == 1 && r.clamped && r.added_bytes == region, "stopped after one step");
    check("register refused");
    // 6. the device pointer fails: unregistered and freed, the step undone
    require(src.shrink_ram_experts(0, nullptr, r, err), err);
    require(g.live.empty(), "back to the floor");
    g = Inject{};
    g.fail_devptr_at = 0;
    const uint64_t before = src.elastic_resident_bytes();
    require(!src.expand_ram_experts(fixed + region, nullptr, &prof_rank, on_gpu, nullptr, r, err) && !err.empty(),
            "a first step's failure is an error");
    require(src.elastic_resident_bytes() == before && g.live.empty() && g.allocs == g.frees && g.unregister_calls == 1,
            "the failed step left nothing");
    check("device pointer failed");
    // 7. a read fails midway: nothing published
    g = Inject{};
    g.fail_read_at = 0;
    gen = src.places_generation();
    require(!src.expand_ram_experts(fixed + region, nullptr, &prof_rank, on_gpu, nullptr, r, err), "a failed read is an error");
    require(src.places_generation() == gen && src.elastic_resident_bytes() == before && g.live.empty(),
            "a failed read publishes nothing");
    check("read failed");
    // 8. the DXGI allowance stops the growth before any allocation
    g = Inject{};
    require(src.expand_ram_experts(fixed + 2 * region, nullptr, &prof_rank, on_gpu,
                                   [](uint64_t& a) { a = 1ull << 20; return true; }, r, err), err);
    require(r.steps == 0 && r.clamped && r.stop_reason.rfind("dxgi", 0) == 0 && g.allocs == 0, "the allowance refused");
    // 9. a give-back whose unregistration fails: kept apart, counted, retried
    require(src.expand_ram_experts(fixed + 2 * region, nullptr, &prof_rank, on_gpu, nullptr, r, err) && r.steps == 2, err);
    g.fail_unregister = true;
    require(src.shrink_ram_experts(fixed + region, nullptr, r, err), err);
    st = check("stranded registered");
    require(r.new_stranded == 1 && st.stranded_regions == 1 && st.stranded_bytes >= region, "one region stranded, counted");
    require(st.physical_bytes >= st.resident_bytes + st.stranded_bytes, "stranded bytes are physical");
    require(src.elastic_resident_bytes() == fixed + region, "the stranded region serves nothing");
    g.fail_unregister = false;
    g.fail_free = true;   // the retry unregisters, then the free fails: stranded unregistered
    require(src.retry_stranded() == 0 && src.stranded_regions() == 1, "still held");
    g.fail_free = false;
    const int unreg = g.unregister_calls;
    require(src.retry_stranded() == 1 && src.stranded_regions() == 0 && src.stranded_bytes() == 0, "the retry gives it back");
    require(g.unregister_calls == unreg, "no second unregistration");
    check("retried");
    require(src.shrink_ram_experts(0, nullptr, r, err), err);
    check("end");
    require(g.live.empty(), "nothing left allocated");
    // 10. deferred free (P7-N2-3C): unregistered in the shrink, freed by the worker thread; held and counted until then
    g = Inject{};
    src.set_ram_deferred_free(true);
    require(src.expand_ram_experts(fixed + 2 * region, nullptr, &prof_rank, on_gpu, nullptr, r, err) && r.steps == 2, err);
    const FileExpertSource::RamStats q0 = src.ram_stats(on_gpu);
    require(q0.free_queued == 0 && q0.free_done == 0 && q0.free_failed == 0 && q0.free_last_done_ns == 0,
            "P8-1: nothing queued yet");
    g.free_delay_ms = 300;   // P8-1: slow frees: the shrink returns while they are in flight
    require(src.shrink_ram_experts(fixed, nullptr, r, err), err);
    require(r.deferred_free && r.free_queued_bytes >= 2 * region && r.steps == 2 && r.new_stranded == 0 &&
                g.unregister_calls == 2, "unregistered at once, the frees handed to the worker");
    require(src.elastic_resident_bytes() == fixed, "the given-back regions serve nothing");
    {   // P8-1: in flight: pending, counted as physical, the finished count below the queued one
        const basalt::core::FreeProgress p0 = src.free_progress();
        const FileExpertSource::RamStats f = src.ram_stats(on_gpu);
        require(p0.pending > 0 && f.pending_free_bytes > 0 && f.free_queued == 2 && p0.done < 2 && f.free_done < 2 &&
                    p0.failed == 0 && f.free_failed == 0 && f.free_seq > q0.free_seq && f.free_last_queued_ns > 0 &&
                    f.physical_bytes >= f.resident_bytes + f.pending_free_bytes,
                "P8-1: the frees in flight are pending, counted and not finished");
        // the engine's look between windows (free_note_look), every 5 ms while the frees run: the RAM tier (its walk,
        // ram_stats, which numbers each reading) is read once, for the line, never while one of the two is done
        basalt::core::FreeNoteMark mark;
        int looks = 0, partial_looks = 0, reads = 0;
        FileExpertSource::RamStats e;
        const auto read = [&] {
            ++reads;
            return src.ram_stats(on_gpu);
        };
        for (;;) {
            const basalt::core::FreeProgress p = src.free_progress();
            ++looks;
            if (p.done == 1 && p.pending > 0) ++partial_looks;
            if (basalt::core::free_note_look(p, mark, read, e)) break;
            require(looks < 4000, "P8-1: the frees end");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(reads == 1 && partial_looks > 0 && e.free_seq == f.free_seq + 1 && mark.done == 2 && mark.failed == 0,
                "P8-1: a partial free reads the counters only; the tier is read once, for the line");
        require(e.free_done == 2 && e.free_queued == 2 && e.free_failed == 0 && e.pending_free_bytes == 0 &&
                    e.free_last_done_ns >= e.free_last_queued_ns &&
                    e.physical_bytes + f.pending_free_bytes == f.physical_bytes,
                "P8-1: both finished: nothing pending, the counts and the later reading's number moved");
        for (int i = 0; i < 20; ++i) require(!basalt::core::free_note_look(src.free_progress(), mark, read, e), "told once");
        require(reads == 1, "P8-1: nothing more ended: no further read of the tier");
        std::printf("  P8-1 RAM_FREE look: %d looks (%d with one of two done), 1 read of the tier\n", looks,
                    partial_looks);
    }
    g.free_delay_ms = 0;
    src.wait_free_idle();
    st = check("deferred freed");
    require(g.frees == 2 && st.pending_free_bytes == 0 && st.async_frees >= 2 && g.live.empty(), "the worker freed both");
    // a free that fails on the worker: stranded unregistered, counted, freed by the retry (no second unregistration)
    require(src.expand_ram_experts(fixed + region, nullptr, &prof_rank, on_gpu, nullptr, r, err) && r.steps == 1, err);
    g.fail_free = true;
    require(src.shrink_ram_experts(fixed, nullptr, r, err) && r.deferred_free, err);
    src.wait_free_idle();
    st = src.ram_stats(on_gpu);
    require(st.stranded_regions == 1 && st.stranded_bytes >= region && st.physical_bytes >= st.resident_bytes + st.stranded_bytes,
            "a failed deferred free is held and counted");
    require(st.free_queued == 3 && st.free_done == 3 && st.free_failed == 1 && st.pending_free_bytes == 0,
            "P8-1: a failed free is finished and counted as failed (held as stranded, not pending)");
    {   // P8-1: a failed free is told at once: one read of the tier, then none (the mark of the two frees above)
        basalt::core::FreeNoteMark mark{2, 0};
        int reads = 0;
        FileExpertSource::RamStats n;
        const auto read = [&] {
            ++reads;
            return src.ram_stats(on_gpu);
        };
        require(basalt::core::free_note_look(src.free_progress(), mark, read, n) && reads == 1 && n.free_failed == 1 &&
                    n.stranded_regions == 1 && mark.done == 3 && mark.failed == 1,
                "P8-1: the failed free is due: the tier read once");
        require(!basalt::core::free_note_look(src.free_progress(), mark, read, n) && reads == 1,
                "P8-1: the failure told once");
    }
    g.fail_free = false;
    const int unreg2 = g.unregister_calls;
    require(src.retry_stranded() == 1 && src.stranded_regions() == 0 && src.stranded_bytes() == 0, "the retry frees it");
    require(g.unregister_calls == unreg2 && g.live.empty(), "no second unregistration, nothing left");
    check("deferred retried");
    // a growth waits for the frees in flight
    require(src.expand_ram_experts(fixed + region, nullptr, &prof_rank, on_gpu, nullptr, r, err), err);
    require(src.shrink_ram_experts(fixed, nullptr, r, err), err);
    require(src.expand_ram_experts(fixed + region, nullptr, &prof_rank, on_gpu, nullptr, r, err), err);
    require(src.pending_free_bytes() == 0, "a growth waited for the frees in flight");
    require(src.shrink_ram_experts(fixed, nullptr, r, err), err);
    // a stepped shrink (P7-N2-3C): at most the step in all, but at least one region; a region is never split
    require(src.expand_ram_experts(fixed + 3 * region, nullptr, &prof_rank, on_gpu, nullptr, r, err) && r.steps == 3, err);
    const uint64_t grown = src.elastic_resident_bytes();
    require(src.shrink_ram_experts(fixed, nullptr, r, err, region + region / 2) && r.steps == 1 && !r.clamped,
            "one region and a half of a step: one region");
    require(src.elastic_resident_bytes() < grown && src.elastic_resident_bytes() > fixed, "the rest is kept for the next step");
    require(src.shrink_ram_experts(fixed, nullptr, r, err, region / 2) && r.steps == 1, "a step under a region: one region");
    require(src.shrink_ram_experts(fixed, nullptr, r, err, 4 * region) && r.steps == 1 &&
                src.elastic_resident_bytes() == fixed, "the last region, the target reached");
    src.set_ram_deferred_free(false);   // drains the worker
    check("deferred end");
    require(g.live.empty() && g.allocs == g.frees, "every allocation freed once");
    detail::set_dyn_host_ops(nullptr);
    std::puts("file_expert_ram_dynamic_test: OK");
    return 0;
}

}  // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        detail::set_dyn_host_ops(nullptr);
        std::fprintf(stderr, "file_expert_ram_dynamic_test: FAILED: %s\n", e.what());
        return 1;
    }
}
