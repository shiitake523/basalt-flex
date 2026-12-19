// P8-1 B-1/B-2: the background growth on the CPU (no CUDA entry point is reached: the host calls are mocks).
//   - the ledgers: one resource's parts (reserved == consumed + unconsumed + quarantined + returned + transferred),
//     the three of a preparation (RAM, commit, DXGI) moved together, failed moves detected and sticky, observed
//     balanced at every point while the worker runs
//   - GrowPrep: the paced, non-contiguous, unbuffered read of a real file, its pace (the gap, the bandwidth cap and a
//     cap wait a cancellation ends at once), short and failed reads, a cancellation (no free while a read runs),
//     nothing of the worker's read before join, the registration (mode A, mode B on the engine thread) and its
//     failures (Fatal: never given back, not even by the destructor)
//   - FileExpertSource::grow_plan / grow_publish: experts that moved meanwhile left out (why: RAM or GPU), all moved,
//     a structural change, budget and cancellation
//   - GrowBgDriver (the engine's state machine with fake hooks): start, preparing, waiting, publication in modes A
//     and B; every way out (request end, expiry, a RAM or VRAM command's priority, a superseding ticket, the hold, a
//     test delay, the destructor); refusals at start and publication; faults (Fatal, a failed give-back, books that
//     disagree, an unpublished region referenced) with nothing given back after them
//   - GrowDiag: routed entries served from an unpublished range are counted (a pseudo illegal reference is caught)
//   - C-4 mode B (ram_grow_bg=2): no host call (registration, alias, unregistration, the admission sample) off the
//     engine thread on any path (ready, cancelled, RAM / VRAM priority, failed, destroyed); the boundary registers
//     once, after its drain; refusals unregister and free there; register and alias failures there are Fatal
// Subprocess modes (exit 86 expected, nothing freed or unregistered after the fault): bg_read_exc,
// bg_fatal_register, bg_fatal_alias, bg_release_fail, bg_shutdown_fatal, bg_ledger_broken, bg_fatal_register_b,
// bg_fatal_alias_b.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/grow_diag.hpp"
#include "basalt/core/ram_grow.hpp"
#include "basalt/core/ram_grow_bg.hpp"
#include "basalt/core/ram_grow_bg_driver.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

namespace basalt::core {
struct RamGrowFixture {
    static constexpr uint64_t blob = 1773568 - 17;
    static void init(FileExpertSource& s, const std::string& path) {
        s.set_ram_elastic(true);
        s.complement_ready_ = true;
        s.n_layers_ = 2;
        s.n_expert_ = 42;
        s.layer_blob_bytes_ = {blob, blob + 7};
        s.layer_offsets_ = {0, 42 * blob};
        s.mapped_bytes_ = 42 * (2 * blob + 7);
        s.complement_offsets_.assign(84, s.kNoComplement);
        s.path_ = path;
    }
    static void adaptive_swap(FileExpertSource& s) { ++s.places_gen_; }   // what spare_land etc. advance
    static void strand(FileExpertSource& s) {
        detail::HomeRegion r;
        r.dynamic = true;
        r.arena = (void*) 0x1000;
        r.alloc_bytes = 2 << 20;
        r.state = detail::DynState::StrandedUnregistered;
        s.stranded_.push_back(r);
    }
    static void unstrand(FileExpertSource& s) { s.stranded_.clear(); }
    static auto places(const FileExpertSource& s) { return s.complement_offsets_; }
    static void set_place(FileExpertSource& s, size_t i, uint64_t v) { s.complement_offsets_[i] = v; }
    static uint64_t none() { return FileExpertSource::kNoComplement; }
};
}  // namespace basalt::core

using namespace basalt::core;
using Source = FileExpertSource;
using Step = Source::GrowStep;

static std::atomic<int> allocations{0}, frees{0}, registrations{0}, unpins{0};
static std::atomic<bool> reading{false}, poison{false}, fail_register{false}, fail_alias{false}, fail_alloc{false};
static std::atomic<bool> fail_unpin{false}, trap_on_fail{false};
static std::atomic<int> unsafe{0};
// C-4: the host calls the mocks stand for (cudaHostRegister, cudaHostGetDevicePointer, cudaHostUnregister) and the
// admission sample (NVML, DXGI) counted when made off the engine (main) thread
static std::thread::id engine_thread;
static std::atomic<int> off_thread{0}, aliases{0};
static void on_host_call() {
    if (std::this_thread::get_id() != engine_thread) ++off_thread;
}
static void action() {
    if (poison.load()) { std::puts("UNSAFE cleanup or reuse"); std::fflush(stdout); std::_Exit(99); }
}
static void arm_trap() {
    poison = true;
    std::puts("DMA unknown, armed cleanup trap");
    std::fflush(stdout);
}
static const detail::DynHostOps mock{
    [](uint64_t n) -> void* {
        action();
        if (fail_alloc.load()) return nullptr;
        ++allocations;
        return ::operator new((size_t) n, std::align_val_t(2097152));
    },
    [](void* p) {
        action();
        if (reading.load()) ++unsafe;   // a free while a read of the region is in flight
        ++frees;
        ::operator delete(p, std::align_val_t(2097152));
        return true;
    },
    [](void*, uint64_t) {
        on_host_call();
        ++registrations;
        if (fail_register.load() && trap_on_fail.load()) arm_trap();
        return !fail_register.load();
    },
    [](void* p, const uint8_t** d) {
        on_host_call();
        ++aliases;
        *d = (uint8_t*) p;
        if (fail_alias.load() && trap_on_fail.load()) arm_trap();
        return !fail_alias.load();
    },
    [](void*) {
        on_host_call();
        action();
        if (fail_unpin.load()) {
            if (trap_on_fail.load()) arm_trap();
            return false;
        }
        ++unpins;
        return true;
    },
    nullptr,
    nullptr,
};

static std::string file_path = "ram_grow_bg_fixture.bin";
static std::vector<uint8_t> file_bytes;
static uint8_t byte_at(uint64_t i) { return (uint8_t) ((i * 2654435761u) >> 13); }

static void make_file(uint64_t n) {
    file_bytes.resize((size_t) n);
    for (uint64_t i = 0; i < n; ++i) file_bytes[(size_t) i] = byte_at(i);
    std::FILE* f = std::fopen(file_path.c_str(), "wb");
    CHECK(f && std::fwrite(file_bytes.data(), 1, file_bytes.size(), f) == file_bytes.size());
    std::fclose(f);
}

static bool wait_done(GrowPrep& p, int ms = 20000) {
    for (int i = 0; i < ms && p.running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return !p.running();
}

static int64_t now_ns() { return grow_time_ns(); }
static constexpr uint64_t kAlloc64 = 64ull << 20;   // 37 experts of 1,773,568 bytes, rounded up to 2 MiB

// ------------------------------------------------------------------------------------------------ ledgers
static void ledger_test() {
    PrepLedger l;
    CHECK(l.balanced() && l.open(584ull << 20) && !l.open(1));
    CHECK(l.consume(64ull << 20) && l.balanced() && l.consumed == (64ull << 20));
    CHECK(!l.consume(1024ull << 20) && l.balanced());          // more than is unconsumed: refused, nothing moved
    CHECK(l.give_back(32ull << 20) && l.balanced() && l.returned == (32ull << 20));
    CHECK(l.quarantine(16ull << 20) && l.balanced() && l.quarantined == (16ull << 20));
    CHECK(!l.give_back(64ull << 20) && l.balanced());
    CHECK(!l.close() && !l.closed);                              // 16 MiB still consumed: not the end
    CHECK(l.give_back(16ull << 20) && l.close() && l.closed && l.unconsumed == 0 && l.balanced() && !l.consume(1));
    CHECK(l.reserved == l.consumed + l.unconsumed + l.quarantined + l.returned + l.transferred && l.transferred == 0);
    PrepLedger pub;   // a publication: what was consumed is the live placement's (transferred), the rest returns
    CHECK(pub.open(386ull << 20) && pub.consume(64ull << 20) && pub.transfer() && pub.close());
    CHECK(pub.balanced() && pub.consumed == 0 && pub.transferred == (64ull << 20) && pub.returned == (322ull << 20));
    // the three of a preparation
    PrepLedgers b;
    CHECK(b.open(386ull << 20, 386ull << 20, kAlloc64) && !b.open(1, 1, 1) && b.broken());   // a second open: broken
    PrepLedgers z;
    CHECK(z.open(386ull << 20, 386ull << 20, kAlloc64));
    CHECK(z.take_alloc(kAlloc64) && z.take_register(kAlloc64));
    auto s = z.snapshot();
    CHECK(s.balanced() && s.ram.consumed == kAlloc64 && s.commit.consumed == kAlloc64 && s.dxgi.consumed == kAlloc64);
    CHECK(!z.close());                                              // a region still held: refused, and broken
    CHECK(z.broken() && !z.snapshot().balanced());
    PrepLedgers y;
    CHECK(y.open(386ull << 20, 32ull << 20, kAlloc64));
    CHECK(!y.take_alloc(kAlloc64) && y.broken());                   // commit cannot cover it: neither axis moves
    s = y.snapshot();
    CHECK(s.ram.consumed == 0 && s.commit.consumed == 0);
    PrepLedgers x;
    CHECK(x.open(386ull << 20, 386ull << 20, kAlloc64) && x.take_alloc(kAlloc64) && x.take_register(kAlloc64));
    CHECK(x.give_back_register(kAlloc64) && x.quarantine_alloc(kAlloc64) && x.close() && !x.broken());
    s = x.snapshot();
    CHECK(s.balanced() && s.ram.quarantined == kAlloc64 && s.dxgi.returned == kAlloc64 && s.ram.returned == (322ull << 20));
    PrepLedgers w;
    CHECK(w.open(386ull << 20, 386ull << 20, kAlloc64));
    w.break_next_for_test();
    CHECK(!w.take_alloc(kAlloc64) && w.broken() && !w.snapshot().balanced());
    std::puts("ledger: five parts balance at every step; three axes move together; a refused move is sticky");
}

// items at sector-aligned and unaligned offsets and lengths, scattered and out of file order
static std::vector<PrepItem> scattered(uint64_t& region) {
    std::vector<PrepItem> items;
    const uint64_t offs[] = {5 * 4096, 123457, 3ull << 20, 999999, 7ull << 20, 64};
    const uint64_t lens[] = {8 * 4096, 1773551, 1773568, 4096 + 13, 2ull << 20, 300000};
    uint64_t at = 0;
    for (int i = 0; i < 6; ++i) {
        items.push_back({offs[i], lens[i], at});
        at += (lens[i] + 4095) / 4096 * 4096;
    }
    region = at;
    return items;
}

static PrepJob scattered_job() {
    uint64_t region = 0;
    PrepJob job;
    job.path = file_path;
    job.items = scattered(region);
    job.region_bytes = region;
    job.reserve_ram = job.reserve_commit = 386ull << 20;
    job.reserve_dxgi = (region + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    return job;
}

static void read_test() {
    make_file(12ull << 20);
    PrepJob job = scattered_job();
    job.pace.chunk = 1ull << 20;   // small chunks: several pauses
    job.pace.gap_us = 2000;
    job.pace.cap_bps = 0;
    const int a0 = allocations, f0 = frees;
    {
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err));
        CHECK(wait_done(p));
        p.join();
        CHECK(p.state() == PrepState::Ready && p.result().reason == "read" && !p.result().registered_here);
        const auto& r = *p.region();
        CHECK(r.arena && r.bytes == job.region_bytes && r.alloc_bytes == job.reserve_dxgi);
        CHECK(!r.registered && r.state == detail::DynState::Draining);
        for (const auto& it : job.items)
            CHECK(std::memcmp((const uint8_t*) r.arena + it.at, file_bytes.data() + it.file, (size_t) it.bytes) == 0);
        const auto& pc = p.result().pace;
        CHECK(pc.items == 6 && pc.direct >= 1 && pc.bounced >= 1 && pc.pieces >= 6);
        uint64_t want = 0;
        for (const auto& it : job.items) want += it.bytes;
        CHECK(pc.bytes == want && pc.chunks >= want / job.pace.chunk);
        CHECK(pc.sleep_ns >= (int64_t) pc.chunks * 1900000 && pc.cap_ns == 0);   // every chunk paused, the last too
        const auto s = p.ledgers().snapshot();
        CHECK(s.balanced() && s.ram.consumed == r.alloc_bytes && s.commit.consumed == r.alloc_bytes && s.dxgi.consumed == 0);
        // F-2 timing: the start's readings bracket the thread's construction, in order, and the worker's marks follow
        const PrepStartProbe& sp = p.probe;
        const PrepResult& pr = p.result();
        CHECK(sp.thread_begin_ns >= p.started_ns && sp.thread_end_ns >= sp.thread_begin_ns);
        CHECK(sp.faults_after >= sp.faults_before);
#ifdef _WIN32
        CHECK(sp.faults_before > 0 && sp.ws_mib_before > 0 && sp.avail_mib_before > 0);   // every fault, WS, Available
        CHECK(sp.kernel_ns_before >= 0 && sp.kernel_ns_after >= sp.kernel_ns_before);   // Linux: one total (user)
#endif
        CHECK(sp.user_ns_before >= 0 && sp.user_ns_after >= sp.user_ns_before);
        CHECK(pr.worker_first_ns >= sp.thread_begin_ns && pr.alloc_begin_ns >= pr.worker_first_ns);
        CHECK(pr.open_begin_ns >= pr.alloc_begin_ns && pr.read_begin_ns >= pr.open_begin_ns);
        std::printf("start: thread %.3f ms, worker first +%.3f ms, faults +%llu, kernel +%.1f ms, user +%.1f ms\n",
                    (sp.thread_end_ns - sp.thread_begin_ns) / 1e6, (pr.worker_first_ns - sp.thread_begin_ns) / 1e6,
                    sp.faults_after - sp.faults_before, (sp.kernel_ns_after - sp.kernel_ns_before) / 1e6,
                    (sp.user_ns_after - sp.user_ns_before) / 1e6);
        std::printf("read: %llu items, %llu direct, %llu bounced, %llu chunks, wall %.1f ms, sleep %.1f ms "
                    "(min %.2f max %.2f ms per chunk)\n", (unsigned long long) pc.items, (unsigned long long) pc.direct,
                    (unsigned long long) pc.bounced, (unsigned long long) pc.chunks, pc.wall_ns / 1e6,
                    pc.sleep_ns / 1e6, pc.sleep_min_ns / 1e6, pc.sleep_max_ns / 1e6);
        CHECK(p.release() == PrepRelease::Released && !p.region()->arena);
        CHECK(p.close_ledgers() && p.ledgers().snapshot().balanced() && p.ledgers().snapshot().ram.returned == (386ull << 20));
    }
    CHECK(allocations == a0 + 1 && frees == f0 + 1);
    // the bandwidth cap: 7 MiB at 64 MiB/s takes ~110 ms whatever the gap (here none)
    job.pace = PaceParams{};
    job.pace.chunk = 1ull << 20;
    job.pace.gap_us = 0;
    job.pace.cap_bps = 64ull << 20;
    {
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err) && wait_done(p));
        p.join();
        const auto& pc = p.result().pace;
        const double floor_ms = (double) pc.bytes / (double) job.pace.cap_bps * 1e3;
        CHECK(p.state() == PrepState::Ready && pc.cap_ns > 0 && pc.sleep_ns == 0);
        CHECK(pc.wall_ns / 1e6 >= floor_ms * 0.97);
        std::printf("cap: %.1f MiB at 64 MiB/s: wall %.1f ms (floor %.1f ms), cap wait %.1f ms\n",
                    pc.bytes / 1048576.0, pc.wall_ns / 1e6, floor_ms, pc.cap_ns / 1e6);
    }
    // a short read (past the file's end) fails the preparation; no buffered fallback
    {
        PrepJob bad = job;
        bad.pace = PaceParams{};
        bad.items.push_back({(12ull << 20) - 1000, 5000, bad.region_bytes});
        bad.region_bytes += 8192;
        GrowPrep p;
        std::string err;
        CHECK(p.start(bad, err) && wait_done(p));
        p.join();
        CHECK(p.state() == PrepState::Failed && p.result().reason == "short_read");
        CHECK(p.release() == PrepRelease::Released && p.close_ledgers());
    }
    // a file that cannot be opened unbuffered fails it too
    {
        PrepJob bad = job;
        bad.path = "no_such_ram_grow_bg_file.bin";
        GrowPrep p;
        std::string err;
        CHECK(p.start(bad, err) && wait_done(p));
        p.join();
        CHECK(p.state() == PrepState::Failed && p.result().reason == "read_open");
    }
    // an allocation that fails: nothing consumed, nothing to free
    {
        fail_alloc = true;
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err) && wait_done(p));
        p.join();
        fail_alloc = false;
        CHECK(p.state() == PrepState::Failed && p.result().reason == "allocation" && !p.region()->arena);
        CHECK(p.ledgers().snapshot().ram.consumed == 0 && p.close_ledgers());
    }
    // reservations smaller than the allocation are refused before any thread starts
    {
        PrepJob bad = job;
        bad.reserve_dxgi = 1;
        GrowPrep p;
        std::string err;
        CHECK(!p.start(bad, err) && err == "reserve" && p.state() == PrepState::Idle);
    }
    std::puts("read: scattered unaligned items land byte for byte; gap and cap pace it; short read, open and "
              "allocation fail it");
}

// Nothing of the worker's is read before join; the ledgers can be read at any time and balance at every point.
static void thread_test() {
    PrepJob job = scattered_job();
    job.pace.chunk = 1ull << 20;
    job.pace.gap_us = 0;
    job.pace.cap_bps = 0;
    std::atomic<int> pieces{0};
    job.read_hook = [&](uint8_t* dst, uint64_t off, uint64_t n) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::memcpy(dst, file_bytes.data() + off, (size_t) n);
        ++pieces;
        return true;
    };
    GrowPrep p;
    std::string err;
    CHECK(p.start(job, err));
    int64_t snaps = 0, held = 0, refused = 0;
    const int f0 = frees, u0 = unpins;
    while (p.running()) {
        CHECK(p.region() == nullptr && p.result().reason.empty() && p.result().pace.bytes == 0);
        // a give-back before join is refused without reading the region the worker writes (no free, no unpin)
        double ms[2] = {7, 7};
        CHECK(p.release(ms) == PrepRelease::RefusedNotJoined && ms[0] == 7 && ms[1] == 7);
        ++refused;
        const auto s = p.ledgers().snapshot();
        CHECK(s.balanced() && (s.ram.consumed == 0 || s.ram.consumed == job.reserve_dxgi) &&
              s.ram.consumed == s.commit.consumed && s.dxgi.consumed == 0);
        held += s.ram.consumed ? 1 : 0;
        ++snaps;
    }
    CHECK(frees == f0 && unpins == u0 && refused > 0);
    // cancelled but not yet joined: still refused
    p.cancel();
    CHECK(p.joined() || p.release() == PrepRelease::RefusedNotJoined);
    p.join();
    CHECK(p.state() == PrepState::Ready || p.state() == PrepState::Cancelled);
    CHECK(p.region() && p.result().pace.pieces == (uint64_t) pieces.load());
    CHECK(held > 0);   // the allocation's books seen from this thread while the worker ran
    CHECK(p.release() == PrepRelease::Released && p.close_ledgers());
    std::printf("threads: %lld snapshots while it ran, all balanced; %lld give-backs before join refused untouched; "
                "the region and results only after join\n", (long long) snaps, (long long) refused);
}

static void cancel_test() {
    PrepJob job = scattered_job();
    job.pace.chunk = 1ull << 20;
    std::atomic<int> started{0};
    job.read_hook = [&](uint8_t* dst, uint64_t off, uint64_t n) {
        reading.store(true);
        ++started;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));   // a slow drive
        std::memcpy(dst, file_bytes.data() + off, (size_t) n);
        reading.store(false);
        return true;
    };
    unsafe = 0;
    const int f0 = frees;
    {
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err));
        while (started.load() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        p.cancel();
        p.join();   // waits for the read in flight
        CHECK(p.state() == PrepState::Cancelled && !reading.load());
        CHECK(p.release() == PrepRelease::Released && p.close_ledgers());
    }
    CHECK(unsafe == 0 && frees == f0 + 1);
    // the destructor of a running preparation: cancels, joins, then frees
    started = 0;
    {
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err));
        while (started.load() < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(unsafe == 0 && frees == f0 + 2);
    // a failed read
    job.read_hook = [&](uint8_t*, uint64_t, uint64_t) { return false; };
    {
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err) && wait_done(p));
        p.join();
        CHECK(p.state() == PrepState::Failed && p.result().reason == "read");
    }
    CHECK(frees == f0 + 3);
    // a long bandwidth wait ends at once on a cancellation (7 MiB at 1 MiB/s would take 7 s)
    job = scattered_job();
    job.pace.chunk = 1ull << 20;
    job.pace.gap_us = 0;
    job.pace.cap_bps = 1ull << 20;
    {
        GrowPrep p;
        std::string err;
        CHECK(p.start(job, err));
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const int64_t t0 = now_ns();
        p.cancel();
        p.join();
        const double ms = (now_ns() - t0) / 1e6;
        CHECK(p.state() == PrepState::Cancelled && ms < 250.0);
        std::printf("cancel: a cap wait ended %.2f ms after the cancellation\n", ms);
        CHECK(p.release() == PrepRelease::Released && p.close_ledgers());
    }
    std::puts("cancel: the worker stops between pieces, join waits for the read in flight; no free before it ends");
}

static void register_test() {
    PrepJob job = scattered_job();
    job.register_here = true;
    job.device = -1;
    std::atomic<bool> admit{true};
    job.admit_register = [&] { return admit.load(); };
    const auto run = [&](PrepState want, const char* why, bool registered) {
        auto p = std::make_unique<GrowPrep>();
        std::string err;
        CHECK(p->start(job, err) && wait_done(*p));
        p->join();
        if (p->state() != want || p->result().reason != why)
            std::fprintf(stderr, "state=%s reason=%s\n", prep_state_name(p->state()), p->result().reason.c_str());
        CHECK(p->state() == want && p->result().reason == why && p->region()->registered == registered);
        if (want == PrepState::Fatal) {
            // never given back here: release refuses, the destructor leaves it held
            const int f = frees, u = unpins;
            CHECK(p->release() == PrepRelease::RefusedFatal && p->region()->arena != nullptr);
            CHECK(frees == f && unpins == u);
            (void) p.release();   // the process would retire; the test leaks the region rather than free it
            return;
        }
        CHECK(p->release() == PrepRelease::Released && p->close_ledgers());
        const auto s = p->ledgers().snapshot();
        CHECK(s.balanced() && s.dxgi.returned == s.dxgi.reserved && s.ram.returned == s.ram.reserved);
    };
    const int r0 = registrations, u0 = unpins;
    run(PrepState::Ready, "registered", true);
    CHECK(registrations == r0 + 1 && unpins == u0 + 1);
    admit = false;
    run(PrepState::Failed, "registration_budget", false);
    CHECK(registrations == r0 + 1);
    admit = true;
    fail_register = true;
    run(PrepState::Fatal, "register", false);   // mocks fail cleanly; the real call would strand the region
    fail_register = false;
    fail_alias = true;
    run(PrepState::Fatal, "alias", true);
    fail_alias = false;
    // the destructor of a Fatal preparation does not give it back either
    {
        const int f = frees, u = unpins;
        fail_alias = true;
        {
            GrowPrep p;
            std::string err;
            CHECK(p.start(job, err) && wait_done(p));
            p.join();
            CHECK(p.state() == PrepState::Fatal);
        }
        fail_alias = false;
        CHECK(frees == f && unpins == u);
    }
    // mode B: the engine thread registers after join
    {
        PrepJob b = job;
        b.register_here = false;
        GrowPrep p;
        std::string err;
        CHECK(p.start(b, err) && wait_done(p));
        CHECK(p.register_now() == PrepState::Failed);   // not joined yet: refused
        p.join();
        const int r1 = registrations;
        CHECK(p.register_now() == PrepState::Ready && registrations == r1 + 1 && p.region()->pinned);
        CHECK(p.ledgers().snapshot().dxgi.consumed == p.region()->alloc_bytes);
        CHECK(p.release() == PrepRelease::Released && p.close_ledgers() && p.ledgers().snapshot().balanced());
    }
    std::puts("register: mode A on the worker, mode B after join; budget refusal; register and alias failures are "
              "Fatal and never given back (release and destructor)");
}

static void freshness_test() {
    GrowSample s;
    const int64_t t = 10'000'000'000LL;
    s.nvml_at = s.ram_at = s.commit_at = s.dxgi_at = t;
    s.limit = 64ull << 30;
    s.commit = 32ull << 30;
    s.nvml = 2ull << 30;
    s.ram = 7000ull << 20;
    s.dxgi = 512ull << 20;
    CHECK(s.fresh(t + 100'000'000) && !s.fresh(t + 100'000'001));
    CHECK(s.allows(t + 1, false, true, 256ull << 20));
    s.ram = (6144ull << 20) - 1;
    CHECK(!s.allows(t + 1, false, true, 256ull << 20));
    s.ram = 7000ull << 20;
    CHECK(!s.allows(t + 100'000'001, false, true, 256ull << 20));   // stale
    s.ram = (6144ull + 583ull) << 20;
    CHECK(!s.allows(t + 1, true, false, 256ull << 20));
    s.ram = (6144ull + 584ull) << 20;
    s.dxgi = (256ull + 256ull) << 20;
    CHECK(s.allows(t + 1, true, false, 256ull << 20));
    std::puts("freshness: a sample older than 100 ms refuses; publication checks the floor, allocation the reserve");
}

static Step armed(bool budget = true, bool commit = true) {
    Step st;
    st.admit = [budget](Step::Phase) { return budget; };
    st.commit = [commit](const std::function<void()>& publish) {
        if (!commit) return false;
        publish();
        return true;
    };
    return st;
}

// a prepared region for a plan, filled from the file and "registered" by the mocks
static detail::HomeRegion prepare(const Source::GrowPlan& plan, bool mode_a = true) {
    PrepJob job;
    job.path = plan.path;
    job.region_bytes = plan.bytes;
    for (const auto& it : plan.items) job.items.push_back({it.file, it.size, it.at});
    job.register_here = mode_a;
    job.pace.gap_us = 0;
    job.pace.cap_bps = 0;
    job.reserve_ram = job.reserve_commit = 1024ull << 20;
    job.reserve_dxgi = 512ull << 20;
    GrowPrep p;
    std::string err;
    CHECK(p.start(job, err) && wait_done(p));
    p.join();
    CHECK(p.state() == PrepState::Ready);
    detail::HomeRegion r = *p.region();
    *p.region() = detail::HomeRegion{};   // handed over
    if (!mode_a) {   // mode B: the boundary registers
        r.registered = detail::ops().host_register(r.arena, r.alloc_bytes);
        const uint8_t* d = nullptr;
        r.pinned = detail::ops().device_pointer(r.arena, &d) && d;
        r.device = d;
    }
    return r;
}

static void publish_test() {
    make_file(42ull * (2 * RamGrowFixture::blob + 7) + 4096);
    Source src;
    RamGrowFixture::init(src, file_path);
    std::vector<int> gpu_set;
    const auto gpu = [&](int l, int e) {
        if (l == 0 && e == 0) return true;
        for (int k : gpu_set) if (k == l * 1000 + e) return true;
        return false;
    };
    std::vector<float> usage(84);
    usage[83] = 99;
    std::vector<int32_t> rank(84, 10);
    rank[11] = 0;
    std::string why;
    Source::GrowPlan plan;
    CHECK(src.grow_plan(&usage, &rank, gpu, 64ull << 20, plan, why));
    CHECK(plan.items.size() == 37 && plan.bytes == 37 * 1773568ull && plan.path == file_path);
    CHECK(plan.items[0].layer == 1 && plan.items[0].expert == 41 && plan.items[1].layer == 0 && plan.items[1].expert == 11);
    CHECK(!src.grow_plan(&usage, &rank, gpu, 96ull << 20, plan, why) && why == "width");
    CHECK(src.grow_plan(&usage, &rank, gpu, 64ull << 20, plan, why));
    const auto lg0 = src.layout_generation(), pg0 = src.places_generation();
    CHECK(plan.layout_gen == lg0 && plan.places_gen == pg0);
    // an adaptive swap meanwhile, two planned experts promoted to the GPU and one given a RAM place: published
    // without them, each counted under its reason
    detail::HomeRegion r = prepare(plan);
    RamGrowFixture::adaptive_swap(src);
    gpu_set = {plan.items[3].layer * 1000 + plan.items[3].expert, plan.items[9].layer * 1000 + plan.items[9].expert};
    const size_t ram_idx = plan.items[5].index;
    RamGrowFixture::set_place(src, ram_idx, 0);
    const auto before = src.ram_stats(gpu);
    Step st = armed();
    CHECK(src.grow_publish(plan, r, gpu, st, why));
    RamGrowFixture::set_place(src, ram_idx, RamGrowFixture::none());   // the fake RAM place goes before any check
    CHECK(r.arena == nullptr && st.planned == 37 && st.skipped == 3 && st.skipped_gpu == 2 && st.skipped_ram == 1);
    uint64_t kept = 0;
    for (size_t i = 0; i < plan.items.size(); ++i)
        if (i != 3 && i != 9 && i != 5) kept += plan.items[i].size;
    CHECK(st.count == 34 && st.kept_bytes == kept && st.added == plan.bytes);
    const auto after = src.ram_stats(gpu);
    CHECK(after.regions == before.regions + 1 && src.check_places(why));
    CHECK(src.places_generation() == pg0 + 2 && src.layout_generation() == lg0 + 1);
    std::vector<uint32_t> mem, file;
    uint64_t mismatched = 9;
    CHECK(src.grown_bytes_match(st, mem, file, mismatched, why) && mismatched == 0 && mem.size() == 34);
    gpu_set.clear();
    // a structural change after the plan (a shrink) discards it; so does every planned expert having moved
    CHECK(src.grow_plan(&usage, &rank, gpu, 128ull << 20, plan, why));
    r = prepare(plan, false);
    Source::RamAdjustResult res;
    CHECK(src.shrink_ram_experts(0, nullptr, res, why) && src.check_places(why));
    const auto old = RamGrowFixture::places(src);
    st = armed();
    CHECK(!src.grow_publish(plan, r, gpu, st, why) && why == "layout_changed" && r.arena && !st.added);
    CHECK(RamGrowFixture::places(src) == old && detail::dyn_region_release(r) == detail::DynState::Released);
    CHECK(src.grow_plan(&usage, &rank, gpu, 64ull << 20, plan, why));
    r = prepare(plan);
    for (const auto& it : plan.items) gpu_set.push_back(it.layer * 1000 + it.expert);
    st = armed();
    CHECK(!src.grow_publish(plan, r, gpu, st, why) && why == "all_moved" && st.skipped == plan.items.size());
    CHECK(st.skipped_gpu == plan.items.size() && r.arena && RamGrowFixture::places(src) == old);
    CHECK(detail::dyn_region_release(r) == detail::DynState::Released);
    gpu_set.clear();
    // a publication's budget refused, a cancelled commit, a source not quiet: nothing changes
    CHECK(src.grow_plan(&usage, &rank, gpu, 64ull << 20, plan, why));
    r = prepare(plan);
    st = armed(false, true);
    CHECK(!src.grow_publish(plan, r, gpu, st, why) && why == "publish_budget" && r.arena);
    st = armed(true, false);
    CHECK(!src.grow_publish(plan, r, gpu, st, why) && why == "cancelled" && r.arena);
    RamGrowFixture::strand(src);
    st = armed();
    CHECK(!src.grow_publish(plan, r, gpu, st, why) && why == "stale" && r.arena);
    RamGrowFixture::unstrand(src);
    st = armed();
    CHECK(src.grow_publish(plan, r, gpu, st, why) && st.count == 37 && st.skipped == 0 && src.check_places(why));
    CHECK(src.shrink_ram_experts(0, nullptr, res, why) && src.check_places(why) && !src.ram_stats(gpu).physical_bytes);
    std::puts("publish: moved experts left out by reason (RAM, GPU); a shrink, all moved, the budget, a cancelled "
              "commit and a stranded region refuse it and change nothing");
}

// ------------------------------------------------------------------------------------------------ the driver
struct Rig {
    Source src;
    std::vector<int> gpu_set;
    std::vector<float> usage = std::vector<float>(84);
    std::vector<int32_t> rank = std::vector<int32_t>(84, 10);
    std::atomic<bool> admit[3] = {true, true, true};   // Allocate, Register, Publish
    bool stale_publish = false, commit_ok = true, diag = false;
    int64_t extra_scan = 0;
    std::string path_override;
    int faults = 0, published = 0, drains = 0, synced = 0;
    std::atomic<int> observed_register{0};
    std::string last_fault;
    std::vector<std::string> logs;
    UnpubRange unpub;
    bool real_fault = false;
    GrowFault gf;
    std::unique_ptr<GrowBgDriver> drv;
    GrowBgParams prm;

    Rig() {
        RamGrowFixture::init(src, file_path);
        usage[83] = 99;
        rank[11] = 0;
        prm.pace.gap_us = 0;
        prm.pace.cap_bps = 0;
    }
    bool gpu(int l, int e) const {
        if (l == 0 && e == 0) return true;
        for (int k : gpu_set) if (k == l * 1000 + e) return true;
        return false;
    }
    void make() {
        GrowBgHooks h;
        h.observe = [this](GrowSample& s, Step::Phase ph, uint64_t, uint64_t, uint64_t) {
            on_host_call();   // the real sample reads NVML and DXGI
            if (ph == Step::Register) ++observed_register;
            const int64_t t = now_ns() - (ph == Step::Publish && stale_publish ? 200'000'000 : 0);
            s.nvml_at = s.ram_at = s.commit_at = s.dxgi_at = t;
            s.decided_at = now_ns();
            return admit[ph].load();
        };
        h.drain = [this](bool sync, int64_t (&t)[7]) {
            ++drains;
            synced += sync ? 1 : 0;
            for (auto& x : t) x = now_ns();
        };
        h.on_gpu = [this](int32_t l, int32_t e) { return gpu(l, e); };
        h.plan = [this](Source::GrowPlan& plan, uint64_t width, std::string& why) {
            const bool ok = src.grow_plan(&usage, &rank, [this](int32_t l, int32_t e) { return gpu(l, e); }, width,
                                          plan, why);
            if (ok && !path_override.empty()) plan.path = path_override;
            return ok;
        };
        h.published = [this](const Step&, std::string&, int64_t&) { ++published; };
        h.fault = [this](const char* what) {
            ++faults;
            last_fault = what;
            if (real_fault) {
                std::fprintf(stderr, "RAM_GROW_FAULT stage=bg_%s code=0\n", what);
                gf.retire();
            }
        };
        h.log = [this](const std::string& line) { logs.push_back(line); };
        h.ram_words = [] { return std::string("ram_test=1 "); };
        if (diag) {
            h.unpub = &unpub;
            h.scan = [this](uintptr_t h0, uintptr_t h1, uintptr_t d0, uintptr_t d1) {
                return grow_diag_places_in(src, 2, 42, h0, h1, d0, d1) + extra_scan;
            };
        }
        drv = std::make_unique<GrowBgDriver>(src, std::move(h));
    }
    GrowCommit commit() {
        return [this](const std::function<void()>& publish) {
            if (!commit_ok) return false;
            publish();
            return true;
        };
    }
    int b(uint64_t ticket, int mode, std::string& reply, bool safe = true, uint64_t width = 64ull << 20,
          bool can_start = true) {
        reply.clear();
        return drv->step(ticket, width, mode, prm, commit(), reply, false, safe, can_start);
    }
    int cancel(uint64_t ticket, const char* cause, std::string& reply) {
        reply = cause;
        return drv->step(ticket, 64ull << 20, 1, prm, commit(), reply, true, false, true);
    }
    // boundaries until the preparation is no longer running (each a decode boundary: preparing)
    int until_ready(uint64_t ticket, int mode, std::string& reply, bool safe = true) {
        for (int i = 0; i < 20000; ++i) {
            GrowPrep* p = drv->prep_for_test();
            if (p && p->running()) {
                const int r = b(ticket, mode, reply, safe);
                CHECK(r == 0 && reply == "phase=preparing");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            return b(ticket, mode, reply, safe);
        }
        CHECK(false);
        return -2;
    }
    void empty_again() {
        std::string why;
        Source::RamAdjustResult res;
        CHECK(src.shrink_ram_experts(0, nullptr, res, why) && src.check_places(why));
        CHECK(src.ram_stats([this](int32_t l, int32_t e) { return gpu(l, e); }).physical_bytes == 0);
    }
};

static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }
static int64_t num(const std::string& s, const char* key) {
    const std::string k = std::string(" ") + key;
    const size_t at = s.find(k);
    return at == std::string::npos ? -1 : std::strtoll(s.c_str() + at + k.size(), nullptr, 10);
}

static void driver_publish_test() {
    // mode A, diagnostics on: started, preparing, published; ledgers to the live placement; the unpublished range
    // seen by no place before, by the published experts after
    {
        Rig r;
        r.diag = true;
        r.make();
        std::string reply;
        const int a0 = allocations, g0 = registrations;
        CHECK(r.b(1, 1, reply) == 0 && has(reply, "phase=started") && has(reply, "joined=0") && r.drv->active());
        CHECK(has(r.drv->words(), "ram_bg_mode=A") && has(r.drv->words(), "ram_bg_ram_reserved_mib=386"));
        CHECK(r.drains == 1 && r.synced == 0);
        CHECK(r.until_ready(1, 1, reply) == 1);
        if (!has(reply, "reason=ok")) std::fprintf(stderr, "%s\n", reply.c_str());
        CHECK(has(reply, "reason=ok") && has(reply, "loaded_experts=37") && has(reply, "mode=A"));
        CHECK(has(reply, "ledger_ram_transferred=67108864") && has(reply, "ledger_dxgi_transferred=67108864"));
        CHECK(has(reply, "ledger_commit_transferred=67108864") && has(reply, "ledger_balanced=1"));
        CHECK(has(reply, "pre_publish_places=0 post_publish_places=37") && has(reply, "unpub_routed_hits=0"));
        CHECK(num(reply, "kept_bytes=") > 0 && num(reply, "unused_bytes=") == (int64_t) kAlloc64 - num(reply, "kept_bytes="));
        CHECK(num(reply, "unused_dxgi_bytes=") == num(reply, "unused_bytes="));
        CHECK(!r.drv->active() && r.published == 1 && r.synced == 1 && !r.unpub.active());
        CHECK(allocations == a0 + 1 && registrations == g0 + 1 && r.faults == 0);
        r.empty_again();
    }
    // mode B: the registration at the publishing boundary only; two experts promoted meanwhile are left out
    {
        Rig r;
        r.make();
        std::string reply;
        const int g0 = registrations;
        CHECK(r.b(2, 2, reply) == 0);
        GrowPrep* p = r.drv->prep_for_test();
        CHECK(wait_done(*p));
        CHECK(registrations == g0);
        p->join();
        r.gpu_set = {1 * 1000 + 41, 0 * 1000 + 11};   // the two hottest planned experts, now on the GPU
        CHECK(r.b(2, 2, reply) == 1 && registrations == g0 + 1);
        CHECK(has(reply, "mode=B") && has(reply, "skipped_gpu=2") && has(reply, "loaded_experts=35"));
        CHECK(has(reply, "ledger_balanced=1") && num(reply, "register_ns=") >= 0 && num(reply, "prep_register_ns=") == 0);
        r.gpu_set.clear();
        r.empty_again();
    }
    // a test delay (and an unsafe boundary) keeps a ready region waiting; it publishes once the delay passed
    {
        Rig r;
        r.prm.publish_delay_ns = 60'000'000;
        r.make();
        std::string reply;
        CHECK(r.b(3, 1, reply) == 0);
        CHECK(wait_done(*r.drv->prep_for_test()));
        CHECK(r.b(3, 1, reply, false) == 0 && reply == "phase=waiting");
        CHECK(r.b(3, 1, reply) == 0 && reply == "phase=waiting");
        std::this_thread::sleep_for(std::chrono::milliseconds(70));
        CHECK(r.b(3, 1, reply) == 1 && has(reply, "reason=ok"));
        r.empty_again();
    }
    std::puts("driver: modes A and B publish (B registers at the boundary), moved experts left out, the ledgers "
              "transferred; the unpublished range had no place before and 37 after");
}

static void driver_exit_test() {
    const auto dropped_clean = [](Rig& r, const char* why) {
        CHECK(!r.logs.empty() && has(r.logs.back(), "RAM_GROW_BG_DROP") && has(r.logs.back(), why));
        CHECK(has(r.logs.back(), "ledger_balanced=1") && has(r.logs.back(), "drop_released=1"));
        const auto& d = r.drv->last_drop();
        CHECK(d.released && d.joined_ns >= d.enter_ns && d.done_ns >= d.joined_ns);
    };
    // the ticket's own end while the worker reads (a 1 MiB/s cap: it cannot finish): request end, expiry, unsafe
    for (const char* cause : {"cancelled", "expired", "stale_or_unsafe"}) {
        Rig r;
        r.prm.pace.cap_bps = 1ull << 20;
        r.prm.pace.chunk = 1ull << 20;
        r.make();
        std::string reply;
        const int f0 = frees;
        CHECK(r.b(10, 1, reply) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(r.b(10, 1, reply) == 0 && reply == "phase=preparing");
        CHECK(r.cancel(10, cause, reply) == -1 && has(reply, (std::string("reason=") + cause).c_str()));
        CHECK(has(reply, "drop_state_before=running") && has(reply, "drop_released=1") && frees == f0 + 1);
        dropped_clean(r, cause);
        CHECK(r.drv->last_drop().joined_ns - r.drv->last_drop().enter_ns < 250'000'000);   // the cap wait ended
        CHECK(!r.drv->active() && r.faults == 0);
    }
    // a RAM, VRAM, or EXPERT command's priority, then the ticket's next boundary reports it; a ready region too
    for (const char* why : {"ram_priority", "vram_priority", "expert_switch"}) {
        for (bool ready : {false, true}) {
            Rig r;
            if (!ready) { r.prm.pace.cap_bps = 1ull << 20; r.prm.pace.chunk = 1ull << 20; }
            r.make();
            std::string reply;
            const int f0 = frees, u0 = unpins;
            CHECK(r.b(11, 1, reply) == 0);
            if (ready) CHECK(wait_done(*r.drv->prep_for_test()));
            r.drv->drop(why);
            CHECK(r.drv->active() && frees == f0 + 1 && unpins == u0 + (ready ? 1 : 0));
            dropped_clean(r, why);
            CHECK(r.b(11, 1, reply) == -1 && has(reply, (std::string("reason=") + why).c_str()) && !r.drv->active());
            CHECK(has(r.drv->words(), "") && r.drv->words().empty());
        }
    }
    // a new ticket supersedes a held preparation
    {
        Rig r;
        r.prm.pace.cap_bps = 1ull << 20;
        r.prm.pace.chunk = 1ull << 20;
        r.make();
        std::string reply;
        CHECK(r.b(12, 1, reply) == 0);
        CHECK(r.b(13, 1, reply) == 0 && has(reply, "phase=started"));
        dropped_clean(r, "superseded");
        CHECK(r.cancel(13, "cancelled", reply) == -1);
    }
    // the hold: a ready region and no safe boundary for longer than it
    {
        Rig r;
        r.prm.hold_ns = 40'000'000;
        r.make();
        std::string reply;
        CHECK(r.b(14, 1, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        CHECK(r.b(14, 1, reply, false) == 0 && reply == "phase=waiting");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(r.b(14, 1, reply, false) == -1 && has(reply, "reason=hold_expired"));
        dropped_clean(r, "hold_expired");
    }
    // the worker's own failures: a read, an allocation
    {
        Rig r;
        r.path_override = "no_such_ram_grow_bg_file.bin";
        r.make();
        std::string reply;
        const int f0 = frees;
        CHECK(r.b(15, 1, reply) == 0);
        CHECK(r.until_ready(15, 1, reply) == -1 && has(reply, "reason=read_open") && frees == f0 + 1);
        dropped_clean(r, "read_open");
    }
    {
        Rig r;
        r.make();
        std::string reply;
        fail_alloc = true;
        const int f0 = frees;
        CHECK(r.b(16, 1, reply) == 0);
        CHECK(r.until_ready(16, 1, reply) == -1 && has(reply, "reason=allocation") && frees == f0);
        fail_alloc = false;
    }
    // the destructor of a driver holding a preparation: dropped ("destroyed"), given back
    {
        const int f0 = frees;
        {
            Rig r;
            r.prm.pace.cap_bps = 1ull << 20;
            r.prm.pace.chunk = 1ull << 20;
            r.make();
            std::string reply;
            CHECK(r.b(17, 1, reply) == 0);
            r.drv.reset();
            CHECK(r.faults == 0 && !r.logs.empty() && has(r.logs.back(), "why=destroyed"));
        }
        CHECK(frees == f0 + 1);
    }
    std::puts("driver: request end, expiry, unsafe, RAM and VRAM priority (reading and ready), superseded, hold, "
              "read and allocation failures, destroyed: joined, given back, ledgers closed balanced");
}

static void driver_refusal_test() {
    // at the start: width, the engine's conditions, an unsafe boundary, admission and allocation budgets, not quiet
    {
        Rig r;
        r.make();
        std::string reply;
        CHECK(r.b(20, 1, reply, true, 96ull << 20) == -1 && reply == "reason=width");
        CHECK(r.b(20, 1, reply, true, 64ull << 20, false) == -1 && reply == "reason=not_ready");
        CHECK(r.b(20, 1, reply, false) == -1 && reply == "reason=stale_or_unsafe");
        r.admit[0] = false;
        CHECK(r.b(20, 1, reply) == -1 && reply == "reason=admission_budget");
        r.admit[0] = true;
        RamGrowFixture::strand(r.src);
        CHECK(r.b(20, 1, reply) == -1 && reply == "reason=not_quiet");
        RamGrowFixture::unstrand(r.src);
        CHECK(!r.drv->active() && allocations >= 0);
    }
    // at the publication: refused, the region given back, the ledgers returned
    struct Case { const char* name; const char* reason; };
    for (const Case c : {Case{"layout", "layout_changed"}, Case{"all_moved", "all_moved"},
                         Case{"budget", "publish_budget"}, Case{"stale", "cancelled"}, Case{"commit", "cancelled"}}) {
        Rig r;
        r.make();
        std::string reply;
        Source::RamAdjustResult res;
        std::string why;
        if (std::strcmp(c.name, "layout") == 0) {   // a published region first, then shrunk while the next prepares
            CHECK(r.b(21, 1, reply) == 0 && r.until_ready(21, 1, reply) == 1);
        }
        CHECK(r.b(22, 1, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        if (std::strcmp(c.name, "layout") == 0) CHECK(r.src.shrink_ram_experts(0, nullptr, res, why));
        const int f0 = frees, u0 = unpins;
        if (std::strcmp(c.name, "all_moved") == 0)
            for (int l = 0; l < 2; ++l)
                for (int e = 0; e < 42; ++e) r.gpu_set.push_back(l * 1000 + e);
        if (std::strcmp(c.name, "budget") == 0) r.admit[2] = false;
        if (std::strcmp(c.name, "stale") == 0) r.stale_publish = true;
        if (std::strcmp(c.name, "commit") == 0) r.commit_ok = false;
        const int out = r.b(22, 1, reply);
        if (out != -1 || !has(reply, (std::string("reason=") + c.reason).c_str()))
            std::fprintf(stderr, "%s: %d %s\n", c.name, out, reply.substr(0, 200).c_str());
        CHECK(out == -1 && has(reply, (std::string("reason=") + c.reason).c_str()));
        CHECK(frees == f0 + 1 && unpins == u0 + 1 && has(reply, "ledger_balanced=1") && has(reply, "ledger_ram_transferred=0"));
        CHECK(r.faults == 0 && !r.drv->active());
        r.gpu_set.clear();
        r.admit[2] = true;
        r.stale_publish = false;
        r.commit_ok = true;
        r.empty_again();
    }
    // a source that is not quiet at the publishing boundary, and a mode B registration budget: dropped
    {
        Rig r;
        r.make();
        std::string reply;
        CHECK(r.b(23, 1, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        RamGrowFixture::strand(r.src);
        CHECK(r.b(23, 1, reply) == -1 && has(reply, "reason=not_quiet"));
        RamGrowFixture::unstrand(r.src);
    }
    {
        Rig r;
        r.make();
        std::string reply;
        const int g0 = registrations;
        CHECK(r.b(24, 2, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        r.admit[1] = false;
        CHECK(r.b(24, 2, reply) == -1 && has(reply, "reason=registration_budget") && registrations == g0);
    }
    std::puts("driver: refusals at the start (width, conditions, unsafe, budgets, not quiet) and the publication "
              "(layout, all moved, budget, a stale sample, a cancelled commit, not quiet, B's registration budget)");
}

// P8-1 C-1: the low-use refusal (GrowBgParams::min_use_permille) and the plan's guard (experts treated as on the GPU)
static void driver_low_use_test() {
    const auto all_but_two = [](Rig& r) {   // every expert on the GPU but the two hottest planned ones
        r.gpu_set.clear();
        for (int l = 0; l < 2; ++l)
            for (int e = 0; e < 42; ++e)
                if (!(l == 1 && e == 41) && !(l == 0 && e == 11)) r.gpu_set.push_back(l * 1000 + e);
    };
    // on: 2 of 37 experts left (about 5 %) under 25 %: refused, the region given back, the ledgers returned
    {
        Rig r;
        r.prm.min_use_permille = 250;
        r.make();
        std::string reply;
        const int f0 = frees, u0 = unpins;
        CHECK(r.b(30, 1, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        const auto before = r.src.ram_stats([&r](int32_t l, int32_t e) { return r.gpu(l, e); });
        all_but_two(r);
        const int out = r.b(30, 1, reply);
        if (out != -1 || !has(reply, "reason=low_use")) std::fprintf(stderr, "low_use: %d %s\n", out, reply.substr(0, 300).c_str());
        CHECK(out == -1 && has(reply, "reason=low_use") && has(reply, "min_use_permille=250"));
        CHECK(num(reply, "use_permille=") >= 0 && num(reply, "use_permille=") < 250 && num(reply, "kept_bytes=") > 0);
        CHECK(has(reply, "skipped_gpu=35") && has(reply, "loaded_experts=0") && has(reply, "added_bytes=0"));
        CHECK(frees == f0 + 1 && unpins == u0 + 1 && has(reply, "ledger_balanced=1") && has(reply, "ledger_ram_transferred=0"));
        const auto after = r.src.ram_stats([&r](int32_t l, int32_t e) { return r.gpu(l, e); });
        CHECK(after.physical_bytes == before.physical_bytes && after.regions == before.regions);
        CHECK(after.dynamic_bytes == before.dynamic_bytes && r.published == 0 && r.faults == 0 && !r.drv->active());
        std::string why;
        CHECK(r.src.check_places(why));
        r.gpu_set.clear();
        r.empty_again();
    }
    // on: 35 of 37 left: published as before
    {
        Rig r;
        r.prm.min_use_permille = 250;
        r.make();
        std::string reply;
        CHECK(r.b(31, 1, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        r.gpu_set = {1 * 1000 + 41, 0 * 1000 + 11};
        CHECK(r.b(31, 1, reply) == 1 && has(reply, "reason=ok") && has(reply, "loaded_experts=35"));
        CHECK(num(reply, "use_permille=") >= 250 && has(reply, "min_use_permille=250") && r.published == 1);
        r.gpu_set.clear();
        r.empty_again();
    }
    // off (the default): the same 2 of 37 are published (B-1..B-4 behaviour unchanged)
    {
        Rig r;
        CHECK(r.prm.min_use_permille == 0);
        r.make();
        std::string reply;
        CHECK(r.b(32, 1, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        all_but_two(r);
        CHECK(r.b(32, 1, reply) == 1 && has(reply, "reason=ok") && has(reply, "loaded_experts=2"));
        CHECK(has(reply, "min_use_permille=0") && r.published == 1);
        r.gpu_set.clear();
        r.empty_again();
    }
    // the plan's guard: experts treated as on the GPU are never planned; the plan still fills its width with the
    // next ones, and the publication checks the real residents only (none of the guarded ones moved)
    {
        Rig r;
        std::string why;
        Source::GrowPlan base, guarded;
        CHECK(r.src.grow_plan(&r.usage, &r.rank, [&r](int32_t l, int32_t e) { return r.gpu(l, e); }, 64ull << 20,
                              base, why));
        const auto in = [](const Source::GrowPlan& p, int32_t l, int32_t e) {
            for (const auto& it : p.items) if (it.layer == l && it.expert == e) return true;
            return false;
        };
        CHECK(in(base, 1, 41) && in(base, 0, 11));
        CHECK(r.src.grow_plan(&r.usage, &r.rank,
                              [&r](int32_t l, int32_t e) { return r.gpu(l, e) || (l == 1 && e == 41) || (l == 0 && e == 11); },
                              64ull << 20, guarded, why));
        CHECK(!in(guarded, 1, 41) && !in(guarded, 0, 11) && guarded.items.size() == base.items.size());
        CHECK(guarded.bytes == base.bytes);
        // the driver with a guarding plan hook publishes every planned expert (the real GPU set is unchanged)
        GrowBgHooks h;
        h.observe = [](GrowSample& s, Step::Phase, uint64_t, uint64_t, uint64_t) {
            s.nvml_at = s.ram_at = s.commit_at = s.dxgi_at = now_ns();
            s.decided_at = now_ns();
            return true;
        };
        h.drain = [](bool, int64_t (&t)[7]) { for (auto& x : t) x = now_ns(); };
        h.on_gpu = [&r](int32_t l, int32_t e) { return r.gpu(l, e); };
        h.plan = [&r](Source::GrowPlan& plan, uint64_t width, std::string& w) {
            return r.src.grow_plan(&r.usage, &r.rank, [&r](int32_t l, int32_t e) {
                return r.gpu(l, e) || (l == 1 && e == 41) || (l == 0 && e == 11);
            }, width, plan, w);
        };
        h.published = [](const Step&, std::string&, int64_t&) {};
        h.fault = [](const char*) {};
        h.log = [](const std::string&) {};
        h.ram_words = [] { return std::string(); };
        r.drv = std::make_unique<GrowBgDriver>(r.src, std::move(h));
        std::string reply;
        CHECK(r.b(33, 1, reply) == 0 && r.until_ready(33, 1, reply) == 1);
        CHECK(has(reply, "reason=ok") && has(reply, "loaded_experts=37") && has(reply, "skipped_gpu=0"));
        CHECK(!r.src.has_resident(1, 41) && !r.src.has_resident(0, 11) && r.src.check_places(why));
        r.empty_again();
    }
    std::puts("driver: C-1 low use refused below min_use_permille and given back (ledgers balanced, places unchanged), "
              "published above it and with it off; the plan's guard leaves its experts out and fills the width");
}

static void driver_fault_test() {
    // Fatal on the worker (mode A register or alias), at the boundary (mode B alias), a failed give-back, books
    // that disagree at the transfer or at a drop, an unpublished region referenced: the fault hook, then nothing
    // given back (the tests' hook returns: the driver throws and leaves the region held)
    struct Case { const char* name; int mode; };
    for (const Case c : {Case{"register", 1}, Case{"alias", 1}, Case{"register_b", 2}, Case{"alias_b", 2}, Case{"release", 1},
                         Case{"transfer", 1}, Case{"close", 1}, Case{"scan", 1}, Case{"routed", 1},
                         Case{"destructor", 1}}) {
        Rig r;
        r.diag = std::strcmp(c.name, "scan") == 0 || std::strcmp(c.name, "routed") == 0;
        if (std::strcmp(c.name, "scan") == 0) { r.prm.pace.cap_bps = 4ull << 20; r.prm.pace.chunk = 1ull << 20; }
        r.make();
        std::string reply;
        if (std::strcmp(c.name, "register") == 0 || std::strcmp(c.name, "destructor") == 0) fail_register = true;
        if (std::strcmp(c.name, "alias") == 0) fail_alias = true;
        CHECK(r.b(30, c.mode, reply) == 0);
        GrowPrep* p = r.drv->prep_for_test();
        if (std::strcmp(c.name, "scan") != 0) CHECK(wait_done(*p));
        else
            for (int i = 0; i < 5000 && !r.unpub.active(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        fail_register = fail_alias = false;
        if (std::strcmp(c.name, "alias_b") == 0) fail_alias = true;
        if (std::strcmp(c.name, "register_b") == 0) fail_register = true;
        const int f0 = frees, u0 = unpins;
        bool threw = false;
        try {
            if (std::strcmp(c.name, "release") == 0) {
                fail_unpin = true;
                r.drv->drop("ram_priority");
            } else if (std::strcmp(c.name, "close") == 0) {
                p->join();
                p->ledgers().break_next_for_test();   // the give-back's own move
                r.drv->drop("ram_priority");
            } else if (std::strcmp(c.name, "transfer") == 0) {
                p->join();
                p->ledgers().break_next_for_test();   // published(): the transfer
                (void) r.b(30, c.mode, reply);
            } else if (std::strcmp(c.name, "scan") == 0) {
                r.extra_scan = 1;   // a place pointing into the unpublished range (pseudo)
                (void) r.b(30, c.mode, reply);
            } else if (std::strcmp(c.name, "routed") == 0) {
                r.unpub.hits.fetch_add(1);   // a routed entry served from it (pseudo)
                (void) r.b(30, c.mode, reply);
            } else if (std::strcmp(c.name, "destructor") == 0) {
                // a Fatal preparation held at the engine's end
                r.drv.reset();
                threw = r.faults == 1;
            } else {
                (void) r.b(30, c.mode, reply);
            }
        } catch (const GrowBgFault&) {
            threw = true;
        }
        fail_unpin = fail_alias = fail_register = false;
        if (!threw || r.faults != 1) std::fprintf(stderr, "%s: threw=%d faults=%d last=%s\n", c.name, threw, r.faults, r.last_fault.c_str());
        CHECK(threw && r.faults == 1);
        const bool freed_ok = std::strcmp(c.name, "close") == 0;   // the free came before the books were checked
        if (!freed_ok) CHECK(frees == f0);
        if (std::strcmp(c.name, "release") != 0 && !freed_ok) CHECK(unpins == u0);
        if (r.drv) {
            CHECK(r.drv->faulted() && !r.drv->active());
            CHECK(r.b(30, c.mode, reply) == -1 && reply == "reason=fault");
            const int f1 = frees;
            r.drv.reset();   // nothing more is given back
            CHECK(frees == f1);
        }
        std::printf("fault %-10s -> %s\n", c.name, r.last_fault.c_str());
    }
    std::puts("driver: Fatal, a failed give-back, books that disagree and an unpublished reference fault; nothing is "
              "given back after the fault");
}

// C-4: mode B (ram_grow_bg=2).  The worker allocates and reads only: no registration, alias, unregistration nor
// admission sample off the engine thread on any of its paths; the publishing boundary registers once, after its
// drain (synced), and a refusal there unregisters and frees on the engine thread.  Mode A is the control (its worker
// registers off the engine thread, so the detector sees it).
static void driver_mode_b_test() {
    const auto slow = [](Rig& r) { r.prm.pace.cap_bps = 1ull << 20; r.prm.pace.chunk = 1ull << 20; };
    // the control: mode A's worker makes its host calls off the engine thread
    {
        Rig r;
        r.make();
        std::string reply;
        const int o0 = off_thread;
        CHECK(r.b(50, 1, reply) == 0 && r.until_ready(50, 1, reply) == 1 && has(reply, "mode=A"));
        CHECK(off_thread > o0 && num(reply, "prep_register_ns=") > 0 && num(reply, "register_ns=") == 0);
        r.empty_again();
    }
    // ready and published: nothing off the engine thread while it prepared, one registration at the boundary
    {
        Rig r;
        r.prm.pace.cap_bps = 64ull << 20;   // about 1 s for 64 MiB: many boundaries while it reads
        r.prm.pace.chunk = 1ull << 20;
        r.make();
        std::string reply;
        const int o0 = off_thread, g0 = registrations, a0 = aliases, u0 = unpins;
        CHECK(r.b(51, 2, reply) == 0 && has(reply, "mode=B") && has(r.drv->words(), "ram_bg_mode=B"));
        int preparing = 0;
        for (int i = 0; i < 50 && r.drv->prep_for_test()->running(); ++i) {
            CHECK(r.b(51, 2, reply) == 0 && reply == "phase=preparing");
            ++preparing;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(preparing > 0 && registrations == g0 && aliases == a0 && r.observed_register == 0 && off_thread == o0);
        const int drains0 = r.drains, synced0 = r.synced;
        CHECK(r.until_ready(51, 2, reply) == 1 && has(reply, "reason=ok") && has(reply, "mode=B"));
        CHECK(registrations == g0 + 1 && aliases == a0 + 1 && r.observed_register == 1 && unpins == u0);
        CHECK(r.drains == drains0 + 1 && r.synced == synced0 + 1);   // the boundary's drain, with the device synced
        CHECK(num(reply, "prep_register_ns=") == 0 && num(reply, "prep_alias_ns=") == 0 && num(reply, "prep_admit_ns=") == 0);
        CHECK(num(reply, "prep_device_ns=") == 0 && num(reply, "register_ns=") >= 0 && num(reply, "alias_ns=") >= 0);
        CHECK(has(reply, "ledger_dxgi_transferred=67108864") && has(reply, "ledger_balanced=1") && off_thread == o0);
        r.empty_again();
    }
    // the ticket's end, RAM/VRAM/EXPERT priority (reading and ready), destroyed: freed, never registered nor unregistered
    for (const char* why : {"cancelled", "ram_priority", "vram_priority", "expert_switch", "destroyed"}) {
        for (bool ready : {false, true}) {
            Rig r;
            if (!ready) slow(r);
            r.make();
            std::string reply;
            const int o0 = off_thread, g0 = registrations, a0 = aliases, u0 = unpins, f0 = frees;
            CHECK(r.b(52, 2, reply) == 0);
            if (ready) CHECK(wait_done(*r.drv->prep_for_test()));
            else std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (std::strcmp(why, "cancelled") == 0) {
                CHECK(r.cancel(52, why, reply) == -1 && has(reply, "reason=cancelled") && has(reply, "drop_released=1"));
            } else if (std::strcmp(why, "destroyed") == 0) {
                r.drv.reset();
                CHECK(!r.logs.empty() && has(r.logs.back(), "why=destroyed"));
            } else {
                r.drv->drop(why);
                CHECK(r.b(52, 2, reply) == -1 && has(reply, (std::string("reason=") + why).c_str()));
            }
            CHECK(frees == f0 + 1 && unpins == u0 && registrations == g0 && aliases == a0 && r.faults == 0);
            CHECK(r.observed_register == 0 && off_thread == o0);
            if (!r.logs.empty()) CHECK(has(r.logs.back(), "ledger_balanced=1"));
        }
    }
    // the worker's failures: a read, an allocation
    {
        Rig r;
        r.path_override = "no_such_ram_grow_bg_file.bin";
        r.make();
        std::string reply;
        const int o0 = off_thread, g0 = registrations, f0 = frees;
        CHECK(r.b(53, 2, reply) == 0);
        CHECK(r.until_ready(53, 2, reply) == -1 && has(reply, "reason=read_open") && frees == f0 + 1);
        CHECK(registrations == g0 && r.observed_register == 0 && off_thread == o0 && r.faults == 0);
    }
    {
        Rig r;
        r.make();
        std::string reply;
        fail_alloc = true;
        const int o0 = off_thread, g0 = registrations, f0 = frees;
        CHECK(r.b(54, 2, reply) == 0);
        CHECK(r.until_ready(54, 2, reply) == -1 && has(reply, "reason=allocation") && frees == f0);
        fail_alloc = false;
        CHECK(registrations == g0 && r.observed_register == 0 && off_thread == o0 && r.faults == 0);
    }
    // the boundary's registration budget: freed, never registered
    {
        Rig r;
        r.make();
        std::string reply;
        const int g0 = registrations, f0 = frees, u0 = unpins;
        CHECK(r.b(55, 2, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        r.admit[1] = false;
        CHECK(r.b(55, 2, reply) == -1 && has(reply, "reason=registration_budget"));
        CHECK(registrations == g0 && frees == f0 + 1 && unpins == u0 && r.observed_register == 1 && r.faults == 0);
    }
    // registered at the boundary, then refused (all moved, low use): unregistered and freed there, ledgers returned
    for (const char* why : {"all_moved", "low_use"}) {
        Rig r;
        if (std::strcmp(why, "low_use") == 0) r.prm.min_use_permille = 250;
        r.make();
        std::string reply;
        const int o0 = off_thread, g0 = registrations, f0 = frees, u0 = unpins;
        CHECK(r.b(56, 2, reply) == 0 && wait_done(*r.drv->prep_for_test()));
        for (int l = 0; l < 2; ++l)
            for (int e = 0; e < 42; ++e)
                if (std::strcmp(why, "all_moved") == 0 || !((l == 1 && e == 41) || (l == 0 && e == 11)))
                    r.gpu_set.push_back(l * 1000 + e);
        const int out = r.b(56, 2, reply);
        if (out != -1 || !has(reply, (std::string("reason=") + why).c_str()))
            std::fprintf(stderr, "mode B %s: %d %s\n", why, out, reply.substr(0, 200).c_str());
        CHECK(out == -1 && has(reply, (std::string("reason=") + why).c_str()) && has(reply, "mode=B"));
        CHECK(registrations == g0 + 1 && unpins == u0 + 1 && frees == f0 + 1 && off_thread == o0);
        CHECK(has(reply, "ledger_balanced=1") && has(reply, "ledger_ram_transferred=0") && r.faults == 0);
        CHECK(num(reply, "unregister_ns=") >= 0 && !r.drv->active() && r.published == 0);
        r.gpu_set.clear();
        r.empty_again();
    }
    std::puts("driver: mode B makes no host call off the engine thread (ready, cancelled, RAM / VRAM priority, failed, "
              "destroyed); the boundary registers once after its synced drain; its budget refusal frees, all moved and "
              "low use unregister and free; mode A's worker (the control) registers off the engine thread");
}

// The dispatch's count of routed entries served from an unpublished range (a pseudo illegal reference).
struct FakeSource : ExpertSource {
    uintptr_t host = 0, dev = 0;
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    const uint8_t* resident_blob(int64_t, int64_t e) const override { return e == 2 ? (const uint8_t*) host : nullptr; }
    const uint8_t* device_alias(int64_t, int64_t e) const override { return e == 3 ? (const uint8_t*) dev : nullptr; }
};

static void diag_test() {
    GrowDiag d;
    d.start(1, 4);
    std::vector<uint8_t> region(1 << 20), devr(1 << 20);
    FakeSource src;
    src.host = (uintptr_t) region.data() + 4096;
    src.dev = (uintptr_t) devr.data() + 8192;
    const int32_t ids[] = {2, 3, 1, 0};
    const int32_t kind[] = {-1, 1, -1, 0};
    d.count(0, ids, kind, 4, &src);
    CHECK(d.unpub.hits == 0 && d.unpub.checked == 0);   // no range: nothing looked at
    d.unpub.set_host((uintptr_t) region.data(), (uintptr_t) region.data() + region.size());
    d.count(0, ids, kind, 4, &src);
    CHECK(d.unpub.hits == 1 && d.unpub.checked == 3);    // the CPU entry of expert 2 inside the host range
    d.unpub.set_device((uintptr_t) devr.data(), (uintptr_t) devr.data() + devr.size());
    d.count(0, ids, kind, 4, &src);
    CHECK(d.unpub.hits == 3 && d.unpub.checked == 6);    // and the PCIe entry of expert 3 inside the device range
    CHECK(grow_diag_places_in(src, 1, 4, (uintptr_t) region.data(), (uintptr_t) region.data() + region.size(), 0, 0) == 1);
    d.unpub.clear();
    d.count(0, ids, kind, 4, &src);
    CHECK(d.unpub.hits == 3 && !d.unpub.active());
    std::puts("diag: entries served from an unpublished range are counted; a full scan finds a place inside it");
}

// ------------------------------------------------------------------------------------------------ subprocesses
static int read_exc() {
    std::atexit(action);
    PrepJob job = scattered_job();
    job.read_hook = [](uint8_t*, uint64_t, uint64_t) -> bool {
        arm_trap();
        throw std::runtime_error("injected background read exception");
    };
    GrowPrep* p = new GrowPrep();   // never destroyed: the worker retires the process first
    std::string err;
    CHECK(p->start(job, err));
    std::this_thread::sleep_for(std::chrono::seconds(10));
    return 2;
}

// The engine's path with the real retirement: the uncertain moment arms the trap; nothing may be freed or
// unregistered after it, and the process ends with 86.
static int retire_mode(const char* mode) {
    std::atexit(action);
    make_file(42ull * (2 * RamGrowFixture::blob + 7) + 4096);
    auto* r = new Rig();   // never destroyed
    r->real_fault = true;
    r->make();
    std::string reply;
    if (std::strcmp(mode, "bg_fatal_register") == 0 || std::strcmp(mode, "bg_fatal_alias") == 0 ||
        std::strcmp(mode, "bg_shutdown_fatal") == 0) {
        trap_on_fail = true;
        if (std::strcmp(mode, "bg_fatal_alias") == 0) fail_alias = true;
        else fail_register = true;
        CHECK(r->b(40, 1, reply) == 0 && wait_done(*r->drv->prep_for_test()));
        if (std::strcmp(mode, "bg_shutdown_fatal") == 0) {
            r->drv.reset();   // the engine's end: the destructor drops, the Fatal preparation retires the process
        } else {
            (void) r->b(40, 1, reply);
        }
        return 2;
    }
    if (std::strcmp(mode, "bg_fatal_register_b") == 0 || std::strcmp(mode, "bg_fatal_alias_b") == 0) {
        // C-4 mode B: the worker read only; the boundary's registration or alias fails, the process retires
        CHECK(r->b(43, 2, reply) == 0 && wait_done(*r->drv->prep_for_test()));
        trap_on_fail = true;
        if (std::strcmp(mode, "bg_fatal_alias_b") == 0) fail_alias = true;
        else fail_register = true;
        (void) r->b(43, 2, reply);
        return 2;
    }
    if (std::strcmp(mode, "bg_release_fail") == 0) {
        CHECK(r->b(41, 1, reply) == 0 && wait_done(*r->drv->prep_for_test()));
        trap_on_fail = true;
        fail_unpin = true;
        r->drv->drop("ram_priority");
        return 2;
    }
    if (std::strcmp(mode, "bg_ledger_broken") == 0) {
        CHECK(r->b(42, 1, reply) == 0 && wait_done(*r->drv->prep_for_test()));
        GrowPrep* p = r->drv->prep_for_test();
        p->join();
        p->ledgers().break_next_for_test();   // the transfer of the publication disagrees
        arm_trap();
        (void) r->b(42, 1, reply);
        return 2;
    }
    return 3;
}

int main(int argc, char** argv) {
    file_path = std::string("ram_grow_bg_fixture_") + (argc == 2 ? argv[1] : "main") + ".bin";
    detail::set_dyn_host_ops(&mock);
    engine_thread = std::this_thread::get_id();
    if (argc == 2 && std::strcmp(argv[1], "bg_read_exc") == 0) {
        make_file(12ull << 20);
        return read_exc();
    }
    if (argc == 2 && std::strncmp(argv[1], "bg_", 3) == 0) return retire_mode(argv[1]);
    ledger_test();
    read_test();
    thread_test();
    cancel_test();
    register_test();
    freshness_test();
    publish_test();
    driver_publish_test();
    driver_exit_test();
    driver_refusal_test();
    driver_low_use_test();
    driver_fault_test();
    driver_mode_b_test();
    diag_test();
    std::remove(file_path.c_str());
    std::puts("ram_grow_bg_test ok");
    return 0;
}
