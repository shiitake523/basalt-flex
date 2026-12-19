#include "basalt/core/ram_grow_bg.hpp"

#include "basalt/core/ram_grow.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace basalt::core {

namespace {
constexpr uint64_t kSector = 4096;

// F-2: the calling thread's kernel and user CPU time (ns; -1 unknown).  Windows counts them by the clock tick
// (about 15.6 ms), so a short start reads 0 on both: the wall time minus them bounds the time spent not running.
void thread_cpu_ns(int64_t& kernel, int64_t& user) {
    kernel = user = -1;
#ifdef _WIN32
    FILETIME c, e, k, u;
    if (GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) {
        kernel = (int64_t) ((((uint64_t) k.dwHighDateTime) << 32 | k.dwLowDateTime) * 100);
        user = (int64_t) ((((uint64_t) u.dwHighDateTime) << 32 | u.dwLowDateTime) * 100);
    }
#else
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) user = (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}
uint64_t round_up(uint64_t n) { return (n + kSector - 1) / kSector * kSector; }

struct Bounce {
    uint8_t* p = nullptr;
    uint64_t bytes = 0;
    explicit Bounce(uint64_t n) : bytes(n) {
        if (n) p = (uint8_t*) ::operator new((size_t) n, std::align_val_t(kSector), std::nothrow);
    }
    ~Bounce() {
        if (p) ::operator delete(p, std::align_val_t(kSector));
    }
    Bounce(const Bounce&) = delete;
    Bounce& operator=(const Bounce&) = delete;
};

const PrepResult kNoResult{};
}  // namespace

const char* prep_state_name(PrepState s) {
    switch (s) {
        case PrepState::Idle: return "idle";
        case PrepState::Running: return "running";
        case PrepState::Ready: return "ready";
        case PrepState::Failed: return "failed";
        case PrepState::Cancelled: return "cancelled";
        case PrepState::Fatal: return "fatal";
    }
    return "?";
}

// ------------------------------------------------------------------------------------------------ ledgers
bool PrepLedgers::done(bool ok) {
    if (fail_next_) { fail_next_ = false; ok = false; }
    if (!ok) broken_ = true;
    return ok;
}
bool PrepLedgers::open(uint64_t ram, uint64_t commit, uint64_t dxgi) {
    std::lock_guard<std::mutex> l(m_);
    return done(ram_.open(ram) && commit_.open(commit) && dxgi_.open(dxgi));
}
bool PrepLedgers::take_alloc(uint64_t n) {
    std::lock_guard<std::mutex> l(m_);
    // both or neither: an allocation is RAM and commit at once
    if (n > ram_.unconsumed || n > commit_.unconsumed) return done(false);
    return done(ram_.consume(n) && commit_.consume(n));
}
bool PrepLedgers::take_register(uint64_t n) {
    std::lock_guard<std::mutex> l(m_);
    return done(dxgi_.consume(n));
}
bool PrepLedgers::give_back_alloc(uint64_t n) {
    std::lock_guard<std::mutex> l(m_);
    if (n > ram_.consumed || n > commit_.consumed) return done(false);
    return done(ram_.give_back(n) && commit_.give_back(n));
}
bool PrepLedgers::quarantine_alloc(uint64_t n) {
    std::lock_guard<std::mutex> l(m_);
    if (n > ram_.consumed || n > commit_.consumed) return done(false);
    return done(ram_.quarantine(n) && commit_.quarantine(n));
}
bool PrepLedgers::give_back_register(uint64_t n) {
    std::lock_guard<std::mutex> l(m_);
    return done(dxgi_.give_back(n));
}
bool PrepLedgers::quarantine_register(uint64_t n) {
    std::lock_guard<std::mutex> l(m_);
    return done(dxgi_.quarantine(n));
}
bool PrepLedgers::transfer() {
    std::lock_guard<std::mutex> l(m_);
    return done(ram_.transfer() && commit_.transfer() && dxgi_.transfer());
}
bool PrepLedgers::close() {
    std::lock_guard<std::mutex> l(m_);
    if (ram_.consumed || commit_.consumed || dxgi_.consumed) return done(false);
    return done(ram_.close() && commit_.close() && dxgi_.close());
}
PrepLedgers::Snapshot PrepLedgers::snapshot() const {
    std::lock_guard<std::mutex> l(m_);
    return Snapshot{ram_, commit_, dxgi_, broken_};
}
bool PrepLedgers::broken() const {
    std::lock_guard<std::mutex> l(m_);
    return broken_;
}

// ------------------------------------------------------------------------------------------------ the worker
GrowPrep::~GrowPrep() {
    cancel();
    join();
    if (region_.arena == nullptr) return;
    // a Fatal preparation (an uncertain registration or alias) and a stranded region are never given back here: the
    // owner retires the process (exit 86) before this runs, and if it did not, the region is left held, not freed
    if (state() == PrepState::Fatal || region_.state == detail::DynState::StrandedRegistered ||
        region_.state == detail::DynState::StrandedUnregistered) {
        std::fprintf(stderr, "RAM_GROW_BG_HELD state=%s region=%s bytes=%llu\n", prep_state_name(state()),
                     detail::dyn_state_name(region_.state), (unsigned long long) region_.alloc_bytes);
        return;
    }
    const PrepRelease s = release();
    if (s != PrepRelease::Released)
        std::fprintf(stderr, "RAM_GROW_BG_LEAK state=%s bytes=%llu\n", prep_release_name(s),
                     (unsigned long long) region_.alloc_bytes);
}

bool GrowPrep::start(PrepJob job, std::string& err) {
    if (state() != PrepState::Idle || thread_.joinable()) { err = "busy"; return false; }
    if (job.items.empty() || !job.region_bytes || job.pace.chunk == 0) { err = "empty"; return false; }
    for (const PrepItem& it : job.items)
        if (!it.bytes || it.at > job.region_bytes || it.bytes > job.region_bytes - it.at) { err = "item_range"; return false; }
    const uint64_t alloc = (job.region_bytes + kGrowUnit - 1) / kGrowUnit * kGrowUnit;
    if (job.reserve_ram < alloc || job.reserve_commit < alloc || job.reserve_dxgi < alloc) { err = "reserve"; return false; }
    if (!ledgers_.open(job.reserve_ram, job.reserve_commit, job.reserve_dxgi)) { err = "ledger"; return false; }
    job_ = std::move(job);
    started_ns = grow_time_ns();
    state_.store(PrepState::Running, std::memory_order_release);
    // F-2: light readings either side of the thread's construction (the stop it causes is the start's)
    probe = PrepStartProbe{};
    {
        const basalt::platform::ProcessMemory m = basalt::platform::process_memory();
        probe.faults_before = m.faults;
        probe.ws_mib_before = m.rss_mib;
        probe.avail_mib_before = m.avail_mib;
        thread_cpu_ns(probe.kernel_ns_before, probe.user_ns_before);
    }
    try {
        probe.thread_begin_ns = grow_time_ns();
        thread_ = std::thread([this] {
            res_.worker_first_ns = grow_time_ns();
            run();
        });
        probe.thread_end_ns = grow_time_ns();
    } catch (...) {
        state_.store(PrepState::Failed, std::memory_order_release);
        (void) ledgers_.close();   // nothing was consumed
        err = "thread";
        return false;
    }
    {
        const basalt::platform::ProcessMemory m = basalt::platform::process_memory();
        probe.faults_after = m.faults;
        probe.ws_mib_after = m.rss_mib;
        probe.avail_mib_after = m.avail_mib;
        thread_cpu_ns(probe.kernel_ns_after, probe.user_ns_after);
    }
    return true;
}

void GrowPrep::cancel() {
    {
        std::lock_guard<std::mutex> l(wait_mu_);
        cancel_.store(true, std::memory_order_release);
    }
    wait_cv_.notify_all();
}

void GrowPrep::join() {
    if (thread_.joinable()) thread_.join();
}

const PrepResult& GrowPrep::result() const { return joined() ? res_ : kNoResult; }

detail::HomeRegion* GrowPrep::region() { return joined() ? &region_ : nullptr; }

void GrowPrep::finish(PrepState s, const char* why) {
    std::string w(why);   // `why` may point into res_.reason itself
    res_.reason = std::move(w);
    res_.ready_ns = grow_time_ns();
    state_.store(s, std::memory_order_release);
}

const char* prep_release_name(PrepRelease r) {
    switch (r) {
        case PrepRelease::Released: return "released";
        case PrepRelease::RefusedNotJoined: return "refused_not_joined";
        case PrepRelease::RefusedFatal: return "refused_fatal";
        case PrepRelease::StrandedRegistered: return "stranded_registered";
        case PrepRelease::StrandedUnregistered: return "stranded_unregistered";
    }
    return "?";
}

PrepRelease GrowPrep::release(double* ms) {
    // before join the worker may still be writing region_: refused without reading any of it
    if (!joined()) return PrepRelease::RefusedNotJoined;
    if (state() == PrepState::Fatal) return PrepRelease::RefusedFatal;
    if (region_.arena == nullptr) return PrepRelease::Released;
    // a registration the driver may still hold is never freed (the stage A contract)
    if (region_.state == detail::DynState::StrandedRegistered) return PrepRelease::StrandedRegistered;
    if (region_.state == detail::DynState::StrandedUnregistered) return PrepRelease::StrandedUnregistered;
    const uint64_t n = region_.alloc_bytes;
    const detail::DynState s = detail::dyn_region_release(region_, ms);
    bool books = true;
    if (dxgi_held_) {
        books = s == detail::DynState::StrandedRegistered ? ledgers_.quarantine_register(n)
                                                          : ledgers_.give_back_register(n);
        dxgi_held_ = false;
    }
    if (alloc_held_) {
        books = (s == detail::DynState::Released ? ledgers_.give_back_alloc(n) : ledgers_.quarantine_alloc(n)) && books;
        alloc_held_ = false;
    }
    (void) books;   // a failed move is sticky (ledgers().broken()): the caller fails closed
    if (s == detail::DynState::Released) {
        region_ = detail::HomeRegion{};
        return PrepRelease::Released;
    }
    return s == detail::DynState::StrandedRegistered ? PrepRelease::StrandedRegistered
                                                     : PrepRelease::StrandedUnregistered;
}

bool GrowPrep::published() {
    if (!joined() || region_.arena != nullptr) return false;   // grow_publish takes the arena when it publishes
    alloc_held_ = dxgi_held_ = false;
    return ledgers_.transfer();
}

PrepState GrowPrep::register_now() {
    if (!joined() || state() != PrepState::Ready || region_.arena == nullptr || region_.registered) {
        return PrepState::Failed;
    }
    const PrepState s = do_register();
    if (s != PrepState::Ready) finish(s, res_.reason.c_str());
    return s;
}

// The registration and the alias (the worker in mode A, the engine thread in mode B).  A driver failure may refer
// to earlier asynchronous work: an uncertain registration is kept (StrandedRegistered) and counted as held until the
// process retires; the injected allocator of the tests fails cleanly.
PrepState GrowPrep::do_register() {
    const int64_t t = grow_time_ns();
    region_.registered = detail::ops().host_register(region_.arena, region_.alloc_bytes);
    res_.register_ns = grow_time_ns() - t;
    if (!region_.registered) {
        if (detail::dyn_ops_real()) {
            region_.state = detail::DynState::StrandedRegistered;
            dxgi_held_ = ledgers_.take_register(region_.alloc_bytes);
        }
        res_.reason = "register";
        return PrepState::Fatal;
    }
    dxgi_held_ = ledgers_.take_register(region_.alloc_bytes);
    if (!dxgi_held_) { res_.reason = "ledger"; return PrepState::Fatal; }
    const int64_t t2 = grow_time_ns();
    const uint8_t* device = nullptr;
    region_.pinned = detail::ops().device_pointer(region_.arena, &device) && device && ((uintptr_t) device % 16 == 0);
    res_.alias_ns = grow_time_ns() - t2;
    region_.device = region_.pinned ? device : nullptr;
    if (!region_.pinned) { res_.reason = "alias"; return PrepState::Fatal; }
    if (job_.on_region) job_.on_region(region_);
    return PrepState::Ready;
}

// Every item piece by piece, one thread, unbuffered: straight into the region when the file offset, the length and
// the destination are whole sectors, else through one sector-aligned bounce buffer (at most a chunk and two sectors)
// and a copy.  A pause after every `chunk` bytes, the last partial chunk included (the B-0a read's shape).
bool GrowPrep::read_all() {
    const PaceParams& pc = job_.pace;
    PaceStats& ps = res_.pace;
    const bool hooked = static_cast<bool>(job_.read_hook);
    int fd = -1;
    res_.open_begin_ns = grow_time_ns();
    if (!hooked) {
        fd = basalt::platform::open_unbuffered(job_.path);
        if (fd < 0) { res_.reason = "read_open"; return false; }
    }
    struct Fd {
        int fd;
        ~Fd() { if (fd >= 0) basalt::platform::close_fd(fd); }
    } guard{fd};
    uint64_t largest = 0;
    for (const PrepItem& it : job_.items) largest = std::max(largest, std::min(it.bytes, pc.chunk));
    Bounce bounce(hooked ? 0 : round_up(largest) + 2 * kSector);
    if (!hooked && bounce.p == nullptr) { res_.reason = "bounce"; return false; }
    uint8_t* const base = (uint8_t*) region_.arena;
    res_.read_begin_ns = grow_time_ns();
    int64_t chunk_begin = res_.read_begin_ns, last_resume = res_.read_begin_ns;
    uint64_t acc = 0, piece = 0;
    const auto pause = [&]() {
        const int64_t io_end = grow_time_ns();
        ps.chunk_io_max_ns = std::max(ps.chunk_io_max_ns, io_end - chunk_begin);
        ++ps.chunks;
        int64_t slept = 0;
        if (pc.gap_us) {
            std::this_thread::sleep_for(std::chrono::microseconds(pc.gap_us));
            slept = grow_time_ns() - io_end;
            ps.sleep_ns += slept;
            ps.sleep_min_ns = ps.chunks == 1 ? slept : std::min(ps.sleep_min_ns, slept);
            ps.sleep_max_ns = std::max(ps.sleep_max_ns, slept);
        }
        if (pc.cap_bps) {
            // the elapsed time the bytes read so far take at the cap; the read is never ahead of it.  The wait ends
            // at once on a cancellation, so a join never waits out a long cap.
            const long double need_s = (long double) ps.bytes / (long double) pc.cap_bps;
            const int64_t target = res_.read_begin_ns + (int64_t) (need_s * 1e9L);
            const int64_t now = grow_time_ns();
            if (now < target) {
                std::unique_lock<std::mutex> l(wait_mu_);
                wait_cv_.wait_for(l, std::chrono::nanoseconds(target - now), [this] { return cancelled(); });
                ps.cap_ns += grow_time_ns() - now;
            }
        }
        const int64_t resume = grow_time_ns();
        ps.interval_max_ns = std::max(ps.interval_max_ns, resume - last_resume);
        last_resume = chunk_begin = resume;
        acc = 0;
    };
    for (const PrepItem& it : job_.items) {
        for (uint64_t done = 0; done < it.bytes;) {
            if (cancelled()) return false;
            const uint64_t n = std::min(pc.chunk, it.bytes - done);
            const uint64_t off = it.file + done;
            uint8_t* const dst = base + it.at + done;
            const int64_t t0 = grow_time_ns();
            bool ok = true;
            if (hooked) {
                ok = job_.read_hook(dst, off, n);
            } else if (off % kSector == 0 && n % kSector == 0 && (uintptr_t) dst % kSector == 0) {
                uint64_t got = 0;
                while (got < n) {
                    const int64_t r = basalt::platform::pread(fd, dst + got, (size_t) (n - got), off + got);
                    if (r <= 0 || ((uint64_t) r % kSector != 0 && got + (uint64_t) r < n)) break;
                    got += (uint64_t) r;
                }
                ok = got >= n;
                ++ps.direct;
            } else {
                const uint64_t a0 = off - off % kSector, a1 = round_up(off + n), need = off + n - a0;
                if (a1 - a0 > bounce.bytes) { res_.reason = "bounce_size"; return false; }
                uint64_t got = 0;
                while (got < need) {
                    const int64_t r = basalt::platform::pread(fd, bounce.p + got, (size_t) (a1 - a0 - got), a0 + got);
                    if (r <= 0) break;
                    got += (uint64_t) r;
                    if ((uint64_t) r % kSector != 0) break;   // the file's end: what came is all there is
                }
                ok = got >= need;
                if (ok) std::memcpy(dst, bounce.p + (off - a0), (size_t) n);
                ++ps.bounced;
            }
            ps.io_ns += grow_time_ns() - t0;
            if (!ok) { res_.reason = hooked ? "read" : "short_read"; return false; }
            done += n;
            ps.bytes += n;
            ++ps.pieces;
            acc += n;
            if (job_.after_piece) job_.after_piece(piece);
            ++piece;
            if (acc >= pc.chunk) pause();
        }
        ++ps.items;
    }
    if (acc > 0 && !cancelled()) pause();
    res_.read_end_ns = grow_time_ns();
    ps.wall_ns = res_.read_end_ns - res_.read_begin_ns;
    return !cancelled();
}

void GrowPrep::run() {
    // mode A: the CUDA device first of all, so every CUDA call of this thread (the admission sample reads NVML and
    // DXGI through the current device, then the registration) is made on it
    if (job_.register_here && job_.device >= 0) {
        const int64_t t0 = grow_time_ns();
        const cudaError_t e = cudaSetDevice(job_.device);
        res_.device_ns = grow_time_ns() - t0;
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return finish(PrepState::Fatal, "set_device");
        }
    }
    int64_t t = grow_time_ns();
    res_.alloc_begin_ns = t;
    const bool allocated = detail::dyn_region_create(job_.region_bytes, region_);
    res_.alloc_ns = grow_time_ns() - t;
    if (!allocated) return finish(PrepState::Failed, "allocation");
    // the books follow the allocation at once (RAM and commit), before anything else can observe the region
    alloc_held_ = ledgers_.take_alloc(region_.alloc_bytes);
    if (!alloc_held_) return finish(PrepState::Fatal, "ledger");
    if (job_.on_region) job_.on_region(region_);
    bool read_ok = false;
    t = grow_time_ns();
    try {
        read_ok = read_all();
    } catch (...) {
        // the stage A contract: a read that threw leaves the region's DMA unknown; nothing unwinds, nothing frees
        std::fprintf(stderr, "RAM_GROW_FAULT stage=bg_read_exception code=0\n");
        std::fflush(stderr);
        std::_Exit(86);
    }
    res_.read_ns = grow_time_ns() - t;
    if (cancelled()) return finish(PrepState::Cancelled, "cancelled");
    if (!read_ok) return finish(PrepState::Failed, res_.reason.empty() ? "read" : res_.reason.c_str());
    if (!job_.register_here) return finish(PrepState::Ready, "read");
    t = grow_time_ns();
    const bool admitted = !job_.admit_register || job_.admit_register();
    res_.admit_ns = grow_time_ns() - t;
    if (cancelled()) return finish(PrepState::Cancelled, "cancelled");
    if (!admitted) return finish(PrepState::Failed, "registration_budget");
    const PrepState s = do_register();
    res_.registered_here = region_.registered;
    if (s != PrepState::Ready) return finish(s, res_.reason.c_str());
    finish(PrepState::Ready, "registered");
}

}  // namespace basalt::core
