// src/program/serve/hostreg_bench.cpp - the P8-1 A/B gate micro-benchmark thread (see hostreg_bench.hpp).  Test only:
// nothing here runs unless the engine was started with --exp hostreg_bench=1 and BASALT_HOSTREG_BENCH_DIR.
#include "hostreg_bench.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/ram_grow.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace basalt::program::serve::hostreg_bench {
namespace {

using basalt::core::grow_time_ns;

std::atomic<bool> g_active{false};

// The driver calls that name a thread's current context and the device's primary one (through the runtime's entry
// points, as ram_load.cpp does: no link to the driver library).
struct CtxFns {
    CUresult (CUDAAPI* get_current)(CUcontext*) = nullptr;
    CUresult (CUDAAPI* get_device)(CUdevice*) = nullptr;
    CUresult (CUDAAPI* get_id)(CUcontext, unsigned long long*) = nullptr;
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* retain)(CUcontext*, CUdevice) = nullptr;
    CUresult (CUDAAPI* release)(CUdevice) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

const CtxFns& ctx_fns() {
    static const CtxFns f = [] {
        CtxFns x;
        x.ok = entry("cuCtxGetCurrent", x.get_current) && entry("cuCtxGetDevice", x.get_device) &&
               entry("cuCtxGetId", x.get_id) && entry("cuDeviceGet", x.device_get) &&
               entry("cuDevicePrimaryCtxRetain", x.retain) && entry("cuDevicePrimaryCtxRelease", x.release);
        return x;
    }();
    return f;
}

// One HOSTREG_BENCH_CTX line for the calling thread: its current context (handle and id), that context's device,
// and the primary context of `device` (retained for the read and released at once).
void context_line(const char* side, int device, const char* when) {
    const CtxFns& f = ctx_fns();
    CUcontext cur = nullptr, primary = nullptr;
    unsigned long long cur_id = 0, primary_id = 0;
    CUdevice cur_dev = -1, dev = -1;
    bool ok = f.ok;
    if (ok) ok = f.get_current(&cur) == CUDA_SUCCESS && cur != nullptr;
    if (ok) ok = f.get_id(cur, &cur_id) == CUDA_SUCCESS && f.get_device(&cur_dev) == CUDA_SUCCESS;
    if (f.ok && f.device_get(&dev, device) == CUDA_SUCCESS && f.retain(&primary, dev) == CUDA_SUCCESS) {
        if (f.get_id(primary, &primary_id) != CUDA_SUCCESS) ok = false;
        (void) f.release(dev);
    } else {
        ok = false;
    }
    basalt::log::raw("HOSTREG_BENCH_CTX side=%s when=%s tid=%llu device=%d ctx=0x%llx ctx_id=%llu ctx_device=%d "
                     "primary=0x%llx primary_id=%llu same_as_primary=%d ok=%d at_ns=%lld\n",
                     side, when, (unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id()),
                     device, (unsigned long long) (uintptr_t) cur, cur_id, (int) cur_dev,
                     (unsigned long long) (uintptr_t) primary, primary_id,
                     ok && cur == primary && cur_id == primary_id ? 1 : 0, ok ? 1 : 0, (long long) grow_time_ns());
}

std::atomic<int> g_device{-1};

struct Dxgi {
    uint64_t budget = 0, usage = 0, allowance = 0;
    bool ok = false;
};

Dxgi dxgi_now() {
    Dxgi d;
    std::string why;
    d.ok = basalt::core::host_nonlocal_memory(d.budget, d.usage) && basalt::core::host_pin_budget(d.allowance, why);
    return d;
}

// CPU time (user, kernel) of the process and of the calling thread, in ns; -1 where the platform tells none.
struct CpuTimes {
    int64_t user = -1, kernel = -1;
};

#ifdef _WIN32
int64_t ft_ns(const FILETIME& f) { return (int64_t) ((((uint64_t) f.dwHighDateTime) << 32) | f.dwLowDateTime) * 100; }
CpuTimes process_cpu() {
    FILETIME c, e, k, u;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return {};
    return {ft_ns(u), ft_ns(k)};
}
CpuTimes thread_cpu() {
    FILETIME c, e, k, u;
    if (!GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) return {};
    return {ft_ns(u), ft_ns(k)};
}
// The calling reader thread at `prio` (see ReadParams); true when the platform took it.
bool set_reader_priority(uint64_t prio) {
    if (prio == 1) return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0;
    if (prio == 2) return SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) != 0;
    return true;
}
void end_reader_priority(uint64_t prio) {
    if (prio == 2) (void) SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
}
#else
CpuTimes process_cpu() { return {}; }
CpuTimes thread_cpu() { return {}; }
bool set_reader_priority(uint64_t prio) { return prio == 0; }
void end_reader_priority(uint64_t) {}
#endif

struct Result {
    bool ok = false;
    std::string reason = "ok";
    int64_t wake = 0, t0 = 0, t1 = 0, done = 0;
    int64_t alloc = 0, touch = 0, read = 0, reg = 0, alias = 0, unreg = 0, freed = 0;
    uint64_t read_bytes = 0;
    int unbuffered = -1;
    int cuda = 0;
    Dxgi before, after;
    ReadParams rd;                     // the read asked for (threads 0: the Loader)
    int prio_ok = -1;                  // every paced reader took its priority
    int64_t rd_user = -1, rd_kernel = -1;   // CPU time of the paced readers, summed (the Loader's is not told)
    int64_t rd_wait = -1;              // the paced readers' pauses, summed
    int64_t proc_user = -1, proc_kernel = -1;   // the whole process's CPU time over [t0, t1]
};

void touch_pages(uint8_t* p, uint64_t bytes) {
    for (uint64_t at = 0; at < bytes; at += 4096) reinterpret_cast<volatile uint8_t*>(p)[at] = 0;
}

bool read_range(const std::string& path, uint64_t off, uint64_t bytes, uint8_t* host, Result& r) {
    basalt::core::LoadPlan plan;
    basalt::core::LoadItem it;
    it.file = plan.file(path);
    it.off = off;
    it.bytes = bytes;
    it.host = host;
    it.count = 0;
    plan.add(it);
    basalt::core::Loader loader;
    std::string err;
    const bool ok = loader.run(plan, err);
    r.unbuffered = loader.unbuffered() ? 1 : 0;
    if (ok) r.read_bytes = bytes;
    else r.reason = "read";
    return ok;
}

// `bytes` of the file at `off` into `host` (aligned) with `rp.threads` unbuffered readers of `rp.chunk_mib` chunks,
// each pausing `rp.gap_us` after a chunk, at `rp.prio`.  No fallback to buffered reads: a file that will not open
// unbuffered fails the read.  Every reader is joined before this returns, so a failed read leaves no writer behind.
bool read_paced(const std::string& path, uint64_t off, uint64_t bytes, uint8_t* host, const ReadParams& rp,
                Result& r) {
    const int fd = basalt::platform::open_unbuffered(path);
    if (fd < 0) { r.reason = "read_open"; r.unbuffered = 0; return false; }
    const uint64_t chunk = rp.chunk_mib * kMiB;
    const uint64_t chunks = (bytes + chunk - 1) / chunk;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> failed{false}, prio_failed{false};
    std::atomic<int64_t> user{0}, kernel{0}, wait{0};
    auto reader = [&] {
        if (!set_reader_priority(rp.prio)) prio_failed.store(true);
        for (;;) {
            const uint64_t i = next.fetch_add(1);
            if (i >= chunks || failed.load()) break;
            const uint64_t at = i * chunk, n = (std::min)(chunk, bytes - at);
            uint64_t done = 0;
            while (done < n) {
                const int64_t got = basalt::platform::pread(fd, host + at + done, (size_t) (n - done), off + at + done);
                if (got <= 0 || ((uint64_t) got % kFileAlign != 0 && done + (uint64_t) got < n)) break;
                done += (uint64_t) got;
            }
            if (done < n) { failed.store(true); break; }
            if (rp.gap_us) {
                const auto w0 = grow_time_ns();
                std::this_thread::sleep_for(std::chrono::microseconds(rp.gap_us));
                wait.fetch_add(grow_time_ns() - w0);
            }
        }
        end_reader_priority(rp.prio);
        const CpuTimes t = thread_cpu();
        if (t.user >= 0) { user.fetch_add(t.user); kernel.fetch_add(t.kernel); }
    };
    // the readers are threads of their own, so their CPU times are theirs alone (the bench thread does not read)
    std::vector<std::thread> pool;
    try {
        for (uint64_t i = 0; i < rp.threads; ++i) pool.emplace_back(reader);
    } catch (...) {
        failed.store(true);
        for (auto& t : pool) t.join();
        basalt::platform::close_fd(fd);
        throw;   // the caller strands the buffer
    }
    for (auto& t : pool) t.join();
    basalt::platform::close_fd(fd);
    r.unbuffered = 1;
    r.prio_ok = prio_failed.load() ? 0 : 1;
    r.rd_user = user.load();
    r.rd_kernel = kernel.load();
    r.rd_wait = wait.load();
    if (failed.load()) { r.reason = "read"; return false; }
    r.read_bytes = bytes;
    return true;
}

class Bench {
public:
    Bench(int device, std::string path, uint64_t file_bytes, std::string dir)
        : device_(device), path_(std::move(path)), file_bytes_(file_bytes), dir_(std::move(dir)) {}

    void run() {
        const cudaError_t e = cudaSetDevice(device_);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::raw("HOSTREG_BENCH_FAULT stage=set_device code=%d\n", (int) e);
            return;
        }
        context_line("bench", device_, "ready");
        basalt::log::raw("HOSTREG_BENCH_READY device=%d file_bytes=%llu ready_ns=%lld\n", device_,
                         (unsigned long long) file_bytes_, (long long) grow_time_ns());
        for (uint64_t next = 1;; ++next) {
            const std::string cmd = command_path(dir_, next);
            std::error_code ec;
            while (!std::filesystem::exists(cmd, ec)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            Result r;
            r.wake = grow_time_ns();
            std::string line;
            {
                std::ifstream in(cmd, std::ios::binary);
                std::getline(in, line);
            }
            std::filesystem::remove(cmd, ec);
            Command c;
            std::string err;
            if (!parse_command(line, file_bytes_, c, err)) {
                r.reason = "parse_" + err;
            } else if (c.seq != next) {
                r.reason = "seq";
            } else if (!allowed(s_, c, err)) {
                r.reason = "refused_" + err;
            } else {
                execute(c, r);
            }
            reply(next, c, r);
            if (r.ok && c.op == Op::Quit) return;
        }
    }

private:
    void execute(const Command& c, Result& r) {
        const uint64_t bytes = c.width_mib * kMiB;   // a multiple of 2 MiB already
        r.before = dxgi_now();
        r.rd = c.rd;
        const CpuTimes p0 = process_cpu();
        r.t0 = grow_time_ns();
        r.ok = true;
        auto stamp = [](int64_t& into, int64_t from) { into = grow_time_ns() - from; };
        switch (c.op) {
            case Op::Noop:
                if (c.noop_us) std::this_thread::sleep_for(std::chrono::microseconds(c.noop_us));
                break;
            case Op::AllocFree:
            case Op::AllocReadFree:
            case Op::Prep:
            case Op::Combo: {
                auto t = grow_time_ns();
                auto* p = (uint8_t*) basalt::platform::alloc_aligned((size_t) bytes, (size_t) kAlign);
                stamp(r.alloc, t);
                if (p == nullptr) { r.ok = false; r.reason = "alloc"; break; }
                t = grow_time_ns();
                touch_pages(p, bytes);
                stamp(r.touch, t);
                if (c.op == Op::AllocReadFree || c.op == Op::Combo) {
                    t = grow_time_ns();
                    bool read_ok = false;
                    try {
                        read_ok = c.rd.paced() ? read_paced(path_, c.off, bytes, p, c.rd, r)
                                               : read_range(path_, c.off, bytes, p, r);
                    } catch (...) {
                        // A loader that threw may still have a worker writing: the buffer is stranded, the bench stops.
                        stamp(r.read, t);
                        r.ok = false;
                        r.reason = "read_exception";
                        s_.faulted = true;
                        break;
                    }
                    stamp(r.read, t);
                    if (!read_ok) {
                        r.ok = false;
                        t = grow_time_ns();
                        basalt::platform::free_aligned(p);
                        stamp(r.freed, t);
                        break;
                    }
                }
                if (c.op == Op::AllocFree || c.op == Op::AllocReadFree) {
                    t = grow_time_ns();
                    basalt::platform::free_aligned(p);
                    stamp(r.freed, t);
                    break;
                }
                buf_ = p;
                s_.held_mib = c.width_mib;
                if (c.op == Op::Combo) register_held(r);
                break;
            }
            case Op::Register:
                register_held(r);
                break;
            case Op::Unregister: {
                const auto t = grow_time_ns();
                const cudaError_t e = cudaHostUnregister(buf_);
                stamp(r.unreg, t);
                if (e != cudaSuccess) {
                    (void) cudaGetLastError();
                    r.cuda = (int) e;
                    r.ok = false;
                    r.reason = "unregister";
                    s_.faulted = true;   // stranded: still registered as far as anyone can tell, never freed
                    break;
                }
                s_.registered = false;
                break;
            }
            case Op::Free: {
                const auto t = grow_time_ns();
                basalt::platform::free_aligned(buf_);
                stamp(r.freed, t);
                buf_ = nullptr;
                s_.held_mib = 0;
                break;
            }
            case Op::Quit:
                break;
        }
        r.t1 = grow_time_ns();
        const CpuTimes p1 = process_cpu();
        if (p0.user >= 0 && p1.user >= 0) { r.proc_user = p1.user - p0.user; r.proc_kernel = p1.kernel - p0.kernel; }
        r.after = dxgi_now();
    }

    void register_held(Result& r) {
        auto t = grow_time_ns();
        const cudaError_t e = cudaHostRegister(buf_, (size_t) (s_.held_mib * kMiB),
                                               cudaHostRegisterPortable | cudaHostRegisterMapped);
        r.reg = grow_time_ns() - t;
        if (e != cudaSuccess) {
            // As the growth does: a failed registration may refer to earlier asynchronous work; keep it stranded.
            (void) cudaGetLastError();
            r.cuda = (int) e;
            r.ok = false;
            r.reason = "register";
            s_.faulted = true;
            return;
        }
        s_.registered = true;
        void* alias = nullptr;
        t = grow_time_ns();
        const cudaError_t a = cudaHostGetDevicePointer(&alias, buf_, 0);
        r.alias = grow_time_ns() - t;
        if (a != cudaSuccess || alias == nullptr) {
            (void) cudaGetLastError();
            r.cuda = (int) a;
            r.ok = false;
            r.reason = "alias";
            s_.faulted = true;   // the buffer stays held and registered; the harness stops the run
        }
        // The device address is never kept, printed or used.
    }

    void reply(uint64_t seq, const Command& c, Result& r) {
        r.done = grow_time_ns();
        char text[1536];
        std::snprintf(text, sizeof text,
                      "HOSTREG_BENCH seq=%llu op=%s width_mib=%llu ok=%d reason=%s wake_ns=%lld t0_ns=%lld t1_ns=%lld "
                      "done_ns=%lld alloc_ns=%lld touch_ns=%lld read_ns=%lld register_ns=%lld alias_ns=%lld "
                      "unregister_ns=%lld free_ns=%lld read_bytes=%llu unbuffered=%d cuda=%d dxgi_ok0=%d "
                      "dxgi_budget0=%llu dxgi_usage0=%llu pin_allow0=%llu dxgi_ok1=%d dxgi_budget1=%llu "
                      "dxgi_usage1=%llu pin_allow1=%llu held_mib=%llu registered=%d faulted=%d reader=%s "
                      "rthreads=%llu chunk_mib=%llu gap_us=%llu prio=%s prio_ok=%d rd_user_ns=%lld rd_kernel_ns=%lld "
                      "rd_wait_ns=%lld proc_user_ns=%lld proc_kernel_ns=%lld\n",
                      (unsigned long long) seq, op_name(c.op), (unsigned long long) c.width_mib, r.ok ? 1 : 0,
                      r.reason.c_str(), (long long) r.wake, (long long) r.t0, (long long) r.t1, (long long) r.done,
                      (long long) r.alloc, (long long) r.touch, (long long) r.read, (long long) r.reg,
                      (long long) r.alias, (long long) r.unreg, (long long) r.freed, (unsigned long long) r.read_bytes,
                      r.unbuffered, r.cuda, r.before.ok ? 1 : 0, (unsigned long long) r.before.budget,
                      (unsigned long long) r.before.usage, (unsigned long long) r.before.allowance,
                      r.after.ok ? 1 : 0, (unsigned long long) r.after.budget, (unsigned long long) r.after.usage,
                      (unsigned long long) r.after.allowance, (unsigned long long) s_.held_mib, s_.registered ? 1 : 0,
                      s_.faulted ? 1 : 0, r.rd.paced() ? "paced" : "loader", (unsigned long long) r.rd.threads,
                      (unsigned long long) r.rd.chunk_mib, (unsigned long long) r.rd.gap_us, prio_name(r.rd.prio),
                      r.prio_ok, (long long) r.rd_user, (long long) r.rd_kernel, (long long) r.rd_wait,
                      (long long) r.proc_user, (long long) r.proc_kernel);
        basalt::log::raw("%s", text);
        const std::string tmp = dir_ + "\\ack_" + std::to_string(seq) + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            out << text;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, ack_path(dir_, seq), ec);
        if (ec) basalt::log::raw("HOSTREG_BENCH_FAULT stage=ack seq=%llu\n", (unsigned long long) seq);
    }

    int device_;
    std::string path_;
    uint64_t file_bytes_;
    std::string dir_;
    State s_;
    void* buf_ = nullptr;
};

}  // namespace

bool start(int device, const std::string& model_path, uint64_t file_bytes, const std::string& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || model_path.empty() || file_bytes == 0) {
        basalt::log::error("basalt serve", "hostreg_bench: BASALT_HOSTREG_BENCH_DIR is not a directory or no model "
                                           "file; the bench stays off");
        return false;
    }
    context_line("init", device, "start");
    g_device.store(device);
    g_active.store(true);
    // Detached: it owns nothing the engine uses, and a buffer it still holds at exit goes with the process.
    std::thread([device, model_path, file_bytes, dir] {
        Bench(device, model_path, file_bytes, dir).run();
    }).detach();
    return true;
}

bool active() { return g_active.load(); }

void decode_context_note(const char* when) {
    if (!g_active.load()) return;
    context_line("decode", g_device.load(), when);
}

}  // namespace basalt::program::serve::hostreg_bench
