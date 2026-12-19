// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/grow_diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

namespace detail {

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit) {
    spares_fit = spare_bytes > 0 && base_bytes <= budget && spare_bytes <= budget - base_bytes;
    return choose_resident_keep_from(slot_bytes, base_bytes, spares_fit ? budget - spare_bytes : budget, lend_from);
}

uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes) {
    return budget_bytes > 0 && budget_bytes >= complement_bytes ? budget_bytes : 0;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes) {
    if (regions.size() >= 8) {
        // regions are appended at increasing bases and removed in place, so the vector stays sorted by base
        auto it = std::upper_bound(regions.begin(), regions.end(), off,
                                   [](uint64_t x, const HomeRegion& r) { return x < r.base; });
        if (it == regions.begin()) return -1;
        --it;
        return off - it->base <= it->bytes && bytes <= it->bytes - (off - it->base) ? (int) (it - regions.begin()) : -1;
    }
    for (size_t i = 0; i < regions.size(); ++i) {
        const HomeRegion& r = regions[i];
        if (off >= r.base && off - r.base <= r.bytes && bytes <= r.bytes - (off - r.base)) return (int) i;
    }
    return -1;
}

bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets) {
    for (const uint64_t o : offsets)
        if (o != kNoCacheComplement && o >= r.base && o - r.base < r.bytes) return true;
    return false;
}

const char* dyn_state_name(DynState s) {
    switch (s) {
        case DynState::Live: return "live";
        case DynState::Draining: return "draining";
        case DynState::StrandedRegistered: return "stranded_registered";
        case DynState::StrandedUnregistered: return "stranded_unregistered";
        case DynState::Released: return "released";
    }
    return "?";
}

namespace {

constexpr uint64_t kDynAlign = 2ull << 20;   // the P7-N2-3A choice: 2 MiB-aligned alloc_aligned + cudaHostRegister

void* real_alloc(uint64_t bytes) { return basalt::platform::alloc_aligned((size_t) bytes, (size_t) kDynAlign); }
bool real_free(void* p) { basalt::platform::free_aligned(p); return true; }
bool real_register(void* p, uint64_t bytes) {
    const auto status = cudaHostRegister(p, (size_t) bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
    const bool ok = status == cudaSuccess;
    if (!ok) basalt::log::error("RAM", "cudaHostRegister code=%d", (int) status);
    if (!ok) (void) cudaGetLastError();
    return ok;
}
bool real_device_pointer(void* p, const uint8_t** device) {
    void* alias = nullptr;
    const auto status = cudaHostGetDevicePointer(&alias, p, 0);
    const bool ok = status == cudaSuccess && alias != nullptr;
    if (!ok) basalt::log::error("RAM", "cudaHostGetDevicePointer code=%d", (int) status);
    if (!ok) (void) cudaGetLastError();
    *device = ok ? (const uint8_t*) alias : nullptr;
    return ok;
}
bool real_unregister(void* p) {
    const auto status = cudaHostUnregister(p);
    const bool ok = status == cudaSuccess;
    if (!ok) basalt::log::error("RAM", "cudaHostUnregister code=%d", (int) status);
    if (!ok) (void) cudaGetLastError();
    return ok;
}

const DynHostOps kRealOps{real_alloc, real_free, real_register, real_device_pointer, real_unregister, nullptr};
std::atomic<const DynHostOps*> g_dyn_ops{&kRealOps};
}  // namespace

const DynHostOps& ops() { return *g_dyn_ops.load(std::memory_order_acquire); }

void set_dyn_host_ops(const DynHostOps* o) { g_dyn_ops.store(o != nullptr ? o : &kRealOps, std::memory_order_release); }

bool dyn_region_create(uint64_t bytes, HomeRegion& r) {
    r = HomeRegion{};
    if (bytes == 0) return false;
    const uint64_t padded = (bytes + kDynAlign - 1) / kDynAlign * kDynAlign;
    void* p = ops().alloc(padded);
    if (p == nullptr) return false;
    r.bytes = bytes;
    r.alloc_bytes = padded;
    r.arena = p;
    r.dynamic = true;
    r.state = DynState::Draining;   // allocated, not referenced by any place yet: Live once published
    return true;
}

bool dyn_region_pin(HomeRegion& r, std::string& err) {
    if (!r.dynamic || r.arena == nullptr || r.registered) { err = "not an unregistered dynamic region"; return false; }
    if (!ops().host_register(r.arena, r.alloc_bytes)) { err = "cudaHostRegister refused"; return false; }
    r.registered = true;
    const uint8_t* device = nullptr;
    if (!ops().device_pointer(r.arena, &device)) {
        err = "cudaHostGetDevicePointer failed after the registration";
        if (ops().host_unregister(r.arena)) r.registered = false;
        else r.state = DynState::StrandedRegistered;
        return false;
    }
    r.device = device;
    r.pinned = true;
    return true;
}

DynState dyn_region_release(HomeRegion& r, double* phase_ms) {
    using Ms = std::chrono::duration<double, std::milli>;
    if (!r.dynamic || r.arena == nullptr || r.state == DynState::Released) {
        r.state = DynState::Released;
        return r.state;
    }
    r.device = nullptr;   // nothing reads it any more
    r.pinned = false;
    if (r.registered) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ops().host_unregister(r.arena);
        if (phase_ms != nullptr) phase_ms[0] += Ms(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
            r.state = DynState::StrandedRegistered;   // never free memory that may still be registered
            return r.state;
        }
        r.registered = false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const bool freed = ops().free(r.arena);
    if (phase_ms != nullptr) phase_ms[1] += Ms(std::chrono::steady_clock::now() - t1).count();
    if (!freed) {
        r.state = DynState::StrandedUnregistered;
        return r.state;
    }
    r.arena = nullptr;
    r.state = DynState::Released;
    return r.state;
}

bool dyn_ops_real() { return &ops() == &kRealOps; }

uint64_t dyn_region_held(const HomeRegion& r) {
    if (r.state == DynState::Released || r.arena == nullptr) return 0;
    return r.dynamic ? r.alloc_bytes : r.bytes;
}

}  // namespace detail

namespace {

// the RAM a copy may take: what page-locked memory may take when it is `pinned`
bool available_memory_bytes(uint64_t& bytes, bool pinned) {
    basalt::platform::HostMemory m;
    if (!basalt::platform::host_available_memory(m)) return false;
    bytes = pinned ? m.pinnable : m.available;
    return m.available > 0;
}

}  // namespace

// ================================ THE FILE-BACKED SOURCE ================================

// P7-N2-3C: the deferred free of unregistered dynamic regions (set_ram_deferred_free).  The regions it gets are in no
// lookup and no longer registered: nothing reads them; only their pages go back to the OS here.
struct FileExpertSource::FreeWorker {
    std::mutex mu;
    std::condition_variable cv, idle_cv;
    std::vector<detail::HomeRegion> q, failed;
    bool busy = false, stop = false;
    uint64_t pending = 0;
    int64_t freed = 0;
    double last_ms = 0, max_ms = 0;
    // P8-1: monotonic counts (regions queued, frees failed, readings taken) and when the last region was queued and
    // when the last one finished
    int64_t queued = 0, failed_n = 0, reads = 0;
    uint64_t last_queued_ns = 0, last_done_ns = 0;
    static uint64_t now_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    std::thread th;
    FreeWorker() : th([this] { run(); }) {}
    ~FreeWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        th.join();   // what is queued is freed first
    }
    void push(const detail::HomeRegion& r) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(r);
            pending += r.alloc_bytes;
            ++queued;
            last_queued_ns = now_ns();
        }
        cv.notify_one();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        idle_cv.wait(lk, [&] { return q.empty() && !busy; });
    }
    void run() {
        for (;;) {
            detail::HomeRegion r;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (q.empty()) return;
                r = q.front();
                q.erase(q.begin());
                busy = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = detail::ops().free(r.arena);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(mu);
                busy = false;
                pending -= r.alloc_bytes;
                last_ms = ms;
                max_ms = std::max(max_ms, ms);
                if (ok) {
                    r.arena = nullptr;
                    r.state = detail::DynState::Released;
                    ++freed;
                } else {
                    r.state = detail::DynState::StrandedUnregistered;   // unregistered, still allocated: counted
                    failed.push_back(r);
                    ++failed_n;
                }
                last_done_ns = now_ns();
            }
            idle_cv.notify_all();
        }
    }
};

FileExpertSource::FileExpertSource() = default;
FileExpertSource::~FileExpertSource() { advise_worker_.reset(); close(); free_worker_.reset(); }

void FileExpertSource::set_ram_deferred_free(bool on) {
    if (!on && free_worker_) {
        free_worker_->wait_idle();
        collect_free_failures();
    }
    ram_deferred_free_ = on;
    if (on && !free_worker_) free_worker_.reset(new FreeWorker());
}

void FileExpertSource::wait_free_idle() {
    if (free_worker_) free_worker_->wait_idle();
}

uint64_t FileExpertSource::pending_free_bytes() const {
    if (!free_worker_) return 0;
    std::lock_guard<std::mutex> lk(free_worker_->mu);
    return free_worker_->pending;
}

FreeProgress FileExpertSource::free_progress() const {
    FreeProgress p;
    if (!free_worker_) return p;
    std::lock_guard<std::mutex> lk(free_worker_->mu);
    p.done = free_worker_->freed + free_worker_->failed_n;
    p.failed = free_worker_->failed_n;
    p.pending = free_worker_->pending;
    return p;
}

void FileExpertSource::collect_free_failures() {
    if (!free_worker_) return;
    std::vector<detail::HomeRegion> f;
    {
        std::lock_guard<std::mutex> lk(free_worker_->mu);
        f.swap(free_worker_->failed);
    }
    for (const detail::HomeRegion& r : f) {
        basalt::log::warn("basalt", "FileExpertSource: the deferred free of a dynamic RAM region of %.0f MiB failed: "
                                    "kept apart, counted as held, retried at the next RAM command",
                          (double) r.alloc_bytes / 1048576.0);
        stranded_.push_back(r);
    }
}

bool FileExpertSource::open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = basalt::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
        layout.fmt.size() != (size_t) n_layers) {
        err = "FileExpertSource: the native expert layout is incomplete";
        return false;
    }
    uint64_t at = 0;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const size_t i = (size_t) layer;
        const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
        if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
            bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
            err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
            return false;
        }
        const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
        if (at > want || layer_bytes > want - at) {
            err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                  std::to_string(layer);
            return false;
        }
        layer_offsets[i] = layout.offset[i];
        layer_blob_bytes[i] = bytes;
        at += layer_bytes;
    }
    if (at != want) {
        err = "FileExpertSource: the native expert layout has an inconsistent size";
        return false;
    }
    const std::string& path = experts.path;
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize)) { err = "FileExpertSource: cannot open " + path; return false; }
    // a whole file is exactly the experts; a section must be, and lie inside the file
    const uint64_t have = experts.bytes != 0 ? experts.bytes : fsize;
    if (have != want || experts.offset > fsize || have > fsize - experts.offset) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) have,
                      (unsigned long long) want);
        err = buf;
        return false;
    }
    platform::MapOptions mo;
    mo.offset = experts.offset;
    mo.bytes = want;
    mo.shared = true;
    std::string map_err;
    auto view_map = platform::MappedFile::open_ro(path, &map_err, mo);
    if (!view_map) { err = "FileExpertSource: " + map_err; return false; }
    // A plain descriptor for the prompt path's positional reads: the view stays read-only for the compute.  The
    // bulk fills read it unbuffered through the loader.  A failure here is not fatal - the caller
    // falls back to copying from the view.
    fd_ = platform::open_fd_utf8(path);
    path_ = path;
    view_ = std::move(*view_map);
    file_off_ = experts.offset;
    base_ = view_.data();
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    return true;
}

void FileExpertSource::close() {
    repin_join();
    if (complement_arena_ != nullptr) {
        if (complement_allocation_.allocation_pinned()) complement_allocation_.reset();
        else if (complement_pinned_ && !complement_partial_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_partial_) unregister_complement();
            if (complement_locked_ > 0)
                basalt::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            if (complement_allocation_.data()) complement_allocation_.reset();
            else basalt::platform::free_aligned(complement_arena_);
        }
    }
    if (top_arena_ != nullptr) {
        if (top_pinned_) (void) cudaFreeHost(top_arena_);
        else {
            if (top_locked_ > 0) basalt::platform::unlock_resident(top_arena_, top_locked_);
            std::free(top_arena_);
        }
    }
    for (detail::HomeRegion& r : homes_) {
        if (r.dynamic) {
            r.state = detail::DynState::Draining;
            if (detail::dyn_region_release(r) != detail::DynState::Released) stranded_.push_back(r);
        } else if (r.pinned) (void) cudaFreeHost(r.arena);
        else {
            if (r.locked > 0) basalt::platform::unlock_resident(r.arena, r.locked);
            std::free(r.arena);
        }
    }
    homes_.clear();
    wait_free_idle();
    (void) retry_stranded();
    if (!stranded_.empty())
        basalt::log::warn("basalt", "FileExpertSource: %lld dynamic RAM regions (%.0f MiB) could not be given back at "
                                    "close; the process exit returns them",
                          (long long) stranded_.size(), (double) stranded_bytes() / 1048576.0);
    stranded_.clear();
    ram_changes_ = 0;
    ram_released_total_ = ram_added_total_ = 0;
    homes_pending_.clear();
    homes_next_ = 0;
    top_arena_ = nullptr;
    top_device_ = nullptr;
    top_bytes_ = top_locked_ = 0;
    top_pinned_ = false;
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchanges_ = 0;
    spare_free_.clear();
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = 0;
    complement_offsets_.clear();
    ++places_gen_;
    ++layout_gen_;
    complement_pinned_ = false;
    unpinned_ = false;
    pin_units_.clear();
    pin_state_.reset();
    complement_partial_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    ram_reads_.store(0);
    file_read_bytes_.store(0);
    file_us_.store(0);
    basalt::platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    view_.reset();
    platform::close_fd(fd_);
    fd_ = -1;
    path_.clear();
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    file_off_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) layer_blob_bytes_[(size_t) layer]);
    return true;
}

bool plan_cache_slots(LoadPlan& plan, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs,
                      const int32_t* slots, int64_t n, std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (int64_t i = 0; i < n; ++i) {
        const auto [layer, expert] = pairs[i];
        uint8_t* dst = cache.device_slot(slots[i]);
        if (dst == nullptr) {
            err = "ExpertCache::fill_slot: slot " + std::to_string(slots[i]) + " is outside the arena";
            return false;
        }
        LoadItem it;
        it.bytes = lay.blob_bytes(layer);
        it.dev = dst;
        it.device = device;
        int fd = -1;
        uint64_t off = 0;
        if (src.file_extent(layer, expert, fd, off)) {
            it.file = plan.file_fd(fd);
            it.off = off;
        } else {   // held in RAM already: copied to the card, counted where it was read
            it.from = src.blob(layer, expert);
            it.count = 0;
            if (it.from == nullptr) {
                err = "expert blob " + std::to_string(layer) + "/" + std::to_string(expert) + " is not readable";
                return false;
            }
        }
        plan.add(it);
    }
    cache.note_filled(n);
    return true;
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || !basalt::platform::read_ahead_enabled()) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        // an expert held in RAM is not read from the file
        if (complement_ready_ && complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e] != kNoComplement)
            continue;
        if (const uint8_t* b = mapped_blob(l, e)) basalt::platform::advise_willneed(b, layer_blob_bytes_[(size_t) l]);
    }
    return true;
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (complement_ready_) {
        const uint8_t* held = complement_offsets_[index] != kNoComplement
                                  ? host_at(complement_offsets_[index], bytes) : nullptr;
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

bool FileExpertSource::file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr || fd_ < 0) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    // a blob held in RAM (the complement, or a staged exchange) is not read from the file
    if (complement_ready_ && (complement_offsets_[index] != kNoComplement || (!override_.empty() && override_[index] != nullptr)))
        return false;
    fd = fd_;
    offset = file_off_ + (uint64_t) (b - base_);
    return true;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    LoadPlan reads;
    if (!plan_cache_complement(reads, cache, err, pin, additional_gpu_pairs, lend_from_slot, headroom_bytes, budget_bytes, rank))
        return false;
    Loader loader;
    if (!loader.run(reads, err)) {
        release_complement();
        return false;
    }
    return finish_complement(loader.unbuffered(), err);
}

bool FileExpertSource::plan_cache_complement(
    LoadPlan& load_plan, const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool allow_empty) {
    err.clear();
    headroom_bytes = std::max(headroom_bytes, platform::ram_reserve());   // never lock into the reserve
    const bool budgeted = budget_bytes > 0;   // (a budget clamped to a room of 0 still ranks: it keeps none)
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // Page-aligned slots let registration cut at any expert without splitting its GPU mapping.
    const uint64_t alignment = pin ? std::max<uint64_t>(1, platform::system_page_size()) : 1;
    const auto stride = [alignment](uint64_t bytes) { return detail::cache_complement_stride(bytes, alignment); };
    std::vector<uint64_t> layer_strides(layer_blob_bytes_.size());
    std::transform(layer_blob_bytes_.begin(), layer_blob_bytes_.end(), layer_strides.begin(), stride);
    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    std::vector<uint8_t> on_gpu((size_t) n_layers_ * (size_t) n_expert_, 0);   // held by the cache (counted when filled)
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            on_gpu[(size_t) layer * (size_t) n_expert_ + (size_t) expert] = 1;
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = layer_strides[(size_t) layer];
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
    const bool what_fits = budget_bytes == kResidentWhatFits;   // the soft mode's second try
    uint64_t budget_physical = 0;   // the RAM reading a budget was sized from (0: no budget)
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; clamped to what the RAM has room for.
        uint64_t physical = 0;
        if (!available_memory_bytes(physical, pin)) {
            err = "FileExpertSource: cannot determine available RAM for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t room = ram_tier_room(physical, headroom_bytes, pin);
        if (budget_bytes > room) {
            if (what_fits)
                basalt::log::info("basalt", "FileExpertSource: RAM room for the complement: %.2f GiB (%.2f GiB %s "
                                     "minus %.0f GiB reserve and the page tracking)",
                             (double) room / 1073741824.0, (double) physical / 1073741824.0,
                             pin ? "pinnable" : "available",
                             (double) headroom_bytes / 1073741824.0);
            else
                basalt::log::warn("basalt", "FileExpertSource: --resident-budget-gib %.2f is more than the RAM has room for "
                                     "(%.2f GiB %s minus %.0f GiB reserve and the page tracking): %.2f GiB",
                             (double) budget_bytes / 1073741824.0, (double) physical / 1073741824.0,
                             pin ? "pinnable" : "available",
                             (double) headroom_bytes / 1073741824.0, (double) room / 1073741824.0);
            budget_bytes = room;
        }
    }
    // The free places after the experts (see set_spares).  A swap takes a place of its layer's blob size and gives one
    // of the same size back, so each size keeps its own share of the n places: its layers' share, at least 8.
    std::vector<std::pair<uint64_t, int64_t>> spare_sizes;   // (blob bytes, places)
    uint64_t spare_bytes = 0;
    if (spares_want_ > 0 && n_layers_ > 0) {
        for (const uint64_t b : layer_blob_bytes_) {
            if (b == 0) continue;
            auto it = std::find_if(spare_sizes.begin(), spare_sizes.end(), [&](const auto& x) { return x.first == b; });
            if (it == spare_sizes.end()) spare_sizes.emplace_back(b, 1);
            else ++it->second;
        }
        for (auto& [b, n] : spare_sizes) {
            n = std::max<int64_t>(8, (spares_want_ * n + n_layers_ - 1) / n_layers_);
            spare_bytes += (uint64_t) n * stride(b);
        }
    }

    uint64_t lend_cap = std::numeric_limits<uint64_t>::max();   // the RAM the lend region and the spares may fill up to
    const uint64_t lend_room = what_fits ? 0 : detail::budget_lend_room(budget_bytes, bytes + spare_bytes);
    if (lend_room > 0) {
        // the budget holds every expert of the complement and the free places for the adaptive swaps: none is left to
        // the files, and the prompt path's lend region is kept in what the budget has left (a budget that holds the
        // experts but not the free places keeps them as before: the swaps would lose their places)
        basalt::log::info("basalt", "FileExpertSource: RAM budget %.2f GiB holds the %.2f GiB of experts the GPU cache does "
                             "not hold; the prompt path's lend region takes the rest of it",
                     (double) budget_bytes / 1073741824.0, (double) bytes / 1073741824.0);
        lend_cap = lend_room;
    } else if (budgeted) {
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        // The places have to fit in the RAM the budget may reach: pack the experts to the budget, but never past what
        // leaves the places room beside it.  A budget with room to spare beside it keeps its experts whole.
        uint64_t max_spare_blob = 0;
        for (const auto& [b, n] : spare_sizes) max_spare_blob = std::max(max_spare_blob, stride(b));
        const uint64_t pack_bytes = ram_tier_pack_bytes(
            budget_bytes, ram_tier_room(budget_physical, headroom_bytes, pin), spare_bytes, max_spare_blob);
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                const uint64_t b = layer_strides[(size_t) pr.first];
                if (b > pack_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if (what_fits && held == 0) {
            if (!allow_empty) {   // nothing to keep - the caller's plain mmap fallback, not an empty copy
                err = "FileExpertSource: the RAM has no room for any expert of the complement";
                return false;
            }
            basalt::log::info("basalt", "FileExpertSource: the complement starts empty for a later top-up");
        }
        basalt::log::info("basalt", "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots;
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own allocations,
        // the file cache) could fail a budget the first one had clamped.  (A budget that leaves experts to the files turns
        // `lend` off.)
        uint64_t physical = budget_physical;
        if (physical == 0 && !available_memory_bytes(physical, pin)) {
            err = "FileExpertSource: cannot determine available RAM for the resident-memory safety check";
            return false;
        }
        budget = std::min(ram_tier_room(physical, headroom_bytes, pin), lend_cap);
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds %s RAM (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, pin ? "pinnable" : "available",
                          (double) physical / 1073741824.0,
                          (double) headroom_bytes / 1073741824.0);
            err = message;
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit next to the free places are kept here too (from the last slot down:
    // a short prompt lends only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        bool spares_fit = false;
        keep_from = detail::choose_resident_room(slot_bytes, bytes, budget, lend_from_slot, spare_bytes, spares_fit);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    const uint64_t spare_at = bytes;
    if (bytes == 0 || bytes + spare_bytes > budget) {   // no room: an evicted expert has nowhere to go
        if (spares_want_ > 0 && bytes > 0)
            basalt::log::warn("basalt", "FileExpertSource: the adaptive swaps have no free place: the %.2f GiB of experts "
                                        "leave no room in the RAM budget for the %.2f GiB of places",
                         (double) bytes / 1073741824.0, (double) spare_bytes / 1073741824.0);
        spare_sizes.clear();
    } else bytes += spare_bytes;

    // The experts the GPU cache was filled from sit in the file cache and the mapping; give them back first, so the
    // arena below does not have to reclaim them while the drive is being read.
    if (bytes > 0) {
        (void) basalt::platform::drop_mapped_view(base_, mapped_bytes_, 0, mapped_bytes_);
        basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    }

    // The copy is allocated here and given its pages by the reads that fill it; it is pinned once they have landed
    // (pin_landed_complement), so the RAM it holds grows with the pass instead of being held for the whole of it.
    RamAllocation allocation;
    void* arena = nullptr;
    const uint8_t* host = nullptr;
    bool register_arena = false;   ///< ordinary memory registered with the driver after its reads
    std::string note;
    // One alignment for both arena paths, so one call releases it whichever way it was chosen.
    constexpr size_t kArenaAlign = 2ull << 20;
    auto release = [&]() {   // nothing is pinned or locked before the reads
        if (arena == nullptr) return;
        if (allocation.data()) allocation.reset();
        else basalt::platform::free_aligned(arena);
        arena = nullptr;
    };
    if (bytes > 0) {
        basalt::log::info("basalt", "FileExpertSource: allocating %.2f GiB %s cache complement",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        if (pin) {
            // Allocation-backed pins need no portable registration. Ordinary spans are registered after the read.
            const bool huge = !pin_reaches_cma(bytes);
            if (!huge)
                basalt::log::info("basalt", "FileExpertSource: the complement reaches into the CMA pageblocks: base "
                                            "pages, so its pin moves no huge page");
            if (allocation.allocate(bytes, true, huge)) arena = allocation.data();
            if (arena != nullptr) {
                register_arena = true;
            } else {
                note = "no aligned memory for registration";
            }
        }
        if (arena == nullptr) {
            arena = basalt::platform::alloc_aligned((size_t) bytes, kArenaAlign);
            if (arena == nullptr) {
                err = "FileExpertSource: pageable resident complement allocation failed";
                return false;
            }
        }
        host = (const uint8_t*) arena;
    }

    const double alloc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count();
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            const uint64_t blob_bytes = layer_blob_bytes_[(size_t) layer];
            if (offsets[index] > bytes || blob_bytes > bytes - offsets[index] || mapped_blob(layer, expert) == nullptr) {
                err = "FileExpertSource: invalid blob bounds while building the cache complement";
                release();
                return false;
            }
        }
    std::vector<uint64_t> bounds;   // where a registration the driver refuses whole may be cut: blob starts
    if (register_arena && !allocation.allocation_pinned()) {
        std::vector<uint64_t> starts;
        for (uint64_t off : offsets) if (off != kNoComplement) starts.push_back(off);
        uint64_t at = spare_at;
        for (const auto& [blob, count] : spare_sizes)
            for (int64_t i = 0; i < count; ++i, at += stride(blob)) starts.push_back(at);
        bounds = ram_pin_slices(std::move(starts), ram_padded(bytes), alignment, 1ull << 30);
    }
    // Experts are read straight into the arena with unbuffered reads, so the file cache neither copies them nor
    // evicts anything; ranges that are not block-aligned, or a file system without unbuffered reads, take the mapped copy.
    // The GPU cache's experts kept here for the prompt path's loan are counted by its fill; experts left on the file are
    // not placed at all.
    const int load_file = fd_ >= 0 ? load_plan.file_fd(fd_) : load_plan.file(path_);   // the path when the descriptor did not open
    uint64_t read_bytes = 0;
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            LoadItem it;
            it.file = load_file;
            it.off = file_off_ + layer_offsets_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
            it.bytes = layer_blob_bytes_[(size_t) layer];
            it.host = (uint8_t*) host + offsets[index];
            it.count = on_gpu[index] ? 0 : it.bytes;
            read_bytes += it.bytes;
            load_plan.add(it);
        }
    pending_complement_ = PendingComplement{0, false, note, pin, pin_t0, alloc_s, read_bytes, lend, n_slots,
                                            lend_from_slot, additional_gpu_pairs.size(), arena != nullptr && pin,
                                            register_arena, std::move(bounds)};
    load_plan.after_reads([this](std::string&) { pin_landed_complement(); return true; });
    complement_arena_ = arena;
    complement_allocation_ = std::move(allocation);
    complement_host_ = host;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    ++places_gen_;
    ++layout_gen_;
    complement_pinned_ = false;
    complement_pin_limit_ = 0;
    complement_partial_ = false;
    complement_locked_ = 0;
    complement_lock_off_ = 0;
    complement_lent_slots_ = lend ? n_slots - keep_from : 0;
    spare_free_.clear();
    {
        uint64_t at = spare_at;
        for (const auto& [b, n] : spare_sizes)
            for (int64_t i = 0; i < n; ++i, at += stride(b)) spare_free_.emplace_back(at, b);
        if (!spare_sizes.empty())
            basalt::log::info("basalt", "FileExpertSource: %lld free places for the adaptive swaps (%zu blob sizes, %.0f MiB)",
                         (long long) spare_free_.size(), spare_sizes.size(), (double) (at - spare_at) / 1048576.0);
    }
    complement_ready_ = true;
    return true;
}

void FileExpertSource::pin_landed_complement() {
    PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads) return;
    pc.pin_after_reads = false;
    void* arena = complement_arena_;
    const uint64_t bytes = complement_bytes_;
    const uint8_t* device = nullptr;
    uint64_t partial_pin = 0, locked = 0, lock_off = 0;
    std::vector<uint64_t> slice_at;
    std::vector<const uint8_t*> slice_dev;
    std::string& note = pc.note;
    const auto reg_t0 = std::chrono::steady_clock::now();
    if (pc.register_arena) {
        RamPin rp = pin_ram(complement_allocation_, pc.bounds, /*mapped=*/true, &device);
        if (rp.allocation_backed) {
            partial_pin = bytes;
            note = "CUDA-pinned through host VMM";
        } else {
            partial_pin = std::min(bytes, rp.registered_bytes);
            lock_off = rp.lock_off;
            locked = rp.locked_bytes;
            slice_at = std::move(rp.slice_starts);
            slice_dev = std::move(rp.slice_devices);
            if (rp.sliced || rp.capped) {
                note = "registered " + std::to_string(partial_pin >> 20) + " MiB in " +
                       std::to_string(slice_at.size()) + " ranges";
                if (rp.capped) note += "; " + rp.cap_why;
                if (!rp.refused.empty()) note += "; CUDA registration refused (" + rp.refused + ")";
            } else if (device != nullptr) {
                note = "page-locked and mapped";
            } else {
                note = "page-locking refused (" + rp.refused + ")";
            }
            if (!rp.lock_note.empty()) note += "; " + rp.lock_note;
        }
    } else {
        // no memory the driver could register: the copy is locked in the working set instead
        const basalt::platform::LockResult lr = basalt::platform::lock_resident((uint8_t*) arena, bytes);
        locked = lr.locked_bytes;
        note += (note.empty() ? "" : "; ") + lr.note;
    }
    pc.register_arena = false;
    pc.reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_t0).count();
    complement_device_ = device;
    complement_slice_at_ = std::move(slice_at);
    complement_slice_dev_ = std::move(slice_dev);
    complement_pinned_ = partial_pin > 0 && bytes > 0;
    complement_pin_limit_ = partial_pin;
    complement_partial_ = partial_pin > 0;
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
}

uint64_t FileExpertSource::pin_pending() const {
    const PendingComplement& pc = pending_complement_;
    return pc.pin_after_reads && pc.register_arena && !complement_allocation_.allocation_pinned()
               ? complement_allocation_.capacity() : 0;
}

void FileExpertSource::release_complement() {
    if (complement_arena_ == nullptr) return;
    if (complement_allocation_.allocation_pinned()) complement_allocation_.reset();
    else if (pending_complement_.pinned_ok) (void) cudaFreeHost(complement_arena_);
    else {
        if (complement_pin_limit_ > 0) {   // registered after the reads
            if (complement_slice_at_.empty()) (void) cudaHostUnregister(complement_arena_);
            else for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
        }
        if (complement_locked_ > 0) basalt::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
        if (complement_allocation_.data()) complement_allocation_.reset();
        else basalt::platform::free_aligned(complement_arena_);
    }
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_ready_ = false;
}

bool FileExpertSource::finish_complement(bool unbuffered, std::string& err) {
    err.clear();
    const PendingComplement& pc = pending_complement_;
    const std::string& note = pc.note;
    const bool pin = pc.pin;
    const bool lend = pc.lend;
    const int64_t n_slots = pc.n_slots, lend_from_slot = pc.lend_from_slot;
    if (!unbuffered) basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    basalt::log::info("basalt", "FileExpertSource: cache complement: allocation %.1f s, registration %.1f s, %.2f GB read in "
                 "the start's pass (%s)", pc.alloc_s, pc.reg_s, (double) pc.read_bytes / 1e9, unbuffered ? "unbuffered" : "buffered");
    // The GPU cache's experts are not in the complement: refilling a lent slot reads them through the view again.
    basalt::platform::ram_guard_reclaim_view(base_, mapped_bytes_);
    basalt::log::info("basalt", "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pc.pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    if (lend)
        basalt::log::info("basalt", "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s", (long long) complement_lent_slots_, (long long) (n_slots - lend_from_slot),
                     complement_lent_slots_ < n_slots - lend_from_slot
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (pc.additional_gpu > 0) {
        basalt::log::info("basalt", "FileExpertSource: %zu experts held only by another GPU are not kept here (read from the "
                             "file when needed)",
                     pc.additional_gpu);
    }
    return true;
}

const uint8_t* FileExpertSource::host_at(uint64_t off, uint64_t bytes) const {
    if (off < complement_bytes_)
        return complement_host_ != nullptr && bytes <= complement_bytes_ - off ? complement_host_ + (size_t) off : nullptr;
    const uint64_t o2 = off - complement_bytes_;
    if (off >= homes_start() && !homes_.empty()) {
        const int r = detail::home_region_find(homes_, off, bytes);
        return r < 0 ? nullptr : (const uint8_t*) homes_[(size_t) r].arena + (size_t) (off - homes_[(size_t) r].base);
    }
    return top_arena_ != nullptr && o2 <= top_bytes_ && bytes <= top_bytes_ - o2 ? (const uint8_t*) top_arena_ + (size_t) o2
                                                                                 : nullptr;
}

// Main thread only, between requests, after wait_commit / apply_pending / xq_drain: no pool, keep-alive or read-ahead
// thread reads blob() or the offsets then.  Regions are appended in the offset space (homes_next_ only grows).
bool FileExpertSource::homes_take(const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err,
                                  std::vector<uint8_t*>& dst) {
    err.clear();
    dst.clear();
    if (!complement_ready_ || !homes_pending_.empty()) { err = "no resident copy to give homes to"; return false; }
    if (!staged_.empty()) { err = "an exchange is in flight"; return false; }
    uint64_t total = 0;
    for (const auto& [l, e] : experts) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) { err = "an expert outside the model"; return false; }
        total += layer_blob_bytes_[(size_t) l];
    }
    if (total == 0) return true;
    // the RAM left over keeps the homes reserve free above the reserve (what the guard stops a request at)
    const uint64_t budget = basalt::platform::ram_budget(nullptr, complement_pinned_ || top_pinned_);
    if (total > budget || homes_reserve_ > budget - total) {
        const uint64_t room = budget > homes_reserve_ ? budget - homes_reserve_ : 0;
        err = "the experts the cache gives back need " + std::to_string((total + (1u << 20) - 1) >> 20) +
              " MiB of RAM, and " + std::to_string(room >> 20) + " MiB are free above the RAM floor";
        return false;
    }
    // regions of a bounded size: one that no expert uses any more can then be returned on its own
    constexpr uint64_t kRegionBytes = 96ull << 20;
    if (homes_next_ < homes_start()) homes_next_ = homes_start();
    size_t k = 0;
    while (k < experts.size()) {
        uint64_t bytes = 0;
        size_t n = 0;
        while (k + n < experts.size() && (n == 0 || bytes < kRegionBytes))
            bytes += layer_blob_bytes_[(size_t) experts[k + n++].first];
        detail::HomeRegion r;
        r.bytes = bytes;
        if (complement_pinned_ || top_pinned_) {
            void* arena = nullptr;
            if (cudaHostAlloc(&arena, (size_t) bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                void* alias = nullptr;
                if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                    r.arena = arena;
                    r.device = (const uint8_t*) alias;
                    r.pinned = true;
                } else {
                    (void) cudaFreeHost(arena);
                }
            }
            (void) cudaGetLastError();
        }
        if (r.arena == nullptr) {
            r.arena = std::malloc((size_t) bytes);
            if (r.arena == nullptr) {
                err = "the RAM for the experts the cache gives back could not be allocated";
                dst.clear();
                homes_abort();
                return false;
            }
            if (complement_locked_ > 0 || top_locked_ > 0)
                r.locked = basalt::platform::lock_resident(r.arena, bytes).locked_bytes;
        }
        r.base = homes_next_;
        homes_next_ += bytes;
        homes_.push_back(r);
        uint64_t at = 0;
        for (size_t m = 0; m < n; ++m) {
            const auto& [l, e] = experts[k + m];
            homes_pending_.emplace_back((size_t) l * (size_t) n_expert_ + (size_t) e, r.base + at);
            dst.push_back((uint8_t*) r.arena + (size_t) at);
            at += layer_blob_bytes_[(size_t) l];
        }
        k += n;
    }
    return true;
}

void FileExpertSource::homes_commit() {
    for (const auto& [i, off] : homes_pending_)
        if (i < complement_offsets_.size()) complement_offsets_[i] = off;
    homes_pending_.clear();
    ++places_gen_;
    ++layout_gen_;
}

void FileExpertSource::homes_abort() {
    homes_pending_.clear();
    (void) homes_reclaim();
}

bool FileExpertSource::home_release(int64_t layer, int64_t expert) {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start())
        return false;
    spare_free_.emplace_back(complement_offsets_[i], layer_blob_bytes_[(size_t) layer]);
    complement_offsets_[i] = kNoComplement;
    ++places_gen_;
    return true;
}

uint64_t FileExpertSource::homes_reclaim() {
    uint64_t freed = 0;
    for (size_t k = homes_.size(); k-- > 0;) {
        const detail::HomeRegion r = homes_[k];
        if (r.dynamic) continue;   // the RAM command gives dynamic regions back (shrink_ram_experts)
        if (detail::home_region_used(r, complement_offsets_)) continue;
        bool pending = false;
        for (const auto& p : homes_pending_) pending = pending || (p.second >= r.base && p.second - r.base < r.bytes);
        if (pending) continue;
        spare_free_.erase(std::remove_if(spare_free_.begin(), spare_free_.end(),
                                         [&](const std::pair<uint64_t, uint64_t>& f) {
                                             return f.first >= r.base && f.first - r.base < r.bytes;
                                         }),
                          spare_free_.end());
        if (r.pinned) (void) cudaFreeHost(r.arena);
        else {
            if (r.locked > 0) basalt::platform::unlock_resident(r.arena, r.locked);
            std::free(r.arena);
        }
        freed += r.bytes;
        homes_.erase(homes_.begin() + (ptrdiff_t) k);
    }
    return freed;
}

uint64_t FileExpertSource::homes_compact() {
    if (!complement_ready_ || homes_.empty() || !homes_pending_.empty() || !staged_.empty() || exchange_live()) return 0;
    // dynamic regions are the RAM command's (registered, given back whole): the compaction moves only the VRAM homes
    if (std::any_of(homes_.begin(), homes_.end(), [](const detail::HomeRegion& r) { return r.dynamic; })) return 0;
    std::vector<std::pair<int32_t, int32_t>> live;
    uint64_t used = 0;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        if (complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start()) continue;
        const int32_t l = (int32_t) (i / (size_t) n_expert_);
        live.emplace_back(l, (int32_t) (i % (size_t) n_expert_));
        used += layer_blob_bytes_[(size_t) l];
    }
    constexpr uint64_t kSlackBytes = 96ull << 20;   // one region of slack is not worth a copy
    const uint64_t held = homes_bytes();
    if (held < used + kSlackBytes) return 0;
    if (live.empty()) return homes_reclaim();
    std::string err;
    std::vector<uint8_t*> dst;
    if (!homes_take(live, err, dst)) return 0;
    // the copies are made from the old places; the offsets move only at the commit
    for (size_t k = 0; k < live.size(); ++k) {
        const size_t i = (size_t) live[k].first * (size_t) n_expert_ + (size_t) live[k].second;
        const uint64_t bytes = layer_blob_bytes_[(size_t) live[k].first];
        const uint8_t* from = host_at(complement_offsets_[i], bytes);
        if (from == nullptr) { homes_abort(); return 0; }
        std::memcpy(dst[k], from, (size_t) bytes);
    }
    homes_commit();
    (void) homes_reclaim();
    return held - homes_bytes();
}

size_t FileExpertSource::homes_release_vram() {
    if (!complement_ready_ || homes_.empty() || base_ == nullptr || !homes_pending_.empty() || !staged_.empty() ||
        exchange_live())
        return 0;
    size_t released = 0;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        const uint64_t off = complement_offsets_[i];
        if (off == kNoComplement || off < homes_start()) continue;
        const bool vram_home = std::any_of(homes_.begin(), homes_.end(), [&](const detail::HomeRegion& r) {
            return !r.dynamic && off >= r.base && off - r.base < r.bytes;
        });
        if (!vram_home) continue;
        const size_t l = i / (size_t) n_expert_;
        spare_free_.emplace_back(off, layer_blob_bytes_[l]);
        complement_offsets_[i] = kNoComplement;
        ++released;
    }
    if (released > 0) { ++places_gen_; ++layout_gen_; }
    return released;
}

bool FileExpertSource::exchange_live() const {
    return std::any_of(override_.begin(), override_.end(), [](const uint8_t* p) { return p != nullptr; });
}

uint64_t FileExpertSource::homes_bytes() const {
    uint64_t n = 0;
    for (const auto& r : homes_) n += r.bytes;
    return n;
}

uint64_t FileExpertSource::dynamic_resident_bytes() const {
    uint64_t n = 0;
    for (const auto& r : homes_)
        if (r.dynamic) n += r.bytes;
    return n;
}

uint64_t FileExpertSource::stranded_bytes() const {
    uint64_t n = 0;
    for (const auto& r : stranded_) n += detail::dyn_region_held(r);
    return n;
}

FileExpertSource::RamStats FileExpertSource::ram_stats(const std::function<bool(int32_t, int32_t)>& on_gpu) const {
    RamStats st;
    st.fixed_bytes = fixed_resident_bytes();
    st.dynamic_bytes = dynamic_resident_bytes();
    st.vram_home_bytes = homes_bytes() - st.dynamic_bytes;
    st.resident_bytes = elastic_resident_bytes();
    st.stranded_bytes = stranded_bytes();
    uint64_t dyn_alloc = 0;
    st.pinned_bytes = (complement_pinned_ ? complement_pin_limit_ : 0) + (top_pinned_ ? top_bytes_ : 0);
    for (const auto& r : homes_) {
        if (r.dynamic) { dyn_alloc += r.alloc_bytes; ++st.regions; }
        if (r.pinned) st.pinned_bytes += r.bytes;
    }
    st.physical_bytes = st.fixed_bytes + st.vram_home_bytes + dyn_alloc + st.stranded_bytes;
    st.stranded_regions = (int64_t) stranded_.size();
    if (free_worker_) {
        std::lock_guard<std::mutex> lk(free_worker_->mu);
        st.pending_free_bytes = free_worker_->pending;
        st.async_frees = free_worker_->freed;
        st.async_free_last_ms = free_worker_->last_ms;
        st.async_free_max_ms = free_worker_->max_ms;
        st.free_queued = free_worker_->queued;
        st.free_failed = free_worker_->failed_n;
        st.free_done = free_worker_->freed + free_worker_->failed_n;
        st.free_seq = ++free_worker_->reads;
        st.free_last_queued_ns = free_worker_->last_queued_ns;
        st.free_last_done_ns = free_worker_->last_done_ns;
        for (const detail::HomeRegion& r : free_worker_->failed) {   // failed, not collected yet: held all the same
            st.stranded_bytes += r.alloc_bytes;
            ++st.stranded_regions;
        }
        st.physical_bytes += st.pending_free_bytes;
        for (const detail::HomeRegion& r : free_worker_->failed) st.physical_bytes += r.alloc_bytes;
    }
    st.changes = ram_changes_;
    st.released_total_bytes = ram_released_total_;
    st.added_total_bytes = ram_added_total_;
    if (complement_ready_) {
        const uint64_t hstart = homes_start();
        const uint64_t page = std::max<uint64_t>(1, platform::system_page_size());
        for (int64_t l = 0; l < n_layers_; ++l) {
            const uint64_t blob = layer_blob_bytes_[(size_t) l];
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
                const uint64_t off = idx < complement_offsets_.size() ? complement_offsets_[idx] : kNoComplement;
                if (off != kNoComplement) {
                    ++st.resident_experts;
                    if (off >= hstart) {
                        const int r = detail::home_region_find(homes_, off, blob);
                        if (r >= 0 && homes_[(size_t) r].dynamic) ++st.dynamic_experts;
                    }
                } else if (!on_gpu || !on_gpu((int32_t) l, (int32_t) e)) {
                    ++st.ssd_experts;
                    st.ssd_bytes += detail::cache_complement_stride(blob, page);   // what a growth places
                }
            }
        }
    }
    st.max_bytes = st.resident_bytes + st.ssd_bytes;
    return st;
}

bool FileExpertSource::give_back_dynamic(detail::HomeRegion r, RamAdjustResult* out) {
    r.state = detail::DynState::Draining;
    if (ram_deferred_free_ && free_worker_ && r.dynamic && r.arena != nullptr) {
        // unregistered here (the driver's page tables: nothing on the GPU reads it after), freed by the worker
        r.device = nullptr;
        r.pinned = false;
        if (r.registered) {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = detail::ops().host_unregister(r.arena);
            if (out != nullptr)
                out->unregister_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!ok) {
                r.state = detail::DynState::StrandedRegistered;   // never free memory that may still be registered
                basalt::log::warn("basalt", "FileExpertSource: a dynamic RAM region of %.0f MiB could not be "
                                            "unregistered: kept apart, counted as held, retried at the next RAM command",
                                  (double) r.alloc_bytes / 1048576.0);
                stranded_.push_back(r);
                if (out != nullptr) ++out->new_stranded;
                return false;
            }
            r.registered = false;
        }
        free_worker_->push(r);
        if (out != nullptr) {
            out->deferred_free = true;
            out->free_queued_bytes += r.alloc_bytes;
        }
        return true;
    }
    double ms[2] = {0, 0};
    const detail::DynState s = detail::dyn_region_release(r, ms);
    if (out != nullptr) {
        out->unregister_ms += ms[0];
        out->free_ms += ms[1];
    }
    if (s == detail::DynState::Released) return true;
    basalt::log::warn("basalt", "FileExpertSource: a dynamic RAM region of %.0f MiB could not be given back (%s): kept "
                                "apart, counted as held, retried at the next RAM command",
                      (double) r.alloc_bytes / 1048576.0, detail::dyn_state_name(s));
    stranded_.push_back(r);
    if (out != nullptr) ++out->new_stranded;
    return false;
}

int64_t FileExpertSource::retry_stranded() {
    collect_free_failures();
    int64_t n = 0;
    for (size_t k = stranded_.size(); k-- > 0;) {
        if (detail::dyn_region_release(stranded_[k]) != detail::DynState::Released) continue;
        stranded_.erase(stranded_.begin() + (ptrdiff_t) k);
        ++n;
    }
    return n;
}

bool FileExpertSource::shrink_ram_experts(uint64_t target_bytes, const std::vector<float>* usage, RamAdjustResult& out,
                                          std::string& err, uint64_t max_release_bytes) {
    using Ms = std::chrono::duration<double, std::milli>;
    err.clear();
    out = RamAdjustResult{};
    out.requested_bytes = target_bytes;
    if (!complement_ready_) { err = "RAM: the resident expert copy is not active"; return false; }
    if (!homes_pending_.empty() || !staged_.empty() || exchange_live()) {
        err = "RAM: an expert swap or a home take is in flight";
        return false;
    }
    if (unpinned_) { err = "RAM: the resident copy is unpinned (asleep)"; return false; }
    drain_advise();
    out.retried_stranded = retry_stranded();
    out.before_bytes = elastic_resident_bytes();
    // the floor: the copy the load made and the VRAM cache's homes (only dynamic regions are given back here)
    const uint64_t floor_b = out.before_bytes - dynamic_resident_bytes();
    uint64_t effective = target_bytes;
    if (effective < floor_b) {
        effective = floor_b;
        out.clamped = true;
        out.stop_reason = "floor";
    }
    out.after_bytes = out.before_bytes;
    if (out.before_bytes <= effective) return true;

    const size_t n_regions = homes_.size();
    std::vector<std::vector<size_t>> experts_in(n_regions);
    std::vector<double> use_sum(n_regions, 0.0);
    std::vector<uint8_t> has_free(n_regions, 0);
    const uint64_t hstart = homes_start();
    for (int64_t l = 0; l < n_layers_; ++l) {
        const uint64_t blob = layer_blob_bytes_[(size_t) l];
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            const uint64_t off = complement_offsets_[idx];
            if (off == kNoComplement || off < hstart) continue;
            const int r = detail::home_region_find(homes_, off, blob);
            if (r < 0 || !homes_[(size_t) r].dynamic) continue;
            experts_in[(size_t) r].push_back(idx);
            if (usage != nullptr && idx < usage->size()) use_sum[(size_t) r] += (double) (*usage)[idx];
        }
    }
    for (const auto& f : spare_free_) {
        if (f.first < hstart) continue;
        const int r = detail::home_region_find(homes_, f.first, f.second);
        if (r >= 0) has_free[(size_t) r] = 1;
    }
    std::vector<size_t> order;
    for (size_t k = 0; k < n_regions; ++k)
        if (homes_[k].dynamic) order.push_back(k);
    auto avg = [&](size_t k) { return experts_in[k].empty() ? 0.0 : use_sum[k] / (double) experts_in[k].size(); };
    // coldest first: a region holding a free place of the adaptive swaps last, then the least used, then the newest
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (has_free[a] != has_free[b]) return has_free[a] < has_free[b];
        if (avg(a) != avg(b)) return avg(a) < avg(b);
        return homes_[a].base > homes_[b].base;
    });
    std::vector<uint8_t> drop(n_regions, 0);
    uint64_t cur = out.before_bytes;
    for (size_t k : order) {
        if (cur <= effective) break;
        if (max_release_bytes > 0 && cur < out.before_bytes && out.before_bytes - cur + homes_[k].bytes > max_release_bytes)
            break;   // a stepped shrink: the rest at the next step (coldest first, so no smaller region is picked instead)
        drop[k] = 1;
        cur -= homes_[k].bytes;
    }
    // 1. take the chosen regions out of every lookup: their experts' places, their free places, the region table
    std::vector<detail::HomeRegion> victims, kept;
    for (size_t k = 0; k < n_regions; ++k) {
        if (!drop[k]) { kept.push_back(homes_[k]); continue; }
        const detail::HomeRegion& r = homes_[k];
        for (size_t idx : experts_in[k]) {
            complement_offsets_[idx] = kNoComplement;
            ++out.evicted_experts;
        }
        spare_free_.erase(std::remove_if(spare_free_.begin(), spare_free_.end(),
                                         [&](const std::pair<uint64_t, uint64_t>& f) {
                                             return f.first >= r.base && f.first - r.base < r.bytes;
                                         }),
                          spare_free_.end());
        victims.push_back(r);
        victims.back().state = detail::DynState::Draining;
    }
    if (victims.empty()) {
        out.clamped = true;
        if (out.stop_reason.empty()) out.stop_reason = "nothing to give back";
        return true;
    }
    homes_.swap(kept);
    ++places_gen_;
    ++layout_gen_;
    // 2. give them back (the engine has synchronized the GPU and drained every reader before the command)
    for (const detail::HomeRegion& r : victims) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!give_back_dynamic(r, &out)) ++out.failed_steps;
        out.released_bytes += r.bytes;
        ++out.steps;
        out.step_max_ms = std::max(out.step_max_ms, Ms(std::chrono::steady_clock::now() - t0).count());
    }
    ++ram_changes_;
    ram_released_total_ += out.released_bytes;
    out.operation = "shrink";
    out.after_bytes = elastic_resident_bytes();
    return true;
}

std::vector<FileExpertSource::Cand> FileExpertSource::growth_candidates(
    const std::vector<float>* usage, const std::vector<int32_t>* rank,
    const std::function<bool(int32_t, int32_t)>& on_gpu) const {
    const bool ranked = rank != nullptr && rank->size() >= complement_offsets_.size();
    std::vector<Cand> cands;
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (complement_offsets_[idx] != kNoComplement) continue;
            if (on_gpu && on_gpu((int32_t) l, (int32_t) e)) continue;
            cands.push_back({(int32_t) l, (int32_t) e, usage != nullptr && idx < usage->size() ? (*usage)[idx] : 0.0f,
                             ranked ? (*rank)[idx] : std::numeric_limits<int32_t>::max()});
        }
    // the hottest experts the SSD serves first: the most used now, then the profile's rank
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.use != b.use) return a.use > b.use;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
    });
    return cands;
}

namespace {
int64_t grow_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

// Until publish this is the sole owner. The reserved quarantine slot cannot allocate on failure.
struct FileExpertSource::PreparedRegion {
    FileExpertSource& source;
    GrowStep& step;
    detail::HomeRegion region{};
    PreparedRegion(FileExpertSource& s, GrowStep& g) : source(s), step(g) {}
    PreparedRegion(const PreparedRegion&) = delete;
    PreparedRegion& operator=(const PreparedRegion&) = delete;
    ~PreparedRegion() {
        if (!region.arena) return;
        const auto start = grow_ns();
        if (region.state == detail::DynState::StrandedRegistered ||
            detail::dyn_region_release(region, step.release_ms) != detail::DynState::Released) {
            source.stranded_.push_back(region);
            step.fatal = true;
        }
        step.cleanup_ns = grow_ns() - start;
    }
};

bool FileExpertSource::grow_one(const std::vector<float>* usage, const std::vector<int32_t>* rank,
                                const std::function<bool(int32_t, int32_t)>& on_gpu, GrowStep& step, std::string& err) {
    const auto start = grow_ns();
    const auto refuse = [&](const char* why) { err = why; return false; };
    const auto quiet = [&] {
        return ram_elastic_ && complement_ready_ && !unpinned_ && pin_threads_.empty() &&
               homes_pending_.empty() && staged_.empty() && !exchange_live() && stranded_.empty() &&
               pending_free_bytes() == 0;
    };
    collect_free_failures();
    if (step.cap != (64ull << 20) && step.cap != (128ull << 20) && step.cap != (256ull << 20)) return refuse("width");
    if (!quiet() || !on_gpu || !step.admit || !step.commit || step.added || ram_elastic_region_bytes_ < step.cap)
        return refuse("not_ready");
    step.gen = places_gen_;
    const uint64_t page = platform::system_page_size();
    const uint64_t base = std::max(homes_next_, homes_start());
    if (!page || page > step.cap || base > UINT64_MAX - step.cap || step.gen == UINT64_MAX)
        return refuse("bounds");
    struct Place { size_t index; int32_t layer, expert; uint64_t offset, file, size; };
    std::vector<Place> plan;
    uint64_t bytes = 0;
    for (const auto& c : growth_candidates(usage, rank, on_gpu)) {
        const size_t l = (size_t) c.layer;
        const uint64_t size = layer_blob_bytes_[l];
        if (!size || size > step.cap) return refuse("blob_size");
        const uint64_t stride = detail::cache_complement_stride(size, page);
        if (stride > step.cap - bytes) break;
        // open() validated each layer's contiguous file range.
        const uint64_t at = layer_offsets_[l] + (uint64_t) c.expert * size;
        if (at > mapped_bytes_ || size > mapped_bytes_ - at || file_off_ > UINT64_MAX - at - size)
            return refuse("file_range");
        plan.push_back({l * (size_t) n_expert_ + (size_t) c.expert, c.layer, c.expert, bytes, file_off_ + at, size});
        bytes += stride;
    }
    if (plan.empty()) return refuse("no_experts");
    auto expected = complement_offsets_;
    const auto prior_spares = spare_free_;
    for (const auto& p : plan) {
        if (expected[p.index] != kNoComplement) return refuse("duplicate");
        expected[p.index] = base + p.offset;
    }
    homes_.reserve(homes_.size() + 1);
    stranded_.reserve(stranded_.size() + 1);
    step.placed.clear();
    step.placed.reserve(plan.size());
    step.plan_ns = grow_ns() - start;
    PreparedRegion prepared(*this, step);
    auto& r = prepared.region;
    if (!step.admit(GrowStep::Allocate)) return refuse("allocation_budget");
    auto t = grow_ns();
    const bool allocated = detail::dyn_region_create(bytes, r);
    step.alloc_ns = grow_ns() - t;
    if (!allocated) return refuse("allocation");
    step.allocated = r.alloc_bytes;
    t = grow_ns();
    bool read_ok = true;
    try {
        LoadPlan reads;
        const int file = fd_ >= 0 ? reads.file_fd(fd_) : reads.file(path_);
        for (const Place& p : plan) {
            LoadItem it;
            it.file = file;
            it.off = p.file;
            it.bytes = p.size;
            it.host = (uint8_t*) r.arena + p.offset;
            it.count = 0;
            if (auto read = detail::ops().read_for_test) {
                if (!read(it.host, it.off, it.bytes)) { read_ok = false; break; }
            } else reads.add(it);
            step.read += p.size;
        }
        if (!detail::ops().read_for_test) {
            Loader loader;
            read_ok = loader.run(reads, err);
            step.buffered = !loader.unbuffered();
        }
        if (read_ok && detail::ops().after_read)
            read_ok = detail::ops().after_read((const uint8_t*) r.arena, bytes);
    } catch (...) {
        std::fprintf(stderr, "RAM_GROW_FAULT stage=read_exception code=0\n");
        std::fflush(stderr);
        std::_Exit(86);
    }
    if (step.buffered && fd_ >= 0) platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    step.read_ns = grow_ns() - t;
    if (!read_ok) return refuse("read");
    if (!step.admit(GrowStep::Register)) return refuse("registration_budget");
    t = grow_ns();
    r.registered = detail::ops().host_register(r.arena, r.alloc_bytes);
    step.register_ns = grow_ns() - t;
    if (!r.registered) {
        // A driver failure may refer to earlier asynchronous work. Retain an uncertain
        // registration until process retirement. The injected allocator knows it failed cleanly.
        if (detail::ops().host_register == detail::real_register)
            r.state = detail::DynState::StrandedRegistered;
        step.fatal = true;
        return refuse("register");
    }
    t = grow_ns();
    r.pinned = detail::ops().device_pointer(r.arena, &r.device) && r.device && ((uintptr_t) r.device % 16 == 0);
    step.alias_ns = grow_ns() - t;
    if (!r.pinned) {
        step.fatal = true;
        return refuse("alias");
    }
    t = grow_ns();
    if (!step.admit(GrowStep::Publish) || step.gen != places_gen_ || !quiet()) return refuse("stale");
    for (const auto& p : plan)
        if (complement_offsets_[p.index] != kNoComplement || on_gpu(p.layer, p.expert)) return refuse("moved");
    step.validate_ns = grow_ns() - t;
    const bool committed = step.commit([&] {
        if (step.added) { step.fatal = true; return; }
        const auto begin = grow_ns();
        r.base = base;
        r.state = detail::DynState::Live;
        step.host = (const uint8_t*) r.arena;
        step.device = r.device;
        for (const auto& p : plan) step.placed.push_back({p.layer, p.expert, p.file, p.size, p.offset});
        homes_.push_back(r);
        r.arena = nullptr;
        for (const auto& p : plan) complement_offsets_[p.index] = base + p.offset;
        homes_next_ = base + bytes;
        ++places_gen_;
        ++layout_gen_;
        ++ram_changes_;
        ram_added_total_ += bytes;
        step.added = bytes;
        step.count = plan.size();
        step.published_ns = grow_ns();
        step.publish_ns = step.published_ns - begin;
    });
    if (!committed && !step.added) return refuse("cancelled");
    if (!committed || !step.added || step.fatal || complement_offsets_ != expected || spare_free_ != prior_spares) {
        step.fatal = true;
        return refuse("published_layout");
    }
    for (const auto& p : plan) {
        if (resident_blob(p.layer, p.expert) != (const uint8_t*) homes_.back().arena + p.offset ||
            device_alias(p.layer, p.expert) != homes_.back().device + p.offset) {
            step.fatal = true;
            return refuse("published_address");
        }
    }
    return true;
}

// P8-1 B-1 -------------------------------------------------------------------------------------------------------

bool FileExpertSource::grow_quiet() const {
    return ram_elastic_ && complement_ready_ && !unpinned_ && pin_threads_.empty() && homes_pending_.empty() &&
           staged_.empty() && !exchange_live() && stranded_.empty() && pending_free_bytes() == 0;
}

// The plan grow_one makes (the same order, widths and bounds), without allocating or reading anything.
bool FileExpertSource::grow_plan(const std::vector<float>* usage, const std::vector<int32_t>* rank,
                                 const std::function<bool(int32_t, int32_t)>& on_gpu, uint64_t cap, GrowPlan& plan,
                                 std::string& err) const {
    plan = GrowPlan{};
    const auto refuse = [&](const char* why) { err = why; plan = GrowPlan{}; return false; };
    if (cap != (64ull << 20) && cap != (128ull << 20) && cap != (256ull << 20)) return refuse("width");
    if (!grow_quiet() || !on_gpu || ram_elastic_region_bytes_ < cap) return refuse("not_ready");
    if (path_.empty()) return refuse("no_path");
    const uint64_t page = platform::system_page_size();
    const uint64_t base = std::max(homes_next_, homes_start());
    if (!page || page > cap || base > UINT64_MAX - cap || places_gen_ == UINT64_MAX || layout_gen_ == UINT64_MAX)
        return refuse("bounds");
    uint64_t bytes = 0;
    for (const auto& c : growth_candidates(usage, rank, on_gpu)) {
        const size_t l = (size_t) c.layer;
        const uint64_t size = layer_blob_bytes_[l];
        if (!size || size > cap) return refuse("blob_size");
        const uint64_t stride = detail::cache_complement_stride(size, page);
        if (stride > cap - bytes) break;
        const uint64_t at = layer_offsets_[l] + (uint64_t) c.expert * size;
        if (at > mapped_bytes_ || size > mapped_bytes_ - at || file_off_ > UINT64_MAX - at - size)
            return refuse("file_range");
        plan.items.push_back({l * (size_t) n_expert_ + (size_t) c.expert, c.layer, c.expert, bytes, file_off_ + at, size});
        plan.read += size;
        bytes += stride;
    }
    if (plan.items.empty()) return refuse("no_experts");
    plan.cap = cap;
    plan.bytes = bytes;
    plan.base = base;
    plan.layout_gen = layout_gen_;
    plan.places_gen = places_gen_;
    plan.path = path_;
    return true;
}

bool FileExpertSource::grow_publish(const GrowPlan& plan, detail::HomeRegion& r,
                                    const std::function<bool(int32_t, int32_t)>& on_gpu, GrowStep& step,
                                    std::string& err) {
    const auto start = grow_ns();
    const auto refuse = [&](const char* why) { err = why; return false; };
    collect_free_failures();
    step.cap = plan.cap;
    step.planned = plan.items.size();
    if (!on_gpu || !step.admit || !step.commit || step.added || plan.items.empty()) return refuse("not_ready");
    if (!grow_quiet()) return refuse("stale");
    // a structural change since the plan (a shrink, an expansion, a VRAM home change, a reload) discards it
    if (plan.layout_gen != layout_gen_ || std::max(homes_next_, homes_start()) != plan.base) return refuse("layout_changed");
    if (!r.dynamic || r.arena == nullptr || r.bytes != plan.bytes || r.alloc_bytes < plan.bytes ||
        r.state != detail::DynState::Draining || !r.registered || !r.pinned || r.device == nullptr)
        return refuse("not_prepared");
    // each planned expert again: still on no tier (no RAM place, the GPU does not hold it); the others are left out
    std::vector<const GrowPlan::Item*> keep;
    keep.reserve(plan.items.size());
    step.skipped_ram = step.skipped_gpu = step.kept_bytes = 0;
    for (const auto& it : plan.items) {
        if (it.index >= complement_offsets_.size()) return refuse("plan_range");
        if (complement_offsets_[it.index] != kNoComplement) ++step.skipped_ram;
        else if (on_gpu(it.layer, it.expert)) ++step.skipped_gpu;
        else { keep.push_back(&it); step.kept_bytes += it.size; }
    }
    step.skipped = plan.items.size() - keep.size();
    if (keep.empty()) return refuse("all_moved");
    auto expected = complement_offsets_;
    for (const auto* it : keep) expected[it->index] = plan.base + it->at;
    const auto prior_spares = spare_free_;
    homes_.reserve(homes_.size() + 1);
    step.placed.clear();
    step.placed.reserve(keep.size());
    step.gen = places_gen_;
    step.allocated = r.alloc_bytes;
    step.read = plan.read;
    if (!step.admit(GrowStep::Publish)) return refuse("publish_budget");
    step.validate_ns = grow_ns() - start;
    const bool committed = step.commit([&] {
        if (step.added) { step.fatal = true; return; }
        const auto begin = grow_ns();
        r.base = plan.base;
        r.state = detail::DynState::Live;
        step.host = (const uint8_t*) r.arena;
        step.device = r.device;
        for (const auto* it : keep) step.placed.push_back({it->layer, it->expert, it->file, it->size, it->at});
        homes_.push_back(r);
        r.arena = nullptr;
        for (const auto* it : keep) complement_offsets_[it->index] = plan.base + it->at;
        homes_next_ = plan.base + plan.bytes;
        ++places_gen_;
        ++layout_gen_;
        ++ram_changes_;
        ram_added_total_ += plan.bytes;
        step.added = plan.bytes;   // the whole region (the left-out experts' places stay unused in it)
        step.count = keep.size();
        step.published_ns = grow_ns();
        step.publish_ns = step.published_ns - begin;
    });
    if (!committed && !step.added) return refuse("cancelled");
    if (!committed || !step.added || step.fatal || complement_offsets_ != expected || spare_free_ != prior_spares) {
        step.fatal = true;
        return refuse("published_layout");
    }
    for (const auto* it : keep) {
        if (resident_blob(it->layer, it->expert) != (const uint8_t*) homes_.back().arena + it->at ||
            device_alias(it->layer, it->expert) != homes_.back().device + it->at) {
            step.fatal = true;
            return refuse("published_address");
        }
    }
    return true;
}

bool FileExpertSource::dyn_region_live(const uint8_t* host) const {
    for (const auto& h : homes_)
        if (h.dynamic && h.state == detail::DynState::Live && (const uint8_t*) h.arena == host) return true;
    return false;
}

bool FileExpertSource::grown_bytes_match(const GrowStep& step, std::vector<uint32_t>& crc_mem,
                                         std::vector<uint32_t>& crc_file, uint64_t& mismatched,
                                         std::string& err) const {
    crc_mem.clear();
    crc_file.clear();
    mismatched = 0;
    if (path_.empty()) { err = "no_path"; return false; }
    std::FILE* f = std::fopen(path_.c_str(), "rb");
    if (f == nullptr) { err = "open"; return false; }
    std::vector<uint8_t> buf;
    bool ok = true;
    for (const auto& p : step.placed) {
        const uint8_t* mem = resident_blob(p.layer, p.expert);
        buf.resize((size_t) p.bytes);
#if defined(_WIN32)
        const bool seek = _fseeki64(f, (long long) p.file_off, SEEK_SET) == 0;
#else
        const bool seek = fseeko(f, (off_t) p.file_off, SEEK_SET) == 0;
#endif
        if (mem == nullptr || !seek || std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
            err = mem == nullptr ? "not_resident" : "read";
            ok = false;
            break;
        }
        crc_mem.push_back(grow_crc32(mem, (size_t) p.bytes));
        crc_file.push_back(grow_crc32(buf.data(), buf.size()));
        if (std::memcmp(mem, buf.data(), buf.size()) != 0) ++mismatched;
    }
    std::fclose(f);
    return ok;
}

bool FileExpertSource::expand_ram_experts(uint64_t target_bytes, const std::vector<float>* usage,
                                          const std::vector<int32_t>* rank,
                                          const std::function<bool(int32_t, int32_t)>& on_gpu,
                                          const std::function<bool(uint64_t&)>& dxgi_allowance, RamAdjustResult& out,
                                          std::string& err) {
    using Ms = std::chrono::duration<double, std::milli>;
    using SClock = std::chrono::steady_clock;
    err.clear();
    out = RamAdjustResult{};
    out.requested_bytes = target_bytes;
    if (!complement_ready_) { err = "RAM: the resident expert copy is not active"; return false; }
    if (!homes_pending_.empty() || !staged_.empty() || exchange_live()) {
        err = "RAM: an expert swap or a home take is in flight";
        return false;
    }
    if (unpinned_) { err = "RAM: the resident copy is unpinned (asleep)"; return false; }
    drain_advise();
    wait_free_idle();   // the deferred frees in flight first: their pages are not free RAM before
    out.retried_stranded = retry_stranded();
    out.before_bytes = out.after_bytes = elastic_resident_bytes();
    if (target_bytes <= out.before_bytes) return true;

    auto cands = growth_candidates(usage, rank, on_gpu);
    if (cands.empty()) { out.stop_reason = "every expert is held already"; return true; }
    if (homes_next_ < homes_start()) homes_next_ = homes_start();
    const uint64_t page = std::max<uint64_t>(1, platform::system_page_size());
    size_t pos = 0;
    uint64_t cur = out.before_bytes;
    auto fail_step = [&](const std::string& why) {
        ++out.failed_steps;
        out.clamped = true;
        out.stop_reason = why;
        if (out.added_bytes == 0) err = "RAM: " + why;
    };
    while (cur < target_bytes && pos < cands.size()) {
        const uint64_t limit = std::min(ram_elastic_region_bytes_, target_bytes - cur);
        std::vector<std::pair<int32_t, int32_t>> chunk;
        std::vector<uint64_t> at;
        uint64_t bytes = 0;
        while (pos < cands.size()) {
            // page-aligned places, as the load's copy: unbuffered reads land in place and the alias stays page-granular
            const uint64_t b = detail::cache_complement_stride(layer_blob_bytes_[(size_t) cands[pos].layer], page);
            if (b > limit - bytes) break;
            at.push_back(bytes);
            chunk.emplace_back(cands[pos].layer, cands[pos].expert);
            bytes += b;
            ++pos;
        }
        // less than the next expert is left to the target: reached, as near as whole experts go (not clamped)
        if (chunk.empty()) { out.stop_reason = "within one expert of the target"; break; }
        const auto step0 = SClock::now();
        const uint64_t padded = (bytes + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20);
        // this process's own checks just before the allocation: the RAM above the reserve and the homes reserve, and
        // what the DXGI non-local budget of this process still allows to be registered
        bool known = false;
        const uint64_t room = basalt::platform::ram_budget(&known, true);
        if (known && (padded > room || homes_reserve_ > room - padded)) {
            out.clamped = true;
            out.stop_reason = "ram: " + std::to_string(room >> 20) + " MiB free above the RAM floor";
            break;
        }
        uint64_t allowance = 0;
        if (dxgi_allowance && dxgi_allowance(allowance) && allowance < padded) {
            out.clamped = true;
            out.stop_reason = "dxgi: " + std::to_string(allowance >> 20) + " MiB of non-local allowance left";
            break;
        }
        detail::HomeRegion r;
        auto t = SClock::now();
        if (!detail::dyn_region_create(bytes, r)) { fail_step("allocation of " + std::to_string(padded >> 20) + " MiB failed"); break; }
        out.alloc_ms += Ms(SClock::now() - t).count();
        LoadPlan plan;
        const int load_file = fd_ >= 0 ? plan.file_fd(fd_) : plan.file(path_);
        for (size_t m = 0; m < chunk.size(); ++m) {
            LoadItem it;
            it.file = load_file;
            it.off = file_off_ + layer_offsets_[(size_t) chunk[m].first] +
                     (uint64_t) chunk[m].second * layer_blob_bytes_[(size_t) chunk[m].first];
            it.bytes = layer_blob_bytes_[(size_t) chunk[m].first];
            it.host = (uint8_t*) r.arena + (size_t) at[m];
            it.count = 0;
            plan.add(it);
        }
        t = SClock::now();
        Loader loader;
        std::string read_err;
        bool read_ok = loader.run(plan, read_err);
        if (read_ok && detail::ops().after_read != nullptr && !detail::ops().after_read((const uint8_t*) r.arena, bytes)) {
            read_ok = false;
            read_err = "the read was refused (test)";
        }
        out.read_ms += Ms(SClock::now() - t).count();
        if (!read_ok) {
            (void) give_back_dynamic(r, &out);
            fail_step("reading the experts failed: " + read_err);
            break;
        }
        if (!loader.unbuffered()) out.buffered_reads = true;
        t = SClock::now();
        std::string pin_err;
        const bool pinned = detail::dyn_region_pin(r, pin_err);
        out.register_ms += Ms(SClock::now() - t).count();
        if (!pinned) {
            if (r.state == detail::DynState::StrandedRegistered) {
                stranded_.push_back(r);
                ++out.new_stranded;
            } else {
                (void) give_back_dynamic(r, &out);
            }
            fail_step(pin_err);
            break;
        }
        // publish: the region joins the lookups, then its experts' places point into it
        r.base = homes_next_;
        homes_next_ += r.bytes;
        r.state = detail::DynState::Live;
        homes_.push_back(r);
        for (size_t m = 0; m < chunk.size(); ++m)
            complement_offsets_[(size_t) chunk[m].first * (size_t) n_expert_ + (size_t) chunk[m].second] = r.base + at[m];
        ++places_gen_;
        ++layout_gen_;
        out.added_bytes += r.bytes;
        out.loaded_experts += (int64_t) chunk.size();
        ++out.steps;
        out.step_max_ms = std::max(out.step_max_ms, Ms(SClock::now() - step0).count());
        cur = elastic_resident_bytes();
    }
    if (out.buffered_reads && fd_ >= 0) basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    if (out.added_bytes > 0) {
        ++ram_changes_;
        ram_added_total_ += out.added_bytes;
        out.operation = "expand";
    }
    out.after_bytes = elastic_resident_bytes();
    return err.empty();
}

bool FileExpertSource::check_places(std::string& why) const {
    why.clear();
    const uint64_t hstart = homes_start();
    for (size_t k = 0; k < homes_.size(); ++k) {
        const detail::HomeRegion& r = homes_[k];
        if (r.arena == nullptr) { why = "a region in the table holds no memory"; return false; }
        if (r.dynamic && (r.state != detail::DynState::Live || !r.registered || r.device == nullptr)) {
            why = std::string("a dynamic region in the table is ") + detail::dyn_state_name(r.state);
            return false;
        }
        if (r.base < hstart) { why = "a region lies inside the fixed copy"; return false; }
        if (k > 0 && r.base < homes_[k - 1].base + homes_[k - 1].bytes) { why = "regions overlap or are out of order"; return false; }
    }
    for (const detail::HomeRegion& r : stranded_) {
        if (r.state != detail::DynState::StrandedRegistered && r.state != detail::DynState::StrandedUnregistered) {
            why = std::string("a kept-apart region is ") + detail::dyn_state_name(r.state);
            return false;
        }
        for (const detail::HomeRegion& h : homes_)
            if (h.arena == r.arena) { why = "a stranded region is still in the table"; return false; }
    }
    auto in_copy = [&](uint64_t off, uint64_t bytes) {
        if (off < complement_bytes_) return bytes <= complement_bytes_ - off;
        if (off < hstart) return bytes <= hstart - off;
        return detail::home_region_find(homes_, off, bytes) >= 0;
    };
    for (size_t idx = 0; idx < complement_offsets_.size(); ++idx) {
        const uint64_t off = complement_offsets_[idx];
        if (off == kNoComplement) continue;
        const uint64_t bytes = layer_blob_bytes_[idx / (size_t) n_expert_];
        if (!in_copy(off, bytes)) { why = "an expert's place points outside the copy and every Live region"; return false; }
    }
    for (const auto& f : spare_free_)
        if (!in_copy(f.first, f.second)) { why = "a free place points outside the copy and every Live region"; return false; }
    if (elastic_resident_bytes() != fixed_resident_bytes() + homes_bytes()) { why = "the byte counts do not add up"; return false; }
    return true;
}

uint64_t FileExpertSource::top_up(const std::vector<std::pair<int32_t, int32_t>>& rank,
                                  const std::function<bool(int32_t, int32_t)>& skip, bool pin, int64_t& count) {
    count = 0;
    if (!complement_ready_ || top_arena_ != nullptr || !override_.empty() || !staged_.empty()) return 0;
    basalt::platform::HostMemory hm;
    const uint64_t avail = basalt::platform::host_available_memory(hm) ? (pin ? hm.pinnable : hm.available) : 0;
    if (avail == 0) return 0;
    // the experts no tier holds; what of them stays in the file keeps the file cache's floor free beside the reserve
    uint64_t want = 0;
    for (int32_t l = 0; l < (int32_t) n_layers_; ++l)
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e)
            if (complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e] == kNoComplement && !skip(l, e))
                want += layer_blob_bytes_[(size_t) l];
    const uint64_t reserve = plan_reserve(basalt::platform::ram_reserve());
    const uint64_t keep = file_cache_keep(avail, reserve, pin, want, file_cache_);
    const uint64_t room =
        ram_tier_room(avail, reserve + (pin ? pinned_cache_keep(keep, hm.available - hm.pinnable) : keep), pin);
    // hottest first, as many as fit
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<uint64_t> at;
    std::vector<uint8_t> seen(complement_offsets_.size(), 0);
    uint64_t total = 0;
    auto consider = [&](int32_t l, int32_t e) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return true;
        const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (seen[i]) return true;
        seen[i] = 1;
        if (complement_offsets_[i] != kNoComplement || skip(l, e)) return true;
        const uint64_t b = layer_blob_bytes_[(size_t) l];
        if (b > room - total) return false;
        pick.emplace_back(l, e);
        at.push_back(total);
        total += b;
        return true;
    };
    bool more = true;
    for (const auto& pr : rank) if (!(more = consider(pr.first, pr.second))) break;
    for (int32_t l = 0; more && l < (int32_t) n_layers_; ++l)
        for (int32_t e = 0; more && e < (int32_t) n_expert_; ++e) more = consider(l, e);
    if (total == 0) return 0;
    void* arena = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    uint64_t locked = 0;
    if (pin && cudaHostAlloc(&arena, (size_t) total, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
            device = (const uint8_t*) alias;
            pinned_ok = true;
        } else {
            (void) cudaFreeHost(arena);
            arena = nullptr;
        }
    }
    (void) cudaGetLastError();
    if (arena == nullptr) {
        arena = std::malloc((size_t) total);
        if (arena == nullptr) return 0;
        if (pin) locked = basalt::platform::lock_resident(arena, total).locked_bytes;
    }
    LoadPlan top_plan;
    const int top_file = fd_ >= 0 ? top_plan.file_fd(fd_) : top_plan.file(path_);
    for (size_t k = 0; k < pick.size(); ++k) {
        LoadItem it;
        it.file = top_file;
        it.off = file_off_ + layer_offsets_[(size_t) pick[k].first] +
                 (uint64_t) pick[k].second * layer_blob_bytes_[(size_t) pick[k].first];
        it.bytes = layer_blob_bytes_[(size_t) pick[k].first];
        it.host = (uint8_t*) arena + (size_t) at[k];
        it.count = 0;
        top_plan.add(it);
    }
    Loader top_loader;
    std::string read_err;
    if (!top_loader.run(top_plan, read_err)) {
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (locked > 0) basalt::platform::unlock_resident(arena, locked);
            std::free(arena);
        }
        return 0;
    }
    top_arena_ = arena;
    top_device_ = device;
    top_bytes_ = total;
    top_locked_ = locked;
    top_pinned_ = pinned_ok;
    for (size_t k = 0; k < pick.size(); ++k)
        complement_offsets_[(size_t) pick[k].first * (size_t) n_expert_ + (size_t) pick[k].second] = complement_bytes_ + at[k];
    ++places_gen_;
    ++layout_gen_;
    count = (int64_t) pick.size();
    return total;
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return index < complement_offsets_.size() && complement_offsets_[index] != kNoComplement;
}

bool FileExpertSource::resident_in_top_up(int64_t layer, int64_t expert) const {
    if (!has_resident(layer, expert)) return false;
    const uint64_t off = complement_offsets_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
    return off >= complement_bytes_ && off < homes_start();
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    const size_t total = (size_t) n * (size_t) blob;
    if (total > platform::ram_budget(nullptr, false)) {
        err = "the exchange buffers need " + std::to_string(total >> 20) + " MiB of RAM, which is not available";
        return false;
    }
    void* p = nullptr;   // page-locked when the pinnable RAM has room, else ordinary memory
    if (total <= platform::ram_budget() && cudaHostAlloc(&p, total, cudaHostAllocDefault) == cudaSuccess &&
        p != nullptr) {
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    return true;
}

uint8_t* FileExpertSource::spare_take(int64_t layer, uint64_t& off) {
    if (!complement_ready_ || layer < 0 || layer >= n_layers_) return nullptr;
    const uint64_t need = layer_blob_bytes_[(size_t) layer];
    size_t pick = spare_free_.size();
    for (size_t i = spare_free_.size(); i-- > 0;)   // a place outside the homes first: those regions can then be freed
        if (spare_free_[i].second == need && (pick == spare_free_.size() || spare_free_[i].first < homes_start())) {
            pick = i;
            if (spare_free_[i].first < homes_start()) break;
        }
    if (pick == spare_free_.size()) return nullptr;
    off = spare_free_[pick].first;
    spare_free_[pick] = spare_free_.back();
    spare_free_.pop_back();
    return (uint8_t*) host_at(off, need);
}

bool FileExpertSource::spare_land(int64_t layer, int64_t out, uint64_t off) {
    if (!complement_ready_ || layer < 0 || out < 0 || layer >= n_layers_ || out >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i >= complement_offsets_.size() || complement_offsets_[i] != kNoComplement ||
        host_at(off, layer_blob_bytes_[(size_t) layer]) == nullptr) return false;
    complement_offsets_[i] = off;
    ++exchanges_;
    ++places_gen_;
    return true;
}

bool FileExpertSource::spare_release(int64_t layer, int64_t in) {
    if (!complement_ready_ || layer < 0 || in < 0 || layer >= n_layers_ || in >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) return false;
    spare_free_.emplace_back(complement_offsets_[i], layer_blob_bytes_[(size_t) layer]);
    complement_offsets_[i] = kNoComplement;
    ++places_gen_;
    return true;
}

bool FileExpertSource::equals_file(int64_t layer, int64_t expert, const uint8_t* bytes) const {
    if (bytes == nullptr || layer < 0 || layer >= n_layers_) return false;
    std::vector<uint8_t> f((size_t) layer_blob_bytes_[(size_t) layer]);
    return copy_from_files(layer, expert, f.data()) && std::memcmp(f.data(), bytes, f.size()) == 0;
}

void FileExpertSource::spare_return(int64_t layer, uint64_t off) {
    if (layer >= 0 && layer < n_layers_) spare_free_.emplace_back(off, layer_blob_bytes_[(size_t) layer]);
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (!has_resident(layer, in) || has_resident(layer, out) || exchange_buffer(q) == nullptr) return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    override_[i_out] = exchange_buffer(q);
    staged_.push_back({i_in, i_out, q, layer_blob_bytes_[(size_t) layer]});
    return true;
}

bool FileExpertSource::copy_exchanges(uint64_t max_bytes) {
    uint64_t base = 0;
    const uint64_t end = xcopy_at_ + max_bytes;
    for (const Exchange& x : staged_) {
        const uint64_t lo = std::max(base, xcopy_at_), hi = std::min(base + x.bytes, end);
        const uint8_t* src = override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        const uint8_t* dst = at != kNoComplement ? host_at(at, x.bytes) : nullptr;
        if (lo < hi && src != nullptr && dst != nullptr)
            std::memcpy((uint8_t*) dst + (size_t) (lo - base), src + (lo - base), (size_t) (hi - lo));
        base += x.bytes;
    }
    xcopy_at_ = std::min(end, base);
    xcopied_ = xcopy_at_ >= base;
    return xcopied_;
}

int64_t FileExpertSource::commit_exchanges() {
    int64_t n = 0;
    const bool copied = xcopied_;
    xcopied_ = false;
    if (!copied && xcopy_at_ > 0) copy_exchanges(~0ull >> 1);   // the rest of a partial copy (the same bytes)
    const bool done = xcopied_ || copied;
    xcopied_ = false;
    xcopy_at_ = 0;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        const uint8_t* dst = at != kNoComplement ? host_at(at, x.bytes) : nullptr;
        if (src != nullptr && dst != nullptr) {
            if (!done) std::memcpy((uint8_t*) dst, src, (size_t) x.bytes);
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) ++n;
        }
        override_[x.out] = nullptr;
    }
    if (!staged_.empty()) ++places_gen_;
    staged_.clear();
    exchanges_ += n;
    return n;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = complement_offsets_[index] != kNoComplement
                     ? host_at(complement_offsets_[index], layer_blob_bytes_[(size_t) layer]) : nullptr;
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        result = mapped_blob(layer, expert);
        if (result != nullptr)
            file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) ++reads_;
    return result;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_offsets_[index] != kNoComplement)
        return host_at(complement_offsets_[index], layer_blob_bytes_[(size_t) layer]);
    return !override_.empty() ? override_[index] : nullptr;
}

// A helper thread issues the read-ahead so the caller never waits on the kernel.  The queue is bounded; a request
// that does not fit is dropped (the pages are then read on first touch, as without the advice).
struct FileExpertSource::AdviseWorker {
    explicit AdviseWorker(const FileExpertSource* s) : src(s), th([this] { run(); }) {}
    ~AdviseWorker() {
        { std::lock_guard<std::mutex> g(mu); stop = true; }
        cv.notify_one();
        done_cv.notify_all();
        th.join();
    }
    /// Until nothing is queued or being advised (advise_pairs reads the offsets).
    void drain() {
        std::unique_lock<std::mutex> g(mu);
        done_cv.wait(g, [this] { return stop || (q.empty() && !busy); });
    }
    void run() {
        std::vector<std::pair<int32_t, int32_t>> batch;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [this] { return stop || !q.empty(); });
                if (q.empty()) { done_cv.notify_all(); return; }
                batch.swap(q);
                busy = true;
            }
            (void) src->advise_pairs(batch.data(), (int64_t) batch.size());
            batch.clear();
            {
                std::lock_guard<std::mutex> g(mu);
                busy = false;
            }
            done_cv.notify_all();
        }
    }
    static constexpr size_t kMaxQueued = 512;
    const FileExpertSource* src;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::pair<int32_t, int32_t>> q;
    bool busy = false;
    bool stop = false;
    std::thread th;
};

void FileExpertSource::drain_advise() {
    if (advise_worker_) advise_worker_->drain();
}

void FileExpertSource::advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const {
    if (base_ == nullptr || ids == nullptr || n <= 0 || !basalt::platform::read_ahead_enabled()) return;
    std::call_once(advise_once_, [this] { advise_worker_.reset(new AdviseWorker(this)); });
    AdviseWorker& w = *advise_worker_;
    {
        std::lock_guard<std::mutex> g(w.mu);
        if (w.q.size() + (size_t) n > AdviseWorker::kMaxQueued) return;
        for (int64_t i = 0; i < n; ++i) w.q.emplace_back((int32_t) layer, ids[i]);
    }
    w.cv.notify_one();
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size() || complement_offsets_[index] == kNoComplement) return false;
    if (complement_offsets_[index] >= homes_start()) {
        const int r = detail::home_region_find(homes_, complement_offsets_[index], layer_blob_bytes_[(size_t) layer]);
        return r >= 0 && homes_[(size_t) r].pinned;
    }
    if (complement_offsets_[index] >= complement_bytes_) return top_pinned_;
    if (!complement_pinned_ || complement_host_ == nullptr) return false;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[index] + layer_blob_bytes_[(size_t) layer] <= complement_pin_limit_;
}

void FileExpertSource::repin_join() {
    for (auto& t : pin_threads_) t.join();
    pin_threads_.clear();
}

// Each range registered by itself: the whole arena (as loaded), or the ranges of an earlier WAKE.
void FileExpertSource::unregister_complement() {
    if (complement_allocation_.allocation_pinned()) return;
    if (unpinned_ || complement_arena_ == nullptr) return;
    if (pin_units_.size() >= 2 && pin_state_) {
        for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
            if (pin_state_[i].load() == 1) (void) cudaHostUnregister((uint8_t*) complement_arena_ + pin_units_[i]);
    } else if (!complement_slice_at_.empty()) {
        for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
    } else {
        (void) cudaHostUnregister(complement_arena_);
    }
    (void) cudaGetLastError();
}

bool FileExpertSource::unpin_complement(std::string& err) {
    if (complement_allocation_.allocation_pinned()) {
        err = "host VMM keeps the expert RAM pinned";
        return false;
    }
    if (unpinned_) return true;
    if (!complement_ready_ || complement_arena_ == nullptr || !complement_partial_ ||
        complement_pin_limit_ != complement_bytes_ || complement_device_ == nullptr ||
        complement_device_ != complement_host_) {
        err = "the RAM copy is not one registered range read at its host addresses";
        return false;
    }
    for (size_t i = 0; i < complement_slice_at_.size(); ++i)
        if (complement_slice_dev_[i] != complement_host_ + complement_slice_at_[i]) {
            err = "the RAM copy is not registered at its host addresses";
            return false;
        }
    repin_join();
    unregister_complement();
    unpinned_ = true;
    pin_units_.clear();   // laid out again at the next WAKE (adaptive swaps may have moved blobs since)
    pin_state_.reset();
    return true;
}

void FileExpertSource::repin_start(int threads) {
    if (!unpinned_ || !pin_threads_.empty()) return;
    if (pin_units_.empty()) {
        // the ranges end where a blob starts on a page boundary, about 1 GiB apart (a blob never spans two ranges,
        // so every copy from one stays a copy from registered memory); the last one ends where the load registered
        constexpr uint64_t kPage = 4096, kUnit = 1ull << 30, kHuge = 2ull << 20;
        const uint64_t end = (complement_bytes_ + kHuge - 1) / kHuge * kHuge;
        std::vector<uint64_t> starts;
        for (uint64_t off : complement_offsets_)
            if (off != kNoComplement && off < complement_bytes_ && off % kPage == 0) starts.push_back(off);
        std::sort(starts.begin(), starts.end());
        pin_units_.push_back(0);
        for (uint64_t s : starts)
            if (s >= pin_units_.back() + kUnit) pin_units_.push_back(s);
        pin_units_.push_back(end);
    }
    const size_t n = pin_units_.size() - 1;
    pin_state_.reset(new std::atomic<int>[n]);
    for (size_t i = 0; i < n; ++i) pin_state_[i].store(0);
    pin_next_.store(0);
    for (int t = 0; t < std::max(1, threads); ++t)
        pin_threads_.emplace_back([this, n] {
            for (;;) {
                const size_t i = pin_next_.fetch_add(1);
                if (i >= n) return;
                const cudaError_t e = cudaHostRegister((uint8_t*) complement_arena_ + pin_units_[i],
                                                       (size_t) (pin_units_[i + 1] - pin_units_[i]),
                                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (e != cudaSuccess) (void) cudaGetLastError();
                pin_state_[i].store(e == cudaSuccess ? 1 : 2, std::memory_order_release);
            }
        });
}

bool FileExpertSource::repin_wait(const void* p, uint64_t n) const {
    if (!unpinned_ || !pin_state_ || pin_units_.size() < 2) return true;
    const uint8_t* base = (const uint8_t*) complement_arena_;
    const uint8_t* q = (const uint8_t*) p;
    if (q < base || q >= base + pin_units_.back()) return true;   // not in the copy (a RAM home)
    const uint64_t lo = (uint64_t) (q - base), hi = std::min<uint64_t>(lo + n, pin_units_.back());
    size_t i = (size_t) (std::upper_bound(pin_units_.begin(), pin_units_.end(), lo) - pin_units_.begin()) - 1;
    for (; i + 1 < pin_units_.size() && pin_units_[i] < hi; ++i) {
        int s;
        while ((s = pin_state_[i].load(std::memory_order_acquire)) == 0) std::this_thread::yield();
        if (s != 1) return false;
    }
    return true;
}

bool FileExpertSource::repin_finish(std::string& err) {
    if (!unpinned_) return true;
    repin_join();
    if (!pin_state_) { err = "the RAM copy was not registered again"; return false; }
    for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
        if (pin_state_[i].load() != 1) {
            err = "the driver refused to register the RAM copy again";
            return false;
        }
    unpinned_ = false;
    return true;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert)) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t off = complement_offsets_[index];
    if (off < complement_bytes_ && complement_device_ == nullptr) return nullptr;
    if (off >= homes_start()) {
        const int r = detail::home_region_find(homes_, off, layer_blob_bytes_[(size_t) layer]);
        return r >= 0 ? homes_[(size_t) r].device + (size_t) (off - homes_[(size_t) r].base) : nullptr;
    }
    if (off >= complement_bytes_) return top_device_ + (size_t) (off - complement_bytes_);
    return complement_slice_at_.empty() ? complement_device_ + (size_t) off :
        ram_pin_alias(complement_slice_at_, complement_slice_dev_, off);
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

// The fingerprint of the model's experts: the index and the layout in full, the experts sampled.
bool shared_arena_range_hash(const ExpertFiles& files, const basalt::kernels::cpu::ExpertLayout& lay, uint64_t& out,
                             std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "basalt-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);
    const std::pair<const char*, const FileRange*> small[] = {{"index", &files.index}, {"layout", &files.layout}};
    for (const auto& [name, r] : small) {
        hash_text(h, name);
        std::vector<uint8_t> raw;
        std::string e;
        if (r->empty() || !read_range(*r, raw, e)) { hash_u64(h, 0); continue; }
        hash_u64(h, 1);
        h = fnv1a64(raw.data(), (uint64_t) raw.size(), h);
    }
    const uint64_t bytes = files.experts.size();
    hash_text(h, "experts");
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        if (!read_range_at(files.experts, at, buf.data(), buf.size(), err)) {
            err = "ArenaExpertSource: cannot sample the experts: " + err;
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const ExpertFiles& files_in, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err,
                             const std::string& shared_arena_file) {
    close();
    const std::string& path = files_in.experts.path;
    // the layout (the per-layer blobs) was loaded by the driver
    const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong file should name the two numbers rather than spend a
    // minute of loading first.
    {
        if (!files_in.experts.exists()) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = files_in.experts.size();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: a file padded for whole-slot copies
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the model this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // THE RAM BEFORE THE ALLOCATION.  The arena is an anonymous mapping that succeeds whatever the host has;
    // its pages are committed as the load writes them, so a container whose memory limit is below the arena would be
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is certain
    // to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an engine
    // still exiting) is refused as well, with the numbers: the arena is locked resident, so the room is needed up front.
    ram_warning_.clear();
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (basalt::platform::HostMemory hm; shared_arena_file.empty() && basalt::platform::host_available_memory(hm)) {
        const uint64_t need = want + (uint64_t) blob;
        const double gib = 1073741824.0;
        char buf[512];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        // the arena is locked resident: it must leave the reserve free, or the machine swaps
        bool known = false;
        const uint64_t budget = platform::ram_budget(&known);
        if ((known && need > budget) || hm.pinnable < need) {
            std::snprintf(buf, sizeof buf,
                          "the experts need %.1f GiB of RAM, %.1f GiB can be pinned; use --resident-experts or "
                          "--mmap-experts", (double) need / gib,
                          (double) (known ? std::min(budget, hm.pinnable) : hm.pinnable) / gib);
            err = buf;
            return false;
        }
    }

    uint64_t arena_hash = 0;
    if (!shared_arena_file.empty() && !shared_arena_range_hash(files_in, lay, arena_hash, err)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.blob_bytes(l) * (uint64_t) n_expert);
    }
    bounds.push_back(want);
    PinnedArena* a = new PinnedArena(want + (uint64_t) blob, bounds, shared_arena_file,
                                     arena_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // read through the file cache, which a warm restart serves from
    const int fd = basalt::platform::open_fd_utf8(path);
    if (fd < 0) {
        delete a;
        err = "ArenaExpertSource: cannot open " + path;
        return false;
    }
    LoadPlan arena_plan;
    const int arena_file = arena_plan.file_fd(fd);
    for (size_t l = 0; l < (size_t) n_layers; ++l) {
        LoadItem it;
        it.file = arena_file;
        it.off = files_in.experts.offset + loff[l];
        it.bytes = lbytes[l];
        it.host = a->data() + (size_t) loff[l];
        arena_plan.add(it);
    }
    Loader arena_loader(std::max(threads, 1));
    const auto arena_t0 = std::chrono::steady_clock::now();
    std::string read_err;
    const bool read_ok = arena_loader.run(arena_plan, read_err);
    const double arena_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_t0).count();
    basalt::platform::close_fd(fd);
    if (!read_ok) {
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + read_err;
        return false;
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = arena_s > 0 ? (double) want / 1073741824.0 / arena_s : 0.0;
    return true;
}

void ArenaExpertSource::close() {
    map_.reset();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
    if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    map_.prefetch(lay.blob_offset(layer, expert), lay.blob_bytes(layer));
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays (see
// MappedFile::release).
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
    if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    return map_.release(lay.blob_offset(layer, expert), lay.blob_bytes(layer));
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * lay.blob_bytes(layer);
}

const uint8_t* ArenaExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_ || layer * n_expert_ + expert >= blobs_)
        return nullptr;
    return base_ + basalt::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    ++reads_;
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + basalt::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

}  // namespace basalt::core
