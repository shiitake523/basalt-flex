// include/basalt/core/expert_source.hpp - the expert pool's adapter to the host loop.
//
// `session_loop` publishes, per layer, the NORMED activation `x_f`, the ten routed expert ids and their router
// weights, and expects `k x n_embd` floats back.  This is the piece that turns those four things into an
// `ExpertPool::run` call; its one job is to get the CONTRACT between them right.
//
// THE CONTRACT, and each clause is a way to be wrong:
//
//   1. **`x_f` IS THE SAME PINNED BUFFER EVERY LAYER.**  Its ADDRESS never changes, so the `ActQ` cannot be
//      cached by pointer - a cache keyed on `x_f` would quantize layer 0 and reuse it for all the remaining
//      layers, which is a finite, plausible, completely wrong token.  There is no cache here at all: the
//      conversion is one pass over the activation, and a correct answer is worth more than the microseconds.
//   2. **THE POOL DOES NOT APPLY THE ROUTER WEIGHT.**  `moe_combine` sums
//      `w[i] * parts[i]` on the device.  `ExpertJob::weight` is a diagnostic field; setting it here would
//      apply the weight twice, which is invisible in a single layer and compounds over the model.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/free_note.hpp"
#include "basalt/core/hit_hook.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <cstddef>
#include <condition_variable>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {
struct ExpertLayout;
}

namespace basalt::core {

class PeerExperts;   // multi-GPU: the second GPU's expert tier (peer_experts.hpp)
class LoadPlan;

namespace detail {

/// Space for one resident expert, including padding before the next registration boundary.
inline uint64_t cache_complement_stride(uint64_t bytes, uint64_t alignment) {
    return bytes + (alignment - bytes % alignment) % alignment;
}

/// Sentinel used by the pure complement planner for a blob that remains in the mmap fallback.
inline constexpr uint64_t kNoCacheComplement = ~uint64_t{0};

/// Build compact offsets for experts absent from both the primary GPU cache and an optional second GPU tier.
/// Kept CPU-only so selection and byte accounting can be tested without initializing a GPU.
bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err);

/// Resolve one blob through the compact copy when present, otherwise preserve its exact mapped-file fallback.
const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback);

/// The resident RAM mode: which GPU-cache slots' experts are kept in RAM too.  The prompt path lends the cache's
/// LAST slots (from `lend_from` on; a short prompt lends only the last few), and a lent slot's expert is streamed
/// from RAM during the prompt and copied back into its slot after it.  `base_bytes` (every expert no slot holds)
/// must fit `budget`; slots are then added from the end down to `lend_from` while they still fit.  Returns the
/// first slot kept in RAM (`slot_bytes.size()` = none), or -1 when `base_bytes` alone exceeds `budget`.
int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from);

/// The resident RAM mode's room after `base_bytes`: the adaptive swaps' free places (`spare_bytes`) are placed first,
/// since without them no swap can run, and the lent slots then fill what is left (choose_resident_keep_from).
/// `spares_fit` says whether the places fit; when they do not, the slots get the whole budget.
int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit);

/// A RAM budget's room for the prompt path's lend region and the free places after the complement: the budget itself
/// when it holds every expert of the complement (`complement_bytes`), so nothing is left to the files; otherwise 0,
/// and the budget keeps the hottest experts it holds with no lend region.
uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes);

/// The adaptive tier swapped `in` into a GPU slot and `out` out of it: `out` takes `in`'s place in the compact copy
/// (the caller copies out's bytes there).  False, and nothing changed, unless `in` is in the copy and `out` is not.
bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out);

/// A RAM region holding experts a shrunken VRAM cache gave up.  Its places live in the offset space after the
/// complement and the top-up region: `[base, base + bytes)`.
///
/// A *dynamic* region (`dynamic`, P7-N2-3B: the `RAM <mib>` command between requests) is a 2 MiB-aligned
/// `alloc_aligned` buffer registered with `cudaHostRegister(Portable | Mapped)` after its experts are read in.  Its
/// ownership state says what it still holds, so an unregistration or a free is never done twice and nothing reads a
/// region that is being given back:
///   Live                  allocated, registered, experts read from it
///   Draining              allocated, no expert's place in it any more (being given back): registered until its
///                         unregistration, then (deferred free) waiting for the free worker
///   StrandedRegistered    allocated, the unregistration failed (it may still be registered): never read, never freed
///   StrandedUnregistered  allocated, unregistered, the free failed: never read
///   Released              nothing held
/// Only Live regions are in FileExpertSource::homes_ (the place lookups); a stranded one is kept apart until a retry
/// gives it back, and its bytes are reported (they are still held).
enum class DynState : uint8_t { Live, Draining, StrandedRegistered, StrandedUnregistered, Released };
const char* dyn_state_name(DynState s);
struct HomeRegion {
    uint64_t base = 0, bytes = 0;
    void* arena = nullptr;
    const uint8_t* device = nullptr;   ///< the mapped device alias when page-locked through the driver
    uint64_t locked = 0;               ///< bytes held in the working set (a malloc'd region)
    bool pinned = false;
    bool dynamic = false;              ///< a RAM-command region (alloc_aligned + cudaHostRegister), see DynState
    bool registered = false;           ///< dynamic: cudaHostRegister holds the pages now
    uint64_t alloc_bytes = 0;          ///< dynamic: the allocation's size (bytes rounded up to 2 MiB)
    DynState state = DynState::Live;
};
/// The host calls a dynamic region makes.  Tests replace them to inject failures (`set_dyn_host_ops`); nullptr
/// restores the real ones (platform::alloc_aligned / free_aligned, cudaHostRegister(Portable | Mapped),
/// cudaHostGetDevicePointer, cudaHostUnregister).
struct DynHostOps {
    void* (*alloc)(uint64_t bytes) = nullptr;                    ///< 2 MiB-aligned, or nullptr
    bool (*free)(void* p) = nullptr;
    bool (*host_register)(void* p, uint64_t bytes) = nullptr;
    bool (*device_pointer)(void* p, const uint8_t** device) = nullptr;
    bool (*host_unregister)(void* p) = nullptr;
    /// Tests only: called on a region's bytes after its reads; false makes the read fail (nullptr: not called).
    bool (*after_read)(const uint8_t* host, uint64_t bytes) = nullptr;
    bool (*read_for_test)(uint8_t* dst, uint64_t off, uint64_t bytes) = nullptr;
};
void set_dyn_host_ops(const DynHostOps* ops);
/// The host calls in use now.
const DynHostOps& ops();
/// A new dynamic region of `bytes` (allocated, not registered, not yet in any lookup), or false.
bool dyn_region_create(uint64_t bytes, HomeRegion& r);
/// Registers a filled region and takes its device alias.  On failure the registration is undone; when that undo
/// fails the region becomes StrandedRegistered.  The caller releases a region this refused (dyn_region_release).
bool dyn_region_pin(HomeRegion& r, std::string& err);
/// Gives a region no place points into back: unregister (when registered), then free.  Released on success,
/// StrandedRegistered / StrandedUnregistered when a step fails (what failed is not tried twice in one call).
/// `phase_ms` (optional, two values added to): the unregistration's and the free's time in ms.
DynState dyn_region_release(HomeRegion& r, double* phase_ms = nullptr);
/// Bytes a region in this state still holds (0 once Released).
uint64_t dyn_region_held(const HomeRegion& r);
/// Whether the host calls in use are the real ones (no test injection): a failed real registration is uncertain.
bool dyn_ops_real();
/// The region holding the `bytes` at `off`, or -1.
int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes);
/// Whether any expert's place lies in the region.
bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets);

}  // namespace detail



/// The files the experts come from: the blobs, and (for the shared arena's fingerprint) the index and layout they
/// were converted with.
struct ExpertFiles {
    FileRange experts, index, layout;
    static ExpertFiles from(const ModelSources& s) {
        ExpertFiles f;
        f.experts = s.experts;
        f.index = s.dense_index;
        f.layout = s.experts_layout;
        return f;
    }
};

/// Where one routed expert's bytes come from.
///
/// The interface lets a test supply an in-memory source without a multi-GB artifact; the implementations are the
/// file-backed readers and the resident arena below.
class ExpertSource {
public:
    virtual ~ExpertSource() = default;

    /// The expert-layout blob for `(layer, expert)`, or nullptr if it cannot be produced.
    ///
    /// The pointer only has to stay valid until the next `blob()` call: with `h = 0` every expert is computed
    /// immediately and nothing is retained.  A CACHING source must return pointers into the cache, not into a
    /// reused staging buffer - otherwise the pool would read the next expert's bytes while computing this one.
    virtual const uint8_t* blob(int64_t layer, int64_t expert) = 0;

    /// Blobs touched, for the driver to report.  A source that does not count returns 0.
    virtual int64_t reads() const { return 0; }

    /// The blob of `(layer, expert)` when it sits in RAM already (no read, no count), else null.  Valid during a verify
    /// window: the places move only between windows.
    virtual const uint8_t* resident_blob(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return nullptr; }

    /// Whether `blob(layer, expert)` lies in page-locked, CUDA-registered memory, so an asynchronous host-to-device
    /// copy can DMA it directly (no staging copy on the CPU).
    virtual bool pinned(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return false; }

    /// The DEVICE address of a pinned, mapped blob (the GPU can read it over PCIe), or null.
    virtual const uint8_t* device_alias(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return nullptr; }
    /// Changes whenever an expert's RAM place (so its `device_alias`) may have changed: a swap's exchange, a spare
    /// place landing or freed, a RAM home, the top-up.  The places move only between verify windows.
    virtual uint64_t places_generation() const { return 0; }
    /// A file-backed source: start reading this expert's pages now (it will be needed by the CPU); no-op elsewhere.
    virtual void prefetch(int64_t layer, int64_t expert) { (void) layer; (void) expert; }
    /// A file-backed source: queue the read of these experts' file pages now (a helper thread issues it, the caller
    /// does not wait), so a layer's CPU experts come off the disk together rather than one page fault at a time;
    /// no-op for an expert held in RAM and elsewhere.
    virtual void advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const { (void) layer; (void) ids; (void) n; }
    /// A file-backed source: this expert lives in VRAM, so its pages need not stay in RAM - hand them back to the
    /// kernel (a later read re-reads the file; no result depends on it).  Returns the bytes released; 0 elsewhere.
    virtual uint64_t release(int64_t layer, int64_t expert) { (void) layer; (void) expert; return 0; }
    /// Whether the verify window may give the GPU a PCIe share of this layer's misses at all (each expert is still
    /// checked with `pinned`).  The arena answers per layer through its expert 0; the resident RAM mode's compact
    /// copy has no expert 0 when the GPU cache holds it, so it answers for the whole copy.
    virtual bool pcie_layer(int64_t layer) const { return device_alias(layer, 0) != nullptr; }

    /// Whether `blob(layer, expert)` is served from the mapped model file (not from a RAM copy): its bytes are at
    /// `offset` of the open file `fd`, so they can be read with pread.  False by default.
    virtual bool file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
        (void) layer; (void) expert; (void) fd; (void) offset; return false;
    }

    /// The blob's bytes into `dst` (blob_bytes(layer) of them).
    virtual bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst);
    /// Asks the OS for these pairs' bytes ahead of the `blob` calls that read them.  False (nothing asked) by default.
    virtual bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
        (void) pairs; (void) n; return false;
    }
};

/// Queues in `reads` the copies of the pairs' blobs into the cache's slots (`slots[i]` for `pairs[i]`) on `device`: a
/// blob the source holds in the file is read with the pass, one held in RAM is copied from there after the pass's reads.
/// The cache counts the slots as filled.
bool plan_cache_slots(LoadPlan& reads, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs,
                      const int32_t* slots, int64_t n, std::string& err);

/// What the GPU computes in a verify window's layer, written by the pool (mapped host memory) right after the ring
/// and published before the CPU starts its own share.  Groups of entries that share a blob; the blob is a VRAM slot or
/// a pinned host blob read over PCIe.
struct GpuPlanSink {
    int32_t* counts = nullptr;             ///< [0] groups, [1] entries
    int32_t* start = nullptr;              ///< cap + 1
    int32_t* dst = nullptr;                ///< cap: the entry's row of parts (token * k + j)
    int32_t* tok = nullptr;                ///< cap: the entry's token
    unsigned long long* ptr = nullptr;     ///< cap: the group's blob, device address
    /// The PCIe share is a second list of groups - `ptr2[q]` is the blob's device alias in the mapped arena, `start2`
    /// indexes the same dst/tok entries - staged by a copy kernel inside the graph, then computed by the GPU.
    /// counts[0] = VRAM groups, counts[1] = all entries, counts[2] = PCIe groups.
    unsigned long long* ptr2 = nullptr;
    int32_t* start2 = nullptr;
    int64_t staging_cap = 0;
    int64_t cap = 0;
    void (*publish)(void* ctx) = nullptr;
    /// Raises flag B: the PCIe groups of this layer are planned and the graph may stage them.
    void (*staged)(void* ctx) = nullptr;
    void* ctx = nullptr;
    /// the window planned this layer on the device; ext_kind[i] is entry i's tier (0 CUDA0, 2 the peer, -1 the CPU).
    /// The pool then computes only the CPU entries, publishes no plan and launches no peer.
    const int32_t* ext_kind = nullptr;
};


/// **THE HITS, LAUNCHED AFTER THE MISSES ARE STAGED AND BEFORE `post[l]`.**  Same shape as `PoolFn` and for the
/// same reason: `session_loop` owns the ORDER and this owns the work, so the loop needs to know nothing about
/// expert caches.  Returns immediately when there are no hits, which is every layer until the cache is warm.
///
/// It must run AFTER the host has copied the misses into `parts_dev` (it writes into the same buffer, on rows
/// the CPU zeroed) and BEFORE `post[l]` (which reads it).  Both are stream-ordered on the loop's own stream.
void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k);
/// The pool half of the same decision; see `ExpertDispatch::is_hit`.

/// **A FILE-BACKED SOURCE: the experts section, memory-mapped, no cache.**
///
/// The experts section holds exactly `n_layers x n_expert` blobs of `BLOB` bytes, so the index is `layer * n_expert + expert`
/// with NO padding.  A mapping is therefore the whole implementation: the blob pointer is base plus a multiply, and
/// the page fault that follows is the read.
///
/// With enough RAM a warm OS page cache holds the whole file, so after the first token a read is a DRAM read, not a
/// disk read; the first token's reads come off the disk and are the cold-path cost.
///
/// IT IS NOT AN LRU, AN LFU OR A PREFETCHER: every read goes through the page cache.
class FileExpertSource : public ExpertSource {
public:
    FileExpertSource();
    ~FileExpertSource() override;
    FileExpertSource(const FileExpertSource&) = delete;
    FileExpertSource& operator=(const FileExpertSource&) = delete;

    /// Maps the model's `experts` section (a FileRange) and checks its size against the loaded expert layout.
    ///
    /// The size check is not a formality: a short file would fault at the END of a long sequence, and an over-long one
    /// means the file is not the one the geometry came from.  Refuses with the two numbers.
    bool open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Pin a compact host mirror of experts absent from a fully filled static GPU cache. The mmap remains open as a
    /// fallback for later cache reloads. This is opt-in because the complement may still be a large allocation.
    ///
    /// The resident RAM mode (`--resident-experts`, `--resident-cpu-experts`):
    ///   - `pin`: page-locked and mapped (`cudaHostAlloc`), so the prompt path copies it by DMA and the verify window
    ///     may read a share of the misses over PCIe; when the driver refuses, ordinary memory locked in the working set
    ///     instead.  `pin = false` is ordinary pageable memory.
    ///   - `lend_from_slot` >= 0: the GPU-cache slots from there to the end are the prompt path's lend region; their
    ///     experts are kept in RAM too, from the last slot down, as far as `available RAM - headroom_bytes` allows (a
    ///     lent slot's expert is streamed during the prompt and copied back after it).
    ///   - the rest (the experts no slot holds) must fit that budget, or nothing is allocated and this returns false.
    ///
    /// `budget_bytes` > 0 (`--resident-budget-gib`): only as many of those experts as fit `budget_bytes`, taken in
    /// `rank` order (the expert profile: the hottest after the GPU cache's), are copied; the rest stay on the mapped
    /// files (the SSD tier).  No lend region then (a lent slot's expert is read from the files).
    /// `budget_bytes` = `kResidentWhatFits` is that path sized by the RAM alone (ram_tier_room of the available RAM and
    /// the headroom) - the soft --resident-experts mode's second try when the whole complement does not fit; false when
    /// not even one expert fits.
    static constexpr uint64_t kResidentWhatFits = ~0ull;
    bool pin_cache_complement(
        const ExpertCache& cache, std::string& err, bool pin = true,
        const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs = {}, int64_t lend_from_slot = -1,
        uint64_t headroom_bytes = 8ull << 30, uint64_t budget_bytes = 0,
        const std::vector<std::pair<int32_t, int32_t>>* rank = nullptr);
    /// pin_cache_complement in two steps, for a start's one pass: the copy is allocated and laid out and its reads are
    /// queued in `reads` (complement_ready() is true, blob() points at where each expert lands); a step of `reads` pins
    /// it once they have landed, before the pass copies from it, and finish_complement() reports it (`unbuffered`: the
    /// pass read around the file cache).
    bool plan_cache_complement(
        LoadPlan& reads, const ExpertCache& cache, std::string& err, bool pin = true,
        const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs = {}, int64_t lend_from_slot = -1,
        uint64_t headroom_bytes = 8ull << 30, uint64_t budget_bytes = 0,
        const std::vector<std::pair<int32_t, int32_t>>* rank = nullptr, bool allow_empty = false);
    bool finish_complement(bool unbuffered, std::string& err);
    /// The bytes of a planned copy its step registers with the driver once its reads have landed (0 when there is none
    /// or it is registered): a tier sized before then leaves their mapping free (pin_mapping_bytes).
    uint64_t pin_pending() const;
    void close();

    bool mapped() const { return base_ != nullptr; }
    int64_t blobs() const { return blobs_; }
    uint64_t pinned_bytes() const { return complement_pinned_ ? complement_pin_limit_ : 0; }
    uint64_t resident_bytes() const { return complement_bytes_; }
    bool complement_pinned() const { return complement_pinned_; }
    bool complement_allocation_pinned() const { return complement_allocation_.allocation_pinned(); }
    bool complement_ready() const { return complement_ready_; }
    uint64_t locked_bytes() const { return complement_locked_; }
    /// SLEEP and WAKE: the RAM copy's registration with the driver.  `unpin_complement` drops it, so a process
    /// checkpoint does not map the whole copy into every context again on restore; false (nothing changed) when the
    /// copy is allocation-pinned or not one registered range read at its host addresses. `repin_start` registers it again at the same
    /// addresses, about 1 GiB at a time on `threads` threads in address order; `repin_wait(p, n)` waits until
    /// [p, p + n) is registered (false once a registration was refused); `repin_finish` waits for all of it.
    bool unpin_complement(std::string& err);
    bool complement_unpinned() const { return unpinned_; }
    void repin_start(int threads);
    bool repin_wait(const void* p, uint64_t n) const;
    bool repin_finish(std::string& err);
    /// Lend-region slots whose experts the compact copy holds (the last ones of the cache).
    int64_t resident_lent_slots() const { return complement_lent_slots_; }

    // ---- the resident RAM mode and the adaptive tier.  A swap puts `in` (held here) into a GPU slot and evicts
    // `out` (held only by that slot).  Before the slot is overwritten the caller copies it back into an exchange
    // buffer and calls `stage_exchange`: `out` is then read from that buffer, and `in` still from here (the CPU
    // computes both until the swap lands).  Once the slot copy has landed, `commit_exchanges` moves `out` into
    // `in`'s place, so the copy keeps holding exactly the experts the GPU does not - with no read of the file.
    /// Whether the compact copy holds `(layer, expert)`.
    bool has_resident(int64_t layer, int64_t expert) const;
    /// Whether `(layer, expert)` sits in the region added after the load (the RAM top-up) rather than the loaded copy.
    bool resident_in_top_up(int64_t layer, int64_t expert) const;
    /// Host room for `n` evicted blobs (page-locked when possible).  Idempotent for the same or a smaller `n`.
    bool reserve_exchanges(int64_t n, std::string& err);
    int64_t exchange_capacity() const { return xstage_cap_; }
    uint8_t* exchange_buffer(int64_t q) const;
    /// Requires `has_resident(layer, in)`, `!has_resident(layer, out)` and `exchange_buffer(q)` holding out's blob.
    bool stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q);
    /// After the GPU copies of every staged swap have landed.  Returns how many exchanges were applied.
    int64_t commit_exchanges();
    /// The copies of `commit_exchanges` ahead of it (it then only moves the bookkeeping), at most `max_bytes` per call
    /// (true once all are done): once every staged `in` is in its GPU slot and resident there, so nothing reads its
    /// place here any more.
    bool copy_exchanges(uint64_t max_bytes);
    bool exchanges_staged() const { return !staged_.empty(); }
    int64_t exchanges() const { return exchanges_; }
    // ---- free places in the compact copy instead of exchange buffers.  `set_spares` (before pin_cache_complement)
    // appends n blob-sized places to it.  A swap's evicted expert is copied by DMA from its GPU slot straight into a
    // free place (`spare_take`), becomes the copy's (`spare_land`) once that copy has landed, and the incoming expert's
    // place joins the free ones (`spare_release`) once it is resident on the GPU: no host copy, no exchange buffer.
    // Call between verify windows (the pool reads the offsets during one).
    void set_spares(int64_t n) { spares_want_ = n; }
    int64_t spares_free() const { return (int64_t) spare_free_.size(); }
    /// A free place for `layer`'s blob (its host address; `off` its offset), or nullptr.
    uint8_t* spare_take(int64_t layer, uint64_t& off);
    /// `out` (held by no place) is read from the place at `off` from now on.
    bool spare_land(int64_t layer, int64_t out, uint64_t off);
    /// `in`'s place is free (it is resident on the GPU now).
    bool spare_release(int64_t layer, int64_t in);
    /// A place `spare_take` gave, unused.
    void spare_return(int64_t layer, uint64_t off);
    /// After loading, before any reader runs: keeps more experts in RAM, in a second region placed after the first
    /// in the offset space, hottest first (`rank`) as far as ram_tier_room of the available RAM and the reserve allows,
    /// less the file cache's floor (set_file_cache) while experts stay in the file.
    /// `skip(l, e)` names experts a GPU holds.  Returns the bytes added (0: nothing done); `count` gets the experts.
    uint64_t top_up(const std::vector<std::pair<int32_t, int32_t>>& rank,
                    const std::function<bool(int32_t, int32_t)>& skip, bool pin, int64_t& count);
    // ---- RAM homes for the experts a shrinking VRAM cache gives up (--vram-elastic in the resident mode).  The
    // caller asks for homes (`homes_take`: one region, refused with `err` when the RAM budget cannot hold it), copies
    // each expert from its slot into `dst[k]`, waits for the copies, and calls `homes_commit`: the experts are then
    // read from RAM like the compact copy's.  `homes_abort` drops an uncommitted take.  When an expert goes back
    // into a slot, `home_release` frees its place (false when its copy is not in a home region); `homes_reclaim`
    // returns the regions no expert uses to the OS.  Only on the main thread between requests, with no swap in flight
    // and no pool, keep-alive or read-ahead thread reading `blob()`; the place space only grows (a freed region's
    // places are not reused).
    bool homes_take(const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err, std::vector<uint8_t*>& dst);
    void homes_commit();
    void homes_abort();
    bool home_release(int64_t layer, int64_t expert);
    uint64_t homes_reclaim();
    /// Moves the experts still in homes into fresh regions and frees the old ones (net bytes freed; 0 when it would
    /// free less than a region or the RAM cannot take the copy).  Only with no exchange in flight.
    uint64_t homes_compact();
    /// P7-N2-3D: frees the place of every expert in a VRAM home (not the RAM command's dynamic regions), in a slot or
    /// not: they are read from the model file again; `homes_reclaim` then returns the regions.  The experts held on
    /// no GPU go back to the SSD remainder.  Returns the experts released; 0 with an exchange or a take in flight, or
    /// no model file mapped.  The same conditions as `home_release`.
    size_t homes_release_vram();
    uint64_t homes_bytes() const;
    /// RAM above the reserve that a take leaves free (the engine's later allocations).
    void set_homes_reserve(uint64_t bytes) { homes_reserve_ = bytes; }
    uint64_t homes_reserve() const { return homes_reserve_; }
    /// Whether homes_take page-locks and registers its regions (they then count in the DXGI non-local usage).
    bool homes_pinned() const { return complement_pinned_ || top_pinned_; }
    /// Whether the model file is mapped, so an expert with no RAM copy is read from it (the SSD remainder's way).
    bool file_mapped() const { return base_ != nullptr; }
    /// The read-only model view, excluding the separate pinned arenas. The caller drains view readers first.
    const void* mapped_expert_view() const { return base_; }

    // ---- the dynamic RAM expert tier (P7-N2-3B, `--ram-elastic`): `RAM <mib>` between requests adds or gives back
    // regions of at most `region_bytes` (default 256 MiB) of the experts no GPU holds, above the copy the load made.
    // The copy the load made (complement + top-up) is fixed: a shrink stops there.  Main thread only, at a request
    // boundary: no swap, home take, pool, keep-alive or read-ahead reader in flight (the engine drains them first).
    void set_ram_elastic(bool on, uint64_t region_bytes = 256ull << 20) {
        ram_elastic_ = on;
        ram_elastic_region_bytes_ = region_bytes > 0 ? region_bytes : (256ull << 20);
    }
    bool ram_elastic() const { return ram_elastic_; }
    /// P7-N2-3C: a shrink unregisters its regions at once (nothing reads them after) and hands the free to a worker
    /// thread, so a decode boundary does not wait for the OS to take the pages back.  Until the worker freed a region
    /// its bytes count as held (pending_free); a free that fails makes it StrandedUnregistered (counted, retried).
    /// A growth first waits for the frees in flight.  Off: the free is done in the shrink, as in P7-N2-3B.
    void set_ram_deferred_free(bool on);
    bool ram_deferred_free() const { return ram_deferred_free_; }
    /// Waits until the free worker has nothing queued or running (no-op without one).
    void wait_free_idle();
    /// Bytes handed to the free worker and not freed yet.
    uint64_t pending_free_bytes() const;
    /// P8-1: the free worker's finished count (freed + failed), failed count and the bytes still in flight, read under
    /// its lock (no walk of the regions: cheap enough for every decode window).  All 0 without a worker.
    FreeProgress free_progress() const;
    /// The copy the load made: the complement and the top-up region (never given back by a shrink).
    uint64_t fixed_resident_bytes() const { return complement_bytes_ + top_bytes_; }
    /// The Live dynamic regions' bytes.
    uint64_t dynamic_resident_bytes() const;
    /// The bytes still held by regions whose give-back failed (StrandedRegistered / StrandedUnregistered).
    uint64_t stranded_bytes() const;
    int64_t stranded_regions() const { return (int64_t) stranded_.size(); }
    /// fixed + every home region (dynamic and the VRAM cache's given-back homes): the experts held in RAM.
    uint64_t elastic_resident_bytes() const { return fixed_resident_bytes() + homes_bytes(); }
    /// Waits until the read-ahead worker has nothing queued or running (it reads the offsets).
    void drain_advise();
    struct RamStats {
        uint64_t resident_bytes = 0;   ///< elastic_resident_bytes
        uint64_t fixed_bytes = 0, dynamic_bytes = 0, vram_home_bytes = 0;
        uint64_t stranded_bytes = 0;   ///< held but unusable (a failed give-back): counted in physical_bytes
        uint64_t physical_bytes = 0;   ///< resident + stranded + Draining: what the process holds for experts in RAM
        uint64_t max_bytes = 0;        ///< resident + what is on the SSD (every expert no GPU holds)
        uint64_t pinned_bytes = 0, ssd_bytes = 0;
        int64_t resident_experts = 0, dynamic_experts = 0, ssd_experts = 0;
        int64_t regions = 0, stranded_regions = 0, changes = 0;
        uint64_t released_total_bytes = 0, added_total_bytes = 0;
        uint64_t pending_free_bytes = 0;     ///< deferred free: handed to the worker, not freed yet (in physical_bytes)
        int64_t async_frees = 0;             ///< deferred free: regions the worker freed so far
        double async_free_last_ms = 0, async_free_max_ms = 0;   ///< the worker's free time per region
        /// P8-1: the free worker's counts, monotonic for the process: regions queued, finished (freed + failed) and
        /// failed; steady_clock ns of the last queueing and the last finish (0: none); and the reading's number, taken
        /// under the worker's lock with the figures above, so of two readings the later one has the larger number.
        int64_t free_queued = 0, free_done = 0, free_failed = 0, free_seq = 0;
        uint64_t free_last_queued_ns = 0, free_last_done_ns = 0;
    };
    RamStats ram_stats(const std::function<bool(int32_t, int32_t)>& on_gpu) const;

    // A single drained decode boundary. The caller serializes publication with cancellation.
    struct GrowStep {
        /// The growth's width: 64, 128 or 256 MiB only (anything else is refused as "width").
        uint64_t cap = 64ull << 20;
        enum Phase { Allocate, Register, Publish };
        std::function<bool(Phase)> admit;
        std::function<bool(const std::function<void()>&)> commit;
        uint64_t gen = 0, added = 0, allocated = 0, read = 0, count = 0;
        int64_t plan_ns = 0, alloc_ns = 0, read_ns = 0, register_ns = 0, alias_ns = 0;
        int64_t validate_ns = 0, publish_ns = 0, published_ns = 0, cleanup_ns = 0;
        double release_ms[2]{};
        bool buffered = false, fatal = false;
        /// P8-1 B-1 (grow_publish): the experts the plan held, and those left out because they moved meanwhile.
        uint64_t planned = 0, skipped = 0;
        /// P8-1 B-2: why they were left out (a RAM place meanwhile, the GPU holds it), and the bytes of the experts
        /// published (the rest of the region stays unused).
        uint64_t skipped_ram = 0, skipped_gpu = 0, kept_bytes = 0;
        /// After a publication: what it placed (file range, offset in the region) and the region's two views.
        struct Placed { int32_t layer, expert; uint64_t file_off, bytes, at; };
        std::vector<Placed> placed;
        const uint8_t* host = nullptr;
        const uint8_t* device = nullptr;
    };
    bool grow_one(const std::vector<float>* usage, const std::vector<int32_t>* rank,
                  const std::function<bool(int32_t, int32_t)>& on_gpu, GrowStep& step, std::string& err);
    /// P8-1 B-1: the background growth in two steps around a preparation the caller runs off the engine thread.
    /// grow_plan (a quiet boundary) picks the experts as grow_one does and snapshots the layout generation; the
    /// region is then allocated, read and maybe registered elsewhere; grow_publish (a later quiet boundary) checks
    /// the layout generation, checks each planned expert again (still on no tier: no RAM place, not on the GPU),
    /// leaves out those that moved, and publishes the rest.  Nothing is published when none is left ("all_moved").
    struct GrowPlan {
        struct Item { size_t index; int32_t layer, expert; uint64_t at, file, size; };
        std::vector<Item> items;
        uint64_t cap = 0, bytes = 0, base = 0, layout_gen = 0, places_gen = 0, read = 0;
        std::string path;
    };
    bool grow_plan(const std::vector<float>* usage, const std::vector<int32_t>* rank,
                   const std::function<bool(int32_t, int32_t)>& on_gpu, uint64_t cap, GrowPlan& plan,
                   std::string& err) const;
    /// `region`: allocated, read and registered with its device alias.  On success it is the source's (its arena
    /// is cleared here); otherwise it stays the caller's.  `step.admit(Publish)` and `step.commit` as in grow_one.
    bool grow_publish(const GrowPlan& plan, detail::HomeRegion& region,
                      const std::function<bool(int32_t, int32_t)>& on_gpu, GrowStep& step, std::string& err);
    /// Advanced by the structural changes only (the RAM tier's size, the VRAM homes, load and close), not by the
    /// adaptive swaps that places_generation also counts.
    uint64_t layout_generation() const { return layout_gen_; }
    /// Diagnostics: each placed expert's bytes in the region against an independent read of the model file (C stdio,
    /// not the Loader). `crc_mem` / `crc_file` get the CRC-32 of each; `mismatched` the experts whose bytes differ.
    bool grown_bytes_match(const GrowStep& step, std::vector<uint32_t>& crc_mem, std::vector<uint32_t>& crc_file,
                           uint64_t& mismatched, std::string& err) const;
    /// Whether a live dynamic region starts at `host` (diagnostics: a released region is gone from the table).
    bool dyn_region_live(const uint8_t* host) const;
    /// A stepped shrink's target now: `target`, but no more than `step` below `now` (a step of 0, or a target at or
    /// above `now`, leaves it as asked).  The shrink gives back whole regions until it is at or below this.
    static uint64_t ram_step_target(uint64_t now, uint64_t target, uint64_t step) {
        if (step == 0 || target >= now || now - target <= step) return target;
        return now - step;
    }
    struct RamAdjustResult {
        std::string operation = "noop";   ///< "shrink", "expand" or "noop"
        uint64_t requested_bytes = 0, before_bytes = 0, after_bytes = 0;
        uint64_t released_bytes = 0, added_bytes = 0;
        int64_t evicted_experts = 0, loaded_experts = 0, steps = 0;
        bool clamped = false;             ///< stopped short of the request (floor, RAM, DXGI, or a failed step);
                                          ///< not set for the remainder of less than one expert
        std::string stop_reason;          ///< why an expansion stopped short / a step failed (empty: none)
        int64_t failed_steps = 0, new_stranded = 0, retried_stranded = 0;
        // time per phase, summed over the steps, and the slowest step (ms)
        double alloc_ms = 0, read_ms = 0, register_ms = 0, unregister_ms = 0, free_ms = 0, step_max_ms = 0;
        bool buffered_reads = false;      ///< a step's reads went through the OS file cache
        bool deferred_free = false;       ///< the frees went to the worker (free_ms is then only the hand-over)
        uint64_t free_queued_bytes = 0;   ///< what was handed to it
    };
    /// Gives back Live dynamic regions until elastic_resident_bytes() <= `target_bytes`, never below
    /// fixed_resident_bytes() + the VRAM homes (clamped).  Coldest region first.  A region whose give-back fails is
    /// kept apart as stranded and counted; its experts are already read from the SSD.  `max_release_bytes` (a step of
    /// a stepped shrink; 0: none): stops before a region that would give back more than that in all, after at least
    /// one region (a region is a little under the step size, so "down to now - step" would take a second one).
    bool shrink_ram_experts(uint64_t target_bytes, const std::vector<float>* usage, RamAdjustResult& out,
                            std::string& err, uint64_t max_release_bytes = 0);
    /// Adds regions of the hottest experts no GPU or RAM holds (`on_gpu`) until `target_bytes`, one region per step
    /// (`usage` and `rank`: per expert index, the current use and the profile's rank, either may be nullptr):
    /// each step checks the RAM (platform::ram_budget above the homes reserve) and the DXGI non-local allowance of
    /// this process (`dxgi_allowance`: bytes this process may still register, or nullptr when unknown) first, then
    /// allocates, reads, registers and only then publishes the region's places.  A failed step is undone whole and
    /// stops the expansion (the earlier steps stay); a failure of the first step is an error.
    bool expand_ram_experts(uint64_t target_bytes, const std::vector<float>* usage,
                            const std::vector<int32_t>* rank,
                            const std::function<bool(int32_t, int32_t)>& on_gpu,
                            const std::function<bool(uint64_t&)>& dxgi_allowance, RamAdjustResult& out,
                            std::string& err);
    /// Tries again to give back the stranded regions; the count given back.
    int64_t retry_stranded();
    /// Debug / tests: every invariant of the places (true when they hold; `why` names the first broken one):
    /// a place points into the fixed copy or a Live region, the free places too, and the byte counts add up.
    bool check_places(std::string& why) const;
    /// The shape of the file cache the experts left in the file read through: the top-up leaves its floor free.
    void set_file_cache(const FileCache& c) { file_cache_ = c; }
    /// Debug: whether `bytes` equal the expert's bytes in the model files.
    bool equals_file(int64_t layer, int64_t expert, const uint8_t* bytes) const;
    /// With the compact copy ready: blobs read from the mapped file since (what the plain mmap mode may read from
    /// the SSD).  0 in a steady resident mode; lend-region experts that did not fit the RAM count here.
    int64_t file_reads() const { return file_reads_.load(std::memory_order_relaxed); }
    /// CS-T per-tier counters: blobs served from the RAM copy, and the bytes read from the mapped files (the blobs
    /// `file_reads` counts, plus the prompt path's copies of them).
    int64_t ram_reads() const { return ram_reads_.load(std::memory_order_relaxed); }
    uint64_t file_read_bytes() const { return file_read_bytes_.load(std::memory_order_relaxed); }
    /// Every expert's bytes (n_layers x n_expert blobs).
    uint64_t expert_bytes() const;
    /// Asks the OS for these pairs' blobs ahead (platform::advise_willneed).  False when read-ahead is off, or before
    /// `open`.
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override;

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override;
    void advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const override;
    bool pinned(int64_t layer, int64_t expert) const override;
    bool file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    uint64_t places_generation() const override { return places_gen_; }
    bool pcie_layer(int64_t layer) const override;
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    /// Blobs touched, for the driver to report.  With `h = 0` this is `48 * k` per token and the number is only
    /// interesting once Phase 3 makes it not so.
    int64_t reads() const override { return reads_; }

private:
    friend struct RamGrowFixture;
    struct Cand { int32_t layer, expert; float use; int32_t rank; };
    std::vector<Cand> growth_candidates(const std::vector<float>* usage, const std::vector<int32_t>* rank,
                                        const std::function<bool(int32_t, int32_t)>& on_gpu) const;
    struct PreparedRegion;
    struct AdviseWorker;
    mutable std::unique_ptr<AdviseWorker> advise_worker_;
    struct FreeWorker;
    std::unique_ptr<FreeWorker> free_worker_;
    bool ram_deferred_free_ = false;
    /// The worker's failed frees into stranded_ (main thread).
    void collect_free_failures();
    mutable std::once_flag advise_once_;
    const uint8_t* mapped_blob(int64_t layer, int64_t expert) const;
    /// The blob's bytes from the mapped file into `dst`.
    bool copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const;
    static constexpr uint64_t kNoComplement = detail::kNoCacheComplement;
    std::atomic<uint64_t> file_us_{0};
    std::atomic<int64_t> ram_reads_{0};
    std::atomic<uint64_t> file_read_bytes_{0};
    platform::MappedFile view_;               ///< the mapped experts; base_ is its first byte
    const uint8_t* base_ = nullptr;
    uint64_t file_off_ = 0;                   ///< where the experts start in the mapped file
    int64_t blobs_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    uint64_t mapped_bytes_ = 0;
    std::vector<uint64_t> layer_offsets_, layer_blob_bytes_;
    void* complement_arena_ = nullptr;
    const uint8_t* complement_host_ = nullptr;
    RamAllocation complement_allocation_;
    const uint8_t* complement_device_ = nullptr;
    std::vector<uint64_t> complement_slice_at_;
    std::vector<const uint8_t*> complement_slice_dev_;
    uint64_t complement_bytes_ = 0;
    // the top-up region: offsets from complement_bytes_ on lie in it
    void* top_arena_ = nullptr;
    const uint8_t* top_device_ = nullptr;
    uint64_t top_bytes_ = 0, top_locked_ = 0;
    bool top_pinned_ = false;
    std::vector<detail::HomeRegion> homes_;
    uint64_t homes_reserve_ = 0;
    bool ram_elastic_ = false;
    uint64_t ram_elastic_region_bytes_ = 256ull << 20;
    std::vector<detail::HomeRegion> stranded_;   ///< dynamic regions whose give-back failed: never looked up
    int64_t ram_changes_ = 0;
    uint64_t ram_released_total_ = 0, ram_added_total_ = 0;
    /// Gives back one region taken out of every lookup; false (and kept in stranded_) when that fails.
    bool give_back_dynamic(detail::HomeRegion r, RamAdjustResult* out);
    FileCache file_cache_;
    bool exchange_live() const;   // a staged exchange's buffer is still read in place of a slot
    uint64_t homes_next_ = 0;   // the next region's base (0: none yet)
    std::vector<std::pair<size_t, uint64_t>> homes_pending_;   // (expert index, place) of an uncommitted take
    uint64_t homes_start() const { return complement_bytes_ + top_bytes_; }
    /// The host address of a blob of `bytes` at offset `off` (either region), or nullptr.
    const uint8_t* host_at(uint64_t off, uint64_t bytes) const;
    std::vector<uint64_t> complement_offsets_;
    bool complement_pinned_ = false;
    bool unpinned_ = false;                   ///< SLEEP dropped the copy's registration; WAKE puts it back
    std::vector<uint64_t> pin_units_;         ///< registered again in these ranges: starts into the arena, then the end
    std::unique_ptr<std::atomic<int>[]> pin_state_;   ///< per range: 0 waiting, 1 registered, 2 refused
    std::atomic<size_t> pin_next_{0};
    std::vector<std::thread> pin_threads_;
    void repin_join();
    void unregister_complement();
    bool complement_partial_ = false;         ///< CS-T: only the first complement_pin_limit_ bytes are registered
    uint64_t complement_pin_limit_ = 0;
    uint64_t complement_lock_off_ = 0;        ///< the working-set lock covers [lock_off, lock_off + locked)
    bool complement_ready_ = false;
    uint64_t complement_locked_ = 0;          ///< bytes held in the working set (pin refused)
    int64_t complement_lent_slots_ = 0;
    /// What finish_complement needs of plan_cache_complement's choices once the reads have landed.
    struct PendingComplement {
        double reg_s = 0;
        bool pinned_ok = false;
        std::string note;
        bool pin = false;
        std::chrono::steady_clock::time_point pin_t0{};
        double alloc_s = 0;
        uint64_t read_bytes = 0;
        bool lend = false;
        int64_t n_slots = 0, lend_from_slot = -1;
        size_t additional_gpu = 0;
        bool pin_after_reads = false;   ///< pinned or locked once the reads have landed
        bool register_arena = false;    ///< by a registration with the driver (else a working-set lock)
        std::vector<uint64_t> bounds;   ///< where a refused registration may be cut
    } pending_complement_;
    /// Pins the landed copy: registered (mapped) where the driver takes it, the rest locked in the working set.
    void pin_landed_complement();
    /// Frees a copy whose reads failed.
    void release_complement();
    std::vector<const uint8_t*> override_;    ///< staged exchanges: an evicted expert read from its exchange buffer
    struct Exchange { size_t in, out; int64_t q; uint64_t bytes; };
    std::vector<Exchange> staged_;
    bool xcopied_ = false;   // copy_exchanges finished staged_
    uint64_t xcopy_at_ = 0;  // copy_exchanges' progress through staged_ (bytes)
    uint8_t* xstage_ = nullptr;               ///< exchange buffers, `xstage_cap_ x xstage_blob_`
    bool xstage_pinned_ = false;
    int64_t xstage_cap_ = 0;
    uint64_t xstage_blob_ = 0;
    int64_t exchanges_ = 0;
    uint64_t places_gen_ = 0;   ///< places_generation
    uint64_t layout_gen_ = 0;   ///< layout_generation
    bool grow_quiet() const;
    int64_t spares_want_ = 0;
    std::vector<std::pair<uint64_t, uint64_t>> spare_free_;   // (offset, bytes) of free places
    std::atomic<int64_t> file_reads_{0};
    int64_t reads_ = 0;
    int fd_ = -1;
    std::string path_;   ///< the mapped file, which the bulk reads open unbuffered
};

// ================================ THE RESIDENT ARENA ================================
//
// A mapped file's pages are file-backed, and file-backed pages are exactly the ones the OS drops from the standby list
// when it wants memory.  The expert stream then re-faults from disk, and the engine's rate depends on whether the
// cache happens to hold the experts section.
//
// This class reads the experts section into a `PinnedArena` once at startup, so the expert stream comes from anonymous
// memory the OS has no cheaper reason to evict.  `PinnedArena` also tries `cudaHostRegister`, which the GPU needs for
// the cache fills and the CPU/PCIe miss split - but registration is best-effort and reported, not assumed.
class ArenaExpertSource : public ExpertSource {
public:
    ArenaExpertSource() = default;
    ~ArenaExpertSource() override;
    ArenaExpertSource(const ArenaExpertSource&) = delete;
    ArenaExpertSource& operator=(const ArenaExpertSource&) = delete;

    /// Allocates and loads the model's `experts` section.  Prints nothing; the caller reports `note()` and the load
    /// rate, because those are the two numbers that say whether the arena is the one that was asked for.
    bool open(const ExpertFiles& files, int64_t n_layers, int64_t n_expert, int threads, std::string& err,
              const std::string& shared_arena_file = {});
    void close();

    bool mapped() const { return base_ != nullptr; }
    int64_t blobs() const { return blobs_; }
    const uint8_t* blob(int64_t layer, int64_t expert) override;
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override;
    int64_t reads() const { return reads_; }
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    void prefetch(int64_t layer, int64_t expert) override;
    uint64_t release(int64_t layer, int64_t expert) override;

    /// What backing was obtained and why, for the startup print.  "The engine adapts to the machine it is on" is
    /// only true if the engine says what it got.
    const std::string& note() const { return note_; }
    /// set by `open` when the RAM available is less than the arena needs (a recommendation; it still loads)
    const std::string& ram_warning() const { return ram_warning_; }
    double load_gib_per_second() const { return gib_per_s_; }

private:
    void* arena_ = nullptr;          ///< the PinnedArena, owned
    platform::MappedFile map_;       ///< the arena file, mapped read-only (not the PinnedArena)
    std::vector<const uint8_t*> dev_slice_;   ///< device alias of each registered slice (or of the whole range)
    uint64_t slice_bytes_ = 0;
    const uint8_t* base_ = nullptr;
    int64_t blobs_ = 0;
    int64_t n_expert_ = 0;
    int64_t reads_ = 0;
    std::string note_;
    std::string ram_warning_;
    double gib_per_s_ = 0.0;
    uint64_t pinned_bytes_ = 0;
};

}  // namespace basalt::core
