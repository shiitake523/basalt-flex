// src/program/serve/hostreg_bench.hpp - P8-1 A/B gate micro-benchmark (test only, off by default).
//
// With `--exp hostreg_bench=1` AND the environment variable BASALT_HOSTREG_BENCH_DIR naming an existing directory, the
// serve engine starts ONE extra host thread right before READY.  That thread binds the engine's CUDA device (the same
// primary context the decode uses) and, on command files the harness drops into the directory, allocates, touches,
// reads (from the model file, the growth's unbuffered loader), registers (cudaHostRegister Portable|Mapped and
// cudaHostGetDevicePointer), unregisters and frees ONE private host buffer.  A reading op may name its own read
// (P8-1 B-0a): reader threads, chunk size, a pause after each chunk and the readers' CPU/I-O priority; without those
// keys it reads with the growth's own Loader, unchanged.  The production Loader is never configured from here.
//  The buffer is never handed to anything:
// no kernel, copy or placement ever sees its host or device address.  It is freed only after a successful unregister;
// a failed register or unregister strands it (never freed, never reused) and latches the bench (every later command
// is refused).  Without the flag nothing here runs: no thread, no file access, no CUDA call.
//
// The command line format and the state machine are pure and checked by tests/program/hostreg_bench_test.cpp.
#pragma once

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::program::serve::hostreg_bench {

enum class Op { Noop, AllocFree, AllocReadFree, Prep, Register, Unregister, Free, Combo, Quit };

inline const char* op_name(Op op) {
    switch (op) {
        case Op::Noop: return "noop";
        case Op::AllocFree: return "alloc_free";
        case Op::AllocReadFree: return "alloc_read_free";
        case Op::Prep: return "prep";
        case Op::Register: return "register";
        case Op::Unregister: return "unregister";
        case Op::Free: return "free";
        case Op::Combo: return "combo";
        case Op::Quit: return "quit";
    }
    return "?";
}

inline bool op_from(std::string_view s, Op& op) {
    for (Op o : {Op::Noop, Op::AllocFree, Op::AllocReadFree, Op::Prep, Op::Register, Op::Unregister, Op::Free,
                 Op::Combo, Op::Quit})
        if (s == op_name(o)) { op = o; return true; }
    return false;
}

inline bool width_ok(uint64_t mib) { return mib == 64 || mib == 128 || mib == 256; }

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kAlign = 2ull << 20;          // the dynamic region's allocation unit (alloc_aligned)
constexpr uint64_t kFileAlign = 4096;            // a read offset is page aligned
constexpr uint64_t kMaxNoopUs = 500000;          // a no-op holds the thread at most 0.5 s
constexpr uint64_t kMaxReadThreads = 8;
constexpr uint64_t kMaxGapUs = 50000;            // the pause after one chunk
constexpr uint64_t kMaxPacingUs = 2000000;       // the pauses of one read, per thread, at most 2 s in all

// The read of a reading op (B-0a): `threads` 0 = the growth's Loader (8 threads, 16 MiB tasks, normal priority).
// Otherwise a paced read of its own: `threads` readers over chunks of `chunk_mib`, each reader pausing `gap_us` after
// every chunk it read, at priority `prio` (0 normal, 1 THREAD_PRIORITY_BELOW_NORMAL, 2 THREAD_MODE_BACKGROUND_BEGIN:
// lowest CPU scheduling and very low I/O priority).
struct ReadParams {
    uint64_t threads = 0, chunk_mib = 0, gap_us = 0, prio = 0;
    bool paced() const { return threads != 0; }
};

inline bool chunk_ok(uint64_t mib) {
    return mib == 1 || mib == 2 || mib == 4 || mib == 8 || mib == 16 || mib == 32 || mib == 64;
}

inline const char* prio_name(uint64_t prio) { return prio == 0 ? "normal" : prio == 1 ? "below_normal" : "background"; }

// How many chunks one reader reads at most, and so how long its pauses last in all.
inline uint64_t chunks_per_thread(uint64_t width_mib, const ReadParams& r) {
    if (!r.paced() || r.chunk_mib == 0) return 0;
    const uint64_t chunks = (width_mib + r.chunk_mib - 1) / r.chunk_mib;
    return (chunks + r.threads - 1) / r.threads;
}

struct Command {
    uint64_t seq = 0;
    Op op = Op::Noop;
    uint64_t width_mib = 0;   // 64/128/256 for every op but quit (noop: the width of the trial it stands in for)
    uint64_t off = 0;         // read offset in the model file (alloc_read_free, combo)
    uint64_t noop_us = 0;     // noop: how long the thread sleeps (no work)
    ReadParams rd;            // reading ops: how to read (all four keys or none)
};

// "seq=<n> op=<name> width_mib=<w> off=<bytes> noop_us=<us> rthreads=<n> chunk_mib=<m> gap_us=<us> prio=<p>": every
// key once, in any order, nothing else.  `off` is required for the reading ops and must keep the read inside the file;
// `noop_us` only for noop; the four read keys together or not at all, only on a reading op: 1..8 threads, a chunk of
// 1..64 MiB (a power of two, at most the width), a pause of at most 50 ms and pauses of at most 2 s per reader.
inline bool parse_command(std::string_view line, uint64_t file_bytes, Command& c, std::string& err) {
    c = Command{};
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
    bool has_seq = false, has_op = false, has_w = false, has_off = false, has_noop = false;
    bool has_rt = false, has_chunk = false, has_gap = false, has_prio = false;
    auto number = [&](std::string_view v, uint64_t& out) {
        if (v.empty() || v.size() > 20) return false;
        const auto r = std::from_chars(v.data(), v.data() + v.size(), out);
        return r.ec == std::errc{} && r.ptr == v.data() + v.size();
    };
    while (!line.empty()) {
        const size_t sp = line.find(' ');
        const std::string_view word = line.substr(0, sp);
        line = sp == std::string_view::npos ? std::string_view{} : line.substr(sp + 1);
        const size_t eq = word.find('=');
        if (eq == std::string_view::npos || eq == 0) { err = "word"; return false; }
        const std::string_view k = word.substr(0, eq), v = word.substr(eq + 1);
        bool* seen = nullptr;
        bool ok = false;
        if (k == "seq") { seen = &has_seq; ok = number(v, c.seq) && c.seq > 0; }
        else if (k == "op") { seen = &has_op; ok = op_from(v, c.op); }
        else if (k == "width_mib") { seen = &has_w; ok = number(v, c.width_mib) && width_ok(c.width_mib); }
        else if (k == "off") { seen = &has_off; ok = number(v, c.off) && c.off % kFileAlign == 0; }
        else if (k == "noop_us") { seen = &has_noop; ok = number(v, c.noop_us) && c.noop_us <= kMaxNoopUs; }
        else if (k == "rthreads") { seen = &has_rt; ok = number(v, c.rd.threads) && c.rd.threads >= 1 &&
                                                     c.rd.threads <= kMaxReadThreads; }
        else if (k == "chunk_mib") { seen = &has_chunk; ok = number(v, c.rd.chunk_mib) && chunk_ok(c.rd.chunk_mib); }
        else if (k == "gap_us") { seen = &has_gap; ok = number(v, c.rd.gap_us) && c.rd.gap_us <= kMaxGapUs; }
        else if (k == "prio") { seen = &has_prio; ok = number(v, c.rd.prio) && c.rd.prio <= 2; }
        else { err = "key"; return false; }
        if (*seen) { err = "duplicate"; return false; }
        if (!ok) { err = "value"; return false; }
        *seen = true;
    }
    if (!has_seq || !has_op) { err = "missing"; return false; }
    const int rd_keys = (int) has_rt + (int) has_chunk + (int) has_gap + (int) has_prio;
    if (c.op == Op::Quit) {
        if (has_w || has_off || has_noop || rd_keys) { err = "extra"; return false; }
        return true;
    }
    if (!has_w) { err = "missing_width"; return false; }
    const bool reads = c.op == Op::AllocReadFree || c.op == Op::Combo;
    if (reads != has_off) { err = reads ? "missing_off" : "extra_off"; return false; }
    if ((c.op == Op::Noop) != has_noop) { err = c.op == Op::Noop ? "missing_noop" : "extra_noop"; return false; }
    if (rd_keys != 0 && rd_keys != 4) { err = "partial_read_keys"; return false; }
    if (rd_keys && !reads) { err = "extra_read_keys"; return false; }
    if (rd_keys && c.rd.chunk_mib > c.width_mib) { err = "chunk_width"; return false; }
    if (rd_keys && chunks_per_thread(c.width_mib, c.rd) * c.rd.gap_us > kMaxPacingUs) { err = "pacing"; return false; }
    if (reads && (file_bytes < c.width_mib * kMiB || c.off > file_bytes - c.width_mib * kMiB)) {
        err = "file_range";
        return false;
    }
    return true;
}

// The one private buffer: absent, allocated (and touched), or registered.  Stranded after a failed register or
// unregister: it is never freed and the bench refuses every later command.
struct State {
    uint64_t held_mib = 0;     // the private buffer's width, 0 when there is none
    bool registered = false;
    bool faulted = false;
};

// Whether `c` may run on `s` (false with the reason): at most ONE private buffer at any time (a temporary
// alloc_free / alloc_read_free buffer only while none is held, so the peak is one width plus the loader's staging),
// registered only once at a time, unregistered before it is freed, nothing after a fault, quit only with nothing held.
inline bool allowed(const State& s, const Command& c, std::string& why) {
    if (s.faulted) { why = "faulted"; return false; }
    switch (c.op) {
        case Op::Noop: return true;
        case Op::AllocFree: case Op::AllocReadFree:
            if (s.held_mib) { why = "buffer_held"; return false; }
            return true;
        case Op::Prep: case Op::Combo:
            if (s.held_mib) { why = "buffer_held"; return false; }
            return true;
        case Op::Register:
            if (!s.held_mib || s.registered || s.held_mib != c.width_mib) { why = "not_prepared"; return false; }
            return true;
        case Op::Unregister:
            if (!s.registered || s.held_mib != c.width_mib) { why = "not_registered"; return false; }
            return true;
        case Op::Free:
            if (!s.held_mib || s.registered || s.held_mib != c.width_mib) { why = "registered_or_absent"; return false; }
            return true;
        case Op::Quit:
            if (s.registered || s.held_mib) { why = s.registered ? "registered" : "held"; return false; }
            return true;
    }
    why = "op";
    return false;
}

// The command file of sequence number `seq` in `dir` (the harness renames a finished file to this name) and the
// acknowledgement the thread writes for it.
inline std::string command_path(const std::string& dir, uint64_t seq) { return dir + "\\cmd_" + std::to_string(seq) + ".txt"; }
inline std::string ack_path(const std::string& dir, uint64_t seq) { return dir + "\\ack_" + std::to_string(seq) + ".txt"; }

// Whether the bench is asked for: the experiment flag at 1 and a directory named.  The engine then also checks the
// directory exists; any failure leaves the bench off with an error line.
inline bool requested(double flag, const char* dir) { return flag == 1.0 && dir != nullptr && dir[0] != '\0'; }

/// Starts the bench thread (detached) on CUDA device `device` over the model file `model_path` of `file_bytes` bytes.
/// Returns false (and logs why) when it cannot; the engine serves on either way.  Logs the starting thread's CUDA
/// context (side=init); the thread logs its own (side=bench) once bound.
bool start(int device, const std::string& model_path, uint64_t file_bytes, const std::string& dir);

/// Whether start() succeeded in this process (false without the flag: then nothing below does anything).
bool active();

/// From the decode thread at a request's end: one HOSTREG_BENCH_CTX side=decode line with the calling thread's
/// current CUDA context, its id and device, and the device's primary context.  Nothing unless active().
void decode_context_note(const char* when);

}  // namespace basalt::program::serve::hostreg_bench
