// Synthetic file geometry, real placement and ownership code. No CUDA entry points.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/ram_grow.hpp"
#include "basalt/core/grow_diag.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

namespace basalt::core {
struct RamGrowFixture {
    static constexpr uint64_t blob = 1773568 - 17;
    static void init(FileExpertSource& s) {
        s.set_ram_elastic(true);
        s.complement_ready_ = true;
        s.n_layers_ = 2;
        s.n_expert_ = 42;
        s.layer_blob_bytes_ = {blob, blob + 7};
        s.layer_offsets_ = {0, 42 * blob};
        s.mapped_bytes_ = 42 * (2 * blob + 7);
        s.complement_offsets_.assign(84, s.kNoComplement);
    }
    static void init_wide(FileExpertSource& s, int64_t experts) {
        init(s);
        s.n_expert_ = experts;
        s.layer_offsets_ = {0, (uint64_t) experts * blob};
        s.mapped_bytes_ = (uint64_t) experts * (2 * blob + 7);
        s.complement_offsets_.assign((size_t) (2 * experts), s.kNoComplement);
    }
    static void init_small(FileExpertSource& s, const std::string& path, uint64_t bytes) {
        s.set_ram_elastic(true);
        s.complement_ready_ = true;
        s.n_layers_ = 1;
        s.n_expert_ = 4;
        s.layer_blob_bytes_ = {bytes};
        s.layer_offsets_ = {0};
        s.mapped_bytes_ = 4 * bytes;
        s.path_ = path;
        s.complement_offsets_.assign(4, s.kNoComplement);
    }
    static auto places(const FileExpertSource& s) { return s.complement_offsets_; }
    static void corrupt(FileExpertSource& s) { s.complement_offsets_[1] = s.homes_next_ + 1; }
};
}

using namespace basalt::core;
using Source = FileExpertSource;
using Step = Source::GrowStep;
enum Failure { None, Alloc, Read, ReadExc, After, Register, Alias, Budget, Cancel, Moved, Unregister, Free };
static Failure fail;
static int allocations, frees, registrations, unpins;
static bool poison;
static void action() {
    if (poison) { std::puts("UNSAFE cleanup or reuse"); std::fflush(stdout); std::_Exit(99); }
}
static const detail::DynHostOps mock{
    [](uint64_t n) -> void* {
        action();
        ++allocations;
        return fail == Alloc ? nullptr : ::operator new((size_t) n, std::align_val_t(2097152));
    },
    [](void* p) {
        action();
        ++frees;
        if (fail == Free) return false;
        ::operator delete(p, std::align_val_t(2097152));
        return true;
    },
    [](void*, uint64_t) { ++registrations; return fail != Register; },
    [](void* p, const uint8_t** d) { *d = (uint8_t*) p; return fail != Alias; },
    [](void*) { action(); ++unpins; return fail != Unregister; },
    [](const uint8_t*, uint64_t) { return fail != After; },
    [](uint8_t* p, uint64_t off, uint64_t n) {
        if (fail == ReadExc) {
            poison = true;
            std::puts("DMA unknown, armed cleanup trap");
            std::fflush(stdout);
            throw std::runtime_error("injected loader exception");
        }
        *p = (uint8_t) off;
        p[n - 1] = 42;
        return fail != Read;
    }
};

static void cli_test() {
    using namespace basalt::models::qwen4exp;
    for (std::string text : {"0", "1", "8", "00", "invalid"}) {
        Options o;
        o.serve = true;
        int i = 0, code = 0;
        char* words[] = {nullptr, text.data()};
        basalt::model::FlagArgs args(2, words, i);
        CHECK(!o.explicit_spec_zero && parse_flag("--spec", args, o, code));
        const bool non_spec = basalt::models::qwen4exp::cli::normalize_speculation_options(o);
        CHECK(o.explicit_spec_zero == (text == "0"));
        if (text == "0" || text == "1") CHECK(non_spec && o.spec == 1);
    }
    std::puts("CLI raw spec=0 only, normalized 0/1 distinguished");
}

// A-6: only 64 / 128 / 256 MiB; three widths in a row (one request's steps) stack up their regions, and the legacy
// shrink takes all of them back.
static void width_test() {
    Source src;
    RamGrowFixture::init_wide(src, 160);
    const auto gpu = [](int, int) { return false; };
    std::vector<float> usage(320);
    std::vector<int32_t> rank(320, 10);
    std::string why;
    auto arm = [](Step& st) {
        st.admit = [](Step::Phase) { return true; };
        st.commit = [](const std::function<void()>& publish) { publish(); return true; };
    };
    const int before_alloc = allocations;
    const uint64_t gen0 = src.places_generation();
    for (uint64_t w : {0ull, 2ull, 32ull, 63ull, 65ull, 96ull, 127ull, 129ull, 192ull, 255ull, 257ull, 512ull}) {
        Step st;
        arm(st);
        st.cap = w << 20;
        CHECK(!src.grow_one(&usage, &rank, gpu, st, why) && why == "width" && st.added == 0 && st.placed.empty());
    }
    CHECK(allocations == before_alloc && src.places_generation() == gen0 && !src.ram_stats(gpu).regions);
    std::puts("widths other than 64/128/256 MiB refused before any allocation");
    const uint64_t expect[] = {37, 75, 151};
    const uint64_t widths[] = {64, 128, 256};
    uint64_t total_added = 0, total_alloc = 0, total_count = 0;
    std::vector<uint64_t> seen;
    for (int i = 0; i < 3; ++i) {
        const auto before = src.ram_stats(gpu);
        const auto gen = src.places_generation();
        Step st;
        arm(st);
        st.cap = widths[i] << 20;
        CHECK(src.grow_one(&usage, &rank, gpu, st, why));
        const auto after = src.ram_stats(gpu);
        CHECK(st.count == expect[i] && st.added == expect[i] * 1773568ull && st.allocated == st.cap);
        CHECK(st.placed.size() == st.count && st.host != nullptr && st.device != nullptr);
        CHECK(after.resident_bytes - before.resident_bytes == st.added);
        CHECK(after.dynamic_bytes - before.dynamic_bytes == st.added);
        CHECK(after.physical_bytes - before.physical_bytes == st.allocated);
        CHECK(after.regions == before.regions + 1 && after.regions == (int64_t) i + 1);
        CHECK(after.ssd_experts + (int64_t) st.count == before.ssd_experts);
        CHECK(src.places_generation() == gen + 1 && src.check_places(why) && src.dyn_region_live(st.host));
        for (const auto& p : st.placed) {
            const uint64_t key = (uint64_t) p.layer * 1000 + (uint64_t) p.expert;
            CHECK(std::find(seen.begin(), seen.end(), key) == seen.end());
            seen.push_back(key);
            CHECK(p.at + p.bytes <= st.added && src.resident_blob(p.layer, p.expert) == st.host + p.at);
        }
        total_added += st.added;
        total_alloc += st.allocated;
        total_count += st.count;
        std::printf("width=%llu count=%llu added=%llu alloc=%llu regions=%lld gen=%llu\n",
                    (unsigned long long) widths[i], (unsigned long long) st.count, (unsigned long long) st.added,
                    (unsigned long long) st.allocated, (long long) after.regions,
                    (unsigned long long) src.places_generation());
    }
    const auto all = src.ram_stats(gpu);
    CHECK(all.dynamic_bytes == total_added && total_count == 263 && total_alloc == (448ull << 20));
    CHECK(all.physical_bytes == total_alloc && all.regions == 3 && src.places_generation() == gen0 + 3);
    // a stepped legacy shrink (RAM_MID step 128 MiB) gives back whole regions until none is left
    int rounds = 0;
    while (src.ram_stats(gpu).regions > 0 && rounds < 8) {
        Source::RamAdjustResult res;
        const uint64_t now = src.ram_stats(gpu).resident_bytes;
        CHECK(src.shrink_ram_experts(Source::ram_step_target(now, 0, 128ull << 20), nullptr, res, why));
        CHECK(src.check_places(why));
        ++rounds;
    }
    const auto empty = src.ram_stats(gpu);
    CHECK(empty.regions == 0 && empty.dynamic_bytes == 0 && empty.physical_bytes == 0 && empty.stranded_bytes == 0);
    CHECK(empty.ssd_experts == all.ssd_experts + (int64_t) total_count);
    std::printf("three regions (64+128+256 MiB) taken back by a stepped shrink in %d rounds\n", rounds);
}

static std::string diag_file;
static bool read_from_file(uint8_t* dst, uint64_t off, uint64_t n) {
    std::FILE* f = std::fopen(diag_file.c_str(), "rb");
    if (!f) return false;
    const bool ok = std::fseek(f, (long) off, SEEK_SET) == 0 && std::fread(dst, 1, (size_t) n, f) == n;
    std::fclose(f);
    return ok;
}
static uint32_t crc_bitwise(const uint8_t* p, size_t n) {   // an independent (bit at a time) CRC-32
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

// A-6 diagnostics: the region's bytes against an independent read of the file, the CRC zlib gives, the hit
// classification by the served address, and nothing left pointing at a released region.
static void diag_test() {
    CHECK(grow_crc32((const uint8_t*) "123456789", 9) == 0xCBF43926u);
    const uint64_t blob = 4096 + 13;
    diag_file = "ram_grow_diag_fixture.bin";
    std::vector<uint8_t> bytes(4 * blob);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (uint8_t) ((i * 2654435761u) >> 13);
    {
        std::FILE* f = std::fopen(diag_file.c_str(), "wb");
        CHECK(f && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);
    }
    detail::DynHostOps ops = mock;
    ops.read_for_test = read_from_file;
    detail::set_dyn_host_ops(&ops);
    Source src;
    RamGrowFixture::init_small(src, diag_file, blob);
    const auto gpu = [](int, int) { return false; };
    std::string why;
    Step st;
    st.admit = [](Step::Phase) { return true; };
    st.commit = [](const std::function<void()>& publish) { publish(); return true; };
    CHECK(src.grow_one(nullptr, nullptr, gpu, st, why) && st.count == 4 && st.allocated == (2ull << 20));
    std::vector<uint32_t> mem, file;
    uint64_t mismatched = 9;
    CHECK(src.grown_bytes_match(st, mem, file, mismatched, why) && mismatched == 0 && mem == file);
    for (size_t i = 0; i < st.placed.size(); ++i)
        CHECK(mem[i] == crc_bitwise(bytes.data() + st.placed[i].file_off, (size_t) st.placed[i].bytes));
    const_cast<uint8_t*>(src.resident_blob(0, 2))[100] ^= 1;
    CHECK(src.grown_bytes_match(st, mem, file, mismatched, why) && mismatched == 1 && mem != file);
    const_cast<uint8_t*>(src.resident_blob(0, 2))[100] ^= 1;
    std::puts("diag: region bytes equal an independent file read; a flipped bit is found; CRC-32 as zlib");
    GrowDiag gd;
    gd.start(1, 4);
    GrowDiag::Range r;
    r.host0 = (uintptr_t) st.host;
    r.host1 = r.host0 + st.allocated;
    r.dev0 = (uintptr_t) st.device;
    r.dev1 = r.dev0 + st.allocated;
    gd.ranges.push_back(r);
    for (int e = 0; e < 4; ++e) { gd.tracked[(size_t) e] = 1; gd.range_of[(size_t) e] = 0; }
    gd.tracked[3] = 0;   // an untracked expert: counted as routed, never as a region hit
    const int32_t ids[] = {0, 1, 2, 3, 0, -1, 7};
    const int32_t kind[] = {-1, 1, 0, -1, 1, -1, -1};
    gd.count(0, ids, kind, 7, &src);
    CHECK(gd.routed[0] == 2 && gd.routed[1] == 1 && gd.routed[2] == 1 && gd.routed[3] == 1);
    CHECK(gd.cpu_region[0] == 1 && gd.bus_region[0] == 1 && gd.bus_region[1] == 1 && gd.vram[2] == 1);
    CHECK(gd.cpu_region[3] == 0 && gd.cpu[3] == 1 && gd.stale[0] == 0);
    CHECK(src.dyn_region_live(st.host));
    Source::RamAdjustResult res;
    CHECK(src.shrink_ram_experts(0, nullptr, res, why) && src.check_places(why) && !src.dyn_region_live(st.host));
    gd.ranges[0].live = false;
    for (int e = 0; e < 4; ++e) CHECK(src.resident_blob(0, e) == nullptr && src.device_alias(0, e) == nullptr);
    gd.count(0, ids, kind, 7, &src);
    CHECK(gd.cpu_region[0] == 1 && gd.bus_region[0] == 1 && gd.stale[0] == 0 && gd.stale[1] == 0);
    std::puts("diag: hits by served address (cpu/bus in region, vram apart); none after the region is released");
    detail::set_dyn_host_ops(&mock);
    std::remove(diag_file.c_str());
}

int main(int argc, char** argv) {
    cli_test();
    detail::set_dyn_host_ops(&mock);
    Source src;
    RamGrowFixture::init(src);
    bool moved = false;
    const auto gpu = [&](int l, int e) { return l == 0 && (e == 0 || (moved && e == 38)); };
    std::string why;
    std::vector<float> usage(84);
    usage[83] = 99;
    std::vector<int32_t> rank(84, 10);
    rank[11] = 0;
    auto grow = [&](Step& st) {
        const auto gen = src.places_generation();
        const auto old = RamGrowFixture::places(src);
        st.admit = [&](Step::Phase phase) {
            CHECK(src.places_generation() == gen && RamGrowFixture::places(src) == old);
            if (phase == Step::Publish && fail == Moved) moved = true;
            return phase != Step::Publish || fail != Budget;
        };
        st.commit = [&](const std::function<void()>& publish) {
            if (fail == Cancel || fail == Unregister || fail == Free) return false;
            publish();
            return true;
        };
        return src.grow_one(&usage, &rank, gpu, st, why);
    };
    Step first;
    const auto before = src.ram_stats(gpu);
    CHECK(grow(first));
    const auto after = src.ram_stats(gpu);
    const uint64_t b = 37 * 1773568ull;
    CHECK(first.count == 37 && first.added == b && first.allocated == (64ull << 20) && first.cap == (64ull << 20));
    CHECK(first.read == RamGrowFixture::blob * 37 + 7);
    CHECK(after.resident_bytes - before.resident_bytes == b && after.dynamic_bytes - before.dynamic_bytes == b);
    CHECK(after.physical_bytes - before.physical_bytes == (64ull << 20) && after.regions == 1);
    CHECK(src.places_generation() == first.gen + 1 && src.check_places(why));
    CHECK(!src.resident_blob(0, 0) && !src.resident_blob(0, 37));
    CHECK(src.resident_blob(1, 41) + 1773568 == src.resident_blob(0, 11));
    CHECK(src.device_alias(0, 11) == src.resident_blob(0, 11));
    CHECK(*src.resident_blob(0, 11) == (uint8_t) (11 * RamGrowFixture::blob));
    std::printf("published count=37 resident=dynamic=%llu physical=67108864 gen+1\n", (unsigned long long) b);
    if (argc == 2) {
        std::atexit(action);
        if (std::strcmp(argv[1], "read_exc") == 0) {
            fail = ReadExc;
            Step exc_step;
            (void) grow(exc_step);
            return 2;
        }
        poison = true;
        GrowFault fault;
        if (std::strcmp(argv[1], "post") == 0) {
            RamGrowFixture::corrupt(src);
            CHECK(!src.check_places(why));
        } else CHECK(std::strcmp(argv[1], "sync") == 0);
        std::puts("DMA unknown, armed cleanup trap");
        std::fflush(stdout);
        if (std::strcmp(argv[1], "post") == 0)
            fault.require(src.check_places(why), "after_places");
        else
            fault.require(false, "cudaDeviceSynchronize", -1);
        return 2;
    }
    const auto old = RamGrowFixture::places(src);
    for (Failure f : {Alloc, Read, After, Register, Alias, Budget, Cancel, Moved, Unregister, Free}) {
        fail = f;
        allocations = frees = registrations = unpins = 0;
        Step st;
        CHECK(!grow(st));
        moved = false;
        CHECK(st.added == 0 && src.places_generation() == first.gen + 1 && RamGrowFixture::places(src) == old);
        CHECK(allocations == 1 && frees == (f == Alloc || f == Unregister ? 0 : 1));
        CHECK(registrations == (f >= Register) && unpins == (f >= Alias));
        CHECK(st.fatal == (f == Register || f == Alias || f == Unregister || f == Free));
        const auto result = src.ram_stats(gpu);
        CHECK(result.resident_bytes == after.resident_bytes && result.dynamic_bytes == after.dynamic_bytes);
        CHECK(result.stranded_regions == (f >= Unregister));
        CHECK(result.physical_bytes == after.physical_bytes + result.stranded_bytes);
        std::printf("fault=%d reason=%s free=%d unregister=%d stranded=%lld old_places=unchanged\n",
                    (int) f, why.c_str(), frees, unpins, (long long) result.stranded_regions);
        fail = None;
        if (f >= Unregister) CHECK(src.retry_stranded() == 1);
        CHECK(src.check_places(why));
    }
    Source::RamAdjustResult result;
    CHECK(src.shrink_ram_experts(0, nullptr, result, why));
    CHECK(src.check_places(why) && !src.ram_stats(gpu).physical_bytes);
    std::puts("legacy shrink recovered published region");
    width_test();
    diag_test();
    return 0;
}
