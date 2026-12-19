// tests/models/qwen4exp/prefill/prefill_warm_gpu_test.cpp - P7-N2-4R-2A: the PLE warm-ups on a real card, at small
// widths: they run one at a time to `done` and give their memory back; with no room above the reserve they are skipped
// (no allocation) and not planned again at every call; a drain cancels the queued ones and returns with none running;
// row counts the start warmed are not warmed again; after the stop nothing is queued.  Skips (77) without a CUDA device.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using basalt::prefill::Gemm;
namespace warm = basalt::prefill::warm;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

constexpr int64_t E = 256, HD = 1024;

long long word(const std::string& words, const char* key) {
    const std::string k = std::string(key) + "=";
    const size_t i = words.find(k);
    return i == std::string::npos ? -1 : std::atoll(words.c_str() + i + k.size());
}

// waits until no warm is queued or running; the most that ran at once, as the status words said
bool settle(int& max_running, double timeout_s = 60.0) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    while (std::chrono::steady_clock::now() < end) {
        const std::string w = Gemm::ple_warm_info();
        max_running = std::max<int>(max_running, (int) word(w, "pf_warm_running"));
        if (word(w, "pf_warm_queued") == 0 && word(w, "pf_warm_running") == 0) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

size_t free_now() {
    size_t f = 0, t = 0;
    basalt::core::gpu_mem_info(&f, &t);
    return f;
}

}  // namespace

// A process whose warms are stopped (a release that did not end cleanly, a fatal CUDA error), run on its own: one
// clean warm, the fault, then nothing more is planned or run; the figures say why.  `mode`: stream_destroy (the
// stream's destruction reported failed: nothing left held, the warms stop all the same) or fatal (the products'
// synchronization reports cudaErrorIllegalAddress - simulated, nothing runs out of bounds).
int stopped_process(const std::string& mode) {
    Gemm::set_ple_warm_reserve(0, 0);
    Gemm::warm_ple_products_at({64}, E, HD);
    int max_running = 0;
    CHECK(settle(max_running));
    CHECK(Gemm::ple_warm_state(0, 64) == warm::State::done);
    Gemm::set_ple_warm_fault((int) (mode == "fatal" ? warm::Fault::fatal : warm::Fault::stream_destroy));
    Gemm::warm_ple_products_at({128}, E, HD);
    CHECK(settle(max_running));
    Gemm::set_ple_warm_fault(0);
    CHECK(Gemm::ple_warm_state(0, 128) == warm::State::failed);
    const std::string w = Gemm::ple_warm_info();
    if (mode == "fatal") {
        CHECK(word(w, "pf_warm_fatal") == 700 && Gemm::ple_warm_fatal() == 700);
        CHECK(word(w, "pf_warm_release_failed") == 0);
    } else {
        CHECK(word(w, "pf_warm_fatal") == 0 && Gemm::ple_warm_fatal() == 0);
        CHECK(word(w, "pf_warm_release_failed") == 1);
        CHECK(word(w, "pf_warm_unreleased_mib") == 0 && word(w, "pf_warm_inflight_mib") == 0);   // nothing held
    }
    // stopped: a new row count is neither planned nor run
    const uint64_t g0 = Gemm::ple_warm_gemm_calls();
    Gemm::warm_ple_products_at({192}, E, HD);
    CHECK(settle(max_running));
    CHECK(Gemm::ple_warm_state(0, 192) == warm::State::none && Gemm::ple_warm_gemm_calls() == g0);
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_queued") == 0);
    // the simulated fatal error left the real context usable (the test's own check)
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    Gemm::stop_ple_warms();
    if (g_fail) {
        std::printf("prefill_warm_gpu_test %s: %d failure(s)\n", mode.c_str(), g_fail);
        return 1;
    }
    std::printf("prefill_warm_gpu_test %s: ok (no more warms after it)\n", mode.c_str());
    return 0;
}

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("prefill_warm_gpu_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaSetDevice(0);
    cudaFree(nullptr);   // the context first, so the free figures below do not include its making
    if (argc > 1) {
        const std::string mode = argv[1];
        if (mode != "stream_destroy" && mode != "fatal") {
            std::printf("prefill_warm_gpu_test: unknown mode %s\n", mode.c_str());
            return 2;
        }
        return stopped_process(mode);
    }
    const size_t total_free = free_now();
    // the start marks the row counts it warmed: they are not planned again
    Gemm::mark_ple_warmed(0, {4096});
    Gemm::set_ple_warm_reserve(0, 0);   // floor = the margin alone
    Gemm::warm_ple_products_at({4096}, E, HD);
    CHECK(Gemm::ple_warm_state(0, 4096) == warm::State::done);
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_queued") == 0);

    // a drain while a warm runs waits for it: the process's first warm (the handle's first making, the module's first
    // load: tens of milliseconds) is caught running, and the drain returns with it finished and its memory back
    int max_running = 0;
    {
        Gemm::warm_ple_products_at({64}, E, HD);
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        bool caught = false;
        while (std::chrono::steady_clock::now() < end && !caught) {
            caught = Gemm::ple_warm_state(0, 64) == warm::State::running;
            if (Gemm::ple_warm_state(0, 64) == warm::State::done) break;
        }
        Gemm::drain_ple_warms();
        const std::string w0 = Gemm::ple_warm_info();
        CHECK(Gemm::ple_warm_state(0, 64) == warm::State::done);   // finished, not cancelled
        CHECK(word(w0, "pf_warm_running") == 0 && word(w0, "pf_warm_inflight_mib") == 0);
        std::printf("drain while running: %s\n", caught ? "caught running, waited" : "finished before the drain");
    }

    // room: each runs, one at a time, to done
    const size_t before = free_now();
    Gemm::warm_ple_products_at({64, 128, 64, 192}, E, HD);
    CHECK(settle(max_running));
    CHECK(max_running <= 1);
    for (const int64_t r : {64, 128, 192}) CHECK(Gemm::ple_warm_state(0, r) == warm::State::done);
    const std::string w1 = Gemm::ple_warm_info();
    CHECK(word(w1, "pf_warm_inflight_mib") == 0);
    CHECK(word(w1, "pf_warm_max_admitted_mib") > 0);
    // the memory went back (the handle's and the buffers'): within a little of before (other allocators may move it)
    const size_t after = free_now();
    CHECK(after + (64u << 20) >= before);
    // a done row count is not run again
    Gemm::warm_ple_products_at({64}, E, HD);
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_queued") == 0);

    // no room above the reserve: skipped, nothing allocated, not planned again while the free memory stays
    Gemm::set_ple_warm_reserve(0, (int64_t) (total_free >> 20) + 4096);
    const size_t s0 = free_now();
    Gemm::warm_ple_products_at({320}, E, HD);
    CHECK(settle(max_running));
    CHECK(Gemm::ple_warm_state(0, 320) == warm::State::skipped);
    CHECK(free_now() + (64u << 20) >= s0);
    Gemm::warm_ple_products_at({320}, E, HD);
    CHECK(Gemm::ple_warm_state(0, 320) == warm::State::skipped);   // not queued again
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_queued") == 0);
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_skipped") >= 1);
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_floor_mib") == (long long) (total_free >> 20) + 4096 + 256);

    // a drain: the queued ones are cancelled (back to none), none runs when it returns, nothing is held
    Gemm::set_ple_warm_reserve(0, 0);
    std::vector<int64_t> many;
    for (int64_t r = 1000; r < 1040; ++r) many.push_back(r);
    Gemm::warm_ple_products_at(many, E, HD);
    Gemm::drain_ple_warms();
    const std::string w2 = Gemm::ple_warm_info();
    CHECK(word(w2, "pf_warm_queued") == 0 && word(w2, "pf_warm_running") == 0 && word(w2, "pf_warm_inflight_mib") == 0);
    int done = 0, none = 0;
    for (const int64_t r : many) {
        const warm::State s = Gemm::ple_warm_state(0, r);
        done += s == warm::State::done;
        none += s == warm::State::none;
    }
    CHECK(done + none == (int) many.size());
    CHECK(none > 0);   // forty small warms do not all finish before the drain
    std::printf("drain: %d done, %d cancelled\n", done, none);
    // the cancelled ones are planned again by a later prompt
    Gemm::warm_ple_products_at({many.back()}, E, HD);
    CHECK(settle(max_running));
    CHECK(Gemm::ple_warm_state(0, many.back()) == warm::State::done);

    // P7-N2-4R-2A S3: a failed step stops what depends on it (fault points injected; warm::Fault)
    {
        const auto run = [&](int64_t rows, warm::Fault f) {
            Gemm::set_ple_warm_fault((int) f);
            Gemm::warm_ple_products_at({rows}, E, HD);
            CHECK(settle(max_running));
            Gemm::set_ple_warm_fault(0);
        };
        uint64_t g0 = Gemm::ple_warm_gemm_calls();
        run(2001, warm::Fault::none);   // a clean one: both products
        CHECK(Gemm::ple_warm_state(0, 2001) == warm::State::done && Gemm::ple_warm_gemm_calls() == g0 + 2);
        g0 = Gemm::ple_warm_gemm_calls();
        run(2002, warm::Fault::set_device);   // no device: nothing runs
        CHECK(Gemm::ple_warm_state(0, 2002) == warm::State::failed && Gemm::ple_warm_gemm_calls() == g0);
        run(2003, warm::Fault::setup);   // the set-up failed: no product
        CHECK(Gemm::ple_warm_state(0, 2003) == warm::State::failed && Gemm::ple_warm_gemm_calls() == g0);
        run(2004, warm::Fault::first_gemm);   // the first product failed: not the second
        CHECK(Gemm::ple_warm_state(0, 2004) == warm::State::failed && Gemm::ple_warm_gemm_calls() == g0);
        // failed ones are not tried again; nothing is held after them
        Gemm::warm_ple_products_at({2002, 2003, 2004}, E, HD);
        CHECK(word(Gemm::ple_warm_info(), "pf_warm_queued") == 0);
        const std::string wf = Gemm::ple_warm_info();
        CHECK(word(wf, "pf_warm_inflight_mib") == 0 && word(wf, "pf_warm_unreleased_mib") == 0);
        CHECK(word(wf, "pf_warm_release_failed") == 0 && word(wf, "pf_warm_failed") >= 3);
        // a release that fails: its memory stays counted (in flight, unreleased), and no more warms run
        run(2005, warm::Fault::free);
        CHECK(Gemm::ple_warm_state(0, 2005) == warm::State::failed);
        const std::string wr = Gemm::ple_warm_info();
        CHECK(word(wr, "pf_warm_unreleased_mib") > 0 && word(wr, "pf_warm_inflight_mib") == word(wr, "pf_warm_unreleased_mib"));
        CHECK(word(wr, "pf_warm_release_failed") == 1 && word(wr, "pf_warm_fatal") == 0);
        g0 = Gemm::ple_warm_gemm_calls();
        Gemm::warm_ple_products_at({2006}, E, HD);
        CHECK(settle(max_running));
        CHECK(Gemm::ple_warm_state(0, 2006) == warm::State::none && Gemm::ple_warm_gemm_calls() == g0);
        std::printf("faults: set-up, first product, device, release - stopped as they should\n");
    }

    // the stop: the worker ends; a later call queues nothing
    Gemm::stop_ple_warms();
    Gemm::warm_ple_products_at({4000}, E, HD);
    CHECK(Gemm::ple_warm_state(0, 4000) == warm::State::none);
    CHECK(word(Gemm::ple_warm_info(), "pf_warm_queued") == 0);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(max_running <= 1);

    if (g_fail) {
        std::printf("prefill_warm_gpu_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_warm_gpu_test: ok\n");
    return 0;
}
