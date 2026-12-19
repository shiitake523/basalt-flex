// tests/models/qwen4exp/adapt_fail_closed_test.cpp - CPU fault-injection tests for adaptive tier fail-closed rules.
#include "models/qwen4exp/serve/adapt_ops.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace {

using basalt::models::qwen4exp::serve::AdaptEventPoll;
using basalt::models::qwen4exp::serve::AdaptFailLatch;
using basalt::models::qwen4exp::serve::resident_spare_swaps_checked;
using basalt::models::qwen4exp::serve::rollback_spares_fail_closed;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

struct FakeSwap {
    int32_t layer, in, out;
};

struct FakeXSwap {
    int32_t lout;
    uint64_t off;
    bool xchg;
};

struct FakeSource {
    bool ready = true;
    std::set<std::pair<int32_t, int32_t>> resident;
    uint64_t next_off = 100;
    uint8_t dummy[16] = {};
    std::vector<std::pair<int32_t, uint64_t>> returned;
    std::vector<std::pair<int32_t, int32_t>> landed;
    int fail_land_at = -1;
    int land_calls = 0;

    bool complement_ready() const { return ready; }
    bool has_resident(int32_t l, int32_t e) const { return resident.count({l, e}) > 0; }
    uint8_t* spare_take(int32_t, uint64_t& off) { off = next_off++; return dummy; }
    void spare_return(int32_t l, uint64_t off) { returned.emplace_back(l, off); }
    bool spare_land(int32_t l, int32_t e, uint64_t) {
        if (land_calls++ == fail_land_at) return false;
        landed.emplace_back(l, e);
        resident.insert({l, e});
        return true;
    }
};

int test_rollback_xq_sync_success_and_failure() {
    // 1. Sync succeeds: all xchg spares are returned and xq is cleared.
    std::vector<FakeXSwap> xq{{0, 10, true}, {1, 20, false}, {2, 30, true}};
    std::vector<std::pair<int32_t, uint64_t>> ret;
    const bool ok1 = rollback_spares_fail_closed(
        xq, []() { return true; }, [&](int32_t l, uint64_t off) { ret.emplace_back(l, off); });
    CHECK(ok1);
    CHECK(xq.empty());
    CHECK(ret.size() == 2);
    CHECK(ret[0].first == 0 && ret[0].second == 10);
    CHECK(ret[1].first == 2 && ret[1].second == 30);

    // 2. Sync fails: NO spare is returned (protects in-flight DMA target from reuse), xq is cleared, returns false.
    std::vector<FakeXSwap> xq2{{0, 40, true}, {3, 50, true}};
    std::vector<std::pair<int32_t, uint64_t>> ret2;
    const bool ok2 = rollback_spares_fail_closed(
        xq2, []() { return false; }, [&](int32_t l, uint64_t off) { ret2.emplace_back(l, off); });
    CHECK(!ok2);
    CHECK(xq2.empty());
    CHECK(ret2.empty());
    return 0;
}

int test_resident_spare_swaps_faults() {
    const int64_t n_expert = 4;
    std::vector<int32_t> host_res(8, -1);
    host_res[0 * n_expert + 1] = 0;   // layer 0, expert 1 resident in slot 0
    host_res[1 * n_expert + 3] = 1;   // layer 1, expert 3 resident in slot 1

    // 1. Copy fails on 2nd swap, wait succeeds -> both spares returned, released rolled back.
    {
        FakeSource src;
        src.resident.insert({0, 0});
        src.resident.insert({1, 2});
        std::vector<FakeSwap> swaps{{0, 0, 1}, {1, 2, 3}};
        std::vector<std::pair<int32_t, int32_t>> released{{9, 9}};
        int calls = 0;
        const bool ok = resident_spare_swaps_checked(
            src, host_res, n_expert, swaps,
            [&](int32_t, int32_t, uint8_t*) { return ++calls == 1; },
            []() { return true; },
            released,
            [](const char*, int32_t, int32_t) {});
        CHECK(!ok);
        CHECK(src.returned.size() == 2);
        CHECK(src.landed.empty());
        CHECK(released.size() == 1 && released[0].first == 9);
    }

    // 2. Copy fails on 2nd swap, wait ALSO fails -> NO spare returned (in-flight DMA safety).
    {
        FakeSource src;
        src.resident.insert({0, 0});
        src.resident.insert({1, 2});
        std::vector<FakeSwap> swaps{{0, 0, 1}, {1, 2, 3}};
        std::vector<std::pair<int32_t, int32_t>> released;
        int calls = 0;
        const bool ok = resident_spare_swaps_checked(
            src, host_res, n_expert, swaps,
            [&](int32_t, int32_t, uint8_t*) { return ++calls == 1; },
            []() { return false; },
            released,
            [](const char*, int32_t, int32_t) {});
        CHECK(!ok);
        CHECK(src.returned.empty());
        CHECK(src.landed.empty());
        CHECK(released.empty());
    }

    // 3. All copies queued, final wait fails -> NO spare returned, nothing landed.
    {
        FakeSource src;
        src.resident.insert({0, 0});
        src.resident.insert({1, 2});
        std::vector<FakeSwap> swaps{{0, 0, 1}, {1, 2, 3}};
        std::vector<std::pair<int32_t, int32_t>> released;
        const bool ok = resident_spare_swaps_checked(
            src, host_res, n_expert, swaps,
            [](int32_t, int32_t, uint8_t*) { return true; },
            []() { return false; },
            released,
            [](const char*, int32_t, int32_t) {});
        CHECK(!ok);
        CHECK(src.returned.empty());
        CHECK(src.landed.empty());
        CHECK(released.empty());
    }

    // 4. Wait succeeds, 2nd spare_land fails -> remaining unlanded spare returned, released rolled back.
    {
        FakeSource src;
        src.resident.insert({0, 0});
        src.resident.insert({1, 2});
        src.fail_land_at = 1;
        std::vector<FakeSwap> swaps{{0, 0, 1}, {1, 2, 3}};
        std::vector<std::pair<int32_t, int32_t>> released;
        const bool ok = resident_spare_swaps_checked(
            src, host_res, n_expert, swaps,
            [](int32_t, int32_t, uint8_t*) { return true; },
            []() { return true; },
            released,
            [](const char*, int32_t, int32_t) {});
        CHECK(!ok);
        CHECK(src.landed.size() == 1);
        CHECK(src.returned.size() == 1 && src.returned[0].first == 1);
        CHECK(released.empty());
    }
    return 0;
}

int test_latch_event_record_query_worker_and_reject_subsequent() {
    constexpr int kNotReady = 600;
    constexpr int kLaunchFail = 719;
    constexpr int kInvalidVal = 1;

    // 1. Event record failure latches fail-closed and blocks subsequent calls.
    {
        AdaptFailLatch st;
        CHECK(st.ok());
        CHECK(!st.check_call(kLaunchFail));
        CHECK(!st.ok());
        CHECK(st.last_error == kLaunchFail);
        // Even a subsequent cudaSuccess call must stay fail-closed.
        CHECK(!st.check_call(0));
        CHECK(st.poll_event(0, kNotReady) == AdaptEventPoll::Failed);
    }

    // 2. Event query returning NotReady is pending; non-NotReady error latches fail-closed.
    {
        AdaptFailLatch st;
        CHECK(st.poll_event(kNotReady, kNotReady) == AdaptEventPoll::Pending);
        CHECK(st.ok());
        CHECK(st.poll_event(0, kNotReady) == AdaptEventPoll::Ready);
        CHECK(st.ok());
        CHECK(st.poll_event(kInvalidVal, kNotReady) == AdaptEventPoll::Failed);
        CHECK(!st.ok());
        CHECK(st.last_error == kInvalidVal);
        // Subsequent poll cannot reuse stale completion event.
        CHECK(st.poll_event(0, kNotReady) == AdaptEventPoll::Failed);
    }

    // 3. Simulated H2D worker failure -> host_res remains unpublished and fail-closed persists.
    {
        AdaptFailLatch st;
        std::vector<int32_t> host_res = {0, -1};
        int worker_err = kInvalidVal;   // simulated H2D cudaMemcpyAsync failure on worker
        bool published = false;
        if (st.check_call(worker_err)) {
            host_res[1] = 0;
            published = true;
        }
        CHECK(!published);
        CHECK(host_res[1] == -1);
        CHECK(!st.ok());
    }
    return 0;
}

}  // namespace

int main() {
    if (test_rollback_xq_sync_success_and_failure() != 0) return 1;
    if (test_resident_spare_swaps_faults() != 0) return 1;
    if (test_latch_event_record_query_worker_and_reject_subsequent() != 0) return 1;
    std::printf("adapt_fail_closed_test: ALL PASS\n");
    return 0;
}
