// tests/models/qwen4exp/staged_table_test.cpp - CPU unit tests for Verifier::staged_table and staged_min_misses
// (default parity, --exp parameter overrides, bounds/stage_slots cap, invalid input fallback, link update preservation).
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}

std::vector<int32_t> reference_default_table(int64_t blob, int stage_slots, double link_gbps) {
    constexpr double kPoolBytesPerUs = 45e3;
    constexpr double kPoolFixUs = 15.0;
    constexpr double kStageFixUs = 35.0;
    const double cpu_us = (double) blob / kPoolBytesPerUs;
    const double link_us = (double) blob / (link_gbps * 1e3);
    std::vector<int32_t> kt((size_t) basalt::kernels::kDmCap + 1, 0);
    for (int m = 1; m <= basalt::kernels::kDmCap; ++m) {
        double best = kPoolFixUs + m * cpu_us;
        for (int k = 1; k <= std::min(m, stage_slots); ++k) {
            const double t = std::max(kPoolFixUs + (m - k) * cpu_us, kStageFixUs + k * link_us);
            if (t < best) {
                best = t;
                kt[(size_t) m] = k;
            }
        }
    }
    return kt;
}

void check_invariants(const std::vector<int32_t>& kt, int stage_slots, const char* label) {
    check((int) kt.size() == basalt::kernels::kDmCap + 1, label);
    check(kt[0] == 0, label);
    for (int m = 1; m <= basalt::kernels::kDmCap; ++m) {
        const int cap = std::min(m, std::max(0, stage_slots));
        check(kt[(size_t) m] >= 0 && kt[(size_t) m] <= cap, label);
    }
    const int smin = basalt::core::Verifier::staged_min_misses(kt);
    int expected_smin = 1;
    while (expected_smin < basalt::kernels::kDmCap && kt[(size_t) expected_smin] == 0) ++expected_smin;
    check(smin == expected_smin, label);
}

}  // namespace

int main() {
    auto& exp = basalt::core::diagnostics().exp;
    const int64_t blob = 1769472;  // Qwen4-35B-A3B NVFP4 expert blob (~1.69 MiB)

    // 1. Default parity (no --exp flags): exact match with original formula
    exp.clear();
    {
        const auto kt18 = basalt::core::Verifier::staged_table(blob, 8, 18.0);
        const auto ref18 = reference_default_table(blob, 8, 18.0);
        check(kt18 == ref18, "default parity at 18.0 GB/s");
        check_invariants(kt18, 8, "invariants default 18.0 GB/s");
        check(kt18[1] == 0 && kt18[2] == 0 && kt18[3] == 0 && kt18[4] == 1, "default 18 GB/s kt[1..4]");
        check(basalt::core::Verifier::staged_min_misses(kt18) == 4, "default 18 GB/s stage_min == 4");

        const auto kt45 = basalt::core::Verifier::staged_table(blob, 8, 45.0);
        const auto ref45 = reference_default_table(blob, 8, 45.0);
        check(kt45 == ref45, "default parity at 45.0 GB/s");
        check_invariants(kt45, 8, "invariants default 45.0 GB/s");
        check(kt45[1] == 0 && kt45[2] == 1 && kt45[3] == 1 && kt45[4] == 2, "default 45 GB/s kt[1..4]");
        check(basalt::core::Verifier::staged_min_misses(kt45) == 2, "default 45 GB/s stage_min == 2");
    }

    // 2. Degenerate edge cases: blob <= 0 or stage_slots <= 0
    {
        const auto kt_zero_blob = basalt::core::Verifier::staged_table(0, 8, 45.0);
        check_invariants(kt_zero_blob, 0, "zero blob returns all zeros");
        const auto kt_zero_slots = basalt::core::Verifier::staged_table(blob, 0, 45.0);
        check_invariants(kt_zero_slots, 0, "zero slots returns all zeros");
    }

    // 3. D1 conservative profile via --exp
    exp.clear();
    exp["stage_pool_gbps"] = 22.0;
    exp["stage_pool_fix_us"] = 15.0;
    exp["stage_fix_us"] = 25.0;
    {
        const auto kt_d1 = basalt::core::Verifier::staged_table(blob, 8, 45.0);
        check_invariants(kt_d1, 8, "D1 invariants at 45.0 GB/s");
        check(kt_d1[1] == 1 && kt_d1[2] == 1 && kt_d1[3] == 2 && kt_d1[4] == 3, "D1 45 GB/s kt[1..4]");
        check(basalt::core::Verifier::staged_min_misses(kt_d1) == 1, "D1 stage_min == 1");

        // Dynamic link_gbps update preserves --exp pool/fix overrides
        const auto kt_d1_slow = basalt::core::Verifier::staged_table(blob, 8, 18.0);
        check_invariants(kt_d1_slow, 8, "D1 invariants at 18.0 GB/s");
        check(kt_d1_slow[1] == 0 && kt_d1_slow[2] == 1, "D1 dynamically adapts to 18.0 GB/s link");
        check(basalt::core::Verifier::staged_min_misses(kt_d1_slow) == 2, "D1 at 18 GB/s stage_min == 2");
    }

    // 4. D2 aggressive profile via --exp
    exp.clear();
    exp["stage_pool_gbps"] = 12.0;
    exp["stage_pool_fix_us"] = 25.0;
    exp["stage_fix_us"] = 15.0;
    {
        const auto kt_d2 = basalt::core::Verifier::staged_table(blob, 8, 45.0);
        check_invariants(kt_d2, 8, "D2 invariants at 45.0 GB/s");
        check(kt_d2[1] == 1 && kt_d2[2] == 2 && kt_d2[3] == 3 && kt_d2[4] == 4, "D2 45 GB/s kt[1..4]");
        check(basalt::core::Verifier::staged_min_misses(kt_d2) == 1, "D2 stage_min == 1");
    }

    // 5. stage_slots cap invariant even with aggressive --exp + stage_min
    exp.clear();
    exp["stage_pool_gbps"] = 5.0;
    exp["stage_fix_us"] = 0.0;
    exp["stage_min"] = 1.0;
    for (int slots : {1, 2, 3}) {
        const auto kt_cap = basalt::core::Verifier::staged_table(blob, slots, 45.0);
        check_invariants(kt_cap, slots, "stage_slots cap respected");
        check(kt_cap[8] == slots, "kt[8] capped at stage_slots");
    }

    // 6. Invalid --exp inputs (NaN, Inf, negative, zero) safely fall back to defaults
    exp.clear();
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();
    exp["stage_pool_gbps"] = -10.0;
    exp["stage_pool_fix_us"] = nan_v;
    exp["stage_fix_us"] = -5.0;
    exp["stage_link_gbps"] = inf_v;
    exp["stage_min"] = 0.5;
    {
        const auto kt_bad = basalt::core::Verifier::staged_table(blob, 8, 45.0);
        const auto ref45 = reference_default_table(blob, 8, 45.0);
        check(kt_bad == ref45, "invalid --exp inputs fall back to default parity");
        check_invariants(kt_bad, 8, "invalid --exp invariants");
    }

    // Also test zero for positive-only keys and invalid link_gbps argument
    exp.clear();
    exp["stage_pool_gbps"] = 0.0;
    exp["stage_link_gbps"] = 0.0;
    {
        const auto kt_zero = basalt::core::Verifier::staged_table(blob, 8, -1.0);
        const auto ref_default_link = reference_default_table(blob, 8, basalt::kernels::kStagedLinkGBps);
        check(kt_zero == ref_default_link, "zero/negative link falls back to kStagedLinkGBps");
    }

    // 7. Explicit stage_link_gbps and stage_min override consistency
    exp.clear();
    exp["stage_link_gbps"] = 45.0;
    exp["stage_min"] = 1.0;
    {
        const auto kt_ov = basalt::core::Verifier::staged_table(blob, 8, 18.0);
        check_invariants(kt_ov, 8, "stage_link_gbps + stage_min invariants");
        check(kt_ov[1] == 1 && kt_ov[2] == 1 && kt_ov[4] == 2, "stage_link_gbps=45 + stage_min=1 applied");
        check(basalt::core::Verifier::staged_min_misses(kt_ov) == 1, "stage_min override reflected in staged_min_misses");
    }

    exp.clear();
    std::printf("qwen4exp_staged_table_test: %d checks ok\n", checks);
    return 0;
}
