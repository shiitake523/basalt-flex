// tests/program/safety_patch_test.cpp - CPU unit tests for H1, H2, M1, and M3 safety patches.
#include "ram_cmd.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cstdio>
#include <string>

using namespace basalt::program::serve;
using namespace basalt::core;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);            \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

void test_m1_ram_command_parser() {
    basalt::model::RamChange rc;
    std::string err;

    // Invalid reclaim forms must fail without falling through to budget_mib.
    for (const char* bad : {
             "RAM reclaim=10 5",
             "RAM reclaim=0",
             "RAM reclaim=4097",
             "RAM reclaim=-1",
             "RAM reclaim=abc",
             "RAM reclaim=10 shrink",
             "RAM reclaim=10 step=256",
             "RAM 1024 extra",
         }) {
        err.clear();
        CHECK(!parse_ram_command(bad, rc, err));
        CHECK(rc.budget_mib == -1);
        CHECK(rc.reclaim_cache_mib == 0);
        CHECK(!err.empty());
    }

    // Valid forms
    CHECK(parse_ram_command("RAM", rc, err));
    CHECK(rc.budget_mib == -1 && rc.reclaim_cache_mib == 0 && !rc.shrink_only && rc.step_mib == 0);

    CHECK(parse_ram_command("RAM reclaim=10", rc, err));
    CHECK(rc.reclaim_cache_mib == 10 && rc.budget_mib == -1);

    CHECK(parse_ram_command("RAM reclaim=4096", rc, err));
    CHECK(rc.reclaim_cache_mib == 4096 && rc.budget_mib == -1);

    CHECK(parse_ram_command("RAM 1024 shrink step=256", rc, err));
    CHECK(rc.budget_mib == 1024 && rc.shrink_only && rc.step_mib == 256 && rc.reclaim_cache_mib == 0);
}

void test_h2_host_cache_invalidation_rule() {
    // Success with actual switch -> invalidate
    CHECK(expert_switch_invalidates_host_cache(true, "EXPERT status=ok expert_count=6 cache_cleared=1\n", ""));
    // Success with noop -> preserve
    CHECK(!expert_switch_invalidates_host_cache(true, "EXPERT status=noop expert_count=8 cache_cleared=0\n", ""));

    // Failure after device cache clear / rollback -> MUST invalidate
    CHECK(expert_switch_invalidates_host_cache(false, "EXPERT status=error expert_count=8 cache_cleared=1\n",
                                               "oom (rolled_back)"));
    CHECK(expert_switch_invalidates_host_cache(false, "", "rebuild failed (rolled_back)"));
    CHECK(expert_switch_invalidates_host_cache(false, "", "rebuild failed (rollback_failed: oom)"));
    CHECK(expert_switch_invalidates_host_cache(false, "EXPERT status=error cache_cleared=1\n", "zero_slot failed"));

    // Pre-flight refusals (no device state cleared) -> preserve
    CHECK(!expert_switch_invalidates_host_cache(false, "", "busy"));
    CHECK(!expert_switch_invalidates_host_cache(false, "", "asleep"));
    CHECK(!expert_switch_invalidates_host_cache(false, "", "unsupported_expert_count"));
    CHECK(!expert_switch_invalidates_host_cache(false, "", "expert_switch_unsupported_with_mtp"));
}

void test_h1_session_moe_alloc_and_mtp_k_alloc() {
    ModelGeometry g;
    g.n_expert = 512;
    g.n_expert_used = 8;

    // Session MoE routing buffer allocation covers at least k=16 even when loaded at k=4/6/8.
    CHECK(session_moe_alloc_k(g, 4) == 16);
    CHECK(session_moe_alloc_k(g, 8) == 16);
    CHECK(session_moe_alloc_k(g, 12) == 16);
    CHECK(session_moe_alloc_k(g, 16) == 16);
    CHECK(moe_buffers_bytes(g, 16) >= moe_buffers_bytes(g, 8));
    CHECK(session_bytes(g, 256, 8) == session_bytes(g, 256, 16));
    CHECK(session_bytes(g, 256, 4) == session_bytes(g, 256, 16));

    // Bounded by n_expert for small / dense models.
    ModelGeometry small = g;
    small.n_expert = 8;
    CHECK(session_moe_alloc_k(small, 4) == 8);
    ModelGeometry dense = g;
    dense.n_expert = 0;
    CHECK(session_moe_alloc_k(dense, 8) == 0);

    // Unloaded MtpDrafter reports k_alloc() == 0 so any K > 0 fails the guard.
    MtpDrafter mtp;
    CHECK(mtp.k_alloc() == 0);
}

void test_m3_disk_identity_helpers() {
    int64_t ek = 0;
    std::string norm;
    extract_expert_identity("kv=int8 expert_count=8 trained_expert_count=8 expert_norm=token_alpha foo=1", ek, norm);
    CHECK(ek == 8 && norm == "none");   // k == trained_k normalizes to none

    extract_expert_identity("EXPERT status=ok expert_count=6 trained_expert_count=8 expert_norm=token_alpha\n", ek, norm);
    CHECK(ek == 6 && norm == "token_alpha");

    extract_expert_identity("EXPERT status=ok expert_count=6 trained_expert_count=8 expert_norm=none\n", ek, norm);
    CHECK(ek == 6 && norm == "none");

    const std::string t8 = build_disk_identity_text("qwen4exp", false, "", 8, "none");
    const std::string t6a = build_disk_identity_text("qwen4exp", false, "", 6, "token_alpha");
    const std::string t6n = build_disk_identity_text("qwen4exp", false, "", 6, "none");
    CHECK(t8 != t6a && t6a != t6n && t8 != t6n);
    CHECK(conversation_store_hash(t8.data(), t8.size(), 1) != conversation_store_hash(t6a.data(), t6a.size(), 1));
    CHECK(conversation_store_hash(t6a.data(), t6a.size(), 1) != conversation_store_hash(t6n.data(), t6n.size(), 1));
}

}  // namespace

int main() {
    test_m1_ram_command_parser();
    test_h2_host_cache_invalidation_rule();
    test_h1_session_moe_alloc_and_mtp_k_alloc();
    test_m3_disk_identity_helpers();
    if (g_fail) {
        std::fprintf(stderr, "safety_patch_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("safety_patch_test: ok\n");
    return 0;
}
