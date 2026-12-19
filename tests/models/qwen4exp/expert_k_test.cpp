// tests/models/qwen4exp/expert_k_test.cpp - host-only tests for P8-2 expert count switching & token_alpha contracts:
// trained_k vs active_k separation, fail-closed CLI flag parsing, and metadata validation preservation (1..10).
#include "basalt/model/flags.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/meta.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Meta {
    std::map<std::string, MetaValue> m;
    const MetaValue* get(const char* k) const {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
    Meta& u(const char* k, uint64_t v) {
        MetaValue x;
        x.u = v;
        m[k] = x;
        return *this;
    }
};

Meta a3b_meta(uint64_t expert_used) {
    Meta m;
    m.u("qwen4exp.block_count", 40)
        .u("qwen4exp.embedding_length", 2048)
        .u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32)
        .u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.expert_feed_forward_length", 512)
        .u("qwen4exp.expert_shared_feed_forward_length", 512)
        .u("qwen4exp.expert_count", 256)
        .u("qwen4exp.expert_used_count", expert_used)
        .u("qwen4exp.hyper_connection.low_rank", 256);
    return m;
}

bool parse_one(const char* flag, const char* val, Options& o, int& code) {
    std::string s0 = "basalt", s1 = flag, s2 = val;
    std::vector<char*> av = {s0.data(), s1.data(), s2.data()};
    int i = 1;
    code = 0;
    model::FlagArgs args{(int) av.size(), av.data(), i};
    return parse_flag(flag, args, o, code);
}

}  // namespace

int main() {
    // 1. Allowed active_k set (exact 5 values, fail-closed outside)
    for (int64_t k : {4, 6, 8, 12, 16})
        check(core::expert_count_allowed(k), "allowed active_k accepted");
    for (int64_t k : {-1, 0, 1, 2, 3, 5, 7, 9, 10, 11, 13, 14, 15, 17, 32})
        check(!core::expert_count_allowed(k), "disallowed active_k rejected");

    // 2. Metadata validation preserves 1..10 (trained_k is not blindly relaxed to 16)
    core::ModelGeometry g;
    check(geometry_from_meta(a3b_meta(8), g).empty() && g.n_expert_used == 8,
          "metadata expert_used_count=8 accepted");
    check(!geometry_from_meta(a3b_meta(12), g).empty(),
          "metadata expert_used_count=12 still refused (1..10 preserved)");
    check(!geometry_from_meta(a3b_meta(16), g).empty(),
          "metadata expert_used_count=16 still refused (1..10 preserved)");

    // 3. trained_k vs active_k and token_alpha identity at r == trained_k
    check(geometry_from_meta(a3b_meta(8), g).empty(), "reload a3b metadata");
    check(g.trained_expert_used() == 8 && g.active_expert_used() == 8 && !g.use_token_alpha(),
          "default active_k equals trained_k=8 and token_alpha is off");

    g.active_k = 8;
    g.expert_norm = core::ModelGeometry::ExpertNorm::TokenAlpha;
    check(g.trained_expert_used() == 8 && g.active_expert_used() == 8 && !g.use_token_alpha(),
          "r == trained_k (8) keeps token_alpha identity (false)");

    for (int64_t r : {4, 6, 12, 16}) {
        g.active_k = r;
        g.expert_norm = core::ModelGeometry::ExpertNorm::TokenAlpha;
        check(g.trained_expert_used() == 8 && g.active_expert_used() == r && g.use_token_alpha(),
              "r != trained_k with token_alpha activates token_alpha while preserving trained_k=8");
        g.expert_norm = core::ModelGeometry::ExpertNorm::None;
        check(!g.use_token_alpha(), "expert_norm=none keeps token_alpha off");
    }

    // 4. CLI flags: fail-closed validation
    for (const char* v : {"4", "6", "8", "12", "16"}) {
        Options o;
        int code = 0;
        const bool handled = parse_one("--expert-count", v, o, code);
        check(handled && code == 0 && o.expert_count == std::atoi(v), "CLI --expert-count accepts allowed value");
    }
    for (const char* bad : {"", "0", "-4", "3", "5", "7", "9", "10", "15", "17", "8x", "abc"}) {
        Options o;
        int code = 0;
        const bool handled = parse_one("--expert-count", bad, o, code);
        check(handled && code == 2 && o.expert_count == 0, "CLI --expert-count rejects invalid value (fail-closed)");
    }
    {
        Options o;
        int code = 0;
        check(parse_one("--expert-norm", "none", o, code) && code == 0 && o.expert_norm == "none",
              "CLI --expert-norm accepts none");
        check(parse_one("--expert-norm", "token_alpha", o, code) && code == 0 && o.expert_norm == "token_alpha",
              "CLI --expert-norm accepts token_alpha");
        for (const char* bad : {"", "global_alpha", "alpha", "TOKEN_ALPHA", "1"}) {
            Options o2;
            int c2 = 0;
            check(parse_one("--expert-norm", bad, o2, c2) && c2 == 2 && o2.expert_norm == "none",
                  "CLI --expert-norm rejects invalid value (fail-closed)");
        }
    }

    std::printf("\n%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
