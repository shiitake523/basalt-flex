// src/program/serve/ram_cmd.hpp - pure command/cache helpers for RAM, EXPERT, and disk cache identity.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>

namespace basalt::program::serve {

/// Parses `RAM [budget_mib [shrink] [step=<mib>]]` or `RAM reclaim=<1..4096>`.
/// Fail-closed: trailing tokens after `reclaim=` or out-of-range values never fall through to `budget_mib`.
inline bool parse_ram_command(const std::string& cmd, basalt::model::RamChange& rc, std::string& err) {
    rc = {};
    const char* usage = "expected: RAM [budget_mib [shrink] [step=<mib>]] or RAM reclaim=<1..4096 MiB>";
    if (cmd.rfind("RAM", 0) != 0 || (cmd.size() > 3 && cmd[3] != ' ' && cmd[3] != '\t')) {
        err = usage;
        return false;
    }
    std::istringstream in(cmd.substr(3));
    std::string w;
    bool first = true;
    auto whole = [](const std::string& s, long long& v) {
        if (s.empty() || s.size() > 18 || s.find_first_not_of("0123456789") != std::string::npos) return false;
        v = std::strtoll(s.c_str(), nullptr, 10);
        return true;
    };
    while (in >> w) {
        long long v = 0;
        if (first && w.rfind("reclaim=", 0) == 0) {
            std::string extra;
            if (!whole(w.substr(8), v) || v <= 0 || v > 4096 || (in >> extra)) {
                rc = {};
                err = usage;
                return false;
            }
            rc.reclaim_cache_mib = v;
            return true;
        }
        if (first && whole(w, v)) rc.budget_mib = v;
        else if (!first && w == "shrink") rc.shrink_only = true;
        else if (!first && w.rfind("step=", 0) == 0 && whole(w.substr(5), v)) rc.step_mib = v;
        else {
            rc = {};
            err = usage;
            return false;
        }
        first = false;
    }
    if (rc.budget_mib > (int64_t) (UINT64_MAX >> 21)) {
        rc = {};
        err = "RAM budget is too large";
        return false;
    }
    return true;
}

/// Whether host-side conversation/prefix/draft caches must be invalidated after `set_expert_config`.
/// Always invalidates on actual switch (`ok && status!=noop`) and whenever device state was cleared
/// prior to a rollback/failure (`cache_cleared=1`, `rolled_back`, `rollback_failed`).
inline bool expert_switch_invalidates_host_cache(bool ok, const std::string& out_line, const std::string& err_msg) {
    if (ok) return out_line.find("status=noop") == std::string::npos;
    return out_line.find("cache_cleared=1") != std::string::npos ||
           err_msg.find("rolled_back") != std::string::npos ||
           err_msg.find("rollback_failed") != std::string::npos;
}

/// Extracts effective `(expert_count, expert_norm)` from `info_words()` or an `EXPERT` reply line.
/// Normalizes `expert_norm` to `"none"` whenever `expert_count == trained_expert_count`.
inline void extract_expert_identity(const std::string& words, int64_t& expert_count, std::string& expert_norm) {
    expert_count = 0;
    int64_t trained = 0;
    std::string norm;
    std::istringstream in(words);
    for (std::string tok; in >> tok;) {
        if (tok.rfind("expert_count=", 0) == 0)
            expert_count = std::strtoll(tok.c_str() + 13, nullptr, 10);
        else if (tok.rfind("trained_expert_count=", 0) == 0)
            trained = std::strtoll(tok.c_str() + 21, nullptr, 10);
        else if (tok.rfind("expert_norm=", 0) == 0)
            norm = tok.substr(12);
    }
    if (expert_count > 0) {
        if (trained > 0 && expert_count == trained) expert_norm = "none";
        else expert_norm = (norm == "token_alpha") ? "token_alpha" : "none";
    } else {
        expert_norm.clear();
    }
}

/// Builds the identity string hashed for the disk conversation cache, including active expert configuration.
inline std::string build_disk_identity_text(const std::string& arch, bool vision_in_engine,
                                            const std::string& rope_words, int64_t expert_count,
                                            const std::string& expert_norm) {
    std::string text = "basalt conversation state " + arch + " vision_in_engine " + (vision_in_engine ? "1" : "0");
    if (!rope_words.empty()) text += " " + rope_words;
    if (expert_count > 0) {
        text += " expert_count=" + std::to_string(expert_count);
        text += " expert_norm=" + (expert_norm.empty() ? std::string("none") : expert_norm);
    }
    return text;
}

}  // namespace basalt::program::serve
