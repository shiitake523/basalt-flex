// src/program/serve/ram_mid.hpp - RAM_MID: a shrink of the RAM expert tier asked at any time, also while a request
// decodes.  The stdin reader only latches the newest ask here (it never touches expert memory and writes nothing);
// the command thread applies it at the next safe point: a decode window's end (the solo request's loop, after the
// window's commit and output, the next window's drafts made) or, idle, before it waits for the next line.  Each ask is
// answered once with a final `RAM_MID status=ok|error|superseded|cancelled id=<n> ...` line, after any number of
// `RAM_MID status=step ...` progress lines (one per decode boundary of a stepped shrink).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::serve {

struct RamMidAsk {
    int64_t budget_mib = 0;   ///< the resident size to shrink to
    int64_t step_mib = 0;     ///< at most this much per decode boundary (0: everything at the first one)
    uint64_t id = 0;          ///< the caller's ticket, echoed in each of its reply lines (0: none given)
    std::chrono::steady_clock::time_point at{};   ///< when the reader took it
};

/// `RAM_MID <budget_mib> [step=<mib>] [id=<n>]` (words after the budget in any order).  False with `err` (and the id
/// when one could be read, so the refusal still names its ask) on anything else.
inline bool parse_ram_mid(const std::string& line, RamMidAsk& a, std::string& err) {
    a = RamMidAsk{};
    err.clear();
    if (line.rfind("RAM_MID", 0) != 0) { err = "not a RAM_MID line"; return false; }
    std::vector<std::string> words;
    for (size_t i = 7; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) words.push_back(line.substr(i, j - i));
        i = j;
    }
    auto whole = [](const std::string& s, int64_t& v) {
        if (s.empty() || s.size() > 18) return false;
        for (char c : s)
            if (c < '0' || c > '9') return false;
        v = (int64_t) std::strtoll(s.c_str(), nullptr, 10);
        return true;
    };
    bool have_budget = false, ok = true;
    for (size_t k = 0; k < words.size(); ++k) {
        const std::string& w = words[k];
        int64_t v = 0;
        if (k == 0 && whole(w, v)) { a.budget_mib = v; have_budget = true; continue; }
        if (w.rfind("step=", 0) == 0 && whole(w.substr(5), v)) { a.step_mib = v; continue; }
        if (w.rfind("id=", 0) == 0 && whole(w.substr(3), v)) { a.id = (uint64_t) v; continue; }
        ok = false;
    }
    if (!have_budget || !ok) {
        err = "expected: RAM_MID <budget_mib> [step=<mib>] [id=<n>]";
        return false;
    }
    if (a.budget_mib > (int64_t) (UINT64_MAX >> 21)) { err = "RAM_MID budget is too large"; return false; }
    return true;
}

/// What a shrink took so far over its boundaries (the final reply's figures).
struct RamMidProgress {
    int boundaries = 0;          ///< changes applied (decode boundaries and an idle one)
    int decode_boundaries = 0;   ///< of them, at a decode window's end
    double pause_sum_ms = 0, pause_max_ms = 0;   ///< the command thread's time in them (a decode stops that long)
    int64_t released_mib = 0;
    int64_t before_mib = -1;     ///< the resident size before the first
    std::chrono::steady_clock::time_point first{};   ///< the first boundary's start
};

/// The newest RAM_MID ask, between the stdin reader (latch) and the command thread (take / settle).  A newer ask
/// replaces one not finished yet: the older is answered `superseded` by the command thread (the reader writes
/// nothing), and its progress is not carried over (the newer one's figures start from where the tier then is).
class RamMidLatch {
public:
    struct Take {
        std::vector<std::pair<uint64_t, uint64_t>> superseded;      ///< (older id, newer id)
        std::vector<std::pair<uint64_t, std::string>> bad;          ///< refused at the reader: (id, why)
        bool has = false;                                           ///< an ask to apply
        uint64_t seq = 0;                                           ///< its latch number (for settle)
        RamMidAsk ask;
        RamMidProgress prog;
    };

    void latch(const RamMidAsk& a) {
        std::lock_guard<std::mutex> lk(mu_);
        if (has_) superseded_.emplace_back(cur_.id, a.id);
        cur_ = a;
        has_ = true;
        ++seq_;
        prog_ = RamMidProgress{};
        flag_.store(true, std::memory_order_release);
    }
    /// A line the reader could not read: answered as an error; an ask still pending stays (a bad line changes nothing).
    void latch_bad(uint64_t id, const std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        bad_.emplace_back(id, why);
        flag_.store(true, std::memory_order_release);
    }
    /// Cheap check for the decode loop (no lock).
    bool pending() const { return flag_.load(std::memory_order_acquire); }
    /// The command thread's look at the work: the answers owed (taken) and the ask to apply (left latched until settle).
    Take take() {
        std::lock_guard<std::mutex> lk(mu_);
        Take t;
        t.superseded.swap(superseded_);
        t.bad.swap(bad_);
        t.has = has_;
        t.seq = seq_;
        t.ask = cur_;
        t.prog = prog_;
        if (!has_) flag_.store(false, std::memory_order_release);
        return t;
    }
    /// After a boundary's change for latch `seq`: `done` clears it, else its progress waits for the next boundary.  False
    /// when a newer ask was latched meanwhile: it has replaced this one, whose final answer is then the `superseded` one
    /// owed (so the caller says this boundary as a step, never as a second final answer).
    bool settle(uint64_t seq, bool done, const RamMidProgress& p) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_ || seq_ != seq) return false;
        if (done) {
            has_ = false;
            if (superseded_.empty() && bad_.empty()) flag_.store(false, std::memory_order_release);
        } else {
            prog_ = p;
        }
        return true;
    }

private:
    std::mutex mu_;
    std::atomic<bool> flag_{false};
    bool has_ = false;
    uint64_t seq_ = 0;
    RamMidAsk cur_{};
    RamMidProgress prog_{};
    std::vector<std::pair<uint64_t, uint64_t>> superseded_;
    std::vector<std::pair<uint64_t, std::string>> bad_;
};

/// One `key=value` word of a `RAM status=...` reply as a whole number (false when absent or not one).
inline bool ram_reply_int(const std::string& reply, const char* key, int64_t& v) {
    const std::string k = std::string(" ") + key + "=";
    const size_t at = reply.find(k);
    if (at == std::string::npos) return false;
    const char* s = reply.c_str() + at + k.size();
    char* end = nullptr;
    const long long x = std::strtoll(s, &end, 10);
    if (end == s) return false;
    v = (int64_t) x;
    return true;
}

/// Whether a boundary's `RAM status=ok` reply finished the ask: the target reached, the floor or nothing more to give
/// back (clamped), or the change gave nothing back (never loop on a shrink that cannot move).
inline bool ram_mid_done(const std::string& reply, int64_t budget_mib) {
    int64_t actual = 0, clamped = 0, released = 0;
    if (!ram_reply_int(reply, "actual_mib", actual)) return true;
    ram_reply_int(reply, "clamped", clamped);
    ram_reply_int(reply, "released_mib", released);
    return actual <= budget_mib || clamped != 0 || released <= 0;
}

/// The words of a `RAM status=ok ...` reply after its status word, for the RAM_MID line that carries them.
inline std::string ram_reply_words(std::string reply) {
    while (!reply.empty() && (reply.back() == '\n' || reply.back() == '\r' || reply.back() == ' ')) reply.pop_back();
    const std::string head = "RAM status=ok";
    if (reply.rfind(head, 0) == 0) reply.erase(0, head.size());
    while (!reply.empty() && reply.front() == ' ') reply.erase(0, 1);
    return reply;
}

/// An error text as one word (the reply lines are space separated).
inline std::string ram_mid_word(std::string s) {
    for (char& c : s)
        if (c == ' ' || c == '\n' || c == '\r' || c == '=') c = '_';
    return s.empty() ? "failed" : s;
}

}  // namespace basalt::program::serve
