// tests/program/phase_sampling_test.cpp - CPU unit tests for P8-3 phase-aware sampling boundary logic.
#include "phase_sampling.hpp"
#include "reply_rows.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        ++g_fails;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

PhaseSamplingState make_state(bool enabled, int32_t think_end_id, bool in_thinking,
                              const RawSamplingFields& think_f, const RawSamplingFields& ans_f) {
    PhaseSamplingState st;
    st.thinking_sp = build_sampler_params(think_f, 42, false);
    if (enabled) {
        st.enabled = true;
        st.think_end_id = think_end_id;
        st.in_thinking = in_thinking;
        st.answer_sp = build_sampler_params(ans_f, 42, false);
    }
    return st;
}

void test_mid_window_truncation() {
    RawSamplingFields tf;
    tf.temperature = 1.0f;
    tf.top_p = 0.95f;
    tf.top_k = 20;
    RawSamplingFields af;
    af.temperature = 0.0f;  // greedy answer
    af.top_p = 1.0f;
    af.top_k = 0;
    af.penalty_present = 0.5f;
    af.penalty_last_n = 64;

    PhaseSamplingState st = make_state(true, 999, true, tf, af);
    CHECK(!st.active().greedy);
    CHECK(st.active().temperature == 1.0f);
    CHECK(st.active_penalty_last_n() == 0);

    // Speculative window T=4, accepted a=3: out = [10, 999 (</think>), 20, 30]
    int32_t out[4] = {10, 999, 20, 30};
    int a = 3;
    const int disc = st.clip_before_grammar(out, 0, a);
    CHECK(disc == 2);
    CHECK(a == 1);
    CHECK(st.in_thinking);  // not committed yet

    const std::vector<int64_t> eos = {2};
    const ReplyRows rr = reply_rows(out, 0, a, 10, 100, eos, false);
    CHECK(rr.emit == 2);
    CHECK(rr.keep == 2);

    const bool sw = st.commit_window(out, 0, rr.emit - 1, 10, disc);
    CHECK(sw);
    CHECK(!st.in_thinking);
    CHECK(st.switched);
    CHECK(st.switch_token_index == 11);  // produced 10 + k(1)
    CHECK(st.truncated_drafts == 2);

    // Next window must observe answer_sp (greedy + presence_penalty 64)
    CHECK(st.active().greedy);
    CHECK(st.active().temperature == 0.0f);
    CHECK(st.active().penalty_present == 0.5f);
    CHECK(st.active_penalty_last_n() == 64);

    // Subsequent window containing </think> again must NOT truncate or re-switch
    int32_t out2[4] = {40, 999, 50, 60};
    int a2 = 3;
    CHECK(st.clip_before_grammar(out2, 0, a2) == 0);
    CHECK(a2 == 3);
    CHECK(!st.commit_window(out2, 0, a2, 12, 0));
}

void test_window_tail_boundary() {
    RawSamplingFields tf;
    tf.temperature = 0.8f;
    tf.top_k = 20;
    RawSamplingFields af;
    af.temperature = 0.2f;
    af.top_p = 0.9f;
    af.top_k = 20;

    PhaseSamplingState st = make_state(true, 999, true, tf, af);
    int32_t out[3] = {11, 12, 999};
    int a = 2;
    const int disc = st.clip_before_grammar(out, 0, a);
    CHECK(disc == 0);
    CHECK(a == 2);
    CHECK(st.commit_window(out, 0, a, 5, disc));
    CHECK(!st.in_thinking);
    CHECK(st.switch_token_index == 7);
    CHECK(st.truncated_drafts == 0);
    CHECK(st.active().temperature == 0.2f);
    CHECK(st.active().top_p == 0.9f);
}

void test_first_window_e0_nonzero() {
    RawSamplingFields tf;
    tf.temperature = 0.9f;
    tf.top_k = 20;
    RawSamplingFields af;
    af.temperature = 0.0f;

    PhaseSamplingState st = make_state(true, 999, true, tf, af);
    // e0 = 2 (rows 0,1 are prompt tokens which might even contain 999 in history)
    int32_t out[3] = {999, 100, 999};
    int a = 2;
    const int disc = st.clip_before_grammar(out, 2, a);
    CHECK(disc == 0);
    CHECK(a == 2);
    CHECK(st.commit_window(out, 2, 2, 0, disc));
    CHECK(!st.in_thinking);
    CHECK(st.switch_token_index == 0);
    CHECK(st.active().greedy);
}

void test_thinking_off_initial_answer() {
    RawSamplingFields tf;
    tf.temperature = 1.0f;
    tf.top_k = 20;
    RawSamplingFields af;
    af.temperature = 0.2f;
    af.top_p = 0.9f;
    af.top_k = 10;

    PhaseSamplingState st = make_state(true, 999, false, tf, af);
    CHECK(!st.in_thinking);
    CHECK(st.active().temperature == 0.2f);
    CHECK(st.active().top_k == 10);

    int32_t out[4] = {10, 999, 20, 30};
    int a = 3;
    CHECK(st.clip_before_grammar(out, 0, a) == 0);
    CHECK(a == 3);
    CHECK(!st.commit_window(out, 0, a, 0, 0));
    CHECK(!st.switched);
}

void test_disabled_noop() {
    RawSamplingFields tf;
    tf.temperature = 0.7f;
    tf.top_k = 20;
    RawSamplingFields af;
    af.temperature = 0.0f;

    PhaseSamplingState st = make_state(false, -1, true, tf, af);
    CHECK(!st.enabled);
    CHECK(st.active().temperature == 0.7f);
    int32_t out[3] = {999, 20, 30};
    int a = 2;
    CHECK(st.clip_before_grammar(out, 0, a) == 0);
    CHECK(a == 2);
    CHECK(!st.commit_window(out, 0, a, 0, 0));
    CHECK(st.active().temperature == 0.7f);
}

void test_wide_sampler_and_grammar_redraw() {
    RawSamplingFields tf;
    tf.temperature = 1.0f;
    tf.top_k = 20;  // narrow
    RawSamplingFields af;
    af.temperature = 0.5f;
    af.top_k = 0;   // wide (whole vocab)

    PhaseSamplingState st = make_state(true, 999, true, tf, af);
    // Even though thinking is narrow, answer is wide -> must reserve wide sampler up front
    CHECK(st.needs_wide_sampler(248320));

    // Greedy answer does NOT need wide sampler even with top_k=0
    af.temperature = 0.0f;
    PhaseSamplingState st2 = make_state(true, 999, true, tf, af);
    CHECK(!st2.needs_wide_sampler(248320));

    // Grammar redraw producing </think> triggers is_boundary_token
    CHECK(st.is_boundary_token(999));
    CHECK(!st.is_boundary_token(123));

    // Grammar rejected row 0 and replaced it with non-boundary token; row 1 (which had 999) is dropped
    int32_t out[3] = {10, 999, 20};
    int a = 2;
    const int disc = st.clip_before_grammar(out, 0, a);
    CHECK(disc == 1 && a == 1);
    // Simulate grammar redraw at miss=0 changing out[0]=55 and truncating a=0
    out[0] = 55;
    a = 0;
    CHECK(!st.commit_window(out, 0, a, 0, disc));
    CHECK(st.in_thinking);
    CHECK(!st.switched);
}

void test_validation() {
    RawSamplingFields ok;
    ok.temperature = 0.2f;
    ok.top_p = 0.9f;
    ok.top_k = 20;
    CHECK(validate_sampling_fields(ok, 4096, false) == nullptr);

    RawSamplingFields bad_temp = ok;
    bad_temp.temperature = -0.1f;
    CHECK(validate_sampling_fields(bad_temp, 4096, false) != nullptr);

    RawSamplingFields bad_top_p = ok;
    bad_top_p.top_p = 0.0f;
    CHECK(validate_sampling_fields(bad_top_p, 4096, false) != nullptr);

    RawSamplingFields bad_pen = ok;
    bad_pen.penalty_last_n = 5000;
    CHECK(validate_sampling_fields(bad_pen, 4096, false) != nullptr);

    RawSamplingFields more = ok;
    more.tfs = 0.9f;
    CHECK(validate_sampling_fields(more, 4096, false) != nullptr);
    CHECK(validate_sampling_fields(more, 4096, true) == nullptr);

    RawSamplingFields wide_tfs = more;
    wide_tfs.top_k = 0;
    CHECK(validate_sampling_fields(wide_tfs, 4096, true) != nullptr);
}

}  // namespace

int main() {
    test_mid_window_truncation();
    test_window_tail_boundary();
    test_first_window_e0_nonzero();
    test_thinking_off_initial_answer();
    test_disabled_noop();
    test_wide_sampler_and_grammar_redraw();
    test_validation();
    if (g_fails == 0) {
        std::printf("phase_sampling_test: all passed\n");
        return 0;
    }
    std::fprintf(stderr, "phase_sampling_test: %d failure(s)\n", g_fails);
    return 1;
}
