#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

Verifier::~Verifier() {
    reset();
}

void Verifier::reset() {
    ple_async_stop();
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    if (lz_s_) cudaStreamSynchronize(lz_s_);
    if (ple_s_) cudaStreamSynchronize(ple_s_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (sh_hi_) cudaStreamSynchronize(sh_hi_);
    if (sh_hi2_) cudaStreamSynchronize(sh_hi2_);
    if (ring_hi_) cudaStreamSynchronize(ring_hi_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamSynchronize(q);
    dm_free();
    for (auto& e : exec_) {
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    for (auto& e : exec_nr_) {
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    if (commit_exec_) { cudaGraphExecDestroy(commit_exec_); commit_exec_ = nullptr; }
    for (auto& kv : solo_sets_) {
        for (auto& e : kv.second.exec)
            if (e) cudaGraphExecDestroy(e);
        for (auto& e : kv.second.exec_nr)
            if (e) cudaGraphExecDestroy(e);
        if (kv.second.commit) cudaGraphExecDestroy(kv.second.commit);
    }
    solo_sets_.clear();
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    commit_bm_.clear();
    bm_used_.clear();
    if (arena_b_) { cudaFree(arena_b_); arena_b_ = nullptr; }
    if (logit_bias_device_) { cudaFree(logit_bias_device_); logit_bias_device_ = nullptr; }
    if (row_bias_device_) { cudaFree(row_bias_device_); row_bias_device_ = nullptr; }
    if (lp_buf_) { cudaFree(lp_buf_); lp_buf_ = nullptr; }
    lp_cap_ = 0;
    logit_bias_host_.clear();
    if (h_commitb_) { cudaFreeHost(h_commitb_); h_commitb_ = nullptr; m_commitb_ = nullptr; }
    if (h_segb_) { cudaFreeHost(h_segb_); h_segb_ = nullptr; m_segb_ = nullptr; }
    if (h_segf_) { cudaFreeHost(h_segf_); h_segf_ = nullptr; m_segf_ = nullptr; }
    if (h_qseg_) { cudaFreeHost(h_qseg_); h_qseg_ = nullptr; m_qseg_ = nullptr; }
    if (cs_) { cudaStreamDestroy(cs_); cs_ = nullptr; }
    if (cm_) { cudaStreamDestroy(cm_); cm_ = nullptr; }
    if (ev_commit_go_) { cudaEventDestroy(ev_commit_go_); ev_commit_go_ = nullptr; }
    if (commit_ctl_) { cudaFree(commit_ctl_); commit_ctl_ = nullptr; }
    if (lz_s_) { cudaStreamDestroy(lz_s_); lz_s_ = nullptr; }
    if (lz_fork_) { cudaEventDestroy(lz_fork_); lz_fork_ = nullptr; }
    if (lz_join_) { cudaEventDestroy(lz_join_); lz_join_ = nullptr; }
    if (df_taps_ev_) { cudaEventDestroy(df_taps_ev_); df_taps_ev_ = nullptr; }
    if (sh_cs_) { cudaStreamDestroy(sh_cs_); sh_cs_ = nullptr; }
    if (sh_hi_) { cudaStreamDestroy(sh_hi_); sh_hi_ = nullptr; }
    if (sh_hi2_) { cudaStreamDestroy(sh_hi2_); sh_hi2_ = nullptr; }
    if (ev_sh2_) { cudaEventDestroy(ev_sh2_); ev_sh2_ = nullptr; }
    if (ring_hi_) { cudaStreamDestroy(ring_hi_); ring_hi_ = nullptr; }
    if (ple_s_) { cudaStreamDestroy(ple_s_); ple_s_ = nullptr; }
    if (ev_ple_fork_) { cudaEventDestroy(ev_ple_fork_); ev_ple_fork_ = nullptr; }
    if (ev_ple_join_) { cudaEventDestroy(ev_ple_join_); ev_ple_join_ = nullptr; }
    for (cudaStream_t& q : qs_) {
        if (q) { cudaStreamDestroy(q); q = nullptr; }
    }
    for (cudaEvent_t& e : qev_) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
    }
    if (ev_ring_) { cudaEventDestroy(ev_ring_); ev_ring_ = nullptr; }
    if (ev_ring_join_) { cudaEventDestroy(ev_ring_join_); ev_ring_join_ = nullptr; }
    if (commit_done_) { cudaEventDestroy(commit_done_); commit_done_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_rg_) { cudaEventDestroy(ev_rg_); ev_rg_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (ev_opt_) { cudaEventDestroy(ev_opt_); ev_opt_ = nullptr; }
    if (fence_ev_) { cudaEventDestroy(fence_ev_); fence_ev_ = nullptr; }
    if (prof_) { cudaFree(prof_); prof_ = nullptr; }
    if (link_st_) { cudaFree(link_st_); link_st_ = nullptr; }
    if (skip_) { cudaFree(skip_); skip_ = nullptr; }
    if (slot_off_d_) { cudaFree(slot_off_d_); slot_off_d_ = nullptr; }
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }
    arena_bytes_ = 0;
    auto free_host_pair = [](auto*& h, auto*& m) {
        if (h) { cudaFreeHost(h); h = nullptr; }
        m = nullptr;
    };
    free_host_pair(h_tok_, m_tok_);
    free_host_pair(h_step_, m_step_);
    free_host_pair(h_pos_, m_pos_);
    free_host_pair(h_commit_, m_commit_);
    free_host_pair(h_ple_, m_ple_);
    free_host_pair(h_out_, m_out_);
    free_host_pair(h_x_, m_x_);
    free_host_pair(h_ids_, m_ids_);
    free_host_pair(h_seq_, m_seq_);
    free_host_pair(h_flag_, m_flag_);
    free_host_pair(h_ymiss_, m_ymiss_);
    free_host_pair(h_pend_, m_pend_);
    free_host_pair(h_flagA_, m_flagA_);
    free_host_pair(h_plan_, m_plan_);
    free_host_pair(h_flagB_, m_flagB_);
    free_host_pair(h_q_, m_q_);
    free_host_pair(h_qp_, m_qp_);
    free_host_pair(h_top_, m_top_);
    free_host_pair(h_head_from_, m_head_from_);
    free_host_pair(h_plan_err_, m_plan_err_);
    free_host_pair(h_pprev_, m_pprev_);
    sink_ = GpuPlanSink{};
    plan_i32_ = 0;
    slots_.clear();
    d_qslots_.clear();
    slot_sp_.clear();
    slot_rope_off_.clear();
    commit_next_keep_.clear();
    ple_defer_keys_.clear();
    ple_defer_n_ = 0;
    prof_h_.clear();
    in_place_[0].clear();
    in_place_[1].clear();
    in_place_run_ = -1;
    std::memset(stale_, 0, sizeof stale_);
    std::memset(stale_nr_, 0, sizeof stale_nr_);
    stale_commit_ = false;
    bind_tick_ = 0;
    bm_tick_ = 0;
    dm_rows_ = 0;
    max_t_ = 0;
    last_t_ = 0;
    last_pos0_ = 0;
    last_nseg_ = 0;
    last_batch_ = false;
    batch_rec_ = false;
    batch_dm_ = false;
    batch_stream_ = false;
    segf_cap_ = 0;
    commitb_ = nullptr;
    tail_snap_b_ = nullptr;
    segb_ = nullptr;
    segf_ = nullptr;
    d_qrows_ = nullptr;
    d_qsegs_ = nullptr;
    d_ple_slots_ = nullptr;
    ple_work_ = nullptr;
    staged_ = false;
    top_valid_ = false;
    commit_pending_ = false;
    commit_deferred_ = 0;
    go_recorded_ = false;
    early_ = false;
    commit_epoch_ = 0;
    lz_pending_ = false;
    head_keep_set_ = 0;
    head_screened_ = false;
    head_from_ = 0;
    solo_rope_off_ = 0;
    ple_side_ = false;
    ple_dev_ = nullptr;
    ple_dev_tried_ = false;
    landed_glue_ = true;
    all_resident_ = false;
    ar_off_ = false;
    ar_forced_ = false;
    device_plan_ = false;
    released_.store(false);
    vhead_scratch_ = nullptr;
    head_from_d_ = nullptr;
    head_keep_d_ = nullptr;
    ple_bg_.stop = false;
    ple_bg_.has = false;
    ple_bg_.active = false;
    ple_bg_.ok = true;
    ple_bg_.done.store(true);
    ple_bg_.err.clear();
    wt_ = nullptr;
    g_ = nullptr;
    ss_ = nullptr;
    home_ss_ = nullptr;
    head_ = nullptr;
    device_ = -1;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    basalt::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    basalt::kernels::hc_fused_init();
    basalt::kernels::wait_abort_init();
    basalt::kernels::mid_chain_init();
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    home_ss_ = &ss;
    hits_ = hits;
    head_ = head;
    if (!g.dense() && ss.k > 0 && (int64_t) max_t * ss.k > basalt::kernels::kResidentPlanEntries)
        max_t = std::max(2, basalt::kernels::kResidentPlanEntries / (int) ss.k);   // a window's entries fit the device plan
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > basalt::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(basalt::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (!g.dense() && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (the model file's profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, a smaller draft vocabulary, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!basalt::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.active_expert_used() || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const basalt::kernels::QsaShapes s = shapes_of(g);
    cap_ = basalt::kernels::qsa_selection_width(basalt::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) basalt::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) basalt::kernels::NG_HIST * basalt::kernels::ple_hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD),
                                                g.dense() ? (uint64_t) g.n_ff : 0);   // a dense feed-forward's down projection reads its width

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * basalt::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((3 + T + nG) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(64, (void**) &h_pend_, (void**) &m_pend_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 16, (void**) &h_q_, (void**) &m_q_) &&
              mapped(T * 4 + 16, (void**) &h_qp_, (void**) &m_qp_) &&
              mapped(T * kTopIds * 4 + 16, (void**) &h_top_, (void**) &m_top_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_head_from_, (void**) &m_head_from_) &&
              mapped(64, (void**) &h_pprev_, (void**) &m_pprev_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.staged = &Verifier::raise_flag_b;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * basalt::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T + nG);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
        sh_xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); gab_ = b.take<float>(2 * T * HV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>((uint64_t) plan_i32_ + 16);
        staging_ = b.take<uint8_t>((uint64_t) kStagingHost * basalt::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        uint64_t nat_act = (N / 32) * 36, nat_scratch = basalt::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff);
        for (const auto& f : basalt::kernels::cpu::expert_layout().fmt) {   // the EXL3 types need more of both
            nat_act = std::max<uint64_t>(nat_act, basalt::kernels::native_expert_act_bytes(f));
            nat_scratch = std::max<uint64_t>(nat_scratch, basalt::kernels::native_expert_scratch_bytes(
                basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) (T * K)));
        }
        nat_xq_ = b.take<uint8_t>(T * nat_act);
        xh16_ = b.take<uint16_t>(T * N);
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            basalt::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff), nat_scratch));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_gate_ = b.take<float>(T * (uint64_t) g.ffn_width());
        sh_up_ = b.take<float>(T * (uint64_t) g.ffn_width()); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        if (head_ != nullptr && head_->vproxy() != nullptr) {
            vhead_scratch_ = b.take<uint8_t>(basalt::kernels::q6k_vhead_scratch_bytes());
            head_from_d_ = b.take<int32_t>(4);
        }
        if (head_ != nullptr && head_->planes()) {
            vhead_scratch_ = b.take<uint8_t>(basalt::kernels::q80p_vhead_scratch_bytes());
            head_keep_d_ = b.take<int32_t>(1);
        }
        hist_snap_ = b.take<float>(T * HS);
        ple_win_ = b.take<float>(2 * T * HC * N);
        ple_key_ = b.take<float>(T * HC * N); ple_val_ = b.take<float>(T * N);
        ple_q8_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N, (int) T));
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    arena_bytes_ = count.used;
    cudaMemset(arena_, 0, count.used);
    {   // two stamps a layer around the staged copies of a batch window (read between windows to measure the link under load)
        const size_t nst = (size_t) g.n_layers * 2;
        if (cudaMalloc((void**) &link_st_, nst * 8) != cudaSuccess) { link_st_ = nullptr; (void) cudaGetLastError(); }
        else cudaMemset(link_st_, 0, nst * 8);
    }
    prof_on_ = diagnostics().profile;
    if (prof_on_) decode_gaps().host_on = true;
    if (next_ == nullptr && exp_flag("host_ev", 0) != 0) decode_events().enable(4000);
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 8;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    sink_.staging_cap = kStagingHost;
    (void) TS;
    int cs_least = 0, cs_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&cs_least, &cs_greatest);
    const int cs_prio = main_high_ ? cs_greatest : 0;
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, cs_prio) != cudaSuccess ||
        cudaStreamCreateWithFlags(&sh_cs_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi2_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_sh2_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithPriority(&ring_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_join_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: side stream create failed";
            return false;
        }
        basalt::log::info("basalt verify", "side branches at stream priority %d", greatest);
    }
    if (cudaStreamCreateWithPriority(&cm_, cudaStreamNonBlocking, cs_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_commit_go_, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void**) &commit_ctl_, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess ||
        cudaMemset(commit_ctl_, 0, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess) {
        err = "verify: commit stream create failed";
        return false;
    }
    {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_ >= 0 ? device_ : 0);
        fin_blocks_ = sms;
        // Qwen4-35B-A3B's windows of five to eight rows take the mid chain on every card (bitwise the three kernels it
        // replaces there, and faster); Flash-Next's keep them at 160 SMs or more
        mid_max_t_ = sms < 160 || basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape
                         ? basalt::kernels::kMidChainMaxT : 4;
        gdn_in_place_ = basalt::core::exp_flag("gdn_in_place", 1) != 0;
        mid_rec_flags_ = basalt::core::exp_flag("mid_rec_flags", 0) != 0;
        df_early_dm_ = basalt::core::exp_flag("df_early_dm", 1) != 0;
        ple_async_ = basalt::core::exp_flag("ple_async", 1) != 0;
        // the mid chain's kernels for this stage's GDN projection types, loaded here: outside any capture, and only those
        for (int64_t l = lb_; l < le_; ++l) {
            if (is_qsa_layer(g, l)) continue;
            const LayerView v(wt, l);
            const WeightRef *wqkv = v.get("attn_qkv.weight"), *wg = v.get("attn_gate.weight"), *wout = v.get("ssm_out.weight");
            if (wqkv != nullptr && wg != nullptr && wout != nullptr && wqkv->native_data && wg->native_data && wout->native_data)
                basalt::kernels::mid_chain_ready((int) g.n_embd, wqkv->native_type, wg->native_type, wout->native_type);
        }
    }
    if (!basalt::kernels::gdn_commit_lazy_none(commit_ctl_) ||
        cudaStreamCreateWithPriority(&lz_s_, cudaStreamNonBlocking, cs_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: lazy commit stream create failed";
        return false;
    }
    *(volatile uint32_t*) h_pend_ = 0;
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_rg_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        bool qok = cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess;
        for (auto& q : qs_) qok = qok && cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, greatest) == cudaSuccess;
        for (auto& e : qev_) qok = qok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!qok) { err = "verify: QSA branch stream create failed"; return false; }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            ar_forced_ = diagnostics().zero_doorbell;
            all_resident_ = all_ok || ar_forced_;
        }
    }
    device_plan_ = false;
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  basalt::core::device_copy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    if (!dm_init(err)) return false;
    basalt::log::info("basalt verify", "window up to %d tokens, %.1f MiB of device buffers%s", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

}  // namespace basalt::core
