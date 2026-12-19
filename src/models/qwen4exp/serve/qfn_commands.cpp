// src/models/qwen4exp/serve/qfn_commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

namespace basalt::models::qwen4exp::serve {

int64_t QfnEngine::gpu_slots() const {
    int64_t n = xcache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<basalt::model::ModelSession::CardExperts> QfnEngine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<basalt::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    return out;
}

basalt::program::serve::LookupCounts QfnEngine::lookup_counts() {
    const basalt::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads()};
}

// a sampled expert's home as the start's tier report (report_expert_tiers) counts it: a card's cache, the peer tier, RAM, the file
bool QfnEngine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    basalt::core::ExpertMapTally& m = drive.d.map;
    if (!m.is_open()) m.open((int) g.n_layers, (int) g.n_expert);
    total = m.total();
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    homes.clear();
    for (const int32_t p : m.pairs()) {
        const int64_t l = p / g.n_expert, e = p % g.n_expert;
        bool on_gpu = (size_t) p < host_res.size() && host_res[(size_t) p] >= 0;
        for (const auto& st : stages) on_gpu = on_gpu || st->cache.slot_of(l, e) >= 0;
        bool on_peer = peer.valid() && peer.has(l, e);
        for (const auto& xpe : xpeers) on_peer = on_peer || (xpe->valid() && xpe->has(l, e));
        homes.push_back((uint8_t) (on_gpu ? basalt::core::ExpertHome::Vram : on_peer ? basalt::core::ExpertHome::Peer
                                   : arena || (ram_ok && src.has_resident(l, e)) ? basalt::core::ExpertHome::Ram
                                                                                 : basalt::core::ExpertHome::File));
    }
    m.take(routed);
    return true;
}


basalt::model::Result QfnEngine::probe_env(basalt::program::ProbeEnv& penv) {
    ba_join();
    penv.pool = &pool;
    penv.ram_blob = [this](int64_t l, int64_t e) { return srcp->resident_blob(l, e); };
    if (const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout(); lay.native) penv.fmt = lay.fmt;
    penv.peer_device = peer.valid() ? peer.device() : -1;
    penv.peer_path = basalt::models::qwen4exp::make_probe_peer_path();
    penv.n_layers = g.n_layers;
    penv.n_expert = g.n_expert;
    return {};
}

bool QfnEngine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore); WAKE registers it again while
    // all caches refill from the ranges already back.  A tier or a registration that cannot come back
    // fails WAKE: the server then starts the engine again.
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<basalt::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply);
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        basalt::log::info("basalt serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (down && verr.empty() && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            basalt::log::info("basalt serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            basalt::log::info("basalt serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!down && peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (!down) {
                if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
            } else {
                basalt::log::warn("basalt serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
            }
        }
    }
    if (!all_peers.empty() && !any_peer_fail) {
        basalt::log::info("basalt serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    slots_now = gpu_slots();
    if (verr.empty()) asleep_ = down;
    return verr.empty();
}

bool QfnEngine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, nullptr);
    slots_now = gpu_slots();
    return ok;
}

bool QfnEngine::vram_change(const basalt::model::VramChange& c, int64_t& slots_now, std::string& e, std::string& reply) {
    const bool ok = vram_command(c.reserve_mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(c.reserve_mib), e,
                                 false, &reply, &c);
    slots_now = gpu_slots();
    return ok;
}

void QfnEngine::teardown_k_workspaces() {
    ver.reset();
    if (n_stages > 1) {
        if (split_same) ver_same.reset();
        for (auto& st : stages) {
            const basalt::core::OnDevice on(st->dev);
            st->ver.reset();
            if (pipe_on) st->ver_b.reset();
        }
        if (pipe_on) ver_b.reset();
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        st->sp.reset();
    }
    sp.reset();
    for (auto& ps : pstages) {
        const basalt::core::OnDevice on(ps->dev);
        ps->sp.reset();
    }
    release_kept_own();
    batch_graphs_warm = false;
    std::string ignore_err;
    (void) cards_idle("EXPERT teardown", ignore_err);
}

bool QfnEngine::rebuild_k_workspaces(int64_t target_k, basalt::core::ModelGeometry::ExpertNorm target_norm, std::string& e) {
    using ExpertNorm = basalt::core::ModelGeometry::ExpertNorm;
    g.active_k = target_k;
    g.expert_norm = (target_k == g.trained_expert_used()) ? ExpertNorm::None : target_norm;
    ss.k = target_k;
    for (auto& st : stages) st->ss.k = target_k;
    for (auto& vec : bslot_ss)
        for (auto& u : vec)
            if (u) u->k = target_k;
    for (auto& rv : rviews) rv.k = target_k;
    for (auto& svs : sviews)
        for (auto& sv : svs) sv.k = target_k;

    // 1) Re-initialize prompt path(s) sized for target_k without shrinking the GPU expert cache.
    if (any_loan && !pf_parts.empty()) {
        int64_t chunk = chunk_full > 0 ? chunk_full : o.prefill_chunk;
        if (pf_parts[0].first >= 0) {
            pf_parts[0].first = loan_plan(xcache.slots(), chunk);
            pf_parts[0].first_now = pf_parts[0].first;
            o.prefill_chunk = chunk;
        }
        for (size_t i = 1; i < pf_parts.size(); ++i) {
            if (pf_parts[i].first >= 0) {
                pf_parts[i].first = (int32_t) std::max<int64_t>(0, pf_parts[i].cache->slots() - part_slots(pf_parts[i], o.prefill_chunk));
                pf_parts[i].first_now = pf_parts[i].first;
            }
        }
        lend_first = pf_parts[0].first;
        borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
        borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
    }
    err.clear();
    for (;;) {
        const int r = init_prompt_paths();
        if (r == 0) break;
        int64_t next = 0;
        for (const int64_t c : kStepChunks)
            if (c < o.prefill_chunk) { next = c; break; }
        if (r == 2 && next > 0) {
            for (auto& stp : stages) {
                const basalt::core::OnDevice on(stp->dev);
                stp->sp.reset();
                (void) cudaGetLastError();
            }
            sp.reset();
            (void) cudaGetLastError();
            o.prefill_chunk = next;
            if (any_loan && !pf_parts.empty()) {
                for (PfPart& p : pf_parts)
                    if (p.first >= 0) {
                        p.first = (int32_t) std::max<int64_t>(0, p.cache->slots() - part_slots(p, next));
                        p.first_now = p.first;
                    }
                lend_first = pf_parts[0].first;
                borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            }
            err.clear();
            continue;
        }
        e = err.empty() ? "prompt_path_reinit_failed" : err;
        err.clear();
        return false;
    }
    if (peer.valid() && o.peer_exclusive) sp.set_ring_peer(&peer);
    if (peer.valid()) {
        std::string pe;
        if (!sp.set_peer(&peer, pe)) basalt::log::warn("basalt serve", "EXPERT: %s", pe.c_str());
        split_peer_rows = sp.peer_routed_rows_max();
    }
    if (df_on) {
        sp.set_dflash2_taps(dflash2.taps(1), dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows, dflash2.config().targets);
    }
    if (split_ready && split_hand_rows > 0) {
        std::string he;
        if (!sp.reserve_hand_off(split_hand_rows, he)) basalt::log::warn("basalt serve", "EXPERT: prompt split hand-off off (%s)", he.c_str());
    }

    // 2) Re-initialize Verifier(s) sized strictly for target_k.
    vh.slot_off = xcache.slot_offsets();
    vh.n_slots = xcache.slots();
    if (n_stages > 1) {
        for (int st = 1; st < n_stages; ++st) {
            bool ok_s = false;
            if (split_same) {
                ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), e);
            } else {
                GpuStage& gs = *stages[(size_t) st - 1];
                const basalt::core::OnDevice on(gs.dev);
                basalt::core::VerifyHits vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                if (!fixed_experts(vs, gs.dev)) { e = "fixed_experts_stage_failed"; return false; }
                ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, basalt::models::qwen4exp::window_rows(o), e);
                if (ok_s && pipe_on && st == 1) {
                    ok_s = gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, basalt::models::qwen4exp::window_rows(o), e);
                }
            }
            if (!ok_s) return false;
        }
    }
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), e)) {
        return false;
    }
    if (df_on) ver.set_dflash2_taps(dflash2.taps(0), dflash2.tap_ld(), dflash2.config().targets);
    if (mtp_on && !mtp.bind(wt, multi_gpu ? &mtp_head : &native_head, ver.final_R_all(), e)) {
        return false;
    }
    if (pipe_on && !ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), e)) {
        return false;
    }
    if (o.batch > 0 && !turns) {
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            std::vector<basalt::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            basalt::core::Verifier& vk = k == 0 ? ver : stages[k - 1]->ver;
            const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (!vk.init_slots(ptrs, e)) return false;
        }
    }
    drive.d.plan = ver.plan_sink();
    for (int st = 0; st < n_stages && n_stages > 1; ++st) {
        split_drive.plan[st] = stage_ver(st).plan_sink();
        if (pipe_on) split_drive_b.plan[st] = stage_verb(st).plan_sink();
    }

    // 3) Re-capture solo & batch CUDA graphs for the new active_k.
    if (o.serve && stages.empty() && !ver.warm_graphs(e)) return false;
    warm_solo_graphs();
    warm_batch_graphs();
    if (!cards_idle("EXPERT rebuild", e)) return false;
    return true;
}

bool QfnEngine::expert_command(const basalt::model::ExpertChange& c, std::string& reply, std::string& e) {
    using ExpertNorm = basalt::core::ModelGeometry::ExpertNorm;
    const auto t0 = Clock::now();
    if (asleep_) {
        e = "asleep";
        return false;
    }
    if (expert_fatal_) {
        e = "expert_switch_failed_state";
        return false;
    }
    if (!reading_.empty()) {
        e = "busy";
        return false;
    }
    for (const PfPart& p : pf_parts) {
        if (!p.lent.empty()) {
            e = "busy";
            return false;
        }
    }
    const int64_t new_k = c.expert_count;
    if (!basalt::core::expert_count_allowed(new_k) || new_k > g.n_expert) {
        e = "unsupported_expert_count";
        return false;
    }
    ExpertNorm req_norm = ExpertNorm::None;
    if (c.expert_norm.empty()) {
        req_norm = (new_k == g.trained_expert_used()) ? ExpertNorm::None : ExpertNorm::TokenAlpha;
    } else if (c.expert_norm == "none") {
        req_norm = ExpertNorm::None;
    } else if (c.expert_norm == "token_alpha") {
        req_norm = ExpertNorm::TokenAlpha;
    } else {
        e = "unsupported_expert_norm";
        return false;
    }
    const ExpertNorm new_eff_norm = (new_k == g.trained_expert_used()) ? ExpertNorm::None : req_norm;
    const int64_t old_k = g.active_expert_used();
    const ExpertNorm old_eff_norm = g.use_token_alpha() ? ExpertNorm::TokenAlpha : ExpertNorm::None;
    if (mtp_on && (new_k != old_k || new_eff_norm != old_eff_norm)) {
        e = "expert_switch_unsupported_with_mtp";
        return false;
    }

    auto format_reply = [&](const char* status, int cache_cleared) -> std::string {
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        const int64_t slots_all = gpu_slots();
        int64_t mib_all = (int64_t) (xcache.bytes() >> 20);
        for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const char* norm_str = g.expert_norm == ExpertNorm::TokenAlpha ? "token_alpha" : "none";
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "EXPERT status=%s expert_count=%lld trained_expert_count=%lld expert_norm=%s "
                      "cache_cleared=%d expert_slots=%lld expert_cache_mib=%lld vram_free_mib=%lld "
                      "verify_buf_mib=%.1f elapsed_ms=%.1f\n",
                      status, (long long) g.active_expert_used(), (long long) g.trained_expert_used(),
                      norm_str, cache_cleared, (long long) slots_all, (long long) mib_all,
                      (long long) (free_b >> 20), (double) ver.arena_bytes() / 1048576.0, elapsed_ms);
        return std::string(buf);
    };

    if (new_k == old_k && new_eff_norm == old_eff_norm) {
        g.expert_norm = new_eff_norm;
        reply = format_reply("noop", 0);
        return true;
    }

    // Drain any in-flight GPU / adaptive / commit / background growth work before invalidating states and freeing workspaces.
    decode_grow_bg_drop("expert_switch");
    ba_join();
    basalt::prefill::Gemm::drain_ple_warms();
    solo_leave(e);
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    if (!apply_pending(true) || !xq_drain()) {
        e = "adaptive_swap_failed";
        return false;
    }
    if (!cards_idle("EXPERT", e)) return false;
    src.drain_advise();

    // Explicitly invalidate all device KV / GDN / PLE / drafter states (never reuse across different k/norm).
    const int nslots = std::max(o.batch, 1);
    for (int b = 0; b < nslots; ++b) {
        if (kv_floor > 0) {
            std::string ke;
            (void) kv_release(slot_state(b), kv_floor, ke, false, false);
        }
        if (!zero_slot(b, e)) {
            reply = format_reply("error", 1);
            return false;
        }
    }
    if (kv_floor > 0) {
        std::string ke;
        (void) cache_regrow(ke);
    }
    if (df_on) dflash2.reset_state();
    solo_cum_ = basalt::core::DraftCumAdapt(draft_table());
    solo_n_ = 0;
    solo_kept_ = 1;
    solo_dpos_ = -1;
    solo_early_ = false;
    bias_bound_ = -1;

    // Free old k-dependent workspaces & graphs FIRST to prevent VRAM fragmentation.
    teardown_k_workspaces();

    std::string rebuild_err;
    if (!rebuild_k_workspaces(new_k, new_eff_norm, rebuild_err)) {
        basalt::log::warn("basalt serve", "EXPERT switch %lld -> %lld failed (%s); attempting rollback",
                          (long long) old_k, (long long) new_k, rebuild_err.c_str());
        teardown_k_workspaces();
        (void) cudaGetLastError();
        std::string rb_err;
        if (!rebuild_k_workspaces(old_k, old_eff_norm, rb_err)) {
            expert_fatal_ = true;
            reply = format_reply("error", 1);
            e = rebuild_err + " (rollback_failed: " + rb_err + ")";
            return false;
        }
        reply = format_reply("error", 1);
        e = rebuild_err + " (rolled_back)";
        return false;
    }

    kv_ceiling_note();
    reply = format_reply("ok", 1);
    basalt::log::info("basalt serve", "EXPERT switched %lld (%s) -> %lld (%s) in %.1f ms (slots=%lld, verify_buf=%.1f MiB)",
                      (long long) old_k, old_eff_norm == ExpertNorm::TokenAlpha ? "token_alpha" : "none",
                      (long long) g.active_expert_used(),
                      g.expert_norm == ExpertNorm::TokenAlpha ? "token_alpha" : "none",
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                      (long long) gpu_slots(), (double) ver.arena_bytes() / 1048576.0);
    return true;
}

QfnEngine::~QfnEngine() {
    // P8-1 B-1/B-2: a background growth's worker stops and its region goes back first, through the one way out (a
    // Fatal preparation or a failed give-back retires the process instead)
    decode_grow_bg_drop("shutdown");
    grow_bg_.reset();
    basalt::prefill::Gemm::stop_ple_warms();   // P7-N2-4R-2A: no warm outlives the engine
    ba_join();
    {
        const basalt::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaDeviceSynchronize();
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (p2p_ev != nullptr) { cudaEventDestroy(p2p_ev); p2p_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (xq_pin != nullptr) { cudaFreeHost(xq_pin); xq_pin = nullptr; }
        if (pair_snap != nullptr) { cudaFree(pair_snap); pair_snap = nullptr; }
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    for (PfPart& p : pf_parts) {   // a read beside the decoding slots that ended with its own memory still held
        if (p.own == nullptr) continue;
        const basalt::core::OnDevice on(p.dev);
        (void) cudaDeviceSynchronize();
        cudaFree(p.own);
        p.own = nullptr;
        p.own_bytes = 0;
    }
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    if (d_hist != nullptr) {
        const basalt::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const basalt::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void QfnEngine::at_exit() {
    basalt::prefill::Gemm::stop_ple_warms();
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) basalt::log::info("basalt serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string QfnEngine::info_words() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    char line[1300];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld "
                  "expert_count=%lld trained_expert_count=%lld expert_norm=%s expert_switch=1 spec=%d "
                  "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  (long long) g.active_expert_used(), (long long) g.trained_expert_used(),
                  g.expert_norm == basalt::core::ModelGeometry::ExpertNorm::TokenAlpha ? "token_alpha" : "none",
                  o.spec, o.mtp_max_t,
                  o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : basalt::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_bytes() : 0)
                                             : basalt::kernels::cpu::expert_layout().total) >> 20));
    return std::string(line) + ram_words() + (decode_grow_enabled() ? "ram_mid_grow=1 " : "") +
           (decode_grow_spec_enabled() ? "ram_mid_grow_spec=1 " : "") +
           " " + basalt::prefill::Gemm::ple_warm_info();
}

// P7-N2-4R-2A: the prompt path's transient memory (warm_gate.hpp) as an INFO line the server keeps for /v1/status
void QfnEngine::pf_note() {
    std::printf("INFO %s\n", basalt::prefill::Gemm::ple_warm_info().c_str());
    std::fflush(stdout);
    basalt::prefill::Gemm::exit_if_ple_warm_fatal("serve");   // after the words (pf_warm_fatal) are out
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int QfnEngine::init() {
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    return init_slots();   // (it reads what the tiers and the windows set: the adaptive tier, the window width)
}

int run(Context& context) {
    QfnEngine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace basalt::models::qwen4exp::serve
