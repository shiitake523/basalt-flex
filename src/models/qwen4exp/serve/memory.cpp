// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/grow_diag.hpp"
#include "basalt/core/grow_caps.hpp"
#include <cstring>
#include <sstream>
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"
#include "regrow_refill.hpp"

#include "basalt/core/host_plan.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vram_evict.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include <chrono>

namespace basalt::models::qwen4exp::serve {

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t QfnEngine::loan_plan(int64_t live, int64_t& chunk) {
    PfPart& p = pf_parts[0];
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void QfnEngine::relend() {   // the prompt path's loan: the end of the slots left, its chunk as large as fits
    if (pf_parts.empty() || pf_parts[0].first < 0) return;
    PfPart& p = pf_parts[0];
    int64_t c = 0;
    p.first = loan_plan(xcache.slots(), c);
    o.prefill_chunk = c;
    p.first_now = -1;   // laid out again at the next loan
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
// P7-N2-3D: with `out` (a VRAM change, not SLEEP), `mode` picks where they go (vram_evict.hpp): RAM homes when the RAM,
// the commit charge and the DXGI allowance keep `margin_mib` after them, else (auto, ssd) nowhere - the experts are
// read from the model file like the SSD remainder: nothing is copied or written, their slots' bytes are the file's.
// The readings are taken after the deferred frees landed: a free in flight is neither free RAM nor a home.
void QfnEngine::vram_evict_readings(basalt::core::VramEvictInputs& in, int64_t margin_mib) {
    in.pinned = src.homes_pinned();
    in.ram_budget = basalt::platform::ram_budget(&in.ram_known, in.pinned);
    in.homes_reserve = src.homes_reserve();
    in.commit_known = basalt::platform::commit_charge(in.commit_avail, in.commit_limit);
    if (in.pinned) {
        std::string why;
        in.dxgi_known = basalt::core::host_pin_budget(in.dxgi_allowance, why);
    }
    in.margin = margin_mib > 0 ? (uint64_t) margin_mib << 20 : 0;
    in.file_ok = src.file_mapped();
}

bool QfnEngine::home_given_up(int64_t live, std::string& e, basalt::core::VramEvict mode, int64_t margin_mib,
                              VramEvictOut* out) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    std::vector<uint8_t*> dst;
    if (out != nullptr) {
        VramEvictOut& ev = *out;
        uint64_t need = 0, need_leaving = 0;
        for (size_t k = 0; k < give.size(); ++k) {
            const uint64_t b = (uint64_t) basalt::kernels::cpu::expert_layout().blob_bytes(give[k].first);
            need += b;
            if (slots[k] >= live) need_leaving += b;   // its slot goes; the others stay, in the prompt loan's range
        }
        ev.experts = (int64_t) give.size();
        ev.bytes = need;
        const auto tw = Clock::now();
        src.wait_free_idle();
        ev.retried_stranded = src.retry_stranded();
        ev.wait_free_ms = std::chrono::duration<double, std::milli>(Clock::now() - tw).count();
        ev.pending_free = src.pending_free_bytes();
        basalt::core::VramEvictInputs in;
        vram_evict_readings(in, margin_mib);
        in.need = need;
        in.need_leaving = need_leaving;
        ev.ram_budget = in.ram_known ? in.ram_budget : 0;
        ev.commit_avail = in.commit_known ? in.commit_avail : 0;
        ev.dxgi_allowance = in.dxgi_known ? in.dxgi_allowance : 0;
        const basalt::core::VramEvictChoice c = basalt::core::choose_vram_evict(mode, in);
        ev.reason = c.reason;
        const long long need_mib = (long long) ((need + (1u << 20) - 1) >> 20);
        if (c.refuse) {
            if (c.reason == "no_file") e = "the experts the cache gives back have no RAM copy and the model file is not mapped";
            else if (c.reason == "ram")
                e = "the experts the cache gives back need " + std::to_string(need_mib) + " MiB of RAM, and " +
                    std::to_string((long long) (in.ram_budget >> 20)) + " MiB are free above the RAM floor (" +
                    std::to_string((long long) ((in.homes_reserve + in.margin) >> 20)) + " MiB kept)";
            else if (c.reason == "commit")
                e = "the experts the cache gives back need " + std::to_string(need_mib) + " MiB of commit charge, and " +
                    std::to_string((long long) (in.commit_avail >> 20)) + " MiB are left (" +
                    std::to_string((long long) ((basalt::core::vram_commit_floor(in.commit_limit) + in.margin) >> 20)) +
                    " MiB kept)";
            else if (c.reason == "dxgi")
                e = "the experts the cache gives back need " + std::to_string(need_mib) + " MiB of the DXGI allowance, and " +
                    std::to_string((long long) (in.dxgi_allowance >> 20)) + " MiB are left";
            else   // ram_unknown, commit_unknown, dxgi_unknown: no RAM home on a guess (P7-N2-4)
                e = "the experts the cache gives back need " + std::to_string(need_mib) + " MiB of RAM homes, and the " +
                    c.reason.substr(0, c.reason.find('_')) + " reading could not be taken";
            return false;
        }
        if (!c.to_ram) {
            ev.to = "ssd";
            basalt::log::info("basalt serve", "VRAM: %zu experts (%lld MiB) given up to the model file, no RAM copy "
                              "(evict=%s, %s)", give.size(), need_mib, basalt::core::vram_evict_name(mode),
                              c.reason.c_str());
            return true;
        }
        if (c.leaving_only) {   // lean: homes for the experts whose slot goes; the loan's are read from the file
            std::vector<std::pair<int32_t, int32_t>> g2;
            std::vector<int32_t> s2;
            for (size_t k = 0; k < give.size(); ++k)
                if (slots[k] >= live) {
                    g2.push_back(give[k]);
                    s2.push_back(slots[k]);
                }
            basalt::log::info("basalt serve", "VRAM: RAM homes for the %zu experts leaving the GPU (%.0f MiB); the %zu of "
                              "the prompt loan are read from the model file (evict=%s, %s)", g2.size(),
                              (double) need_leaving / 1048576.0, give.size() - g2.size(),
                              basalt::core::vram_evict_name(mode), c.reason.c_str());
            give.swap(g2);
            slots.swap(s2);
            ev.leaving_experts = (int64_t) give.size();
            ev.leaving_bytes = need_leaving;
            if (give.empty()) {
                ev.to = "lean";
                return true;
            }
        }
        if (!src.homes_take(give, e, dst)) {
            if (mode == basalt::core::VramEvict::Auto && in.file_ok) {   // the RAM moved between the reading and now
                basalt::log::info("basalt serve", "VRAM: no RAM homes (%s): %zu experts given up to the model file",
                                  e.c_str(), give.size());
                e.clear();
                ev.to = "ssd";
                ev.reason = "ram";
                return true;
            }
            return false;
        }
        ev.to = c.leaving_only ? "lean" : "ram";
    } else if (!src.homes_take(give, e, dst)) {
        return false;
    }
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(give[k].first);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            (void) cudaDeviceSynchronize();   // queued copies stop writing before their regions are freed
            (void) cudaGetLastError();
            src.homes_abort();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        src.homes_abort();
        return false;
    }
    src.homes_commit();
    basalt::log::info("basalt serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool QfnEngine::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply,
                             const basalt::model::VramChange* change) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a peer card (gpu-mode peer)"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    decode_grow_bg_drop("vram_priority");   // P8-1 B-2: a VRAM change goes first; the preparation is given back
    // the same drain as a RAM change (ram_command): nothing reads the places or the slots while they change
    ba_join();
    basalt::prefill::Gemm::drain_ple_warms();   // P7-N2-4R-2A: no warm holds memory while the cache changes
    if (!ver.wait_commit(e)) return false;
    if (!apply_pending(true) || !xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    src.drain_advise();
    // P7-N2-3D: where the given-up experts go.  SLEEP keeps the official RAM homes (WAKE refills from them).
    // P7-N2-4: `VRAM homes` resizes nothing and hands every VRAM home back (as a growth that asks ssd does).
    const bool homes_only = !for_sleep && change != nullptr && change->homes_only;
    if (homes_only && !src.file_mapped()) {
        e = "VRAM homes: the model file is not mapped (the RAM homes are the only copy of their experts)";
        return false;
    }
    const basalt::core::VramEvict evict = for_sleep ? basalt::core::VramEvict::Ram
                                          : homes_only ? basalt::core::VramEvict::Ssd
                                          : change != nullptr ? change->evict : basalt::core::VramEvict::Auto;
    const int64_t margin_mib = change != nullptr && change->margin_mib >= 0 ? change->margin_mib
                               : evict == basalt::core::VramEvict::Auto ? kVramEvictMarginMib : 0;
    VramEvictOut ev;
    int64_t refill_file = 0;
    uint64_t refill_file_bytes = 0;
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    auto homes_after = [&](int64_t live, bool growth) {
        // the slots hold the experts again: every expert in a slot below the loan has its RAM home freed (the
        // copy is the slots' now: those given up, those the loan range kept, and those the adaptive tier moved
        // back).  The loan's own slots keep theirs: a prompt overwrites them and reads those experts from RAM.
        // P7-N2-3D: not when the growth asks lean or ssd, or auto finds the RAM, the commit charge or the DXGI
        // allowance under the margin: the loan's homes go too and its experts are read from the model file when a
        // prompt overwrites their slots (as after a lean or ssd shrink).  Otherwise every ram or lean shrink and
        // growth would leave the homes of the experts that came back into the loan's range (most of the cache)
        // held for good - measured: 4.4 GiB after one ram cycle, 7.3 GiB after eight ram and lean cycles.  Then the
        // homes of the experts no slot holds go too (8.8 GiB measured, the DXGI allowance down to 0.7 GiB): every VRAM
        // home is released and the experts are read from the model file.
        if (!src.complement_ready()) return;
        const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
        bool keep_loan = true;
        if (!for_sleep && src.file_mapped() && evict != basalt::core::VramEvict::Ram) {
            if (evict == basalt::core::VramEvict::Auto) {
                basalt::core::VramEvictInputs in;
                vram_evict_readings(in, margin_mib);
                keep_loan = basalt::core::vram_evict_short_of(in, 0).empty();
            } else {
                keep_loan = false;
            }
        }
        if (!growth && keep_loan) return;   // the official rule frees homes at a growth only
        const int64_t release_below = keep_loan ? loan_from : INT64_MAX;
        size_t released = 0;
        if (keep_loan) {
            for (size_t j = 0; j < host_res.size(); ++j)
                if (host_res[j] >= 0 && host_res[j] < release_below &&
                    src.home_release((int64_t) j / g.n_expert, (int64_t) j % g.n_expert))
                    ++released;
        } else {
            // every VRAM home goes, the experts held on no GPU too (the prompts' loans moved them out of the slots):
            // they would otherwise stay a RAM tier outside the budget, that the RAM command cannot give back
            released = src.homes_release_vram();
        }
        const uint64_t freed = src.homes_reclaim() + src.homes_compact();
        ev.loan_homes = keep_loan ? "kept" : "released";
        ev.homes_released = (int64_t) released;
        ev.homes_freed = freed;
        basalt::log::info("basalt serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB held; the prompt "
                          "loan's (slots from %lld) %s", released, (double) freed / 1048576.0,
                          (double) src.homes_bytes() / 1048576.0, (long long) std::min<int64_t>(loan_from, live),
                          keep_loan ? "kept" : "released too, and every other VRAM home (read from the model file)");
    };
    std::string note;
    if (homes_only) {   // the cache keeps its size whatever the free VRAM is: only the homes go
        homes_after(xcache.slots(), false);
        note = " (homes only)";
    } else if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots);
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e, evict, margin_mib, for_sleep ? nullptr : &ev)) {
            e = "VRAM: " + e + " (nothing changed)";
            return false;
        }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        res_upload();
        if (!shrunk) return false;
    } else if (mapped < xcache.full_bytes() || regrow_refill_due(vram_evicted, xcache.slots())) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; int32_t layer, ex; bool file; };
        std::vector<Fill> fills;
        std::vector<char> queued(host_res.size(), 0);
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / g.n_expert;
            int64_t pick = i;
            if (queued[(size_t) i] || host_res[(size_t) i] >= 0) {   // back already (the adaptive tier): the layer's most-routed miss
                pick = -1;
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const size_t j = (size_t) (layer * g.n_expert + ex);
                    if (queued[j] || host_res[j] >= 0 || (src.complement_ready() && !src.has_resident(layer, ex))) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                return false;
            }
            // an expert given up to the model file (P7-N2-3D) comes back from it: read ahead below
            const bool file = src.complement_ready() && !src.has_resident(layer, pick % g.n_expert);
            fills.push_back({slot, b, (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer),
                             (int32_t) layer, (int32_t) (pick % g.n_expert), file});
            queued[(size_t) pick] = 1;
        }
        {
            std::vector<std::pair<int32_t, int32_t>> ahead;
            for (const Fill& f : fills)
                if (f.file) {
                    ahead.emplace_back(f.layer, f.ex);
                    ++refill_file;
                    refill_file_bytes += (uint64_t) f.bytes;
                }
            if (!ahead.empty()) (void) srcp->advise_pairs(ahead.data(), (int64_t) ahead.size());
        }
        // after a SLEEP the RAM copy is registered again in address order (WAKE): the copies follow it
        const bool repinning = src.complement_unpinned();
        if (repinning)
            std::sort(fills.begin(), fills.end(),
                      [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
        auto drain_failure = [&] {
            std::string drain;
            if (!xcache.sync_queued(drain)) e += "; " + drain;
            return false;
        };
        for (const Fill& f : fills) {
            if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) {
                e = "VRAM: the RAM copy could not be registered again";
                return drain_failure();
            }
            if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) {
                e = "VRAM: refilling the cache failed: " + ferr;
                return drain_failure();
            }
        }
        if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; return false; }
        for (const Fill& f : fills) {
            host_res[(size_t) f.layer * g.n_expert + f.ex] = f.slot;
            xcache.restore(f.layer, f.ex, f.slot);
        }
        vram_evicted.swap(keep_out);
        res_upload();
        relend();
        homes_after(live, true);
    } else {
        homes_after(xcache.slots(), false);   // no resize: only a release the growth rule would make (lean, ssd, short)
    }
    relend();
    basalt::core::gpu_mem_info(&free_b, &total_b);
    basalt::log::info("basalt serve", "VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    const double vram_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    char line[1200];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld evict_mode=%s evict_margin_mib=%lld evict=%s evict_reason=%s evict_experts=%lld "
                  "evict_mib=%lld evict_ram_budget_mib=%lld evict_commit_avail_mib=%lld evict_dxgi_allowance_mib=%lld "
                  "evict_wait_free_ms=%.1f evict_retried_stranded=%lld evict_homed_experts=%lld evict_homed_mib=%lld "
                  "refill_file_experts=%lld refill_file_mib=%lld loan_homes=%s homes_released=%lld homes_freed_mib=%lld "
                  "homes_only=%d vram_ms=%.1f", reserve, (long long) gpu_slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20),
                  basalt::core::vram_evict_name(evict), (long long) margin_mib, ev.to.c_str(), ev.reason.c_str(),
                  (long long) ev.experts, (long long) ((ev.bytes + (1u << 20) - 1) >> 20),
                  (long long) (ev.ram_budget >> 20), (long long) (ev.commit_avail >> 20),
                  (long long) (ev.dxgi_allowance >> 20), ev.wait_free_ms, (long long) ev.retried_stranded,
                  (long long) (ev.to == "ram" ? ev.experts : ev.to == "lean" ? ev.leaving_experts : 0),
                  (long long) ((ev.to == "ram" ? ev.bytes : ev.to == "lean" ? ev.leaving_bytes : 0) >> 20),
                  (long long) refill_file, (long long) (refill_file_bytes >> 20), ev.loan_homes.c_str(),
                  (long long) ev.homes_released, (long long) (ev.homes_freed >> 20), homes_only ? 1 : 0, vram_ms);
    // P7-N2-4: the RAM tier's figures after the change too (ram_vram_home_mib, pending, stranded, DXGI), so the
    // server's status is fresh after a VRAM change as after a RAM one
    std::string out = line;
    if (srcp == &src && src.complement_ready()) {
        std::string words = ram_words();
        while (!words.empty() && words.back() == ' ') words.pop_back();
        out += " " + words;
    }
    out += "\n";
    if (reply != nullptr) *reply = out;
    else std::fputs(out.c_str(), stdout);
    // P7-N2-4R-2A: the warms leave the new reserve (and the margin) free
    basalt::prefill::Gemm::set_ple_warm_reserve(o.vram_reserve_mib, reserve);
    if (!for_sleep && !homes_only) vram_reserve_now_ = reserve;
    if (xcache.slots() != before && (solo_rule_on_ || solo_df_rule_on_)) {
        for (int k = 0; k <= basalt::core::kDraftRuleMax + 1; ++k) {
            solo_rule_.n[k] = 0.0;
            solo_rule_.warm[k] = 0;
        }
    }
    pf_note();
    return true;
}

// an expert any card holds (the primary cache, a later stage's, a peer card's): the RAM tier skips it
bool QfnEngine::expert_on_gpu(int32_t l, int32_t ex) const {
    const size_t idx = (size_t) l * (size_t) g.n_expert + (size_t) ex;
    if (idx < host_res.size() && host_res[idx] >= 0) return true;
    for (const auto& st : stages)
        if (st->cache.slot_of(l, ex) >= 0) return true;
    if (peer.valid() && peer.has(l, ex)) return true;
    for (const auto& xpe : xpeers)
        if (xpe->valid() && xpe->has(l, ex)) return true;
    return false;
}

// The RAM tier's figures (INFO and the RAM reply share them): fixed / dynamic / stranded, and this process's own DXGI
// non-local budget and usage, read now.
std::string QfnEngine::ram_words() {
    const bool on = srcp == &src && src.complement_ready() && src.ram_elastic() && !g.dense();
    basalt::core::FileExpertSource::RamStats st;
    if (srcp == &src && src.complement_ready())
        st = src.ram_stats([this](int32_t l, int32_t e) { return expert_on_gpu(l, e); });
    uint64_t budget = 0, usage = 0, allowance = 0;
    const bool dxgi = on && basalt::core::host_nonlocal_memory(budget, usage);
    std::string why;
    const bool allow = on && basalt::core::host_pin_budget(allowance, why);
    char line[1400];
    std::snprintf(line, sizeof line,
                  "ram_elastic=%d ram_mid=%d ram_resident_mib=%lld ram_fixed_mib=%lld ram_dynamic_mib=%lld ram_vram_home_mib=%lld "
                  "ram_stranded_mib=%lld ram_stranded_regions=%lld ram_physical_mib=%lld ram_min_mib=%lld "
                  "ram_max_mib=%lld ram_pinned_mib=%lld ram_ssd_mib=%lld ram_ssd_experts=%lld ram_regions=%lld "
                  "ram_changes=%lld ram_step_mib=%lld dxgi_known=%d dxgi_budget_mib=%lld dxgi_usage_mib=%lld "
                  "dxgi_allowance_mib=%lld ram_pending_free_mib=%lld ram_async_frees=%lld ram_async_free_max_ms=%.1f "
                  "ram_deferred_free=%d vram_evict=%d ram_free_queued=%lld ram_free_done=%lld ram_free_failed=%lld "
                  "ram_free_seq=%lld ",
                  on ? 1 : 0, on ? 1 : 0, (long long) (st.resident_bytes >> 20), (long long) (st.fixed_bytes >> 20),
                  (long long) (st.dynamic_bytes >> 20), (long long) (st.vram_home_bytes >> 20),
                  (long long) (st.stranded_bytes >> 20), (long long) st.stranded_regions,
                  (long long) (st.physical_bytes >> 20),
                  (long long) ((st.resident_bytes - st.dynamic_bytes) >> 20), (long long) (st.max_bytes >> 20),
                  (long long) (st.pinned_bytes >> 20), (long long) (st.ssd_bytes >> 20), (long long) st.ssd_experts,
                  (long long) st.regions, (long long) st.changes, (long long) o.ram_elastic_region_mib, dxgi ? 1 : 0,
                  (long long) (budget >> 20), (long long) (usage >> 20), (long long) (allow ? (allowance >> 20) : -1),
                  (long long) (st.pending_free_bytes >> 20), (long long) st.async_frees, st.async_free_max_ms,
                  src.ram_deferred_free() ? 1 : 0, on && xcache.segmented() ? 1 : 0, (long long) st.free_queued,
                  (long long) st.free_done, (long long) st.free_failed, (long long) st.free_seq);
    return std::string(line) + "ram_cache_reclaim=" +
        (on && src.file_mapped() && basalt::platform::mapped_reclaim_supported() ? "1 " : "0 ") +
        (grow_bg_ ? grow_bg_->words() : std::string());
}

// P8-1: the end of the deferred frees, told to the server without waiting for a command.  The free worker never
// writes: the main thread asks here between windows and between requests.  Nothing is said while the worker's finished
// count has not moved, nor while more is in flight and no free failed (the line comes when the last one ends); both
// are told from the worker's counters alone, so the RAM tier (its walk of every layer and expert) is read only for a
// line (free_note_look).  The line carries the worker's counts and the reading's number (ram_free_seq), so the server
// keeps the later of this reading and a reply read before it, and the RAM tier's free figures read now (a failed free
// shows as stranded).
std::string QfnEngine::ram_free_note(bool& waiting) {
    waiting = false;
    if (srcp != &src || !src.complement_ready()) return {};
    const basalt::core::FreeProgress p = src.free_progress();
    waiting = p.pending > 0;
    const auto t0 = std::chrono::steady_clock::now();
    basalt::core::FileExpertSource::RamStats st;
    if (!basalt::core::free_note_look(
            p, free_note_, [&] { return src.ram_stats([this](int32_t l, int32_t e) { return expert_on_gpu(l, e); }); },
            st))
        return {};
    waiting = st.pending_free_bytes > 0;
    const auto t1 = std::chrono::steady_clock::now();
    char line[800];
    std::snprintf(line, sizeof line,
                  "RAM_FREE pid=%lld ram_free_queued=%lld ram_free_done=%lld ram_free_failed=%lld ram_free_seq=%lld "
                  "ram_pending_free_mib=%lld ram_physical_mib=%lld ram_stranded_mib=%lld ram_stranded_regions=%lld "
                  "ram_async_frees=%lld ram_async_free_max_ms=%.1f free_last_queued_ns=%llu free_last_done_ns=%llu "
                  "note_ns=%llu note_us=%.1f",
                  (long long) basalt::platform::process_id(), (long long) st.free_queued, (long long) st.free_done,
                  (long long) st.free_failed, (long long) st.free_seq, (long long) (st.pending_free_bytes >> 20),
                  (long long) (st.physical_bytes >> 20), (long long) (st.stranded_bytes >> 20),
                  (long long) st.stranded_regions, (long long) st.async_frees, st.async_free_max_ms,
                  (unsigned long long) st.free_last_queued_ns, (unsigned long long) st.free_last_done_ns,
                  (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
                      t1.time_since_epoch()).count(),
                  std::chrono::duration<double, std::micro>(t1 - t0).count());
    return line;
}

bool QfnEngine::decode_grow_enabled() const {
    return basalt::core::exp_flag("ram_mid_grow", 0) == 1 && o.serve && o.explicit_spec_zero &&
           no_spec && o.spec == 1 && !o.suffix_draft && !df_on && !mtp_on && !batch_spec &&
           o.batch == 1 && o.gpus.cards.size() == 1 && !multi_gpu && !pipe_on && !peer.valid() &&
           xpeers.empty() && srcp == &src && src.ram_elastic() && src.complement_ready() &&
           !g.dense() && !grow_fault_.latched.load();
}

basalt::core::GrowSpecCaps QfnEngine::decode_grow_spec_caps() const {
    basalt::core::GrowSpecCaps c;   // the rule itself: include/basalt/core/grow_caps.hpp (CPU tests read it too)
    c.mid_grow = basalt::core::exp_flag("ram_mid_grow", 0);
    c.mid_grow_spec = basalt::core::exp_flag("ram_mid_grow_spec", 0);
    c.grow_bg = basalt::core::exp_flag("ram_grow_bg", 0);
    c.serve = o.serve;
    c.dflash2 = df_on;
    c.mtp = mtp_on;
    c.suffix = o.suffix_draft != 0;
    c.batch = o.batch;
    c.spec = o.spec;
    c.cards = o.gpus.cards.size();
    c.multi_gpu = multi_gpu;
    c.pipeline = pipe_on;
    c.peer = peer.valid();
    c.xpeers = !xpeers.empty();
    c.own_source = srcp == &src;
    c.elastic = c.own_source && src.ram_elastic();
    c.complement = c.own_source && src.complement_ready();
    c.dense = g.dense();
    c.fault = grow_fault_.latched.load();
    return c;
}

// P8-1 D-1: a round's end with DFlash2 drafts held is a growth boundary only when this round's drafts were read back on
// its solo window (spec_taken_), the verifier's commit landed (its own stream) and the window's stream is idle without
// an error.  A commit or stream error retires the process (the boundary cannot prove the device is quiet).
bool QfnEngine::decode_grow_settled() {
    // P8-1 D-2 diagnostics (--exp ram_grow_diag=1 only): which check decided, as it decided (nothing re-run)
    const bool diag = basalt::core::exp_flag("ram_grow_diag", 0) == 1;
    const auto said = [&](const char* why, int commit, int query, bool r) {
        if (diag)
            basalt::log::raw("RAM_GROW_SETTLE why=%s taken=%d commit=%d query=%d settled=%d\n", why, spec_taken_ ? 1 : 0,
                             commit, query, r ? 1 : 0);
        return r;
    };
    if (!decode_grow_spec_enabled()) return said("not_spec", -1, -1, false);
    if (!spec_taken_) return said("not_taken", -1, -1, false);
    if (!reading_.empty()) return said("reading", -1, -1, false);
    if (ov_active) return said("ov_active", -1, -1, false);
    if (adapt_failed_) return said("adapt_failed", -1, -1, false);
    for (const auto& p : pf_parts) if (!p.lent.empty()) return said("lent", -1, -1, false);
    std::string why;
    if (!commit_settle(why) || !ver.wait_commit(why)) {
        basalt::log::error("basalt serve", "RAM grow fault: spec commit: %s", why.c_str());
        std::fprintf(stderr, "RAM_GROW_FAULT stage=spec_commit code=0\n");
        std::fflush(stderr);
        grow_fault_.retire();
    }
    const cudaError_t q = cudaStreamQuery(ver.stream());
    if (q == cudaErrorNotReady) return said("not_ready", 1, (int) q, false);
    grow_fault_.require(q == cudaSuccess, "spec_stream", (int) q);
    return said("ok", 1, 0, true);
}

bool QfnEngine::decode_grow(uint64_t width, const basalt::core::GrowCommit& commit, std::string& reply) try {
    using basalt::core::grow_time_ns;
    using Source = basalt::core::FileExpertSource;
    using Step = Source::GrowStep;
    const auto fault = [&](const char* what) {
        basalt::log::error("basalt serve", "RAM grow fault: %s", what);
        grow_fault_.retire();
    };
    reply = "reason=not_ready";
    if (width % (1ull << 20) || !basalt::core::grow_width_ok(width >> 20)) {
        reply = "reason=width";
        return false;
    }
    if (!decode_grow_enabled() || !reading_.empty() || ov_active || adapt_failed_) return false;
    for (const auto& p : pf_parts) if (!p.lent.empty()) return false;
    std::string why;
    Step step;
    step.cap = width;
    const uint64_t reserve_bytes = basalt::core::grow_reserve_bytes(width);
    basalt::core::GrowSample samples[4];
    int64_t publish_fresh_at = 0;
    auto observe = [&](basalt::core::GrowSample& snap, Step::Phase phase) {
        size_t free = 0, total = 0;
        snap.nvml_at = grow_time_ns();
        if (!basalt::core::nvml_device_memory(free, total) || free > total) return false;
        snap.nvml = free;
        snap.ram_at = grow_time_ns();
        basalt::platform::HostMemory host;
        if (!basalt::platform::host_available_memory(host)) return false;
        snap.ram = host.available;
        const uint64_t reserve = basalt::platform::ram_reserve();
        const uint64_t charge = phase == Step::Allocate ? reserve_bytes : 0;
        if (host.pinnable < reserve || host.pinnable - reserve < charge ||
            host.pinnable - reserve - charge < src.homes_reserve()) return false;
        snap.commit_at = grow_time_ns();
        if (!basalt::platform::commit_charge(snap.commit, snap.limit)) return false;
        snap.dxgi_at = grow_time_ns();
        uint64_t budget = 0, usage = 0;
        if (!basalt::core::host_nonlocal_memory(budget, usage) || usage > budget ||
            !basalt::core::host_pin_budget(snap.dxgi, why)) return false;
        snap.dxgi = std::min(snap.dxgi, budget - usage);
        const bool guard = basalt::platform::ram_guard_level() == basalt::platform::RamLevel::Ok;
        snap.decided_at = grow_time_ns();
        return guard && snap.allows(snap.decided_at, phase == Step::Allocate, phase == Step::Publish, width);
    };
    // An admission sample is separate from the pre-allocation sample after the drain.
    if (!observe(samples[3], Step::Allocate)) {
        reply = "reason=admission_budget";
        return false;
    }
    const auto admitted = grow_time_ns();
    const auto start = grow_time_ns();
    if (drive.d.pool) drive.d.pool->idle_stop();
    ba_join();
    basalt::prefill::Gemm::drain_ple_warms();
    const auto joined = grow_time_ns();
    if (!commit_settle(why) || !ver.wait_commit(why)) fault("commit");
    const auto settled = grow_time_ns();
    if (!apply_pending(true)) fault("pending");
    const auto applied = grow_time_ns();
    if (!xq_drain() || ba_job || adapt_failed_ || !pending.empty() || !pending_spare.empty() ||
        xq_stage || xq_unsettled || !xq.empty() || xq_error != cudaSuccess) fault("adaptive");
    const auto drained = grow_time_ns();
    for (const auto& st : stages) if (st->adapt_live) fault("stage_live");
    const auto sync = cudaDeviceSynchronize();
    grow_fault_.require(sync == cudaSuccess, "cudaDeviceSynchronize", (int) sync);
    const auto synced = grow_time_ns();
    src.drain_advise();
    src.wait_free_idle();
    const auto idle = grow_time_ns();
    if (!src.check_places(why)) fault("before_places");
    const auto gpu = [this](int32_t l, int32_t e) { return expert_on_gpu(l, e); };
    const auto before = src.ram_stats(gpu);
    if (before.pending_free_bytes || before.stranded_bytes || before.ssd_bytes < step.cap) return false;
    step.admit = [&](Step::Phase phase) { return observe(samples[phase], phase); };
    step.commit = [&](const std::function<void()>& publish) {
        bool live = false;
        return commit([&] {
            publish_fresh_at = grow_time_ns();
            if (!samples[Step::Publish].fresh(publish_fresh_at)) return;
            publish();
            live = true;
        }) && live;
    };
    const bool ok = src.grow_one(drive.d.usage.empty() ? nullptr : &drive.d.usage,
                                 prof_rank.empty() ? nullptr : &prof_rank, gpu, step, why);
    if (step.fatal) fault(why.c_str());
    const auto after = src.ram_stats(gpu);
    if (after.pending_free_bytes || after.stranded_bytes || after.fixed_bytes != before.fixed_bytes ||
        after.vram_home_bytes != before.vram_home_bytes || after.resident_bytes != before.resident_bytes + step.added ||
        after.dynamic_bytes != before.dynamic_bytes + step.added ||
        after.ssd_bytes + step.added != before.ssd_bytes || after.pinned_bytes != before.pinned_bytes + step.added ||
        after.physical_bytes != before.physical_bytes + (ok ? step.allocated : 0) ||
        after.ssd_experts + (int64_t) step.count != before.ssd_experts ||
        after.regions != before.regions + (ok ? 1 : 0) || ok != (step.added != 0) ||
        (ok && src.places_generation() != step.gen + 1)) fault("after_stats");
    std::string check;
    grow_fault_.require(src.check_places(check), "after_places");
    const auto checked = grow_time_ns();
    if (ok) {
        basalt::platform::watch_resident_ram(true, after.resident_bytes);
        report_expert_tiers();
    }
    // Diagnostics only (--exp ram_grow_diag=1): the placed bytes against the file and the experts' list, after the
    // post check and timed apart (diag_ns); never in a performance run.
    std::string diag;
    int64_t diag_ns = 0;
    if (ok && basalt::core::exp_flag("ram_grow_diag", 0) == 1) {
        const auto d0 = grow_time_ns();
        grow_diag_published(step, diag);
        diag_ns = grow_time_ns() - d0;
    }
    std::ostringstream out;
    out << "reason=" << (ok ? "ok" : why) << " width_mib=" << (width >> 20)
        << " reserve_mib=" << (reserve_bytes >> 20) << " publish_fresh_at=" << publish_fresh_at
        << " diag=" << (diag.empty() ? 0 : 1) << " diag_ns=" << diag_ns
        << " before_resident=" << before.resident_bytes << " resident=" << after.resident_bytes
        << " before_dynamic=" << before.dynamic_bytes << " dynamic=" << after.dynamic_bytes
        << " before_physical=" << before.physical_bytes << " physical=" << after.physical_bytes
        << " fixed=" << before.fixed_bytes << " added_bytes=" << step.added << " alloc_bytes=" << step.allocated
        << " loaded_experts=" << step.count << " read_bytes=" << step.read << " buffered=" << step.buffered
        << " before_gen=" << step.gen << " places_gen=" << src.places_generation()
        << " before_pinned=" << before.pinned_bytes << " pinned=" << after.pinned_bytes
        << " before_regions=" << before.regions << " regions=" << after.regions << " vram_home=" << after.vram_home_bytes
        << " stranded=" << after.stranded_bytes << " pending_free=" << after.pending_free_bytes
        << " ssd_experts=" << after.ssd_experts << " file_reads=" << src.file_reads()
        << " admission_ns=" << admitted << " join_ns=" << joined - start << " commit_ns=" << settled - joined
        << " pending_ns=" << applied - settled
        << " xq_ns=" << drained - applied << " device_ns=" << synced - drained << " drain_ns=" << idle - synced
        << " sync_ns=" << idle - start << " plan_ns=" << step.plan_ns << " alloc_ns=" << step.alloc_ns
        << " read_ns=" << step.read_ns << " register_ns=" << step.register_ns << " alias_ns=" << step.alias_ns
        << " validate_ns=" << step.validate_ns << " publish_ns=" << step.publish_ns
        << " published_ns=" << step.published_ns << " unregister_ns=" << (int64_t) (step.release_ms[0] * 1e6)
        << " free_ns=" << (int64_t) (step.release_ms[1] * 1e6)
        << " post_check_ns=" << checked << " cleanup_ns=" << step.cleanup_ns
        << " check_ns=" << (ok ? checked - step.published_ns : 0) << " stats_ns=" << grow_time_ns() - checked;
    int i = 0;
    for (const auto& s : samples) {
        out << " nvml_at" << i << "=" << s.nvml_at << " ram_at" << i << "=" << s.ram_at
            << " commit_at" << i << "=" << s.commit_at << " dxgi_at" << i << "=" << s.dxgi_at
            << " nvml_free" << i << "=" << s.nvml << " host_free" << i << "=" << s.ram
            << " commit_free" << i << "=" << s.commit << " commit_limit" << i << "=" << s.limit
            << " dxgi_free" << i << "=" << s.dxgi << " decided_at" << i << "=" << s.decided_at;
        ++i;
    }
    reply = out.str() + " " + ram_words();
    return ok;
} catch (...) {
    grow_fault_.retire();
}

// ================================ P8-1 B-1: the background growth ================================
//
// Off by default (--exp ram_grow_bg=1: mode A, the worker registers; 2: mode B, the publishing boundary registers),
// on top of --exp ram_mid_grow=1.  One RAM_MID_GROW ticket spans several boundaries: the first plans the experts
// and starts a worker (GrowPrep) that allocates, reads (one thread, paced) and, in mode A, registers a region no
// lookup holds; the boundaries while it runs do nothing; the first safe one after it is ready publishes
// (FileExpertSource::grow_publish).  The stage A path (decode_grow) is not changed.

namespace {
using GrowPhase = basalt::core::FileExpertSource::GrowStep::Phase;

// The stage A observation (decode_grow's `observe`) as a function of its inputs only, so the worker can take the
// registration's sample too.  `homes_reserve`: the source's figure, read on the engine thread.
bool grow_observe(basalt::core::GrowSample& snap, GrowPhase phase, uint64_t width, uint64_t reserve_bytes,
                  uint64_t homes_reserve) {
    using basalt::core::grow_time_ns;
    std::string why;
    size_t free = 0, total = 0;
    snap.nvml_at = grow_time_ns();
    if (!basalt::core::nvml_device_memory(free, total) || free > total) return false;
    snap.nvml = free;
    snap.ram_at = grow_time_ns();
    basalt::platform::HostMemory host;
    if (!basalt::platform::host_available_memory(host)) return false;
    snap.ram = host.available;
    const uint64_t reserve = basalt::platform::ram_reserve();
    const uint64_t charge = phase == GrowPhase::Allocate ? reserve_bytes : 0;
    if (host.pinnable < reserve || host.pinnable - reserve < charge || host.pinnable - reserve - charge < homes_reserve)
        return false;
    snap.commit_at = grow_time_ns();
    if (!basalt::platform::commit_charge(snap.commit, snap.limit)) return false;
    snap.dxgi_at = grow_time_ns();
    uint64_t budget = 0, usage = 0;
    if (!basalt::core::host_nonlocal_memory(budget, usage) || usage > budget ||
        !basalt::core::host_pin_budget(snap.dxgi, why)) return false;
    snap.dxgi = std::min(snap.dxgi, budget - usage);
    const bool guard = basalt::platform::ram_guard_level() == basalt::platform::RamLevel::Ok;
    snap.decided_at = grow_time_ns();
    return guard && snap.allows(snap.decided_at, phase == GrowPhase::Allocate, phase == GrowPhase::Publish, width);
}

}  // namespace

int QfnEngine::decode_grow_bg_mode() const {
    // P8-1 D-1 / C-4: under DFlash2 the mode GrowSpecCaps::bg_mode gives (A: 1, B: 2); spec=0's rule below is unchanged
    const basalt::core::GrowSpecCaps spec = decode_grow_spec_caps();
    if (spec.enabled()) return spec.bg_mode();
    if (!decode_grow_enabled()) return 0;
    return basalt::core::plain_growth_mode(spec.grow_bg);
}

// The stage A drain (decode_grow's), its timestamps in `t`: joined, settled, applied, drained, synced, idle, checked.
bool QfnEngine::grow_drain_boundary(bool device_sync, int64_t (&t)[7]) {
    using basalt::core::grow_time_ns;
    const auto fault = [&](const char* what) {
        basalt::log::error("basalt serve", "RAM grow fault: %s", what);
        grow_fault_.retire();
    };
    std::string why;
    if (drive.d.pool) drive.d.pool->idle_stop();
    ba_join();
    basalt::prefill::Gemm::drain_ple_warms();
    t[0] = grow_time_ns();
    if (!commit_settle(why) || !ver.wait_commit(why)) fault("commit");
    t[1] = grow_time_ns();
    if (!apply_pending(true)) fault("pending");
    t[2] = grow_time_ns();
    if (!xq_drain() || ba_job || adapt_failed_ || !pending.empty() || !pending_spare.empty() ||
        xq_stage || xq_unsettled || !xq.empty() || xq_error != cudaSuccess) fault("adaptive");
    for (const auto& st : stages) if (st->adapt_live) fault("stage_live");
    t[3] = grow_time_ns();
    if (device_sync) {
        const auto sync = cudaDeviceSynchronize();
        grow_fault_.require(sync == cudaSuccess, "cudaDeviceSynchronize", (int) sync);
    }
    t[4] = grow_time_ns();
    src.drain_advise();
    src.wait_free_idle();
    t[5] = grow_time_ns();
    if (!src.check_places(why)) fault("before_places");
    t[6] = grow_time_ns();
    return true;
}

// The driver with this engine's parts (created on the first background growth's boundary, the engine thread).
basalt::core::GrowBgDriver& QfnEngine::grow_bg_driver() {
    if (grow_bg_) return *grow_bg_;
    basalt::core::GrowBgHooks h;
    h.observe = [](basalt::core::GrowSample& s, GrowPhase phase, uint64_t width, uint64_t reserve, uint64_t homes) {
        return grow_observe(s, phase, width, reserve, homes);
    };
    h.drain = [this](bool device_sync, int64_t (&t)[7]) { grow_drain_boundary(device_sync, t); };
    h.on_gpu = [this](int32_t l, int32_t e) { return expert_on_gpu(l, e); };
    h.plan = [this](basalt::core::FileExpertSource::GrowPlan& plan, uint64_t width, std::string& why) {
        // C-1 / P2 (--exp ram_grow_bg_guard_swaps=N): the N experts the adaptive round would bring to the
        // GPU first (its own ranking, read only) are left out of the plan, as if the GPU held them already; the
        // publication still checks the GPU's real residents (h.on_gpu), and the swaps themselves are not touched.
        // When omitted under adapt_tier_aware=1, guards up to min(4096, ssd_swaps_cap * 2) SSD candidates.
        const size_t n = (size_t) g.n_layers * (size_t) g.n_expert;
        const bool gs_set = basalt::core::exp_flag_set("ram_grow_bg_guard_swaps");
        const double gs = gs_set ? basalt::core::exp_flag("ram_grow_bg_guard_swaps", 0.0) : 0.0;
        const RamGrowGuardPlan gp = resolve_ram_grow_guard_swaps(gs_set, gs, adapt_policy);
        const size_t want = gp.want;
        std::vector<uint8_t> guard;
        std::vector<Swap> swaps;
        if (want && drive.d.usage.size() == n && host_res.size() == n && (!xq_across || prof_rank.size() == n))
            rank_swaps(swaps, xq_across);
        const size_t ranked = swaps.size();
        size_t guarded = 0, skipped_ram = 0, retries = 0;
        auto attempt = [&](RamGrowGuardPlan budget, size_t& count, uint64_t& bytes) {
            build_ram_grow_guard_mask(swaps, (size_t) g.n_layers, (size_t) g.n_expert, budget,
                                      [this](int32_t l, int32_t e) { return src.has_resident(l, e); },
                                      guard, guarded, skipped_ram);
            count = guarded;
            why.clear();
            const bool planned = src.grow_plan(drive.d.usage.empty() ? nullptr : &drive.d.usage,
                                               prof_rank.empty() ? nullptr : &prof_rank,
                                               [this, &guard](int32_t l, int32_t e) {
                                                   const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) e;
                                                   return expert_on_gpu(l, e) || (i < guard.size() && guard[i]);
                                               },
                                               width, plan, why);
            bytes = plan.bytes;
            return planned;
        };
        const bool ok = plan_with_ram_guard(gp, width, retries, attempt);
        if (ok && basalt::core::exp_flag("ram_grow_diag", 0) == 1) {   // P8-1 D-2: the plan, for RAM_GROW_SWAPS
            diag_plan_mask_.assign(n, 0);
            for (const auto& it : plan.items) {
                const size_t i = (size_t) it.layer * (size_t) g.n_expert + (size_t) it.expert;
                if (i < n) diag_plan_mask_[i] = 1;
            }
            diag_plan_ns_ = basalt::core::grow_time_ns();
            diag_plan_swapped0_ = xq_swapped;
            diag_plan_n_ = (int) plan.items.size();
            diag_plan_hits_ = diag_plan_rounds_ = 0;
        }
        if (want)
            basalt::log::raw("RAM_GROW_GUARD want=%llu ranked=%llu guarded=%llu planned=%llu ok=%d across=%d auto=%d skipped_ram=%llu "
                             "retries=%zu final_guarded=%zu\n",
                             (unsigned long long) want, (unsigned long long) ranked, (unsigned long long) guarded,
                             (unsigned long long) plan.items.size(), ok ? 1 : 0, xq_across ? 1 : 0,
                             gp.is_auto ? 1 : 0, (unsigned long long) skipped_ram, retries, guarded);
        return ok;
    };
    h.published = [this](const basalt::core::FileExpertSource::GrowStep& step, std::string& diag, int64_t& diag_ns) {
        basalt::platform::watch_resident_ram(true, src.elastic_resident_bytes());
        report_expert_tiers();
        if (basalt::core::exp_flag("ram_grow_diag", 0) == 1) {
            const auto d0 = basalt::core::grow_time_ns();
            grow_diag_published(step, diag);
            diag_ns = basalt::core::grow_time_ns() - d0;
        }
    };
    h.fault = [this](const char* what) {
        basalt::log::error("basalt serve", "RAM grow fault: %s", what);
        std::fprintf(stderr, "RAM_GROW_FAULT stage=bg_%s code=0\n", what);
        std::fflush(stderr);
        grow_fault_.retire();
    };
    h.log = [](const std::string& line) { basalt::log::raw("%s\n", line.c_str()); };
    h.ram_words = [this] { return ram_words(); };
    if (basalt::core::exp_flag("ram_grow_diag", 0) == 1) {
        // B-2: the unpublished region is watched from its allocation (routed entries and full place scans)
        auto& gd = basalt::core::grow_diag();
        gd.start(g.n_layers, g.n_expert);
        h.unpub = &gd.unpub;
        h.scan = [this](uintptr_t h0, uintptr_t h1, uintptr_t d0, uintptr_t d1) {
            return basalt::core::grow_diag_places_in(src, g.n_layers, g.n_expert, h0, h1, d0, d1);
        };
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
    h.device = dev;
    grow_bg_ = std::make_unique<basalt::core::GrowBgDriver>(src, std::move(h));
    return *grow_bg_;
}

// A held background growth goes back (a RAM or VRAM command's priority, the engine's end): the driver cancels, joins
// and gives it back, or retires the process (a Fatal preparation, a failed give-back, books that disagree).
void QfnEngine::decode_grow_bg_drop(const char* why) {
    if (!grow_bg_ || !grow_bg_->active()) return;
    try {
        grow_bg_->drop(why);
    } catch (...) {
        grow_fault_.retire();
    }
}

int QfnEngine::decode_grow_bg(uint64_t ticket, uint64_t width, const basalt::core::GrowCommit& commit,
                              std::string& reply, bool cancel, bool safe) try {
    const int mode = decode_grow_bg_mode();
    if (!mode && !cancel && !grow_bg_) { reply = "reason=not_ready"; return -1; }
    // P8-1 D-1: under DFlash2 a ticket of 64 MiB only (128 and 256 stay with spec=0); never started, nothing held
    if (!cancel && !decode_grow_enabled() && decode_grow_spec_enabled() &&
        (width % (1ull << 20) || !basalt::core::GrowSpecCaps::width_ok(width >> 20)) &&
        !(grow_bg_ && grow_bg_->active())) {
        reply = "reason=width";
        return -1;
    }
    auto& d = grow_bg_driver();
    bool can_start = decode_grow_any() && reading_.empty() && !ov_active && !adapt_failed_;
    for (const auto& p : pf_parts) if (!p.lent.empty()) can_start = false;
    basalt::core::GrowBgParams prm;
    const double gap = basalt::core::exp_flag("ram_grow_bg_gap_us", 2000);
    const double cap = basalt::core::exp_flag("ram_grow_bg_cap_mibs", 1024);
    const double delay = basalt::core::exp_flag("ram_grow_bg_publish_delay_ms", 0);
    prm.pace.gap_us = gap >= 0 && gap <= 50000 ? (uint32_t) gap : 2000;
    prm.pace.cap_bps = cap >= 0 && cap <= 65536 ? (uint64_t) cap << 20 : 1ull << 30;
    prm.publish_delay_ns = delay > 0 && delay <= 5000 ? (int64_t) (delay * 1e6) : 0;
    const double use = basalt::core::exp_flag("ram_grow_bg_min_use_pct", 0);   // C-1: off by default
    prm.min_use_permille = use >= 1 && use <= 90 ? (uint32_t) (use * 10.0 + 0.5) : 0;
    return d.step(ticket, width, mode ? mode : 1, prm, commit, reply, cancel, safe, can_start);
} catch (...) {
    grow_fault_.retire();
}

// Diagnostics (--exp ram_grow_diag=1): the grown experts' bytes against an independent read of the file, their list
// (layer, expert, file offset, size, CRC-32 of the region's bytes) and the start of their hit counters.  Addresses are
// kept in memory to classify later hits; none is printed.
void QfnEngine::grow_diag_published(const basalt::core::FileExpertSource::GrowStep& step, std::string& reply) {
    auto& gd = basalt::core::grow_diag();
    gd.start(g.n_layers, g.n_expert);
    std::vector<uint32_t> crc_mem, crc_file;
    uint64_t mismatched = 0;
    std::string err;
    const bool read = src.grown_bytes_match(step, crc_mem, crc_file, mismatched, err);
    uint64_t bytes = 0;
    uint32_t list_crc = 0;
    std::ostringstream items;
    for (size_t i = 0; i < step.placed.size(); ++i) {
        const auto& p = step.placed[i];
        bytes += p.bytes;
        const uint32_t c = i < crc_mem.size() ? crc_mem[i] : 0;
        list_crc = basalt::core::grow_crc32((const uint8_t*) &c, sizeof c, list_crc);
        items << (i ? ";" : "") << p.layer << "." << p.expert << "." << p.file_off << "." << p.bytes << "." << c;
    }
    const bool equal = read && mismatched == 0 && crc_mem == crc_file && crc_mem.size() == step.placed.size();
    basalt::core::GrowDiag::Range range;
    range.host0 = (uintptr_t) step.host;
    range.host1 = (uintptr_t) step.host + (uintptr_t) step.allocated;
    range.dev0 = (uintptr_t) step.device;
    range.dev1 = (uintptr_t) step.device + (uintptr_t) step.allocated;
    range.ticket = gd.ranges.size() + 1;
    gd.ranges.push_back(range);
    for (const auto& p : step.placed) {
        const size_t idx = (size_t) p.layer * (size_t) g.n_expert + (size_t) p.expert;
        gd.tracked[idx] = 1;
        gd.range_of[idx] = (int32_t) (gd.ranges.size() - 1);
    }
    basalt::log::raw("RAM_GROW_DIAG region=%llu places_gen=%llu experts=%llu bytes=%llu read_ok=%d mismatched=%llu "
                     "bytes_equal=%d list_crc=%u err=%s\n",
                     (unsigned long long) range.ticket, (unsigned long long) src.places_generation(),
                     (unsigned long long) step.placed.size(), (unsigned long long) bytes, read ? 1 : 0,
                     (unsigned long long) mismatched, equal ? 1 : 0, list_crc, err.empty() ? "-" : err.c_str());
    basalt::log::raw("RAM_GROW_DIAG_EXPERTS region=%llu list=%s\n", (unsigned long long) range.ticket,
                     items.str().c_str());
    reply = equal ? "1" : "0";
}

// Diagnostics: at a request's end (bdone) or after a RAM change (shrink / change), the grown experts' hits since the
// diagnostics started, by tier and by where the served address lay, and where they are now.
void QfnEngine::decode_grow_diag(const char* when) {
    auto& gd = basalt::core::grow_diag();
    if (!gd.on || srcp != &src) return;
    if (std::strcmp(when, "bdone") == 0) ba_join();   // the adaptive copies settle before the places are read
    for (auto& r : gd.ranges)
        if (r.live && !src.dyn_region_live((const uint8_t*) r.host0)) r.live = false;
    uint64_t tracked = 0, routed = 0, vram = 0, bus = 0, cpu = 0, bus_region = 0, cpu_region = 0, stale = 0;
    uint64_t hit_experts = 0, vram_experts = 0, on_gpu = 0, in_region = 0, released = 0, refs_released = 0;
    uint64_t routed_all = 0;
    for (size_t idx = 0; idx < gd.routed.size(); ++idx) {
        routed_all += gd.routed[idx];
        if (!gd.tracked[idx]) continue;
        ++tracked;
        const int32_t l = (int32_t) (idx / (size_t) g.n_expert), e = (int32_t) (idx % (size_t) g.n_expert);
        routed += gd.routed[idx];
        vram += gd.vram[idx];
        bus += gd.bus[idx];
        cpu += gd.cpu[idx];
        bus_region += gd.bus_region[idx];
        cpu_region += gd.cpu_region[idx];
        stale += gd.stale[idx];
        hit_experts += gd.bus_region[idx] + gd.cpu_region[idx] > 0;
        vram_experts += gd.vram[idx] > 0;
        on_gpu += expert_on_gpu(l, e);
        const uintptr_t h = (uintptr_t) src.resident_blob(l, e), d = (uintptr_t) src.device_alias(l, e);
        const int rh = h ? gd.find(h, false) : -1, rd = d ? gd.find(d, true) : -1;
        const int r = gd.range_of[idx];
        const bool live = r >= 0 && gd.ranges[(size_t) r].live;
        in_region += live && rh == r;
        released += r >= 0 && !gd.ranges[(size_t) r].live;
        refs_released += (rh >= 0 && !gd.ranges[(size_t) rh].live) || (rd >= 0 && !gd.ranges[(size_t) rd].live);
    }
    uint64_t live_ranges = 0;
    for (const auto& r : gd.ranges) live_ranges += r.live;
    // a request's end is not drained: only after a RAM change (drained, quiet) are the places checked here
    std::string check;
    const int places = std::strcmp(when, "bdone") == 0 ? -1 : (src.check_places(check) ? 1 : 0);
    basalt::log::raw("RAM_GROW_DIAG_HITS when=%s regions=%llu live_regions=%llu tracked=%llu routed=%llu vram=%llu "
                     "bus=%llu cpu=%llu bus_region=%llu cpu_region=%llu region_hits=%llu stale_hits=%llu "
                     "hit_experts=%llu vram_experts=%llu on_gpu_now=%llu in_region_now=%llu released_experts=%llu "
                     "refs_to_released=%llu routed_all=%llu check_places=%d places_gen=%llu\n",
                     when, (unsigned long long) gd.ranges.size(), (unsigned long long) live_ranges,
                     (unsigned long long) tracked, (unsigned long long) routed, (unsigned long long) vram,
                     (unsigned long long) bus, (unsigned long long) cpu, (unsigned long long) bus_region,
                     (unsigned long long) cpu_region, (unsigned long long) (bus_region + cpu_region),
                     (unsigned long long) stale, (unsigned long long) hit_experts, (unsigned long long) vram_experts,
                     (unsigned long long) on_gpu, (unsigned long long) in_region, (unsigned long long) released,
                     (unsigned long long) refs_released, (unsigned long long) routed_all, places,
                     (unsigned long long) src.places_generation());
}

// RAM [budget_mib], between requests: the RAM tier grows (hottest experts the SSD serves, a region of at most
// --ram-elastic-region-mib per step) or shrinks (coldest dynamic regions first, never below the load's copy) to
// `budget_mib`; `budget_mib` < 0: no change, the figures only.  The KV cache and the conversations are not touched.
bool QfnEngine::ram_command(int64_t budget_mib, std::string& reply, std::string& e, int64_t step_mib, bool shrink_only,
                           int64_t reclaim_cache_mib) {
    using Ms = std::chrono::duration<double, std::milli>;
    e.clear();
    reply.clear();
    if (srcp != &src || !src.complement_ready() || !src.ram_elastic() || g.dense()) {
        e = "RAM needs the resident RAM expert mode (a routed-expert model whose RAM copy is ready)";
        return false;
    }
    const auto t0 = Clock::now();
    basalt::core::FileExpertSource::RamAdjustResult res;
    double sync_ms = 0;
    uint64_t target_bytes = 0;
    if (budget_mib >= 0 && shrink_only && ((uint64_t) budget_mib << 20) > src.elastic_resident_bytes()) {
        // checked before any wait: a decode boundary never pays for a refusal
        e = "RAM_MID shrinks only (the tier is " + std::to_string((long long) (src.elastic_resident_bytes() >> 20)) +
            " MiB); grow between requests with RAM";
        return false;
    }
    if (reclaim_cache_mib > 0 && (!src.file_mapped() || !basalt::platform::mapped_reclaim_supported())) {
        e = "RAM: the mapped expert cache cannot be reclaimed";
        return false;
    }
    if (budget_mib >= 0 || reclaim_cache_mib > 0) {
        decode_grow_bg_drop("ram_priority");   // P8-1 B-1: a RAM change goes first; the preparation is given back
        for (const PfPart& p : pf_parts)
            if (!p.lent.empty()) { e = "RAM: a prompt's loan is still out"; return false; }
        // nothing reads the places while they change: the adaptive copies, the verifier's commit, the swaps in flight,
        // the GPU (it reads the registered regions through their aliases) and the read-ahead worker
        ba_join();
        if (!ver.wait_commit(e)) {
            if (decode_grow_any()) grow_fault_.retire();
            return false;
        }
        if (!apply_pending(true) || !xq_drain()) {
            if (decode_grow_any()) grow_fault_.retire();
            e = "RAM: an adaptive swap failed";
            return false;
        }
        const auto sync = cudaDeviceSynchronize();
        if (sync != cudaSuccess) {
            e = std::string("RAM: ") + cudaGetErrorString(sync);
            if (decode_grow_any()) grow_fault_.retire();
            return false;
        }
        src.drain_advise();
        if (reclaim_cache_mib > 0) {
            const auto r = basalt::platform::reclaim_mapped_pages(src.mapped_expert_view(), uint64_t(reclaim_cache_mib) << 20);
            reply = "RAM status=ok operation=reclaim scanned_bytes=" + std::to_string(r.scanned_bytes) +
                    " offered_bytes=" + std::to_string(r.offered_bytes);
            return true;
        }
        sync_ms = Ms(Clock::now() - t0).count();
        target_bytes = (uint64_t) budget_mib << 20;
        const uint64_t now = src.elastic_resident_bytes();
        if (step_mib > 0) target_bytes = basalt::core::FileExpertSource::ram_step_target(now, target_bytes, (uint64_t) step_mib << 20);
        const std::vector<float>* usage = drive.d.usage.empty() ? nullptr : &drive.d.usage;
        bool ok = true;
        if (target_bytes < now) {
            ok = src.shrink_ram_experts(target_bytes, usage, res, e, step_mib > 0 ? (uint64_t) step_mib << 20 : 0);
        } else if (target_bytes > now) {
            const std::vector<int32_t>* rank = prof_rank.empty() ? nullptr : &prof_rank;
            ok = src.expand_ram_experts(
                target_bytes, usage, rank, [this](int32_t l, int32_t x) { return expert_on_gpu(l, x); },
                [](uint64_t& allowance) {
                    std::string why;
                    return basalt::core::host_pin_budget(allowance, why);
                },
                res, e);
        } else {
            res.requested_bytes = target_bytes;
            res.before_bytes = res.after_bytes = now;
            res.retried_stranded = src.retry_stranded();
        }
        if (!ok) {
            basalt::log::warn("basalt serve", "RAM %lld MiB refused: %s (resident %lld MiB, nothing published)",
                              (long long) budget_mib, e.c_str(), (long long) (src.elastic_resident_bytes() >> 20));
            return false;
        }
        std::string why;
        if (!src.check_places(why)) {   // never expected: a broken place would read freed memory
            if (decode_grow_any()) grow_fault_.retire();
            e = "RAM: the places are inconsistent after the change: " + why;
            basalt::log::error("basalt serve", "%s", e.c_str());
            return false;
        }
        basalt::platform::watch_resident_ram(true, src.elastic_resident_bytes());
        if (res.operation != "noop") report_expert_tiers();
        // diagnostics only: which grown experts this change took back (the places are consistent and quiet here)
        if (res.operation != "noop") decode_grow_diag(res.operation == "shrink" ? "shrink" : "change");
    } else {
        res.operation = "query";
        res.before_bytes = res.after_bytes = src.elastic_resident_bytes();
    }
    std::string stop = res.stop_reason.empty() ? "-" : res.stop_reason;
    for (char& c : stop)
        if (c == ' ' || c == '\n' || c == '\r' || c == '=') c = '_';
    const double elapsed_ms = Ms(Clock::now() - t0).count();
    char line[1400];
    std::snprintf(line, sizeof line,
                  "RAM status=ok operation=%s requested_mib=%lld actual_mib=%lld before_mib=%lld released_mib=%lld "
                  "added_mib=%lld evicted_experts=%lld loaded_experts=%lld steps=%lld failed_steps=%lld "
                  "new_stranded=%lld retried_stranded=%lld clamped=%d stop=%s sync_ms=%.1f alloc_ms=%.1f read_ms=%.1f "
                  "register_ms=%.1f unregister_ms=%.1f free_ms=%.1f step_max_ms=%.1f buffered=%d elapsed_ms=%.1f "
                  "deferred_free=%d free_queued_mib=%lld ",
                  res.operation.c_str(), (long long) (budget_mib < 0 ? -1 : budget_mib),
                  (long long) (res.after_bytes >> 20), (long long) (res.before_bytes >> 20),
                  (long long) (res.released_bytes >> 20), (long long) (res.added_bytes >> 20),
                  (long long) res.evicted_experts, (long long) res.loaded_experts, (long long) res.steps,
                  (long long) res.failed_steps, (long long) res.new_stranded, (long long) res.retried_stranded,
                  res.clamped ? 1 : 0, stop.c_str(), sync_ms, res.alloc_ms, res.read_ms, res.register_ms,
                  res.unregister_ms, res.free_ms, res.step_max_ms, res.buffered_reads ? 1 : 0, elapsed_ms,
                  res.deferred_free ? 1 : 0, (long long) (res.free_queued_bytes >> 20));
    reply = line + ram_words();
    while (!reply.empty() && reply.back() == ' ') reply.pop_back();
    reply += '\n';
    if (res.operation != "query")
        basalt::log::info("basalt serve", "RAM %s: %lld -> %lld MiB (requested %lld, -%lld/+%lld MiB, %lld steps, "
                                          "clamped=%d %s) in %.1f ms",
                          res.operation.c_str(), (long long) (res.before_bytes >> 20), (long long) (res.after_bytes >> 20),
                          (long long) budget_mib, (long long) (res.released_bytes >> 20),
                          (long long) (res.added_bytes >> 20), (long long) res.steps, res.clamped ? 1 : 0, stop.c_str(),
                          elapsed_ms);
    return true;
}

int QfnEngine::init_memory() {
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = basalt::core::host_plan_release(); held > 0)
        basalt::log::info("basalt serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (g.dense()) return 0;   // no experts: no RAM copy to top up, no tiers to report
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
        }, o.resident_pin, n_top);
        if (add > 0) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes() + add);
            basalt::log::info("basalt generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    report_expert_tiers();
    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    if (const uint64_t avail = basalt::platform::available_memory(); avail > 0)
        basalt::log::info("basalt serve", "RAM %.2f GiB free", (double) avail / 1073741824.0);
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
