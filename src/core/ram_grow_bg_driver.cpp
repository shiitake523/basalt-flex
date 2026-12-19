#include "basalt/core/ram_grow_bg_driver.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace basalt::core {

namespace {
using Step = FileExpertSource::GrowStep;
constexpr uint64_t kMiB = 1ull << 20;

void axis_words(std::ostringstream& o, const char* prefix, const char* axis, const PrepLedger& l) {
    o << " " << prefix << "_" << axis << "_reserved=" << l.reserved << " " << prefix << "_" << axis
      << "_consumed=" << l.consumed << " " << prefix << "_" << axis << "_unconsumed=" << l.unconsumed << " " << prefix
      << "_" << axis << "_quarantined=" << l.quarantined << " " << prefix << "_" << axis << "_returned=" << l.returned
      << " " << prefix << "_" << axis << "_transferred=" << l.transferred << " " << prefix << "_" << axis
      << "_balanced=" << (l.balanced() ? 1 : 0);
}
}  // namespace

std::string prep_ledger_words(const char* prefix, const PrepLedgers::Snapshot& s) {
    std::ostringstream o;
    axis_words(o, prefix, "ram", s.ram);
    axis_words(o, prefix, "commit", s.commit);
    axis_words(o, prefix, "dxgi", s.dxgi);
    o << " " << prefix << "_broken=" << (s.broken ? 1 : 0) << " " << prefix << "_balanced=" << (s.balanced() ? 1 : 0);
    return o.str();
}

GrowBgDriver::~GrowBgDriver() {
    if (g_ && g_->dropped.empty() && !faulted_) {
        try {
            drop("destroyed");
        } catch (const GrowBgFault&) {
        }
    }
}

void GrowBgDriver::die(const char* what) {
    faulted_ = true;
    // nothing held is given back after a fault: the state (and its region) is left as it is
    if (g_) (void) g_.release();
    if (h_.fault) h_.fault(what);
    throw GrowBgFault(what);
}

std::string GrowBgDriver::words() const {
    if (!g_) return "";
    const State& g = *g_;
    const auto s = g.prep.ledgers().snapshot();
    std::ostringstream o;
    o << "ram_bg_state=" << prep_state_name(g.prep.state()) << " ram_bg_mode=" << (g.mode == 1 ? "A" : "B")
      << " ram_bg_width_mib=" << (g.width >> 20) << " ram_bg_dropped=" << (g.dropped.empty() ? "-" : g.dropped);
    const auto mib = [&](const char* axis, const PrepLedger& l) {
        o << " ram_bg_" << axis << "_reserved_mib=" << (l.reserved / kMiB) << " ram_bg_" << axis
          << "_consumed_mib=" << (l.consumed / kMiB) << " ram_bg_" << axis << "_unconsumed_mib=" << (l.unconsumed / kMiB)
          << " ram_bg_" << axis << "_quarantined_mib=" << (l.quarantined / kMiB) << " ram_bg_" << axis
          << "_returned_mib=" << (l.returned / kMiB) << " ram_bg_" << axis << "_transferred_mib=" << (l.transferred / kMiB);
    };
    mib("ram", s.ram);
    mib("commit", s.commit);
    mib("dxgi", s.dxgi);
    o << " ram_bg_ledger_broken=" << (s.broken ? 1 : 0) << " ";
    return o.str();
}

// What a line says about the preparation: the plan and the start (the engine thread's) at any time, the worker's
// results only once it was joined, the ledgers (locked) always.
std::string GrowBgDriver::prep_words(State& g) const {
    std::ostringstream o;
    o << " bg=1 mode=" << (g.mode == 1 ? "A" : "B") << " prep_state=" << prep_state_name(g.prep.state())
      << " planned=" << g.plan.items.size() << " plan_bytes=" << g.plan.bytes << " plan_read=" << g.plan.read
      << " plan_alloc=" << g.alloc << " start_enter_ns=" << g.start_enter << " start_exit_ns=" << g.start_exit
      << " start_places_gen=" << g.start_places_gen << " start_layout_gen=" << g.start_layout_gen
      << " boundaries=" << g.boundaries << " prep_started_ns=" << g.prep.started_ns << " ready_seen_ns=" << g.ready_seen_ns
      << " joined=" << (g.prep.joined() ? 1 : 0);
    {
        // F-2: the engine thread's readings around the worker thread's construction (set before the thread ran)
        const PrepStartProbe& sp = g.prep.probe;
        o << " start_thread_begin_ns=" << sp.thread_begin_ns << " start_thread_end_ns=" << sp.thread_end_ns
          << " start_faults_before=" << sp.faults_before << " start_faults_after=" << sp.faults_after
          << " start_ws_mib_before=" << sp.ws_mib_before << " start_ws_mib_after=" << sp.ws_mib_after
          << " start_avail_mib_before=" << sp.avail_mib_before << " start_avail_mib_after=" << sp.avail_mib_after
          << " start_kernel_ns_before=" << sp.kernel_ns_before << " start_kernel_ns_after=" << sp.kernel_ns_after
          << " start_user_ns_before=" << sp.user_ns_before << " start_user_ns_after=" << sp.user_ns_after;
    }
    if (g.prep.joined()) {
        const PrepResult& r = g.prep.result();
        const PaceStats& pc = r.pace;
        o << " prep_worker_first_ns=" << r.worker_first_ns << " prep_alloc_begin_ns=" << r.alloc_begin_ns
          << " prep_open_begin_ns=" << r.open_begin_ns;
        o << " prep_reason=" << (r.reason.empty() ? "-" : r.reason) << " prep_device_ns=" << r.device_ns
          << " prep_alloc_ns=" << r.alloc_ns << " prep_read_ns=" << r.read_ns << " prep_read_begin_ns=" << r.read_begin_ns
          << " prep_read_end_ns=" << r.read_end_ns << " prep_admit_ns=" << r.admit_ns
          << " prep_register_ns=" << (r.registered_here ? r.register_ns : 0)
          << " prep_alias_ns=" << (r.registered_here ? r.alias_ns : 0) << " prep_ready_ns=" << r.ready_ns
          << " pace_bytes=" << pc.bytes << " pace_items=" << pc.items << " pace_pieces=" << pc.pieces
          << " pace_direct=" << pc.direct << " pace_bounced=" << pc.bounced << " pace_chunks=" << pc.chunks
          << " pace_io_ns=" << pc.io_ns << " pace_sleep_ns=" << pc.sleep_ns << " pace_cap_ns=" << pc.cap_ns
          << " pace_wall_ns=" << pc.wall_ns << " pace_chunk_io_max_ns=" << pc.chunk_io_max_ns
          << " pace_sleep_min_ns=" << pc.sleep_min_ns << " pace_sleep_max_ns=" << pc.sleep_max_ns
          << " pace_interval_max_ns=" << pc.interval_max_ns;
    }
    if (h_.unpub) {
        o << " unpub_hits=" << h_.unpub->hits.load() << " unpub_checked=" << h_.unpub->checked.load()
          << " unpub_scans=" << g.scans << " unpub_scan_hits=" << g.scan_hits;
    }
    o << prep_ledger_words("ledger", g.prep.ledgers().snapshot());
    return o.str();
}

std::string GrowBgDriver::drop_words(const DropInfo& d) const {
    std::ostringstream o;
    o << " drop_why=" << d.why << " drop_state_before=" << d.state_before << " drop_state=" << d.state
      << " drop_enter_ns=" << d.enter_ns << " drop_joined_ns=" << d.joined_ns << " drop_done_ns=" << d.done_ns
      << " drop_join_ns=" << (d.joined_ns - d.enter_ns) << " drop_total_ns=" << (d.done_ns - d.enter_ns)
      << " drop_unregister_ns=" << (int64_t) (d.release_ms[0] * 1e6)
      << " drop_free_ns=" << (int64_t) (d.release_ms[1] * 1e6) << " drop_released=" << (d.released ? 1 : 0);
    return o.str();
}

// Diagnostics: every place pointing into the unpublished range, while the worker may still be storing it (the range
// is read through its atomics only).
void GrowBgDriver::scan_unpublished(State& g) {
    if (!h_.unpub || !h_.scan || !h_.unpub->active()) return;
    const auto& u = *h_.unpub;
    const int64_t n = h_.scan(u.h0.load(std::memory_order_acquire), u.h1.load(std::memory_order_acquire),
                              u.d0.load(std::memory_order_acquire), u.d1.load(std::memory_order_acquire));
    ++g.scans;
    g.scan_hits += n;
    if (n) die("unpublished_reference");
}

void GrowBgDriver::drop(const char* why) {
    if (!g_ || !g_->dropped.empty() || faulted_) return;
    State& g = *g_;
    DropInfo d;
    d.why = why;
    d.enter_ns = grow_time_ns();
    d.state_before = prep_state_name(g.prep.state());
    g.prep.cancel();
    g.prep.join();   // no read is in flight on the region from here
    d.joined_ns = grow_time_ns();
    d.state = prep_state_name(g.prep.state());
    if (h_.unpub) h_.unpub->clear();
    last_drop_ = d;
    if (g.prep.state() == PrepState::Fatal) {
        // an uncertain registration or alias: never given back, the process retires
        const std::string what = "background " + g.prep.result().reason;
        die(what.c_str());
    }
    const PrepRelease s = g.prep.release(d.release_ms);
    d.released = s == PrepRelease::Released;
    last_drop_ = d;
    if (!d.released) die("release");
    if (!g.prep.close_ledgers() || !g.prep.ledgers().snapshot().balanced()) die("ledger");
    d.done_ns = grow_time_ns();
    last_drop_ = d;
    g.dropped = why;
    if (h_.log) {
        std::ostringstream o;
        o << "RAM_GROW_BG_DROP id=" << g.ticket << " why=" << why << " state=" << d.state << drop_words(d)
          << prep_ledger_words("ledger", g.prep.ledgers().snapshot());
        h_.log(o.str());
    }
}

int GrowBgDriver::step(uint64_t ticket, uint64_t width, int mode, const GrowBgParams& p, const GrowCommit& commit,
                       std::string& reply, bool cancel, bool safe, bool can_start) {
    if (faulted_) { reply = "reason=fault"; return -1; }
    // ------------------------------------------------------------------------------------------ cancel
    if (cancel) {
        const std::string cause = reply.empty() ? "cancelled" : reply;
        if (!g_) { reply = "reason=" + cause; return -1; }
        drop(cause.c_str());
        reply = "reason=" + g_->dropped + prep_words(*g_) + drop_words(last_drop_);
        g_.reset();
        return -1;
    }
    reply = "reason=not_ready";
    if (mode != 1 && mode != 2) return -1;
    if (g_ && g_->ticket != ticket) {
        drop("superseded");
        g_.reset();
    }
    // ------------------------------------------------------------------------------------------ 1. start
    if (!g_) {
        if (width % kMiB || !grow_width_ok(width >> 20)) { reply = "reason=width"; return -1; }
        if (!can_start) return -1;
        if (!safe) { reply = "reason=stale_or_unsafe"; return -1; }
        auto g = std::make_unique<State>();
        g->ticket = ticket;
        g->width = width;
        g->mode = mode;
        g->reserve_bytes = grow_reserve_bytes(width);
        g->start_enter = grow_time_ns();
        g->homes_reserve = src_.homes_reserve();
        g->pace = p.pace;
        if (!h_.observe(g->samples[3], Step::Allocate, width, g->reserve_bytes, g->homes_reserve)) {
            reply = "reason=admission_budget";
            return -1;
        }
        int64_t t[7];
        const auto d0 = grow_time_ns();
        h_.drain(false, t);
        const auto before = src_.ram_stats(h_.on_gpu);
        if (before.pending_free_bytes || before.stranded_bytes || before.ssd_bytes < width) {
            reply = "reason=not_quiet";
            return -1;
        }
        std::string why;
        const auto p0 = grow_time_ns();
        if (!h_.plan(g->plan, width, why)) {
            reply = "reason=" + why;
            return -1;
        }
        const auto p1 = grow_time_ns();
        g->start_places_gen = g->plan.places_gen;
        g->start_layout_gen = g->plan.layout_gen;
        if (!h_.observe(g->samples[0], Step::Allocate, width, g->reserve_bytes, g->homes_reserve)) {
            reply = "reason=allocation_budget";
            return -1;
        }
        g->alloc = (g->plan.bytes + kGrowUnit - 1) / kGrowUnit * kGrowUnit;
        PrepJob job;
        job.path = g->plan.path;
        job.region_bytes = g->plan.bytes;
        for (const auto& it : g->plan.items) job.items.push_back({it.file, it.size, it.at});
        job.register_here = mode == 1;
        job.device = mode == 1 ? h_.device : -1;
        job.pace = p.pace;
        job.reserve_ram = job.reserve_commit = g->reserve_bytes;
        job.reserve_dxgi = g->alloc;
        State* gp = g.get();
        // the worker's copy of the observation: it reads gp's start values (written before the thread starts) and
        // writes samples[Register] (read by the engine only after join)
        job.admit_register = [this, gp] {
            return h_.observe(gp->samples[Step::Register], Step::Register, gp->width, gp->reserve_bytes,
                              gp->homes_reserve);
        };
        if (h_.unpub) {
            h_.unpub->clear();
            h_.unpub->reset_counts();
            UnpubRange* u = h_.unpub;
            job.on_region = [u](const detail::HomeRegion& r) {
                if (r.arena) u->set_host((uintptr_t) r.arena, (uintptr_t) r.arena + (uintptr_t) r.alloc_bytes);
                if (r.device) u->set_device((uintptr_t) r.device, (uintptr_t) r.device + (uintptr_t) r.alloc_bytes);
            };
        }
        if (!g->prep.start(std::move(job), why)) {
            reply = "reason=prep_" + why;
            return -1;
        }
        g->start_exit = grow_time_ns();
        g->start_pause_ns = g->start_exit - g->start_enter;
        std::ostringstream o;
        o << "phase=started width_mib=" << (width >> 20) << " reserve_mib=" << (g->reserve_bytes >> 20)
          << " join_ns=" << t[0] - d0 << " commit_ns=" << t[1] - t[0] << " pending_ns=" << t[2] - t[1]
          << " xq_ns=" << t[3] - t[2] << " device_ns=" << t[4] - t[3] << " drain_ns=" << t[5] - t[4]
          << " check_ns=" << t[6] - t[5] << " plan_ns=" << p1 - p0 << " gap_us=" << p.pace.gap_us
          << " cap_bps=" << p.pace.cap_bps;
        for (int i : {3, 0}) {
            const auto& sm = g->samples[i];
            o << " nvml_at" << i << "=" << sm.nvml_at << " ram_at" << i << "=" << sm.ram_at << " commit_at" << i << "="
              << sm.commit_at << " dxgi_at" << i << "=" << sm.dxgi_at << " host_free" << i << "=" << sm.ram
              << " decided_at" << i << "=" << sm.decided_at;
        }
        g_ = std::move(g);
        reply = o.str() + prep_words(*g_);   // the worker's fields are not read here (not joined)
        return 0;
    }
    State& g = *g_;
    ++g.boundaries;
    if (!g.dropped.empty()) {   // a RAM or VRAM command took priority: already given back
        reply = "reason=" + g.dropped + prep_words(g) + drop_words(last_drop_);
        g_.reset();
        return -1;
    }
    // ------------------------------------------------------------------------------------------ 2. preparing
    const PrepState st = g.prep.state();
    if (st == PrepState::Running) {
        scan_unpublished(g);
        reply = "phase=preparing";
        return 0;
    }
    const auto now = grow_time_ns();
    if (!g.ready_seen_ns) g.ready_seen_ns = now;
    g.prep.join();
    if (st == PrepState::Fatal) {
        const std::string what = "background " + g.prep.result().reason;
        die(what.c_str());
    }
    if (st != PrepState::Ready) {
        const std::string why = g.prep.result().reason.empty() ? std::string("failed") : g.prep.result().reason;
        drop(why.c_str());
        reply = "reason=" + why + prep_words(g) + drop_words(last_drop_);
        g_.reset();
        return -1;
    }
    if (now - g.ready_seen_ns > p.hold_ns) {
        drop("hold_expired");
        reply = "reason=hold_expired" + prep_words(g) + drop_words(last_drop_);
        g_.reset();
        return -1;
    }
    if (!safe || now - g.ready_seen_ns < p.publish_delay_ns) {
        scan_unpublished(g);
        reply = "phase=waiting";
        return 0;
    }
    // ------------------------------------------------------------------------------------------ 3. publish
    detail::HomeRegion& r = *g.prep.region();
    int64_t t[7];
    const auto start = grow_time_ns();
    h_.drain(true, t);
    const auto before = src_.ram_stats(h_.on_gpu);
    if (before.pending_free_bytes || before.stranded_bytes) {
        drop("not_quiet");
        reply = "reason=not_quiet" + prep_words(g) + drop_words(last_drop_);
        g_.reset();
        return -1;
    }
    int64_t register_ns = 0, alias_ns = 0;
    if (g.mode == 2) {   // mode B: the registration and the alias here, inside the boundary
        if (!h_.observe(g.samples[Step::Register], Step::Register, g.width, g.reserve_bytes, src_.homes_reserve())) {
            drop("registration_budget");
            reply = "reason=registration_budget" + prep_words(g) + drop_words(last_drop_);
            g_.reset();
            return -1;
        }
        const PrepState rs = g.prep.register_now();
        register_ns = g.prep.result().register_ns;
        alias_ns = g.prep.result().alias_ns;
        if (rs != PrepState::Ready) {
            const std::string what = "boundary " + g.prep.result().reason;
            die(what.c_str());
        }
    }
    // diagnostics: no place points into the region before its publication (a full scan), and no routed entry was
    // served from it meanwhile
    const uintptr_t h0 = (uintptr_t) r.arena, h1 = h0 + (uintptr_t) r.alloc_bytes;
    const uintptr_t dv0 = (uintptr_t) r.device, dv1 = dv0 ? dv0 + (uintptr_t) r.alloc_bytes : 0;
    int64_t pre_places = -1, post_places = -1;
    uint64_t unpub_hits = 0, unpub_checked = 0;
    if (h_.unpub && h_.scan) {
        pre_places = h_.scan(h0, h1, dv0, dv1);
        ++g.scans;
        g.scan_hits += pre_places;
        unpub_hits = h_.unpub->hits.load();
        unpub_checked = h_.unpub->checked.load();
        if (pre_places || unpub_hits) die("unpublished_reference");
    }
    Step step;
    int64_t publish_fresh_at = 0;
    // C-1: grow_publish asks admit(Publish) after it checked each planned expert again (kept_bytes known) and
    // before anything moves; a low share is refused there, on the refusal path every other budget takes
    bool low_use = false;
    step.admit = [&](Step::Phase phase) {
        if (phase == Step::Publish && p.min_use_permille && g.plan.bytes &&
            step.kept_bytes * 1000 < g.plan.bytes * (uint64_t) p.min_use_permille) {
            low_use = true;
            return false;
        }
        return h_.observe(g.samples[phase], phase, g.width, g.reserve_bytes, src_.homes_reserve());
    };
    step.commit = [&](const std::function<void()>& publish) {
        bool live = false;
        return commit([&] {
            publish_fresh_at = grow_time_ns();
            if (!g.samples[Step::Publish].fresh(publish_fresh_at)) return;
            publish();
            live = true;
        }) && live;
    };
    std::string why;
    const bool ok = src_.grow_publish(g.plan, r, h_.on_gpu, step, why);
    if (step.fatal) die(why.c_str());
    if (!ok && low_use) why = "low_use";
    double release_ms[2]{};
    if (ok) {
        if (h_.unpub && h_.scan) {
            // the positive control: the published experts' places are found in the range now
            post_places = h_.scan(h0, h1, dv0, dv1);
        }
        if (h_.unpub) h_.unpub->clear();
        if (!g.prep.published()) die("ledger_transfer");
    } else {
        // refused (all moved, a layout change, a budget): nothing published; the region goes back (unregistered
        // and freed here, after its worker ended)
        if (h_.unpub) h_.unpub->clear();
        if (g.prep.release(release_ms) != PrepRelease::Released) die("refused_release");
    }
    if (!g.prep.close_ledgers()) die("ledger");
    const auto led = g.prep.ledgers().snapshot();
    if (!led.balanced()) die("ledger");
    const auto after = src_.ram_stats(h_.on_gpu);
    uint64_t kept_ssd = 0;
    const uint64_t page = std::max<uint64_t>(1, basalt::platform::system_page_size());
    for (const auto& pl : step.placed) kept_ssd += detail::cache_complement_stride(pl.bytes, page);
    if (after.pending_free_bytes || after.stranded_bytes || after.fixed_bytes != before.fixed_bytes ||
        after.vram_home_bytes != before.vram_home_bytes || after.resident_bytes != before.resident_bytes + step.added ||
        after.dynamic_bytes != before.dynamic_bytes + step.added || after.ssd_bytes + kept_ssd != before.ssd_bytes ||
        after.pinned_bytes != before.pinned_bytes + step.added ||
        after.physical_bytes != before.physical_bytes + (ok ? step.allocated : 0) ||
        after.ssd_experts + (int64_t) step.count != before.ssd_experts ||
        after.regions != before.regions + (ok ? 1 : 0) || ok != (step.added != 0) ||
        (ok && src_.places_generation() != step.gen + 1) ||
        (ok && (led.ram.transferred != g.alloc || led.commit.transferred != g.alloc || led.dxgi.transferred != g.alloc)))
        die("after_stats");
    std::string check;
    if (!src_.check_places(check)) die("after_places");
    const auto checked = grow_time_ns();
    std::string diag;
    int64_t diag_ns = 0;
    if (ok && h_.published) h_.published(step, diag, diag_ns);
    const uint64_t unused = ok && step.allocated > step.kept_bytes ? step.allocated - step.kept_bytes : 0;
    std::ostringstream out;
    out << "reason=" << (ok ? "ok" : why) << " width_mib=" << (g.width >> 20)
        << " reserve_mib=" << (g.reserve_bytes >> 20) << " publish_fresh_at=" << publish_fresh_at
        << " diag=" << (diag.empty() ? 0 : 1) << " diag_ns=" << diag_ns
        << " before_resident=" << before.resident_bytes << " resident=" << after.resident_bytes
        << " before_dynamic=" << before.dynamic_bytes << " dynamic=" << after.dynamic_bytes
        << " before_physical=" << before.physical_bytes << " physical=" << after.physical_bytes
        << " fixed=" << before.fixed_bytes << " added_bytes=" << step.added << " alloc_bytes=" << step.allocated
        << " loaded_experts=" << step.count << " skipped_experts=" << step.skipped
        << " skipped_ram=" << step.skipped_ram << " skipped_gpu=" << step.skipped_gpu
        << " kept_bytes=" << step.kept_bytes << " unused_bytes=" << unused << " unused_dxgi_bytes=" << unused
        << " use_permille=" << (g.plan.bytes ? step.kept_bytes * 1000 / g.plan.bytes : 0)
        << " min_use_permille=" << p.min_use_permille
        << " read_bytes=" << step.read << " buffered=0 before_gen=" << step.gen
        << " places_gen=" << src_.places_generation() << " layout_gen=" << src_.layout_generation()
        << " before_pinned=" << before.pinned_bytes << " pinned=" << after.pinned_bytes
        << " before_regions=" << before.regions << " regions=" << after.regions << " vram_home=" << after.vram_home_bytes
        << " stranded=" << after.stranded_bytes << " pending_free=" << after.pending_free_bytes
        << " ssd_experts=" << after.ssd_experts << " file_reads=" << src_.file_reads()
        << " admission_ns=" << g.start_enter << " join_ns=" << t[0] - start << " commit_ns=" << t[1] - t[0]
        << " pending_ns=" << t[2] - t[1] << " xq_ns=" << t[3] - t[2] << " device_ns=" << t[4] - t[3]
        << " drain_ns=" << t[5] - t[4] << " sync_ns=" << t[5] - start << " places_check_ns=" << t[6] - t[5]
        << " plan_ns=0 alloc_ns=0 read_ns=0 register_ns=" << register_ns << " alias_ns=" << alias_ns
        << " validate_ns=" << step.validate_ns << " publish_ns=" << step.publish_ns
        << " published_ns=" << step.published_ns << " unregister_ns=" << (int64_t) (release_ms[0] * 1e6)
        << " free_ns=" << (int64_t) (release_ms[1] * 1e6) << " post_check_ns=" << checked << " cleanup_ns=0"
        << " check_ns=" << (ok ? checked - step.published_ns : 0) << " stats_ns=" << grow_time_ns() - checked
        << " start_pause_ns=" << g.start_pause_ns << " pre_publish_places=" << pre_places
        << " post_publish_places=" << post_places << " unpub_routed_hits=" << unpub_hits
        << " unpub_routed_checked=" << unpub_checked;
    int i = 0;
    for (const auto& sm : g.samples) {
        out << " nvml_at" << i << "=" << sm.nvml_at << " ram_at" << i << "=" << sm.ram_at
            << " commit_at" << i << "=" << sm.commit_at << " dxgi_at" << i << "=" << sm.dxgi_at
            << " nvml_free" << i << "=" << sm.nvml << " host_free" << i << "=" << sm.ram
            << " commit_free" << i << "=" << sm.commit << " commit_limit" << i << "=" << sm.limit
            << " dxgi_free" << i << "=" << sm.dxgi << " decided_at" << i << "=" << sm.decided_at;
        ++i;
    }
    reply = out.str() + prep_words(g) + " " + (h_.ram_words ? h_.ram_words() : std::string());
    g_.reset();
    return ok ? 1 : -1;
}

}  // namespace basalt::core
