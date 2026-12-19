"""One manual decode growth reservation per process engine, surviving a pump restart."""
import queue
import threading
from contextlib import contextmanager

from serve.engine.errors import EngineDied

# The widths a manual decode growth takes (MiB): explicit, never any other size.
WIDTHS = (64, 128, 256)
# P8-1 D-1: the widths a growth under DFlash2 takes (the engine's ram_mid_grow_spec): 64 MiB only for now.
SPEC_WIDTHS = (64,)

# The RAM tier's figures the engine's ram_words() prints (src/models/qwen4exp/serve/memory.cpp): the only keys of a
# growth reply that may update the engine's INFO facts. A growth reply also carries its own one-off diagnostics
# (ram_at0..3, dxgi_at0..3, dxgi_free0..3, ...); those stay in the reply and never reach /v1/status.
RAM_WORDS_KEYS = frozenset((
    "ram_elastic", "ram_mid", "ram_resident_mib", "ram_fixed_mib", "ram_dynamic_mib", "ram_vram_home_mib",
    "ram_stranded_mib", "ram_stranded_regions", "ram_physical_mib", "ram_min_mib", "ram_max_mib", "ram_pinned_mib",
    "ram_ssd_mib", "ram_ssd_experts", "ram_regions", "ram_changes", "ram_step_mib", "dxgi_known", "dxgi_budget_mib",
    "dxgi_usage_mib", "dxgi_allowance_mib", "ram_pending_free_mib", "ram_async_frees", "ram_async_free_max_ms",
    "ram_deferred_free", "ram_cache_reclaim", "ram_free_queued", "ram_free_done", "ram_free_failed", "ram_free_seq",
))

_MIB = 1 << 20
_UNIT = 2 << 20
_LOADER_BOUND = 256 * _MIB + 128 * 1024
_MARGIN = 64 * _MIB


def reserve_mib(delta_mib):
    """What a growth of `delta_mib` holds while it runs (core::grow_reserve_bytes): its allocation (2 MiB units), the
    page tracking (1/36), the loader's raw staging bound and a 64 MiB margin, rounded up to a MiB (64: 386, 128: 452,
    256: 584)."""
    alloc = (delta_mib * _MIB + _UNIT - 1) // _UNIT * _UNIT
    raw = alloc + (alloc + 35) // 36 + _LOADER_BOUND + _MARGIN
    return (raw + _MIB - 1) // _MIB


def capable(engine):
    """spec=0's decode growth (the engine's INFO ram_mid_grow=1, spec=1): unchanged by P8-1 D-1."""
    info = getattr(engine, "info", {}) or {}
    needed = ("ram_mid_grow", "ram_mid", "ram_elastic", "continuous", "batch_slots", "spec")
    return all(type(info.get(k)) is int and info[k] == 1 for k in needed) and engine.engine_id() is not None


def capable_spec(engine):
    """P8-1 D-1: the decode growth under DFlash2 (INFO ram_mid_grow_spec=1, from --exp ram_mid_grow_spec=1): one slot of
    a continuous engine, a drafter's window of 8 rows (spec=8 only: P8-1 D-2, as the engine's GrowSpecCaps), no suffix
    drafter (lookup=0) and never with spec=0's word."""
    info = getattr(engine, "info", {}) or {}
    needed = ("ram_mid_grow_spec", "ram_mid", "ram_elastic", "continuous", "batch_slots")
    spec, lookup, plain = info.get("spec"), info.get("lookup"), info.get("ram_mid_grow", 0)
    return (all(type(info.get(k)) is int and info[k] == 1 for k in needed) and
            type(spec) is int and spec == 8 and type(lookup) is int and lookup == 0 and
            type(plain) is int and plain == 0 and engine.engine_id() is not None)


def widths(engine):
    """The widths the engine's capability takes: spec=0's, DFlash2's (64 only), or none."""
    return WIDTHS if capable(engine) else SPEC_WIDTHS if capable_spec(engine) else ()


@contextmanager
def ordinary(engine, urgent=False):
    """Serialize *admission* only. No lock held over queues, pipe I/O or a wait."""
    ledger = getattr(engine, "grow_ledger", None)
    if urgent or ledger is None:
        yield True
        return
    with ledger.lock:
        admitted = ledger.pending is None
        if admitted:
            ledger.resizes += 1
    try:
        yield admitted
    finally:
        if admitted:
            with ledger.lock:
                ledger.resizes -= 1


class GrowLedger:
    def __init__(self):
        self.lock = threading.Lock()
        self.seq = self.resizes = 0
        self.active = self.pending = self.last = None

    def state(self, engine):
        with self.lock:
            # mid_decode_grow keeps its meaning (spec=0): a supervisor that knows only it sees no DFlash2 growth
            plain, spec = capable(engine), capable_spec(engine)
            enabled = plain or spec
            active = self.active if enabled and self.active and self.active[0] is engine.proc else None
            return {"mid_decode_grow": plain, "mid_decode_grow_spec": spec,
                    "grow_widths_mib": list(WIDTHS if plain or not spec else SPEC_WIDTHS),
                    "request_epoch": active[1] if active else None,
                    "slot_epoch": active[2] if active else None, "last_grow": self.last,
                    "grow_reserved_mib": reserve_mib(self.pending[1]["delta_mib"]) if self.pending else 0}

    def route(self, engine, proc, kind, facts):
        with self.lock:
            if kind in ("BDONE", "EOF"):
                if self.active and self.active[0] is proc:
                    self.active = None
                if kind == "EOF" and self.pending and self.pending[0] is proc:
                    self.last = {**self.pending[1], "status": "unknown", "reason": "child_exit"}
                    self.pending[2].put(self.last)
                return
            if engine.proc is not proc:
                return
            if kind == "RAM_GROW_ACTIVE":
                self.active = (proc, facts.get("request_epoch"), facts.get("slot_epoch"))
                return
            if not self.pending or self.pending[0] is not proc:
                return
            _, ticket, waiter = self.pending
            if any(facts.get(k) != ticket[k] for k in ("id", "request_epoch", "slot_epoch", "delta_mib")):
                return
            if facts.get("status") == "applied":
                b, a = facts.get("added_bytes"), facts.get("alloc_bytes")
                unit = 2 << 20
                if not (type(b) is int and type(a) is int and 0 < b <= a <= ticket["delta_mib"] << 20 and
                        a == (b + unit - 1) // unit * unit and
                        all(type(facts.get(k)) is int and facts[k] > 0 for k in
                            ("token_index", "enter_ns", "published_ns", "post_check_ns", "loaded_experts")) and
                        facts["enter_ns"] <= facts["published_ns"] <= facts["post_check_ns"] and
                        all(type(facts.get(k)) is int and type(facts.get("before_" + k)) is int and
                            facts[k] - facts["before_" + k] == d
                            for k, d in (("resident", b), ("dynamic", b), ("physical", a))) and
                        type(facts.get("before_gen")) is int and facts.get("places_gen") == facts["before_gen"] + 1):
                    return  # incomplete publication evidence: keep the reservation
                # only the RAM tier's own figures: never the growth's one-off diagnostics (ram_at0, dxgi_free0, ...)
                figures = {k: v for k, v in facts.items() if k in RAM_WORDS_KEYS}
                if hasattr(engine, "ram_info_update"):   # P8-1: an older reading never undoes a RAM_FREE line
                    engine.ram_info_update(proc, figures)
                else:
                    engine.info.update(figures)
            elif facts.get("status") != "refused" or not facts.get("reason"):
                return
            self.last = {**facts, **ticket}
            self.pending = None
            waiter.put(self.last)

    def ask(self, svc, body, timeout=120.0):
        engine = svc.engine
        if (set(body) != {"engine_id", "request_epoch", "slot_epoch", "delta_mib"} or
                not isinstance(body["engine_id"], str) or not body["engine_id"] or
                any(type(body[k]) is not int or not 0 < body[k] < 1 << 64
                    for k in ("request_epoch", "slot_epoch", "delta_mib")) or body["delta_mib"] not in WIDTHS):
            raise ValueError("expected engine_id, positive request_epoch and slot_epoch, delta_mib 64, 128 or 256")
        r, s, w = body["request_epoch"], body["slot_epoch"], body["delta_mib"]
        with self.lock:
            if (self.pending or self.resizes or svc.ram_queued is not None or svc.vram_queued is not None or
                    getattr(svc, "expert_switching", False)):
                return {"status": "busy"}
            allowed = widths(engine)
            if not allowed:
                return {"status": "unsupported"}
            if w not in allowed:   # DFlash2: 64 MiB only; never sent
                return {"status": "unsupported", "reason": "width"}
            if svc.status.get("queued") or len(svc.live_reqs) > 1:
                return {"status": "busy"}
            if not svc.live_reqs and not svc.status.get("busy"):
                return {"status": "stale"}
            proc, lock = engine.proc, engine.wlock
            if (body["engine_id"] != engine.engine_id() or not self.active or self.active[0] is not proc or
                    self.active[1:] != (r, s) or engine.proc is not proc):
                return {"status": "stale"}
            self.seq += 1
            ticket = {**body, "id": self.seq}
            waiter = queue.Queue()
            self.pending = (proc, ticket, waiter)
            self.last = {**ticket, "status": "reserved", "reserved_mib": reserve_mib(w)}
        try:
            engine._send(f"RAM_MID_GROW {ticket['id']} {r} {s} {w}", target=(proc, lock))
            return waiter.get(timeout=timeout)
        except (queue.Empty, EngineDied):
            with self.lock:
                if not waiter.empty():
                    return waiter.get_nowait()
                self.last = {**ticket, "status": "unknown", "reason": "no_reply"}
                return self.last
