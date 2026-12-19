"""Loads only through a supervisor (server option `autoload: false`, P7-N2-3B).

With autoload on (the default, as the release) nothing changes: a request loads an unloaded model (lazy), POST /load
loads it, no token is asked for.

With autoload off the server never starts a load by itself: a generation request, a model swap or a wake that would
load is answered 503 before anything is allocated (no before_load hook, no VRAM wait, no engine start), and the
startup load is not made. POST /load (/v1/load, /models/load) loads only with a token from the supervisor in the
`X-Basalt-Load-Token` header; a missing, malformed, forged, expired or already used (or older) token is 403.

A token is `<seq>.<expires>.<hmac>`: HMAC-SHA256 of `<seq>.<expires>` under the key the supervisor gave the server in
the BASALT_LOAD_TOKEN_KEY environment variable (hex). `seq` must grow from one token to the next (a used or older
token is refused), `expires` is a Unix time at most MAX_LIFETIME_S ahead. Without a key, every token is refused."""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from contextlib import contextmanager

from serve.engine.errors import GpuBusy

TOKEN_HEADER = "X-Basalt-Load-Token"
KEY_ENV = "BASALT_LOAD_TOKEN_KEY"
MAX_LIFETIME_S = 300


class LoadRefused(GpuBusy):
    """A load the server does not start by itself (autoload off): 503 wherever a busy GPU is."""


class TokenRefused(Exception):
    """POST /load without a valid supervisor token: 403."""


def make_token(key: bytes, seq: int, expires: float) -> str:
    msg = f"{int(seq)}.{int(expires)}"
    return msg + "." + hmac.new(key, msg.encode("ascii"), hashlib.sha256).hexdigest()


def key_from_env(env=None) -> bytes | None:
    raw = (os.environ if env is None else env).get(KEY_ENV, "").strip()
    if not raw:
        return None
    try:
        key = bytes.fromhex(raw)
    except ValueError:
        return None
    return key if len(key) >= 16 else None


class LoadGate:
    def __init__(self, autoload: bool = True, key: bytes | None = None, clock=time.time):
        self.autoload, self.key, self.clock = bool(autoload), key, clock
        self.last_seq = 0
        self.lock = threading.Lock()
        self.local = threading.local()
        self.refused = 0                                # loads refused since the start (status)

    def accept(self, token: str | None) -> int:
        """Check a POST /load token and use it up; its seq. TokenRefused says why. Nothing is asked with autoload on."""
        if self.autoload:
            return 0
        if not self.key:
            raise TokenRefused(f"loads go through the supervisor, and this server has no load key ({KEY_ENV})")
        if not token:
            raise TokenRefused(f"loads go through the supervisor: {TOKEN_HEADER} is missing")
        parts = token.strip().split(".")
        if (
            len(parts) != 3
            or not (parts[0].isascii() and parts[0].isdigit())
            or not (parts[1].isascii() and parts[1].isdigit())
            or not parts[2].isascii()
        ):
            raise TokenRefused("malformed load token")
        seq, expires = int(parts[0]), int(parts[1])
        want = make_token(self.key, seq, expires).rsplit(".", 1)[1]
        if not hmac.compare_digest(want, parts[2].lower()):
            raise TokenRefused("invalid load token")
        now = self.clock()
        if expires < now:
            raise TokenRefused("expired load token")
        if expires > now + MAX_LIFETIME_S:
            raise TokenRefused("load token lives too long")
        with self.lock:
            if seq <= self.last_seq:
                raise TokenRefused("load token already used, or older than the last one")
            self.last_seq = seq
        return seq

    def is_authorized(self) -> bool:
        """Whether this thread currently holds an accepted supervisor load token."""
        return bool(getattr(self.local, "ok", False))

    @contextmanager
    def authorized(self):
        """The load this thread starts now came with an accepted token."""
        self.local.ok = True
        try:
            yield
        finally:
            self.local.ok = False

    def check(self, what: str = "load the model") -> None:
        """Before anything is allocated for a load: LoadRefused unless autoload is on or this thread holds a token."""
        if self.autoload or getattr(self.local, "ok", False):
            return
        with self.lock:
            self.refused += 1
        raise LoadRefused(f"the server does not {what} by itself (autoload is off): loads go through the supervisor")

    def status(self) -> dict:
        return {"autoload": self.autoload, "token_required": not self.autoload, "key": bool(self.key),
                "refused": self.refused}


_shared: LoadGate | None = None


def shared(autoload: bool, env=None) -> LoadGate:
    """The server's one gate (every model's service shares it), made at the first call."""
    global _shared
    if _shared is None:
        _shared = LoadGate(autoload, key_from_env(env))
    return _shared

