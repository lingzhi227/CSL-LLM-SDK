"""Resident device sessions: one program load, then turns of one conversation, its KV and GDN state on the
device (the device side of serve/). Everything is token ids; the chat template and tokenizer are the
caller's.

    s = open_session("wafer", plan=PLAN, artifact=ARTIFACT, model=MODEL_DIR, log=print)   # or "stub"
    for tok in s.turn(ids, max_new=512):         # ids: this turn's new tokens only
        tok.id, tok.index, tok.position, tok.tsc, tok.cycles
    s.last_turn                                   # n_prompt, n_generated, prefill / decode cycles, finish ...
    s.new_conversation()                          # rc1: ResetUnsupported (reload with allow_reload=True)
    s.close()

A turn feeds the token the last turn ended on (`pending_token`: its EOS or its last token, which the wafer
made but did not take as an input), then `ids`, then the wafer's own tokens, up to max_new generated or a
generated EOS. Positions: position after = position before + passes; a turn that does not fit in the KV
cache raises ContextFull before it runs, and max_new is clipped to what fits (finish "context").
The generator yields every generated token as the corner logs it, and a progress Token (id None) every
PROGRESS_EVERY prompt positions. It must be run to its end; if it is closed early, the turn is stopped
(stop_turn) and drained first, so the conversation stays exact.

One caller at a time: turn / new_conversation / close take a re-entrant lock. Every device call happens in
the calling thread (the SDK runtime's calls must stay on one thread: call everything from the main
thread); stop_turn() may be called from any thread. No timers: max_hold_s is checked when a call starts
(the session then closes itself and raises SessionClosed); heartbeat() gives the caller a status line to
log while idle (watchdogs). install_signals=True turns SIGTERM into KeyboardInterrupt in the main thread;
close() also runs at exit.

Backends: WaferSession (CS-3: host/wafer_device.open_wafer + the closed loop of host/closed_loop.py) and
StubSession (host/corner_model.CornerModel: the same corner protocol and the rc1 wafer's timing, with a
scripted reply; no SDK, no torch).
"""
from __future__ import annotations

import atexit
import json
import signal
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Union

CLOCK_HZ = 749e6                 # the WSE-3 clock the corner's TSC counts
PROGRESS_EVERY = 1024            # prompt positions per progress Token


class SessionError(RuntimeError):
    pass


class ContextFull(SessionError):
    """The turn does not fit in what is left of the KV cache."""


class SessionClosed(SessionError):
    """The session was closed (by close(), an error or max_hold_s)."""


class ResetUnsupported(SessionError):
    """This build cannot start a new conversation without reloading (rc1); see new_conversation()."""


@dataclass(frozen=True)
class Token:
    id: Optional[int]             # the token; None for a prompt progress event
    index: Optional[int]          # generated index in this turn (0 = the first); None for progress
    position: int                 # the position of the pass that made it (its input's position)
    q: int                        # the pass's index in the turn
    tsc: int                      # the corner's TSC when it was made (32-bit, wraps every 5.7 s at 749 MHz)
    cycles: Optional[int]         # TSC difference to the turn's previous pass (mod 2^32); None for pass 0


class Session:
    def __init__(self, dev, release: Callable[[], None], info: dict, eos_ids: Sequence[int], log=None,
                 max_hold_s: Optional[float] = None, reopen: Optional[Callable[[], tuple]] = None,
                 install_signals: bool = False):
        self.dev, self._release, self.info = dev, release, dict(info)
        self.eos_ids = tuple(int(t) for t in eos_ids)
        self.log = log or (lambda m: None)
        self.max_hold_s, self._reopen = max_hold_s, reopen
        self.pending_token: Optional[int] = None
        self.last_turn: Optional[dict] = None
        self.turns, self.state, self.last_error = 0, "idle", None
        self.t_open = self.t_idle = time.monotonic()
        self._lock, self._stop = threading.RLock(), threading.Event()
        self.info.setdefault("capacity", self.capacity)
        ref = weakref.ref(self)
        atexit.register(lambda: ref() is not None and ref().close())
        if install_signals and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _raise_interrupt)

    # ---------------------------------------------------------------- state
    @property
    def capacity(self) -> int:
        return int(self.dev.kv_capacity)

    @property
    def position(self) -> int:
        return int(self.dev.next_position)

    @property
    def context_left(self) -> int:
        return self.capacity - self.position

    def status(self) -> dict:
        now = time.monotonic()
        return dict(state=self.state, turns=self.turns, position=self.position, capacity=self.capacity,
                    held_s=round(now - self.t_open, 1), idle_s=round(now - self.t_idle, 1) if self.state == "idle" else 0.0,
                    pending_token=self.pending_token, last_error=self.last_error, backend=self.info.get("backend"))

    def heartbeat(self) -> str:
        st = self.status()
        line = (f"session {st['state']}: idle {st['idle_s']:.0f} s, held {st['held_s']:.0f} s, "
                f"position {st['position']} / {st['capacity']}, turns {st['turns']}")
        self.log(line)
        return line

    def _usable(self):
        if self.state == "closed":
            raise SessionClosed(f"session closed ({self.last_error or 'by close()'})")
        if self.max_hold_s is not None and time.monotonic() - self.t_open > self.max_hold_s:
            self.last_error = f"max_hold_s {self.max_hold_s:.0f} s reached"
            self.close()
            raise SessionClosed(self.last_error)

    # ---------------------------------------------------------------- turns
    def stop_turn(self):
        """Ask the running turn to stop (any thread): the corner's budget is lowered to the pass in flight
        once the first token is out; the turn's generator then ends with finish "stopped"."""
        self._stop.set()

    def turn(self, ids: Sequence[int], max_new: int, eos_ids: Optional[Sequence[int]] = None) -> Iterator[Token]:
        """One turn (see the module docstring). Raises ContextFull / SessionClosed before it runs."""
        with self._lock:
            self._usable()
            fed = ([self.pending_token] if self.pending_token is not None else []) + [int(t) for t in ids]
            if not fed:
                raise SessionError("an empty first turn")
            if max_new < 1:
                raise SessionError("max_new must be at least 1")
            if len(fed) > self.context_left:
                raise ContextFull(f"{len(fed)} positions > {self.context_left} left of {self.capacity}")
            n_new = min(max_new, self.context_left - len(fed) + 1)
        return self._turn(fed, n_new, n_new < max_new, self.eos_ids if eos_ids is None else tuple(eos_ids))

    def _turn(self, fed: List[int], n_new: int, clipped: bool, eos: Sequence[int]) -> Iterator[Token]:
        with self._lock:
            self._usable()
            self.state, self._stop = "running", threading.Event()
            n_prompt, p0 = len(fed), self.position
            n_pass = n_prompt + n_new - 1
            stream = self.dev.stream_closed(fed, n_pass, eos, stop=self._stop.is_set)
            prev, pre, dec, n_gen, last, closing = None, 0, 0, 0, None, False
            try:
                for q, tok, ts in stream:
                    cyc = None if prev is None else (ts - prev) % (1 << 32)
                    prev, last = ts, tok
                    if q >= n_prompt - 1:
                        index = q - (n_prompt - 1)
                        n_gen += 1
                        if index == 0:
                            pre += cyc or 0
                        else:
                            dec += cyc
                        out = Token(tok, index, p0 + q, q, ts, cyc)
                    else:
                        pre += cyc or 0
                        if (p0 + q + 1) % PROGRESS_EVERY != 0:
                            continue
                        out = Token(None, None, p0 + q, q, ts, cyc)
                    if closing:
                        continue
                    try:
                        yield out
                    except GeneratorExit:
                        closing = True                  # the caller stopped listening: stop and drain
                        self._stop.set()
            except BaseException as e:                  # the device's state is unknown: release it
                self.last_error = f"{type(e).__name__}: {e}"
                self.close()
                raise
            finally:
                t = getattr(self.dev, "last_stream", None) or {}
                passes = t.get("passes", 0)
                if passes:
                    self.pending_token = int(last)
                finish = {"eos": "eos", "stopped": "stopped"}.get(t.get("stop"), "context" if clipped else "length")
                self.last_turn = dict(n_prompt=n_prompt, n_generated=n_gen, passes=passes, prefill_cycles=pre,
                                      decode_cycles=dec, host_s=t.get("host_s"), finish=finish,
                                      position=self.position, first_position=p0, refills=t.get("refills"))
                self.turns += 1
                if self.state == "running":
                    self.state = "idle"
                self.t_idle = time.monotonic()
                self.log(f"turn {self.turns}: {n_prompt} fed, {n_gen} generated, finish {finish}, "
                         f"position {self.position} / {self.capacity}")
            if closing:
                return

    # ---------------------------------------------------------------- conversations
    def new_conversation(self, allow_reload: bool = False):
        """Positions, GDN / conv state and KV fill back to an empty conversation. info["reset"]: "onchip"
        does it in place (the position tag and zero GDN state uploads: WaferDevice.reset_conversation, about a
        second); "reload" (rc1, which latches positions at f_init) raises ResetUnsupported unless
        allow_reload, which releases the system and loads the program again (minutes)."""
        with self._lock:
            self._usable()
            if self.info.get("reset") == "onchip":
                self.dev.reset_conversation()
            elif allow_reload and self._reopen is not None:
                self.log("new conversation: releasing and reloading the program")
                self._release()
                self.dev, self._release = self._reopen()
            else:
                raise ResetUnsupported("this build latches positions at f_init: a new conversation needs a "
                                       "reload (new_conversation(allow_reload=True))")
            self.pending_token, self.last_turn = None, None
            self.t_idle = time.monotonic()

    def close(self):
        """Release the device (idempotent)."""
        with self._lock:
            if self.state == "closed":
                return
            self.state = "closed"
            try:
                self._release()
            finally:
                self.log(f"session closed after {time.monotonic() - self.t_open:.0f} s, {self.turns} turns")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


# ---------------------------------------------------------------- backends
class WaferSession(Session):
    @classmethod
    def open(cls, plan, artifact, model_dir, log=None, max_hold_s: Optional[float] = None,
             install_signals: bool = False) -> "WaferSession":
        """Take a CS-3 system, load the program and every weight, arm it (host/wafer_device.open_wafer)."""
        from host.checkpoint import Checkpoint
        from host.config import ModelConfig
        from host.wafer_device import open_wafer
        model_dir = Path(model_dir)
        cfg, ckpt = ModelConfig.load(model_dir), Checkpoint(model_dir)

        def load():
            t = time.monotonic()
            dev, release = open_wafer(plan, artifact, ckpt, log=log)
            assert dev.embed and dev.head, "a session needs the closed-loop program (gen/wafer.py --head --embed)"
            (log or (lambda m: None))(f"session: program loaded in {time.monotonic() - t:.0f} s")
            return dev, release

        dev, release = load()
        R, M, E = dev.loop_sizes()
        info = dict(backend="wafer", plan=str(plan), artifact=str(artifact),
                    reset="onchip" if dev.can_reset else "reload", prompt_ring=R,
                    log_ring=M, eos_max=E, clock_hz=CLOCK_HZ)
        return cls(dev, release, info, cfg.eos_ids, log=log, max_hold_s=max_hold_s, reopen=load,
                   install_signals=install_signals)


def default_reply() -> List[int]:
    """The stub's canned reply: sunny_morning's reply ids without the EOS (host/workloads)."""
    p = Path(__file__).resolve().parent / "workloads" / "sunny_morning.json"
    try:
        return [int(t) for t in json.loads(p.read_text())["expected_ids"]][:-1]
    except (OSError, KeyError, ValueError):
        return list(range(1000, 1032))


class StubSession(Session):
    @classmethod
    def open(cls, capacity: int = 18_496, eos_ids: Sequence[int] = (248046, 248044),
             reply: Union[None, Sequence[int], Callable[[List[int]], Sequence[int]]] = None,
             speed: float = 1.0, rate_tok_s: Optional[float] = None, load_s: float = 1.0, reload_s: float = 0.0,
             rings: Sequence[int] = (2048, 2048), log=None, max_hold_s: Optional[float] = None,
             install_signals: bool = False) -> "StubSession":
        """The session API without hardware: each turn's reply is `reply(conversation ids)` (or the fixed
        list; default: sunny_morning's reply), then eos_ids[0]; passes take the rc1 wafer's time at their
        position (scaled by speed; 0: instant) or 1 / rate_tok_s. reload_s > 0 makes new_conversation
        behave as on rc1 (info reset "reload", allow_reload needed, that long)."""
        from host.corner_model import CornerModel
        fixed = default_reply() if reply is None else reply
        script: dict = {}

        def next_token(inputs, q, n_prompt):
            if q < n_prompt - 1:
                return 0                                      # a prompt pass: its token is not used
            if q == n_prompt - 1:                             # the turn's first generated token
                script["ids"] = list(fixed(list(inputs)) if callable(fixed) else fixed)
            k = q - (n_prompt - 1)
            ids = script["ids"]
            return int(ids[k]) if k < len(ids) else int(eos_ids[0])

        def load():
            time.sleep(load_s if not script.get("loaded") else reload_s)
            script["loaded"] = True
            dev = CornerModel(next_token, capacity=capacity, rings=rings, speed=speed, rate_tok_s=rate_tok_s,
                              clock_hz=CLOCK_HZ, log=log)
            return dev, (lambda: None)

        dev, release = load()
        R, M, E = dev.loop_sizes()
        info = dict(backend="stub", reset="reload" if reload_s > 0 else "onchip", prompt_ring=R, log_ring=M,
                    eos_max=E, clock_hz=CLOCK_HZ)
        return cls(dev, release, info, eos_ids, log=log, max_hold_s=max_hold_s, reopen=load,
                   install_signals=install_signals)


def open_session(backend: str = "wafer", **kw) -> Session:
    """open_session("wafer", plan=, artifact=, model=, log=, max_hold_s=, install_signals=) or
    open_session("stub", **StubSession.open keywords)."""
    if backend == "wafer":
        return WaferSession.open(kw.pop("plan"), kw.pop("artifact"), kw.pop("model"), **kw)
    if backend == "stub":
        return StubSession.open(**kw)
    raise ValueError(f"unknown backend {backend!r}")
