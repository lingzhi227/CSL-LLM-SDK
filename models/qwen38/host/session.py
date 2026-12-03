"""Resident device sessions: one program load, then turns of one conversation, its KV and GDN state on the
device (the device side of serve/). Everything is token ids; the chat template and tokenizer are the
caller's.

    s = open_session("wafer", plan=PLAN, artifact=ARTIFACT, model=MODEL_DIR, log=print)   # or "stub"
    for tok in s.turn(ids, max_new=512):         # ids: this turn's new tokens only
        tok.id, tok.index, tok.position, tok.tsc, tok.cycles
    s.last_turn                                   # n_prompt, n_generated, prefill / decode cycles, finish,
                                                  # by_position (every pass's cycles, per 1,024 positions) ...
    s.turn(ids, max_new, record=True)             # last_turn also has every pass's token and TSC (prompt too)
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

Region pipelining (a program built with gen/wafer.py --pipeline, docs/pipeline.md): the prompt's passes run up
to info["window"] at a time (None: an unpipelined program), so prefill_cycles is ~4x shorter; decode is as
before. Nothing else changes for the caller: the passes are logged in order.

MTP verify (a program built with --verify K, docs/pipeline.md §7): the same Tokens; last_turn also has the record
tools/mtp_draft_check.py reads: first_position, n_prompt, prompt_ids, the raw corner log `entries`, `emitted` (the
corner's emitted count; the ids in `emitted_ids`), `mtp_passes` (host/mtp_log.turn_acceptance's per-pass list) and
`acceptance` (its hist, tokens_per_pass, E). The host's own replay (host/closed_loop.VerifyReplay) must agree with
turn_acceptance on the emitted ids and every pass, or the turn raises AssertionError (after last_turn is set).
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
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

from host import mtp_log

CLOCK_HZ = 749e6                 # the WSE-3 clock the corner's TSC counts
PROGRESS_EVERY = 1024            # prompt positions per progress Token


def verify_acceptance(rec: dict, p0: int, n_prompt: int, K: int) -> Tuple[Optional[dict], Optional[str]]:
    """A verify turn's per-pass record from its corner log (host/mtp_log.turn_acceptance, the one derivation) and
    where the host's replay (rec: host/closed_loop stream_verify's keep) disagrees with it (None: they agree on the
    emitted ids and every pass's first position, certain token, drafts, accepted and emitted ids)."""
    entries, emitted = rec.get("entries") or [], [int(t) for t in rec.get("emitted_ids") or []]
    if not entries:
        return None, None
    try:
        acc = mtp_log.turn_acceptance(entries, p0, n_prompt, len(emitted), K)
    except Exception as e:                          # noqa: BLE001 (reported by the caller after last_turn is set)
        return None, f"turn_acceptance: {type(e).__name__}: {e}"
    if acc["emitted_ids"] != emitted:
        return acc, f"emitted ids: replay {emitted} != turn_acceptance {acc['emitted_ids']}"

    def key(r):
        return (int(r["first_position"]), int(r["certain"]), [int(d) for d in r["drafts"]], int(r["accepted"]),
                [int(t) for t in r["emitted"]])
    mine, theirs = [key(r) for r in rec.get("passes") or []], [key(r) for r in acc["passes"]]
    if mine != theirs:
        i = next((i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y), min(len(mine), len(theirs)))
        return acc, (f"pass {i} of {len(mine)} / {len(theirs)}: replay {mine[i] if i < len(mine) else None} != "
                     f"turn_acceptance {theirs[i] if i < len(theirs) else None}")
    return acc, None


def prompt_cycles(entries: Sequence[Sequence[int]], last_pp: int) -> int:
    """A verify turn's prefill cycles: its log's TSC steps from the first prompt output to the prompt's last output
    (the first generated token), as _turn_plain counts them."""
    pre = 0
    for a, b in zip(entries, entries[1:]):
        tag = int(a[1])
        if not tag & mtp_log.PROMPT_BIT or (tag & mtp_log.P_MASK) >= last_pp:
            break
        pre += (int(b[3]) - int(a[3])) % (1 << 32)
    return pre


def by_position(tscs: Sequence[int], p0: int, width: int = PROGRESS_EVERY) -> list:
    """Per band of `width` positions of the conversation: the median and max cycles of its passes (a pass's
    cycles = its corner TSC minus the previous pass's, 32-bit; prompt and generated positions alike: one
    position per pass). The pass at position p0 has no predecessor in the turn and is left out."""
    if len(tscs) < 2:
        return []
    d = [(b - a) % (1 << 32) for a, b in zip(tscs, tscs[1:])]          # d[i]: the pass at position p0 + 1 + i
    out = []
    first = p0 + 1
    start = first - first % width                                    # bands aligned to the conversation
    for b0 in range(start, first + len(d), width):
        v = sorted(d[max(0, b0 - first):b0 + width - first])
        if v:
            out.append(dict(positions=[max(b0, first), min(b0 + width, first + len(d)) - 1],
                            median=float(v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2),
                            max=int(v[-1])))
    return out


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

    def turn(self, ids: Sequence[int], max_new: int, eos_ids: Optional[Sequence[int]] = None,
             record: bool = False) -> Iterator[Token]:
        """One turn (see the module docstring). Raises ContextFull / SessionClosed before it runs. record: keep
        every pass's token and TSC, prompt passes included, in last_turn["tokens_all"] / ["tsc_all"] (tests)."""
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
        return self._turn(fed, n_new, n_new < max_new, self.eos_ids if eos_ids is None else tuple(eos_ids), record)

    def _verify(self) -> bool:
        """A verify program (gen/wafer.py --verify; with --mtp the drafts come from the MTP region)."""
        return bool((((getattr(self.dev, "head", None) or {}).get("loop")) or {}).get("verify"))

    def _turn(self, fed: List[int], n_new: int, clipped: bool, eos: Sequence[int], record: bool = False
              ) -> Iterator[Token]:
        if self._verify():
            return self._turn_verify(fed, n_new, clipped, eos)
        return self._turn_plain(fed, n_new, clipped, eos, record)

    def _turn_verify(self, fed: List[int], n_new: int, clipped: bool, eos: Sequence[int]) -> Iterator[Token]:
        """One turn of MTP verify (host/closed_loop.stream_verify): the corner issues the certain token and the MTP's
        drafts and keeps only what the main model verifies; the tokens come as the corner's log shows them. The turn
        runs to its limit or an EOS (stop_turn has no effect: the corner takes the limit at the turn's start).
        last_turn: the module docstring's MTP verify keys, and prefill / decode cycles as _turn_plain's."""
        with self._lock:
            self._usable()
            self.state, self._stop = "running", threading.Event()
            n_prompt, p0 = len(fed), self.position
            rec: dict = {}
            stream = self.dev.stream_verify(fed, p0, n_new, None, 0, eos, keep=rec)
            prev, n_gen, last, closing, dec, problem = None, 0, None, False, 0, None
            try:
                for pos, tok, ts in stream:
                    cyc = None if prev is None else (ts - prev) % (1 << 32)
                    prev, last = ts, tok
                    out = Token(tok, n_gen, pos, pos - p0, ts, cyc)
                    dec += cyc or 0                     # the first generated token's step is the prompt's
                    n_gen += 1
                    if closing:
                        continue
                    try:
                        yield out
                    except GeneratorExit:
                        closing = True                  # the caller stopped listening: the turn drains
            except BaseException as e:                  # the device's state is unknown: release it
                self.last_error = f"{type(e).__name__}: {e}"
                self.close()
                raise
            finally:
                if last is not None:
                    self.pending_token = int(last)
                emitted = [int(t) for t in rec.get("emitted_ids", [])]
                entries = rec.get("entries", [])
                finish = ("error" if rec.get("error") else "eos" if emitted and emitted[-1] in set(eos)
                          else "context" if clipped else "length")
                acc, problem = verify_acceptance(rec, p0, n_prompt, int(self.dev.head["loop"]["verify"]))
                self.last_turn = dict(n_prompt=n_prompt, n_generated=n_gen, prompt_ids=list(fed), first_position=p0,
                                      position=self.position, finish=finish, host_s=rec.get("host_s"),
                                      refills=rec.get("refills"), window=rec.get("window"), passes=len(entries),
                                      prefill_cycles=prompt_cycles(entries, p0 + n_prompt - 1), decode_cycles=dec,
                                      entries=entries, emitted=len(emitted), emitted_ids=emitted,
                                      last_verified=rec.get("last_verified"),
                                      mtp_passes=acc["passes"] if acc else [],
                                      acceptance=None if acc is None else {
                                          k: acc[k] for k in ("hist", "tokens_per_pass", "E")},
                                      replay_mismatch=problem)
                self.turns += 1
                if self.state == "running":
                    self.state = "idle"
                self.t_idle = time.monotonic()
                self.log(f"turn {self.turns} (verify): {n_prompt} fed, {n_gen} generated, "
                         f"{len(self.last_turn['mtp_passes'])} passes, E {acc['E'] if acc else None}, "
                         f"finish {finish}, position {self.position} / {self.capacity}")
            assert problem is None, f"the verify replay and host/mtp_log.turn_acceptance disagree: {problem}"

    def _turn_plain(self, fed: List[int], n_new: int, clipped: bool, eos: Sequence[int], record: bool = False
                    ) -> Iterator[Token]:
        with self._lock:
            self._usable()
            self.state, self._stop = "running", threading.Event()
            n_prompt, p0 = len(fed), self.position
            n_pass = n_prompt + n_new - 1
            stream = self.dev.stream_closed(fed, n_pass, eos, stop=self._stop.is_set)
            prev, pre, dec, n_gen, last, closing = None, 0, 0, 0, None, False
            tscs: List[int] = []                        # every pass's corner TSC: speed against context
            all_tok: List[int] = []                     # record: every pass's token
            try:
                for q, tok, ts in stream:
                    tscs.append(int(ts))
                    if record:
                        all_tok.append(int(tok))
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
                                      position=self.position, first_position=p0, refills=t.get("refills"),
                                      by_position=by_position(tscs, p0), window=t.get("window"))
                if record:
                    self.last_turn.update(tokens_all=all_tok, tsc_all=list(tscs))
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
                    log_ring=M, eos_max=E, clock_hz=CLOCK_HZ, window=dev.loop_window())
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
             rings: Sequence[int] = (2048, 2048), window: Optional[int] = None, log=None,
             max_hold_s: Optional[float] = None, install_signals: bool = False) -> "StubSession":
        """The session API without hardware: each turn's reply is `reply(conversation ids)` (or the fixed
        list; default: sunny_morning's reply), then eos_ids[0]; passes take the rc1 wafer's time at their
        position (scaled by speed; 0: instant) or 1 / rate_tok_s. reload_s > 0 makes new_conversation
        behave as on rc1 (info reset "reload", allow_reload needed, that long). window: model a region-pipelined
        program with that default window (None: unpipelined, as rc1 / rc2)."""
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
                              clock_hz=CLOCK_HZ, window=window, log=log)
            return dev, (lambda: None)

        dev, release = load()
        R, M, E = dev.loop_sizes()
        info = dict(backend="stub", reset="reload" if reload_s > 0 else "onchip", prompt_ring=R, log_ring=M,
                    eos_max=E, clock_hz=CLOCK_HZ, window=dev.loop_window())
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
