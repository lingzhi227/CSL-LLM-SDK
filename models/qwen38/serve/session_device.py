"""A resident device session (host/session.py) as the scheduler's slot device: one slot, one conversation.

The scheduler (serve/scheduler.py) drives a device through submit() / poll() from its own thread. A
session's device calls must all come from one thread, the main thread, where the server also takes
its signals (serve/server.py), so the work is split:

    scheduler thread   submit()  commands into an inbox; a STOP also calls session.stop_turn() at once
                       poll()    result records out of a queue
    main thread        run()     applies the inbox in order, runs each turn's generator and turns its
                                 Tokens into result records as the corner logs them; heartbeats while idle

Commands (serve/protocol.py; the one slot is index 0):
    ADMIT    a new conversation: session.new_conversation(), unless the session is still empty. A build
             that has to reload the program for it (rc1: info["reset"] == "reload") does so only with
             allow_reload, after a status note to the request; otherwise the request fails with ERROR.
    PROMPT   ids queued for the next turn. After a turn the first one must be session.pending_token (the
             token the turn ended on, which the session feeds itself), so turn() gets the rest.
    DECODE   runs the turn: every generated token becomes a RUNNING entry the moment it is logged, every
             progress Token a count-0 entry, and the generator's end the final entry (EOS, LENGTH,
             CONTEXT or STOPPED from last_turn["finish"]) whose record carries the turn's timings (info).
    STOP     session.stop_turn(): the wafer stops after the pass in flight; every token it made is still
             reported, so the scheduler's mirror of the conversation stays exact.
    reset()  (not a protocol record; Scheduler.reset) a new conversation as for ADMIT, in order with the
             commands, then done(position) once the wafer's conversation is cleared, or done(error=why).
    PARK / RESUME  not supported (the wafer holds one conversation): ERROR.

Timings (the final record's `info`, from the corner's TSC at info["clock_hz"], 749 MHz): prefill is the
turn's prompt passes up to the first token (pass 0 has no earlier TSC, so the n - 1 measured passes are
scaled to n), decode is tokens 2..n over their passes (session.last_turn), plus the host's view.
"""
import queue
import threading
import time

from serve import protocol
from serve.protocol import CONTEXT, EOS, ERROR, LENGTH, RUNNING, STOPPED, Entry, Result

FINISH_CODES = dict(eos=EOS, length=LENGTH, context=CONTEXT, stopped=STOPPED)


class _Reset:
    """Scheduler.reset's item in the inbox (applied in order with the commands, in the main thread)."""

    def __init__(self, done):
        self.done = done


class SessionDevice:
    slots = 1
    prefill_window = None               # the scheduler sends whole prompts: a turn takes all its ids at once
    continues_from_last_token = True    # a reused conversation must go on with session.pending_token
    reports_turn_info = True            # the final record carries the turn's timings (Result.info)

    def __init__(self, session, log=None, allow_reload=False, heartbeat_s=60.0, record_dir=None):
        """record_dir: write every conversation's turns there (serve/record.py; the oracle's input format)."""
        self.session = session
        self.eos_ids = tuple(session.eos_ids)
        self.max_context = int(session.capacity)
        self.allow_reload = allow_reload
        self.heartbeat_s = heartbeat_s
        self.log = log or (lambda msg: None)
        self._inbox = queue.Queue()
        self._results = queue.Queue()
        self._queued = []               # prompt ids of the next turn
        self._max_new = None            # set by DECODE: the turn is armed
        self._failed = False            # after an ERROR: PROMPT / DECODE ignored until the next ADMIT
        self._running = threading.Event()   # a turn is on the wafer (submit's STOP calls stop_turn)
        self._closing = threading.Event()
        self._seq = 0
        self._pass_id = 0
        self.closed_reason = None       # the session ended (hold time, device error): requests now fail
        self.last_error = None
        self.counters = dict(commands=0, turns=0, tokens=0, prefill_positions=0, resets=0, reloads=0, errors=0)
        self.recorder = None
        if record_dir:
            from serve.record import TurnRecorder
            self.recorder = TurnRecorder(record_dir)

    # ------------------------------------------------------------------ scheduler side (any thread)
    def submit(self, commands):
        commands = list(commands)
        if any(c.op == protocol.STOP for c in commands) and self._running.is_set():
            self.session.stop_turn()
        self._inbox.put(commands)

    def reset(self, done):
        """Clear the conversation (scheduler side): done(position) is called from the main thread once the wafer's
        conversation is cleared, or done(error=why) if it cannot be."""
        self._inbox.put([_Reset(done)])

    def poll(self, timeout):
        out = []
        try:
            out.append(self._results.get(timeout=timeout) if timeout > 0 else self._results.get_nowait())
        except queue.Empty:
            return out
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    @property
    def can_reset(self):
        """A new conversation is possible now: on chip, or by a reload that is allowed."""
        return self.allow_reload or self.session.info.get("reset") != "reload"

    def stats(self):
        return dict(self.counters, slots=1, busy_slots=int(self._running.is_set()), last_error=self.last_error,
                    closed=self.closed_reason, session=self.session.status())

    def close(self):
        """Ends run() at its next idle point (the session itself is closed by whoever opened it)."""
        self._closing.set()

    # ------------------------------------------------------------------ main thread
    def run(self, should_stop=lambda: False, poll_s=0.25):
        """Serve commands until should_stop() or close(); every session call happens here."""
        next_beat = time.monotonic() + self.heartbeat_s
        while not self._closing.is_set() and not should_stop():
            try:
                batch = self._inbox.get(timeout=poll_s)
            except queue.Empty:
                if self.heartbeat_s and time.monotonic() >= next_beat:
                    self.session.heartbeat()
                    next_beat = time.monotonic() + self.heartbeat_s
                continue
            for cmd in batch:
                self._apply(cmd)
            if self._max_new is not None:
                self._turn()
            next_beat = time.monotonic() + self.heartbeat_s

    # ------------------------------------------------------------------ commands
    def _push(self, entry, info=None, note=None):
        self._pass_id += 1
        self._results.put(Result(self._pass_id, self._seq, int(time.monotonic() * 1e6) & protocol.U32, [entry],
                                 info=info, note=note))

    def _note(self, text):
        self._push(Entry(0, [], RUNNING, self.session.position), note=text)

    def _fail(self, why):
        self.counters["errors"] += 1
        self.last_error = why
        self.log(f"request failed: {why}")
        self._queued, self._max_new, self._failed = [], None, True
        self._push(Entry(0, [], ERROR, self.session.position), note=why)

    def _apply(self, cmd):
        if isinstance(cmd, _Reset):
            self._reset(cmd.done)
            return
        self._seq = cmd.seq
        self.counters["commands"] += 1
        if self.closed_reason:
            if cmd.op == protocol.DECODE:
                self._fail(f"the CS-3 session has ended ({self.closed_reason}); restart the server")
            return
        if cmd.slot != 0:
            self._fail(f"command for slot {cmd.slot}; this device has one slot")
        elif cmd.op == protocol.ADMIT:
            self._queued, self._max_new, self._failed = [], None, False
            if self.session.position > 0 or self.session.pending_token is not None:
                self._new_conversation(for_request=True)
        elif cmd.op == protocol.PROMPT:
            if self._failed:
                return
            expect = self.session.position + len(self._queued)
            if cmd.arg0 != expect:
                self._fail(f"PROMPT at position {cmd.arg0}, the conversation is at {expect}")
            else:
                self._queued.extend(cmd.ids)
        elif cmd.op == protocol.DECODE:
            if self._failed:
                return
            if not self._queued:
                self._fail("DECODE without prompt ids")
            else:
                self._max_new = max(1, int(cmd.arg0))
        elif cmd.op == protocol.STOP:
            if self._queued or self._max_new is not None:      # a turn not started yet: drop it
                self._queued, self._max_new = [], None
                self._push(Entry(0, [], STOPPED, self.session.position))
        else:
            self._fail(f"{protocol.OP_NAMES.get(cmd.op, cmd.op)} is not supported by the wafer session")

    def _reset(self, done):
        """Scheduler.reset in the main thread: a new conversation unless the session is still empty."""
        self._queued, self._max_new, self._failed = [], None, False
        if self.closed_reason:
            done(error=f"the CS-3 session has ended ({self.closed_reason})")
            return
        why = None
        if self.session.position > 0 or self.session.pending_token is not None:
            why = self._new_conversation(for_request=False)
        if why:
            done(error=why)
        else:
            self.log(f"conversation reset by a client: position {self.session.position}")
            done(self.session.position)

    def _new_conversation(self, for_request):
        """session.new_conversation(): None when done, else why not. for_request: an ADMIT's (a reload's note
        and the failure go to the request as entries)."""
        from host.session import ResetUnsupported, SessionError
        reload = self.session.info.get("reset") == "reload"
        if reload and not self.allow_reload:
            why = ("this build cannot start a new conversation without reloading the program "
                   "(rc1: positions are latched at load). Continue the current conversation, restart the "
                   "server, or run it with --allow-reload")
            if for_request:
                self._fail(why)
            return why
        if reload:
            if for_request:
                self._note("starting a new conversation: this build reloads the program for it "
                           "(a new CS-3 job and 10-40 min of loading)")
            self.counters["reloads"] += 1
        t = time.monotonic()
        try:
            self.session.new_conversation(allow_reload=self.allow_reload)
        except ResetUnsupported as exc:
            if for_request:
                self._fail(str(exc))
            return str(exc)
        except SessionError as exc:
            self.closed_reason = f"{type(exc).__name__}: {exc}"
            why = f"the CS-3 session has ended ({self.closed_reason})"
            if for_request:
                self._fail(why)
            return why
        self.counters["resets"] += 1
        if self.recorder:
            self.recorder.new_conversation()
        self.log(f"new conversation in {time.monotonic() - t:.3f} s ({'reload' if reload else 'on chip'})")
        return None

    def _closed(self, exc):
        self.closed_reason = f"{type(exc).__name__}: {exc}"
        self._fail(f"the CS-3 session has ended ({self.closed_reason})")

    def _turn(self):
        from host.session import ContextFull, SessionClosed, SessionError
        ids, max_new = self._queued, self._max_new
        self._queued, self._max_new = [], None
        fed, p0, generated = list(ids), self.session.position, []
        pending = self.session.pending_token
        if pending is not None:
            if ids[0] != pending:
                self._fail(f"the prompt does not continue the conversation (next token {ids[0]}, the "
                           f"conversation ends on {pending})")
                return
            ids = ids[1:]
        t0, t_first, n = time.monotonic(), None, 0
        self._running.set()
        try:
            for tok in self.session.turn(ids, max_new):
                if tok.id is None:                              # prefill progress
                    self._push(Entry(0, [], RUNNING, tok.position + 1))
                    continue
                if t_first is None:
                    t_first = time.monotonic()
                n += 1
                generated.append(int(tok.id))
                self._push(Entry(0, [int(tok.id)], RUNNING, tok.position + 1))
        except ContextFull as exc:
            self._fail(f"{exc}: start a new conversation")
            return
        except SessionClosed as exc:
            self._closed(exc)
            return
        except SessionError as exc:
            self._fail(str(exc))
            return
        except Exception as exc:                # a device error: the session has released the system
            self._closed(exc)
            raise
        finally:
            self._running.clear()
        last = self.session.last_turn
        self.counters["turns"] += 1
        self.counters["tokens"] += n
        self.counters["prefill_positions"] += last["n_prompt"]
        info = self.timings(last, t_first - t0 if t_first else None, time.monotonic() - t0)
        if self.recorder:
            info["record"] = str(self.recorder.add(p0, fed, generated, last["finish"], dict(info)))
        self._push(Entry(0, [], FINISH_CODES.get(last["finish"], LENGTH), self.session.position), info=info)

    def timings(self, last, host_first_s, host_s):
        """A turn's numbers for the client: wafer prefill and decode from the corner's TSC, and context; a verify
        turn (MTP) adds mtp_tokens_per_pass, its acceptance E (tokens emitted per verify pass)."""
        hz = float(self.session.info.get("clock_hz", 749e6))
        n_p, n_g = int(last["n_prompt"]), int(last["n_generated"])
        prefill_s = last["prefill_cycles"] / hz * n_p / (n_p - 1) if n_p > 1 else None
        decode_s = last["decode_cycles"] / hz if n_g > 1 else None
        capacity, position = self.session.capacity, self.session.position
        out = dict(clock="wafer corner TSC", clock_hz=hz, backend=self.session.info.get("backend"),
                   prompt_positions=n_p, prefill_s=prefill_s,
                   prefill_tok_s=n_p / prefill_s if prefill_s else None,
                   generated=n_g, decode_s=decode_s,
                   decode_tok_s=(n_g - 1) / decode_s if decode_s else None,
                   finish=last["finish"], host_first_token_s=host_first_s, host_turn_s=host_s,
                   context_used=position, context_max=capacity, context_left=capacity - position)
        acceptance = last.get("acceptance")
        if acceptance and acceptance.get("E") is not None:
            out["mtp_tokens_per_pass"] = float(acceptance["E"])
        return out
