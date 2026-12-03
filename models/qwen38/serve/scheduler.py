"""Scheduler: requests -> conversation slots -> device commands; result records -> text streams.

One driver thread owns all slot and request state and is the only caller of the
device (submit/poll), so none of it needs locks; HTTP threads talk to it through
an inbox queue (submit, cancel) and read their request's event queue.

Policy:
* Admission is FIFO. A request goes to the idle slot whose resident history its
  prompt extends (longest match; only the new suffix is prefilled), else to an
  empty slot (ADMIT), else the least recently used idle conversation is evicted
  (ADMIT over it: its history is forgotten and re-prefilled if it comes back).
  Only strict extension counts: the GDN recurrent state cannot be rewound, so a
  history can be reused only as a whole. Requests wait when every slot is busy.
* Prompts are sent in PROMPT records with at most `prefill_window` ids in flight
  per slot (the device reports progress as cache positions), so a 128K-token prompt
  neither floods the controller's buffer nor delays other slots' commands; DECODE
  follows the last chunk. Decode fairness is the device's pass policy (one token
  per decoding slot per pass, round robin; protocol/device docs). A device whose
  turn takes the whole prompt at once (a session device: `prefill_window = None`)
  gets it in one go.
* A device that feeds the last emitted token itself at the start of the next turn
  (`continues_from_last_token`, the wafer session) can reuse a history only if the
  new prompt goes on with exactly that token.
* A device that cannot start a new conversation now (`can_reset` false: rc1 without
  --allow-reload) keeps its resident one: a request that does not continue it fails
  at once instead of replacing it.
* Limits: the device stops at EOS (248046, 248044), max_tokens and the context
  limit by itself; stop strings are matched here on the detokenized text, then
  the host finishes the request at once and sends STOP. Tokens the device emitted
  after that still count toward the resident history (they are in its cache).

Reset (Scheduler.reset, the server's POST /v1/conversation/reset): a reset waits in the same FIFO as the
requests, behind every request queued or running before it, then clears every slot's mirror and the device's
conversations: a device with reset(done) (the session device) clears its conversation in its own thread and
calls done; any other gets an ADMIT per slot.

Events per request, in order: ("delta", text)... then exactly one ("done", info)
with finish_reason (stop | length | cancelled | error), OpenAI-style usage
(prompt_tokens_details.cached_tokens = the reused history), host timing and, from
a device that reports them (`reports_turn_info`), the turn's wafer timings under
"wafer" (the done event then waits for the device's final entry). Between them,
("status", text) for device notes (e.g. a program reload) and ("progress",
{"done", "total"}) every PROGRESS_EVERY prefilled positions.
"""
import itertools
import queue
import sys
import threading
import time
from collections import deque

from serve import protocol
from serve.protocol import CONTEXT, EOS, ERROR, LENGTH, RUNNING, STOPPED

FINISH = {EOS: "stop", LENGTH: "length", CONTEXT: "length", STOPPED: "stop", ERROR: "error"}
PROGRESS_EVERY = 1024            # prefilled positions between ("progress", ...) events


class QueueFull(RuntimeError):
    pass


class ContextLengthExceeded(ValueError):
    """The prompt leaves no room in the context (start a new conversation)."""


class StopMatcher:
    """Stop strings on streamed text: emit text as soon as it cannot be the start of
    a stop string; on a match emit only what precedes it."""

    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.buf = ""

    def push(self, text):
        """-> (text safe to emit now, matched)."""
        if not self.stops:
            return text, False
        buf = self.buf + text
        hits = [i for i in (buf.find(s) for s in self.stops) if i >= 0]
        if hits:
            self.buf = ""
            return buf[:min(hits)], True
        keep = 0                     # longest tail of buf that some stop string starts with
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.buf = buf[len(buf) - keep:]
        return buf[:len(buf) - keep], False

    def flush(self):
        out, self.buf = self.buf, ""
        return out


class Slot:
    """Host mirror of one device slot."""

    def __init__(self, index):
        self.index = index
        self.tokens = []             # resident history: what the device's cache holds
        self.next_token = None       # the last emitted token (not in the cache): the next turn's first input
        self.request = None          # request bound to the slot until the device's final entry
        self.last_used = 0.0


class Reset:
    """A queued reset of the conversations (Scheduler.reset); wait() until the device's are cleared. Then
    `result` is dict(context=dict(used, max, left)), or `error` says why it could not be done."""

    def __init__(self):
        self._event = threading.Event()
        self.result = self.error = None
        self.t_submit = time.monotonic()
        self.t_start = None          # when it reached the device (after the replies before it)

    def complete(self, result=None, error=None):
        self.result, self.error = result, error
        self._event.set()

    def wait(self, timeout=None):
        """True when done (result or error), False on timeout."""
        return self._event.wait(timeout)


class Request:
    """One completion. Created by Scheduler.submit; read with next_event()."""

    _ids = itertools.count(1)

    def __init__(self, scheduler, prompt_ids, max_tokens, stop, detokenizer):
        self.id = next(self._ids)
        self.prompt_ids = [int(t) for t in prompt_ids]
        self.max_tokens = max_tokens
        self.stopper = StopMatcher(stop)
        self.detok = detokenizer
        self.events = queue.Queue()
        self._scheduler = scheduler
        # driver-thread state
        self.slot = None
        self.sent = 0                # prompt ids sent to the device (index into prompt_ids)
        self.position = 0            # the slot's cache length as last reported
        self.decode_sent = False
        self.device_done = False     # the device's final entry for this request arrived
        self.stop_sent = False
        self.emitted = []            # every token the device emitted for this request
        self.completion_tokens = 0   # tokens that count for the client (up to the finish)
        self.cached_tokens = 0
        self.finish_reason = None
        self.done_pending = False    # finished, the done event waits for the device's final entry
        self.wafer = None            # the device's turn timings (final record's info)
        self.error = None            # the device's error message (an ERROR final entry)
        self.progress_at = 0         # cache position of the last ("progress", ...) event
        self.t_submit = time.monotonic()
        self.t_admit = self.t_first = self.t_done = None

    @property
    def finished(self):
        return self.finish_reason is not None

    def cancel(self):
        """The client went away: stop generating (thread-safe)."""
        self._scheduler._inbox.put(("cancel", self))

    def next_event(self, timeout=None):
        """("delta", text) or ("done", info); None if nothing arrived within `timeout`."""
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None

    def __iter__(self):
        while True:
            event = self.events.get()
            yield event
            if event[0] == "done":
                return

    def usage(self):
        n = len(self.prompt_ids)
        return dict(prompt_tokens=n, completion_tokens=self.completion_tokens,
                    total_tokens=n + self.completion_tokens,
                    prompt_tokens_details=dict(cached_tokens=self.cached_tokens))

    def timing(self):
        t = dict(queue_s=(self.t_admit or self.t_done) - self.t_submit, total_s=self.t_done - self.t_submit)
        if self.t_first is not None:
            t["ttft_s"] = self.t_first - self.t_submit
            if self.completion_tokens > 1 and self.t_done > self.t_first:
                t["decode_tok_s"] = (self.completion_tokens - 1) / (self.t_done - self.t_first)
        return t


class Scheduler:
    def __init__(self, device, detokenizer_factory, eos_ids=None, max_context=None,
                 prefill_window=512, max_queue=256, poll_s=0.005, log=None):
        self.device = device
        self.new_detokenizer = detokenizer_factory
        self.eos_ids = frozenset(eos_ids or device.eos_ids)
        self.max_context = min(max_context or device.max_context, device.max_context)
        self.prefill_window = getattr(device, "prefill_window", prefill_window)     # None: whole prompts
        self.continues = bool(getattr(device, "continues_from_last_token", False))
        self.defer_done = bool(getattr(device, "reports_turn_info", False))
        self.max_queue = max_queue
        self.poll_s = poll_s
        self.log = log or (lambda msg: None)
        self.slots = [Slot(i) for i in range(device.slots)]
        self.counters = dict(requests=0, finished=0, evictions=0, prefill_tokens=0, cached_tokens=0,
                             stray_entries=0, history_mismatch=0, resets=0)
        self._inbox = queue.Queue()
        self._waiting = deque()
        self._cmds = []
        self._seq = itertools.count(1)
        self._failure = None
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)
        self._thread.start()

    # ---- client side (any thread) -------------------------------------------------------------

    def submit(self, prompt_ids, max_tokens=None, stop=()):
        """Queue a completion; returns its Request. ValueError for an impossible
        request (empty; ContextLengthExceeded: no room left in the context), QueueFull
        when overloaded."""
        if self._failure:
            raise RuntimeError(f"scheduler failed: {self._failure!r}")
        n = len(prompt_ids)
        if n == 0:
            raise ValueError("empty prompt")
        if n >= self.max_context:
            raise ContextLengthExceeded(f"the conversation has {n} tokens and the context holds {self.max_context}: "
                                        "start a new conversation")
        room = self.max_context - n + 1          # the last emitted token is not fed: n + max_tokens - 1 positions
        max_tokens = room if max_tokens is None else max(1, min(int(max_tokens), room))
        if len(self._waiting) >= self.max_queue:
            raise QueueFull(f"{len(self._waiting)} requests waiting")
        stop = [stop] if isinstance(stop, str) else list(stop or ())
        req = Request(self, prompt_ids, max_tokens, stop, self.new_detokenizer())
        self._inbox.put(("submit", req))
        return req

    def reset(self):
        """Queue a reset of every conversation (module docstring); returns its Reset."""
        if self._failure:
            raise RuntimeError(f"scheduler failed: {self._failure!r}")
        r = Reset()
        self._inbox.put(("reset", r))
        return r

    def busy(self):
        """A request is queued, running, or not yet taken in by the driver (thread-safe enough: reads only)."""
        return bool(self._waiting) or not self._inbox.empty() or any(s.request is not None for s in self.slots)

    def snapshot(self):
        return dict(self.counters, queued=len(self._waiting),
                    active=sum(1 for s in self.slots if s.request is not None),
                    resident=sum(1 for s in self.slots if s.tokens), slots=len(self.slots),
                    device=self.device.stats(), failed=repr(self._failure) if self._failure else None)

    def close(self):
        self._inbox.put(("close",))
        self._thread.join(timeout=10)

    # ---- driver thread ----------------------------------------------------------------------

    def _run(self):
        try:
            while True:
                idle = not self._waiting and not self._cmds and all(s.request is None for s in self.slots)
                if not self._drain(block=idle):
                    self._abort("the server is shutting down")
                    return
                self._admit()
                self._feed()
                if self._cmds:
                    cmds, self._cmds = self._cmds, []
                    self.device.submit(cmds)
                if any(s.request is not None for s in self.slots):
                    for res in self.device.poll(self.poll_s):
                        self._on_result(res)
        except Exception as exc:
            self._failure = exc
            print(f"[scheduler] failed: {exc!r}", file=sys.stderr, flush=True)
            for req in list(self._waiting) + [s.request for s in self.slots if s.request]:
                if isinstance(req, Reset):
                    req.complete(error=f"scheduler failed: {exc!r}")
                elif not req.finished:
                    req.finish_reason = "error"
                    req.t_done = time.monotonic()
                    req.events.put(("done", dict(finish_reason="error", error=repr(exc), usage=req.usage())))
            raise

    def _abort(self, why):
        """Finish every queued or running request with an error (close)."""
        for req in list(self._waiting) + [s.request for s in self.slots if s.request is not None]:
            if isinstance(req, Reset):
                req.complete(error=why)
            elif not req.finished:
                req.error = why
                self._finish(req, "error")
                if req.done_pending:
                    self._done(req)
        self._waiting.clear()

    def _drain(self, block):
        """Take inbox items; False on close. Blocks only when there is nothing else to do."""
        try:
            item = self._inbox.get() if block else self._inbox.get_nowait()
        except queue.Empty:
            return True
        while True:
            if item[0] == "close":
                return False
            if item[0] == "submit":
                self._waiting.append(item[1])
                self.counters["requests"] += 1
            elif item[0] == "reset":
                self._waiting.append(item[1])
            elif item[0] == "cancel":
                self._cancel(item[1])
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return True

    def _send(self, cmd):
        cmd.seq = next(self._seq) & protocol.U32
        self._cmds.append(cmd)

    def _choose_slot(self, req):
        idle = [s for s in self.slots if s.request is None]
        if not idle:
            return None, 0
        p, best = req.prompt_ids, None
        for s in idle:
            n = len(s.tokens)
            if 0 < n < len(p) and (best is None or n > len(best.tokens)) and p[:n] == s.tokens \
                    and (not self.continues or s.next_token is None or p[n] == s.next_token):
                best = s
        if best is not None:
            return best, len(best.tokens)
        empty = [s for s in idle if not s.tokens]
        if empty:
            return empty[0], 0
        victim = min(idle, key=lambda s: s.last_used)
        self.counters["evictions"] += 1
        self.log(f"slot {victim.index}: evicting an idle conversation of {len(victim.tokens)} tokens")
        return victim, 0

    def _admit(self):
        while self._waiting:
            if isinstance(self._waiting[0], Reset):
                if any(s.request is not None for s in self.slots):
                    return                              # behind the replies running now
                self._reset(self._waiting.popleft())
                continue
            slot, cached = self._choose_slot(self._waiting[0])
            if slot is None:
                return
            req = self._waiting.popleft()
            if cached == 0 and slot.tokens and not getattr(self.device, "can_reset", True):
                req.t_admit, req.device_done = time.monotonic(), True
                req.error = ("the wafer holds another conversation, and this build cannot start a new one without "
                             "reloading the program: continue that conversation, or restart the server (or run it "
                             "with --allow-reload)")
                self._finish(req, "error")
                continue
            slot.request, req.slot = req, slot
            if cached == 0:
                self._send(protocol.admit(slot.index))
                slot.tokens, slot.next_token = [], None
            req.cached_tokens = req.sent = req.position = req.progress_at = cached
            req.t_admit = time.monotonic()
            self.counters["prefill_tokens"] += len(req.prompt_ids) - cached
            self.counters["cached_tokens"] += cached

    def _reset(self, r):
        """Clear every slot's mirror and the device's conversations (module docstring)."""
        r.t_start = time.monotonic()
        self.counters["resets"] += 1
        for s in self.slots:
            s.tokens, s.next_token = [], None
        cap = self.max_context

        def done(position=0, error=None):
            r.complete(None if error else dict(context=dict(used=position, max=cap, left=cap - position)), error)
        if hasattr(self.device, "reset"):
            self.device.reset(done)
        else:
            for s in self.slots:
                self._send(protocol.admit(s.index))
            done(0)

    def _feed(self):
        for slot in self.slots:
            req = slot.request
            if req is None or req.finished or req.decode_sent:
                continue
            p = req.prompt_ids
            room = (len(p) - req.sent) if self.prefill_window is None else self.prefill_window - (req.sent - req.position)
            if room > 0 and req.sent < len(p):
                n = min(room, len(p) - req.sent)
                for cmd in protocol.prompt(slot.index, req.sent, p[req.sent:req.sent + n]):
                    self._send(cmd)
                req.sent += n
            if req.sent == len(p):
                self._send(protocol.decode(slot.index, req.max_tokens, self.max_context))
                req.decode_sent = True

    def _on_result(self, res):
        for e in res.entries:
            slot = self.slots[e.slot] if e.slot < len(self.slots) else None
            req = slot.request if slot else None
            if req is None:
                self.counters["stray_entries"] += 1
                continue
            if res.note and e.stop == ERROR:
                req.error = res.note                      # the device's reason for this request
            elif res.note and not req.finished:
                req.events.put(("status", res.note))
            req.position = e.position
            req.device_done = e.stop != RUNNING        # before the tokens: no STOP for a finished slot
            if req.device_done and res.info is not None:
                req.wafer = res.info
            if req.t_first is None and not e.tokens and e.position - req.progress_at >= PROGRESS_EVERY:
                req.progress_at = e.position              # prefill progress, for long prompts
                req.events.put(("progress", dict(done=e.position - req.cached_tokens,
                                                 total=len(req.prompt_ids) - req.cached_tokens)))
            for t in e.tokens:
                self._on_token(req, t)
            if e.stop != RUNNING:
                self._on_final(slot, req, e)

    def _on_token(self, req, token):
        req.emitted.append(token)
        if req.finished:
            return
        if req.t_first is None:
            req.t_first = time.monotonic()
        req.completion_tokens += 1
        if token in self.eos_ids:
            self._finish(req, "stop")
            return
        text, matched = req.stopper.push(req.detok.push([token]))
        if text:
            req.events.put(("delta", text))
        if matched:
            self._finish(req, "stop", matched=True)
        elif req.completion_tokens >= req.max_tokens:
            self._finish(req, "length")

    def _finish(self, req, reason, matched=False):
        """Close the client's text now; the slot stays bound until the device's final entry. The done
        event goes out now, or with the final entry when the device reports turn timings."""
        if req.finished:
            return
        if not matched and reason != "cancelled":
            text, matched = req.stopper.push(req.detok.flush())
            if not matched:
                text += req.stopper.flush()
            if text:
                req.events.put(("delta", text))
        req.finish_reason = reason
        req.t_done = time.monotonic()
        self.counters["finished"] += 1
        if self.defer_done and not req.device_done and reason != "cancelled":
            req.done_pending = True
        else:
            self._done(req)
        if req.slot is not None and not req.device_done and not req.stop_sent:
            self._send(protocol.stop(req.slot.index))
            req.stop_sent = True

    def _done(self, req):
        req.done_pending = False
        info = dict(finish_reason=req.finish_reason, usage=req.usage(), timing=req.timing())
        if req.wafer is not None:
            info["wafer"] = req.wafer
        if req.error:
            info["error"] = req.error
        req.events.put(("done", info))

    def _on_final(self, slot, req, e):
        error = None
        if e.stop == ERROR:
            error = req.error = req.error or str(self.device.stats().get("last_error") or "device error")
        if not req.finished:
            self._finish(req, FINISH[e.stop])
        if req.done_pending:
            self._done(req)
        known = req.prompt_ids + req.emitted
        if e.stop == ERROR:
            self.log(f"slot {slot.index}: device error ({error})")
            slot.tokens, slot.next_token = [], None    # state unknown: the next use ADMITs
        elif e.stop != STOPPED and e.position != len(known) - 1:
            self.counters["history_mismatch"] += 1
            self.log(f"slot {slot.index}: cache length {e.position}, expected {len(known) - 1}")
            slot.tokens, slot.next_token = [], None
        else:
            slot.tokens = known[:e.position]
            slot.next_token = known[e.position] if e.position < len(known) else None
        slot.request, req.slot = None, None
        slot.last_used = time.monotonic()

    def _cancel(self, req):
        if req.finished:
            return
        if req in self._waiting:
            self._waiting.remove(req)
        self._finish(req, "cancelled")
