"""Slot devices: the interface the scheduler drives, a mock wafer and the CPU reference.

The interface is what the wafer driver will implement (docs/serve.md):

    slots                       number of conversation slots
    eos_ids                     ids the device stops at by itself
    max_context                 positions one slot's cache can hold
    submit(commands)            queue protocol.Command records; never blocks; the
                                device applies them in order at pass boundaries
    poll(timeout) -> [Result]   result records since the last poll, in pass order;
                                waits up to `timeout` s for the first, [] on timeout
    stats() -> dict             counters for /health and tests
    close()

The scheduler calls submit and poll from one thread, so a driver may do its stream
I/O inside them (the memcpy path serializes H2D and D2H anyway; docs/serving.md).

What the scheduler relies on in the results:
* every slot that took part in a pass has an entry, prefill-only slots too (count 0)
  with their new cache length: the host's prefill window advances on it;
* each DECODE ends with exactly one entry with a nonzero stop code, also after a
  STOP (count may be 0), and its cache length obeys the convention below;
* the last prompt id is held until DECODE arrives (its output is the first token).

Both devices here run their passes in their own thread, like the wafer runs
independently of the host, and both push every command and result through the
u32 wire format (protocol.encode_* / decode_*), so the records the wafer driver
will stream are exercised on every call.

Cache convention (protocol.py): the last token a slot emits is not fed back, so a
finished slot's cache holds prompt + emitted[:-1] and its next turn starts by
prefilling the tokens after that (the chat template re-renders the reply and
appends <|im_end|>, which is usually exactly that last emitted token).
"""
import queue
import sys
import threading
import time
from collections import deque

from serve import protocol
from serve.protocol import CONTEXT, EOS, ERROR, LENGTH, RUNNING, STOPPED, Entry

DEFAULT_EOS = (248046, 248044)        # <|im_end|>, <|endoftext|> (generation_config.json)
MAX_CONTEXT = 131072


class _Slot:
    """One conversation slot as the device sees it."""

    def __init__(self):
        self.history = []            # tokens in the cache (fed through the layers); len = next position
        self.pending = deque()       # prompt ids queued but not yet fed
        self.decoding = False        # a DECODE is armed or running
        self.max_new = 0
        self.max_ctx = 0
        self.emitted = 0             # tokens emitted by the current DECODE
        self.last = None             # last emitted token, not fed yet
        self.failed = False          # after ERROR: ignore PROMPT/DECODE until ADMIT/RESUME
        self.extra = None            # subclass state (mock: the reply it will emit)


class ThreadedSlotDevice:
    """Command/pass/result machinery shared by the mock and the reference adapter.

    A pass carries at most `positions` positions. Decoding slots get one position
    each first (round robin when more are ready than fit), prompt positions fill the
    rest; a lone decoding slot with nothing to prefill gets `burst` tokens per pass,
    the stand-in for MTP drafts (docs/serving.md, "Conversation slots").
    Subclasses implement `_compute` (feed one token, optionally return the next)."""

    positions = 4
    burst = 3

    def __init__(self, slots, eos_ids=DEFAULT_EOS, pass_time=0.0, max_context=MAX_CONTEXT, name="device"):
        assert 1 <= slots <= 255
        self.slots = slots
        self.eos_ids = tuple(eos_ids)
        self.pass_time = pass_time
        self.max_context = max_context
        self._slots = [_Slot() for _ in range(slots)]
        self._parked = {}            # handle -> (_Slot, subclass state)
        self._cv = threading.Condition()
        self._inbox = []             # [n, CMD_WORDS] word arrays from submit()
        self._results = queue.Queue()
        self._closed = False
        self._failure = None
        self._thread = None
        self._name = name
        self._seq = 0                # last applied command seq
        self._pass_id = 0
        self._rr_decode = 0          # round-robin pointers (slot index to start from)
        self._rr_prefill = 0
        self._t0 = time.monotonic()
        self.counters = dict(passes=0, records=0, commands=0, prefill_positions=0, decode_positions=0,
                             tokens=0, errors=0, max_decoding=0)
        self.last_error = None

    # ---- interface -------------------------------------------------------------------------

    def submit(self, commands):
        words = protocol.encode_commands(list(commands))
        with self._cv:
            if self._failure:
                raise RuntimeError(f"{self._name} failed: {self._failure!r}")
            if self._thread is None:            # start lazily: subclasses finish __init__ first
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread.start()
            self._inbox.append(words)
            self._cv.notify()

    def poll(self, timeout):
        if self._failure:
            raise RuntimeError(f"{self._name} failed: {self._failure!r}")
        words = []
        try:
            words.append(self._results.get(timeout=timeout) if timeout > 0 else self._results.get_nowait())
        except queue.Empty:
            return []
        while True:
            try:
                words.append(self._results.get_nowait())
            except queue.Empty:
                break
        return [protocol.decode_result(w) for w in words]

    def stats(self):
        busy = sum(1 for s in self._slots if s.decoding or s.pending)
        return dict(self.counters, slots=self.slots, busy_slots=busy, parked=len(self._parked),
                    last_error=self.last_error)

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=60)

    # ---- subclass hooks --------------------------------------------------------------------

    def _compute(self, index, slot, token, want_output):
        """Feed `token` at position len(slot.history); return the next token if wanted."""
        raise NotImplementedError

    def _on_admit(self, index, slot):
        """A fresh, empty conversation now occupies slot `index`."""

    def _on_decode(self, index, slot):
        """A DECODE was armed (slot.history + slot.pending is the whole context)."""

    def _save(self, index, slot):
        """PARK: state beyond _Slot to keep (e.g. the KV cache object)."""
        return None

    def _restore(self, index, slot, state):
        """RESUME: put `state` from _save back."""

    # ---- device thread ---------------------------------------------------------------------

    def _fillable(self, s):
        """Prompt positions the slot may feed now. The last prompt token waits for
        DECODE: its output is the first generated token, and the cache cannot be
        rewound to compute it later (GDN state is recurrent)."""
        return len(s.pending) - (0 if s.decoding else 1) if s.pending else 0

    def _busy(self):
        return any((s.decoding and not s.pending) or self._fillable(s) > 0 for s in self._slots)

    def _run(self):
        try:
            while True:
                with self._cv:
                    while not self._closed and not self._inbox and not self._busy():
                        self._cv.wait()
                    if self._closed:
                        return
                    batches, self._inbox = self._inbox, []
                began = time.monotonic()
                entries = []
                for words in batches:
                    for record in words:
                        self._apply(protocol.decode_command(record), entries)
                if self._busy():
                    self._pass(entries)
                    self.counters["passes"] += 1
                if entries:
                    self._publish(entries)
                if self.pass_time > 0:
                    rest = began + self.pass_time - time.monotonic()
                    if rest > 0:
                        time.sleep(rest)
        except Exception as exc:                 # surface the failure in the host thread
            self._failure = exc
            print(f"[{self._name}] device thread failed: {exc!r}", file=sys.stderr, flush=True)
            raise

    def _publish(self, entries):
        self._pass_id += 1
        clock = int((time.monotonic() - self._t0) * 1e6)
        for res in protocol.pack_results(self._pass_id, self._seq, clock, entries):
            self._results.put(protocol.encode_result(res))
            self.counters["records"] += 1

    def _entry(self, entries, index):
        """The open entry for slot `index` in this pass (a final entry is never reused,
        so an ADMIT after a STOP in the same batch reports the two separately)."""
        for e in reversed(entries):
            if e.slot == index:
                if e.stop == RUNNING:
                    return e
                break
        e = Entry(index, [], RUNNING, len(self._slots[index].history))
        entries.append(e)
        return e

    def _finish(self, index, entries, code):
        s = self._slots[index]
        e = self._entry(entries, index)
        s.decoding = False
        s.pending.clear()
        e.stop, e.position = code, len(s.history)

    def _fail(self, index, entries, why):
        self.counters["errors"] += 1
        self.last_error = f"slot {index}: {why}"
        self._finish(index, entries, ERROR)
        self._slots[index].failed = True

    def _apply(self, cmd, entries):
        self._seq = cmd.seq
        self.counters["commands"] += 1
        i = cmd.slot
        if i >= self.slots:
            self.counters["errors"] += 1
            self.last_error = f"command for slot {i} of {self.slots}: {cmd!r}"
            return
        s = self._slots[i]
        if cmd.op == protocol.ADMIT:
            if s.decoding or s.pending:
                self._finish(i, entries, STOPPED)
            self._slots[i] = _Slot()
            self._on_admit(i, self._slots[i])
        elif cmd.op == protocol.PROMPT:
            if s.failed:
                return
            expect = len(s.history) + len(s.pending)
            if s.decoding:
                self._fail(i, entries, "PROMPT while decoding")
            elif cmd.arg0 != expect:
                self._fail(i, entries, f"PROMPT at position {cmd.arg0}, slot is at {expect}")
            elif expect + len(cmd.ids) > self.max_context:
                self._fail(i, entries, f"prompt exceeds the context ({self.max_context})")
            else:
                s.pending.extend(cmd.ids)
        elif cmd.op == protocol.DECODE:
            if s.failed:
                return
            if s.decoding or not s.pending:
                self._fail(i, entries, "DECODE needs pending prompt ids and an idle slot")
                return
            s.decoding, s.emitted, s.last = True, 0, None
            s.max_new = cmd.arg0
            s.max_ctx = min(cmd.arg1 or self.max_context, self.max_context)
            self._on_decode(i, s)
        elif cmd.op == protocol.STOP:
            if s.decoding or s.pending:
                self._finish(i, entries, STOPPED)
        elif cmd.op == protocol.PARK:
            if s.decoding or s.pending:
                self._fail(i, entries, "PARK of a busy slot")
                return
            self._parked[cmd.arg0] = (s, self._save(i, s))
            self._slots[i] = _Slot()
            self._on_admit(i, self._slots[i])
        elif cmd.op == protocol.RESUME:
            if cmd.arg0 not in self._parked:
                self._fail(i, entries, f"RESUME of unknown handle {cmd.arg0}")
                return
            if s.decoding or s.pending:
                self._finish(i, entries, STOPPED)
            saved, state = self._parked.pop(cmd.arg0)
            self._slots[i] = saved
            self._restore(i, saved, state)

    def _rotated(self, indices, start):
        return sorted(indices, key=lambda i: (i - start) % self.slots)

    def _pass(self, entries):
        ready = [i for i, s in enumerate(self._slots) if s.decoding and not s.pending]
        filling = [i for i, s in enumerate(self._slots) if self._fillable(s) > 0]
        self.counters["max_decoding"] = max(self.counters["max_decoding"], len(ready))
        if len(ready) == 1 and not filling:
            self._decode(ready[0], self.burst, entries)
            return
        budget = self.positions
        for i in self._rotated(ready, self._rr_decode)[:budget]:
            self._decode(i, 1, entries)
            budget -= 1
            self._rr_decode = (i + 1) % self.slots
        for i in self._rotated(filling, self._rr_prefill):
            if budget == 0:
                break
            n = min(budget, self._fillable(self._slots[i]))
            self._prefill(i, n, entries)
            budget -= n
            self._rr_prefill = (i + 1) % self.slots

    def _feed(self, index, s, token, want_output):
        out = self._compute(index, s, token, want_output)
        s.history.append(int(token))
        return out

    def _prefill(self, index, n, entries):
        s = self._slots[index]
        e = self._entry(entries, index)
        for _ in range(n):
            token = s.pending.popleft()
            want = s.decoding and not s.pending
            out = self._feed(index, s, token, want)
            self.counters["prefill_positions"] += 1
            if want:
                self._emit(index, s, out, e, entries)
        e.position = len(s.history)

    def _decode(self, index, k, entries):
        s = self._slots[index]
        e = self._entry(entries, index)
        for _ in range(k):
            out = self._feed(index, s, s.last, True)
            self.counters["decode_positions"] += 1
            self._emit(index, s, out, e, entries)
            if not s.decoding:
                break
        e.position = len(s.history)

    def _emit(self, index, s, token, e, entries):
        token = int(token)
        e.tokens.append(token)
        s.emitted += 1
        s.last = token
        self.counters["tokens"] += 1
        code = (EOS if token in self.eos_ids else LENGTH if s.emitted >= s.max_new
                else CONTEXT if len(s.history) >= s.max_ctx else RUNNING)
        if code != RUNNING:
            self._finish(index, entries, code)


# ---- mock wafer ----------------------------------------------------------------------------

def canned_reply(ids):
    """The same reply every turn (the server's default mock: canned text, tokenized)."""
    ids = [int(t) for t in ids]
    return lambda context: ids


def echo_reply(user_header, end_id=248046):
    """Reply with the ids of the last user message: `user_header` is the tokenized
    '<|im_start|>user\\n', the message ends at `end_id` (<|im_end|>). Each request
    then gets a different, predictable reply, so tests can tell streams apart."""
    header = [int(t) for t in user_header]
    n = len(header)

    def reply(context):
        for start in range(len(context) - n, -1, -1):
            if context[start:start + n] == header:
                body = context[start + n:]
                return body[:body.index(end_id)] if end_id in body else body
        return []
    return reply


def seeded_reply(seed=0, length=24, low=1000, high=100000):
    """Deterministic pseudo-random ids (no tokenizer needed), varying with the context."""
    def reply(context):
        x = (seed * 2654435761 + len(context) * 40503 + sum(context)) & 0xFFFFFFFF
        out = []
        for _ in range(length):
            x = (1103515245 * x + 12345) & 0x7FFFFFFF
            out.append(low + x % (high - low))
        return out
    return reply


class MockDevice(ThreadedSlotDevice):
    """Simulated wafer: `pass_ms` per pass, up to `burst` (3) tokens per pass for a lone
    decoding slot and 1 per slot when several decode. The reply comes from
    `reply(context_ids) -> ids` and is followed by EOS (eos_ids[0]); max_new_tokens
    and the context limit apply as on the wafer."""

    def __init__(self, slots=4, reply=None, pass_ms=1.5, eos_ids=DEFAULT_EOS, max_context=MAX_CONTEXT):
        super().__init__(slots, eos_ids, pass_ms / 1e3, max_context, name="mock-device")
        self.reply = reply or seeded_reply()

    def _on_decode(self, index, slot):
        slot.extra = [int(t) for t in self.reply(list(slot.history) + list(slot.pending))]

    def _compute(self, index, slot, token, want_output):
        if not want_output:
            return None
        return slot.extra[slot.emitted] if slot.emitted < len(slot.extra) else self.eos_ids[0]


# ---- CPU reference adapter -----------------------------------------------------------------

class ReferenceSlotDevice(ThreadedSlotDevice):
    """One slot over the CPU reference: `layers` is host.ref_device.ReferenceDevice (or
    anything with reset() / forward(h_bits, position) and a `cache` attribute),
    `embedding` and `head` are host.vocab's. One position per pass, prefilled one at a
    time like the wafer, then greedy decode with the tie-aware head (`last_top` keeps
    the head's record of the latest token). 10-35 s per position on a 28-core CPU node."""

    positions = 1
    burst = 1

    def __init__(self, layers, embedding, head, eos_ids=DEFAULT_EOS, max_context=MAX_CONTEXT):
        super().__init__(1, eos_ids, 0.0, max_context, name="reference-device")
        self.layers, self.embedding, self.head = layers, embedding, head
        self.last_top = None
        self.forward_calls = 0

    @classmethod
    def load(cls, model_dir, reference_dir, tensors_json, threads=4):
        """The full CPU reference (torch, ~25 GB RAM; streamed head, no f32 copy)."""
        from host.checkpoint import Checkpoint
        from host.config import ModelConfig
        from host.ref_device import ReferenceDevice
        from host.vocab import Embedding, Head
        cfg = ModelConfig.load(model_dir)
        ckpt = Checkpoint(model_dir)
        layers = ReferenceDevice(model_dir, reference_dir, tensors_json, threads=threads)
        return cls(layers, Embedding(ckpt), Head(ckpt, cfg, resident=False), cfg.eos_ids)

    def _on_admit(self, index, slot):
        self.layers.reset()

    def _save(self, index, slot):
        return self.layers.cache

    def _restore(self, index, slot, state):
        self.layers.cache = state

    def _compute(self, index, slot, token, want_output):
        h = self.layers.forward(self.embedding.row(token), len(slot.history))
        self.forward_calls += 1
        if not want_output:
            return None
        token, self.last_top = self.head.step(h)
        return token
