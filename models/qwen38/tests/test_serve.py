"""Host serving stack (serve/) without the wafer: protocol, chat edges, scheduler and HTTP.

Every check runs against MockDevice (or a stub for the reference adapter), so the
whole file takes seconds and needs no torch:

    python3 tests/test_serve.py --model MODEL_DIR [--out tests/result-serve.json]

Checks:
  protocol        command/result records round trip through u32 words; chunking; bad magic
  chat            sunny_morning renders to exactly its prompt_ids; a second turn with the
                  reference reply re-renders as an extension (what suffix reuse needs)
  detokenizer     CJK + emoji ids pushed one at a time: no U+FFFD, same text as one decode
  scheduler       5 concurrent requests on 2 slots (stream order, overlap), max_tokens,
                  stop strings, cancel, multi-turn suffix-only prefill, LRU eviction
  device          PARK/RESUME and the PROMPT position check on MockDevice
  reference stub  ReferenceSlotDevice over a stub layer device: one position per pass,
                  suffix-only prefill on the next turn (counted forward calls)
  http            3 concurrent SSE streams via urllib on 127.0.0.1:<random>, plus
                  non-streaming, /v1/models, /health, errors
  reset (mock)    POST /v1/conversation/reset on a 2-slot MockDevice: both conversations forgotten
  client          serve/client.py's per-reply table from recorded responses (fresh, resident
                  with cached tokens and MTP E, host- and client-clock fallbacks) and from live
                  servers (the stub session's wafer numbers, --compact, MockDevice's host clock)
  reference       the real CPU reference (only with --reference/--tensors and >= 30 GB free)
"""
import argparse
import json
import random
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import protocol  # noqa: E402
from serve.chat import ChatFormatter  # noqa: E402
from serve.device import MockDevice, ReferenceSlotDevice, echo_reply  # noqa: E402
from serve.scheduler import Scheduler, StopMatcher  # noqa: E402
from serve.server import ChatService, make_server  # noqa: E402

WORKLOAD = json.loads((ROOT / "host/workloads/sunny_morning.json").read_text())
SUNNY = "Write two short sentences about a sunny morning, mentioning warm sunlight and birds singing."
MULTIBYTE = "早上好，阳光明媚 🌞🐦 鸟儿在唱歌。Ça va? 👩‍👩‍👧 Grüße"
EOS = 248046

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


def user(text):
    return [dict(role="user", content=text)]


def mock(fmt, slots=2, pass_ms=1.5):
    return MockDevice(slots=slots, reply=echo_reply(fmt.encode("<|im_start|>user\n"), EOS),
                      pass_ms=pass_ms, eos_ids=fmt.eos_ids)


def collect(req, timeout=30.0):
    """All events of a request; asserts deltas come first and exactly one done ends it."""
    events = []
    while True:
        ev = req.next_event(timeout=timeout)
        assert ev is not None, f"request {req.id}: no event within {timeout} s"
        events.append(ev)
        if ev[0] == "done":
            break
    assert all(k == "delta" for k, _ in events[:-1]), "deltas must precede done"
    assert req.next_event(timeout=0.05) is None, "an event after done"
    return "".join(v for _, v in events[:-1]), events[-1][1], len(events) - 1


# ---- protocol ------------------------------------------------------------------------------

@check
def protocol_round_trip(fmt, a):
    rng = random.Random(1)
    n = 0
    for _ in range(300):
        op = rng.choice(list(protocol.OP_NAMES))
        if op == protocol.PROMPT:
            ids = [rng.randrange(248320) for _ in range(rng.randint(1, protocol.PROMPT_IDS))]
            cmd = protocol.prompt(rng.randrange(256), rng.randrange(1 << 17), ids)[0]
        else:
            cmd = protocol.Command(op, rng.randrange(256), rng.randrange(1 << 32), rng.randrange(1 << 32))
        cmd.seq = rng.randrange(1 << 32)
        words = protocol.encode_command(cmd)
        assert words.dtype == np.uint32 and words.shape == (protocol.CMD_WORDS,)
        assert protocol.decode_command(words) == cmd, cmd
        n += 1
    ids = list(range(1000, 1030))
    chunks = protocol.prompt(3, 100, ids)
    assert [c.arg1 for c in chunks] == [12, 12, 6] and [c.arg0 for c in chunks] == [100, 112, 124]
    batch = protocol.encode_commands(chunks)
    assert batch.shape == (3, 16)
    assert [t for w in batch for t in protocol.decode_command(w).ids] == ids
    for _ in range(300):
        entries, budget = [], protocol.MAX_TOKENS
        for _ in range(rng.randint(0, protocol.MAX_ENTRIES)):
            k = rng.randint(0, budget)
            budget -= k
            entries.append(protocol.Entry(rng.randrange(256), [rng.randrange(248320) for _ in range(k)],
                                          rng.choice(list(protocol.STOP_NAMES)), rng.randrange(1 << 17)))
        res = protocol.Result(rng.randrange(1 << 32), rng.randrange(1 << 32), rng.randrange(1 << 32), entries,
                              rng.random() < 0.5)
        words = protocol.encode_result(res)
        assert words.shape == (protocol.RES_WORDS,) and protocol.decode_result(words) == res, res
        n += 1
    many = [protocol.Entry(i, [7] * (2 if i < 3 else 0), protocol.RUNNING, i) for i in range(6)]
    packed = protocol.pack_results(5, 9, 0, many)
    assert [len(r.entries) for r in packed] == [2, 4] and [r.more for r in packed] == [True, False]
    assert all(r.pass_id == 5 for r in packed) and [e for r in packed for e in r.entries] == many
    errors = 0
    bad = protocol.encode_command(protocol.admit(1))
    for broken in (np.roll(bad, 1), bad[:15], protocol.encode_result(protocol.Result(1))):
        try:
            protocol.decode_command(broken)
        except protocol.ProtocolError:
            errors += 1
    for overfull in ([protocol.Entry(0, [1, 2, 3]), protocol.Entry(1, [4, 5])],
                     [protocol.Entry(i) for i in range(5)]):
        try:
            protocol.encode_result(protocol.Result(1, entries=overfull))
        except protocol.ProtocolError:
            errors += 1
    assert errors == 5, f"{errors} of 5 malformed records rejected"
    return dict(round_trips=n, rejected_malformed=errors)


# ---- chat edges ----------------------------------------------------------------------------

@check
def sunny_morning_prompt_ids(fmt, a):
    prompt = fmt.render(user(SUNNY))
    ids = fmt.encode(prompt)
    assert prompt == WORKLOAD["rendered_prompt"], "rendered prompt differs"
    assert ids == WORKLOAD["prompt_ids"], f"prompt ids differ: {ids}"
    return dict(prompt_tokens=len(ids), equal=True)


@check
def multi_turn_template_extends(fmt, a):
    """Turn 2 carries the reference's reply; its ids must start with turn 1's prompt +
    the reply ids (which end with <|im_end|>), or a resident slot could not be reused."""
    p1 = WORKLOAD["prompt_ids"]
    reply = WORKLOAD["expected_ids"]
    assert fmt.decode(reply) == WORKLOAD["expected_text"]
    p2 = fmt.prompt_ids(user(SUNNY) + [dict(role="assistant", content=WORKLOAD["expected_text"]),
                                       dict(role="user", content="Now one about the evening.")])
    head = p1 + reply
    assert p2[:len(head)] == head, "turn 2 does not extend turn 1 + reply"
    return dict(turn1=len(p1), reply=len(reply), turn2=len(p2), resident=len(p1) + len(reply) - 1,
                suffix=len(p2) - (len(p1) + len(reply) - 1))


@check
def detokenizer_multibyte(fmt, a):
    ids = fmt.encode(MULTIBYTE)
    assert fmt.decode(ids) == MULTIBYTE
    det = fmt.detokenizer()
    deltas = [det.push([t]) for t in ids]
    tail = det.flush()
    text = "".join(deltas) + tail
    held = sum(1 for d in deltas if d == "")
    assert text == MULTIBYTE, repr(text)
    assert not any("�" in d for d in deltas), "a delta contains U+FFFD"
    assert held > 0, "no id was held back: the test text does not split characters"
    det3 = fmt.detokenizer()
    text3 = "".join(det3.push(ids[i:i + 3]) for i in range(0, len(ids), 3)) + det3.flush()
    assert text3 == MULTIBYTE
    cut = fmt.detokenizer()                    # a stream cut inside an emoji: flush shows U+FFFD
    partial = "".join(cut.push([t]) for t in ids[:4])
    end = cut.flush()
    assert "�" not in partial and end.endswith("�"), (partial, end)
    return dict(ids=len(ids), held_back_pushes=held, multibyte_chars=sum(1 for c in MULTIBYTE if ord(c) > 127))


@check
def stop_matcher(fmt, a):
    m = StopMatcher(["o w", "xyz"])
    out = [m.push(s) for s in ("Hel", "lo", " wor", "ld")]
    assert out[:3] == [("Hel", False), ("l", False), ("", True)], out      # "Hell" in all
    m = StopMatcher(["xyz"])
    assert m.push("abc") == ("abc", False) and m.push("ax") == ("a", False) and m.flush() == "x"
    m = StopMatcher(["gamma", "beta"])
    assert m.push("alpha beta gamma") == ("alpha ", True), "earliest stop string wins"
    return dict(ok=True)


# ---- scheduler on MockDevice ---------------------------------------------------------------

def reply_ids(fmt, text):
    return fmt.encode(text)


@check
def scheduler_concurrent(fmt, a):
    texts = ["The quick brown fox jumps over the lazy dog near the river bank today.",
             "Warm sunlight and birds singing on a quiet morning in early spring.",
             MULTIBYTE,
             "Concurrency test number four: slots, passes and fair interleaving.",
             "Five requests share two slots; three of them have to wait in the queue."]
    dev = mock(fmt, slots=2)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    try:
        results = [None] * len(texts)

        def client(i):
            req = sched.submit(fmt.prompt_ids(user(texts[i])), max_tokens=200)
            results[i] = (req,) + collect(req)
        threads = [threading.Thread(target=client, args=(i,)) for i in range(len(texts))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        rows = []
        for i, (req, text, info, ndelta) in enumerate(results):
            assert text == texts[i], f"request {i}: {text!r}"
            assert info["finish_reason"] == "stop", info
            assert info["usage"]["completion_tokens"] == len(reply_ids(fmt, texts[i])) + 1   # + EOS
            assert ndelta > 1, "the reply arrived in one piece: not streamed"
            rows.append(dict(i=i, deltas=ndelta, tokens=info["usage"]["completion_tokens"],
                             t_first=req.t_first, t_done=req.t_done))
        overlap = sum(1 for x in rows for y in rows if x["i"] < y["i"]
                      and x["t_first"] < y["t_done"] and y["t_first"] < x["t_done"])
        st, snap = dev.stats(), sched.snapshot()
        assert st["max_decoding"] == 2, "the two slots never decoded in the same pass"
        assert overlap >= 1, "no two requests streamed at the same time"
        assert snap["evictions"] >= 3 and snap["active"] == 0 and snap["queued"] == 0, snap
        return dict(requests=len(texts), slots=2, overlapping_pairs=overlap, evictions=snap["evictions"],
                    device_passes=st["passes"], device_tokens=st["tokens"],
                    deltas=[r["deltas"] for r in rows], completion_tokens=[r["tokens"] for r in rows])
    finally:
        sched.close()
        dev.close()


@check
def scheduler_limits(fmt, a):
    """max_tokens, stop strings (one split over tokens) and cancel."""
    dev = mock(fmt, slots=2)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    try:
        long_text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu."
        ids = reply_ids(fmt, long_text)
        req = sched.submit(fmt.prompt_ids(user(long_text)), max_tokens=5)
        text, info, _ = collect(req)
        assert info["finish_reason"] == "length" and info["usage"]["completion_tokens"] == 5, info
        assert text == fmt.decode(ids[:5]), text
        limited = text

        req = sched.submit(fmt.prompt_ids(user(long_text)), max_tokens=100, stop=["gamma", "theta"])
        text, info, _ = collect(req)
        assert text == "Alpha beta " and info["finish_reason"] == "stop", (text, info)
        stopped = text

        req = sched.submit(fmt.prompt_ids(user(long_text)), max_tokens=100, stop="lta eps")    # inside tokens
        text, info, _ = collect(req)
        assert text == "Alpha beta gamma de" and info["finish_reason"] == "stop", (text, info)

        slow = mock(fmt, slots=1, pass_ms=20)
        s2 = Scheduler(slow, fmt.detokenizer, eos_ids=fmt.eos_ids)
        try:
            req = s2.submit(fmt.prompt_ids(user(long_text * 4)), max_tokens=500)
            first = req.next_event(timeout=10)
            assert first and first[0] == "delta"
            req.cancel()
            text, info, _ = collect(req)
            assert info["finish_reason"] == "cancelled", info
            for _ in range(200):                    # the device's STOP acknowledgement frees the slot
                if s2.snapshot()["active"] == 0:
                    break
                time.sleep(0.01)
            assert s2.snapshot()["active"] == 0 and slow.stats()["busy_slots"] == 0
            cancelled = info["usage"]["completion_tokens"]
        finally:
            s2.close()
            slow.close()
        return dict(max_tokens_text=limited, stop_text=stopped, cancelled_after_tokens=cancelled)
    finally:
        sched.close()
        dev.close()


@check
def scheduler_multi_turn(fmt, a):
    """Turn 2 of a resident conversation prefills only its suffix; LRU eviction forces a
    full re-prefill later. Prefilled tokens are counted on the device itself."""
    dev = mock(fmt, slots=2)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    try:
        def run(messages):
            before = dev.stats()["prefill_positions"]
            req = sched.submit(fmt.prompt_ids(messages), max_tokens=200)
            text, info, _ = collect(req)
            return req, text, info, dev.stats()["prefill_positions"] - before

        conv = user("Tell me about warm sunlight.")
        r1, t1, i1, pre1 = run(conv)
        assert pre1 == len(r1.prompt_ids) and i1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        conv = conv + [dict(role="assistant", content=t1), dict(role="user", content="And birds singing?")]
        r2, t2, i2, pre2 = run(conv)
        cached = i2["usage"]["prompt_tokens_details"]["cached_tokens"]
        reply = reply_ids(fmt, t1)
        assert cached == len(r1.prompt_ids) + len(reply), (cached, len(r1.prompt_ids), len(reply))
        assert pre2 == len(r2.prompt_ids) - cached, (pre2, len(r2.prompt_ids), cached)
        assert t2 == "And birds singing?"

        rb, _, ib, _ = run(user("Another user, conversation B."))
        rc, _, ic, _ = run(user("A third user, conversation C."))     # evicts A (least recently used)
        conv = conv + [dict(role="assistant", content=t2), dict(role="user", content="Thanks!")]
        r3, t3, i3, pre3 = run(conv)
        assert i3["usage"]["prompt_tokens_details"]["cached_tokens"] == 0 and pre3 == len(r3.prompt_ids)
        snap = sched.snapshot()
        assert snap["evictions"] == 2 and snap["history_mismatch"] == 0, snap
        return dict(turn1_prompt=len(r1.prompt_ids), turn1_prefilled=pre1,
                    turn2_prompt=len(r2.prompt_ids), turn2_cached=cached, turn2_prefilled=pre2,
                    turn3_after_eviction_prefilled=pre3, evictions=snap["evictions"])
    finally:
        sched.close()
        dev.close()


@check
def device_park_resume(fmt, a):
    """PARK keeps a conversation's state off-slot; RESUME brings it back, and its next
    PROMPT continues at the old position. A wrong position is an ERROR, not corruption."""
    dev = MockDevice(slots=2, reply=lambda ctx: [len(ctx)], pass_ms=0.2)
    seq = [0]

    def run(cmds, slot, timeout=5.0):
        for c in cmds:
            seq[0] += 1
            c.seq = seq[0]
        dev.submit(cmds)
        tokens, end = [], time.monotonic() + timeout
        while time.monotonic() < end:
            for res in dev.poll(0.05):
                for e in res.entries:
                    if e.slot == slot:
                        tokens += e.tokens
                        if e.stop:
                            return tokens, e
        raise AssertionError("no final entry")
    try:
        p = list(range(100, 110))
        toks, e = run([protocol.admit(0)] + protocol.prompt(0, 0, p) + [protocol.decode(0, 8, 0)], 0)
        assert toks == [10, EOS] and e.stop == protocol.EOS and e.position == 11, (toks, e)
        dev.submit([protocol.park(0, 77)])
        toks, e = run([protocol.admit(0)] + protocol.prompt(0, 0, [5, 6]) + [protocol.decode(0, 1, 0)], 0)
        assert toks == [2] and e.stop == protocol.LENGTH and e.position == 2, (toks, e)
        toks, e = run([protocol.resume(1, 77)] + protocol.prompt(1, 11, [EOS, 7]) + [protocol.decode(1, 8, 0)], 1)
        assert toks == [13, EOS] and e.position == 14, (toks, e)
        toks, e = run(protocol.prompt(1, 3, [1]) + [protocol.decode(1, 8, 0)], 1)
        assert e.stop == protocol.ERROR and toks == [], (toks, e)
        toks, e = run([protocol.admit(1)] + protocol.prompt(1, 0, [1, 2, 3]) + [protocol.decode(1, 8, 3)], 1)
        assert toks == [3] and e.stop == protocol.CONTEXT, (toks, e)        # the cache is full at 3
        return dict(ok=True, errors=dev.stats()["errors"], last_error=dev.stats()["last_error"])
    finally:
        dev.close()


# ---- reference adapter over a stub ---------------------------------------------------------

class StubLayers:
    """reset()/forward() like host.ref_device.ReferenceDevice, with its position assert."""

    def __init__(self):
        self.cache, self.resets, self.positions = [0], 0, []

    def reset(self):
        self.cache, self.resets = [0], self.resets + 1

    def forward(self, h_bits, position):
        assert self.cache[0] == position, (self.cache[0], position)
        self.cache[0] += 1
        self.positions.append(position)
        return h_bits


class StubEmbedding:
    def row(self, token):
        return np.array([token], np.int64)


class StubHead:
    """Emits a fixed reply in order (text that re-tokenizes the same inside the template)."""

    def __init__(self, reply):
        self.reply, self.calls = list(reply), 0

    def step(self, h):
        self.calls += 1
        return self.reply[(self.calls - 1) % len(self.reply)], dict(ties=[])


@check
def reference_adapter_stub(fmt, a):
    layers = StubLayers()
    dev = ReferenceSlotDevice(layers, StubEmbedding(), StubHead(fmt.encode("Sunlight warms the garden.")),
                              fmt.eos_ids)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    try:
        conv = user(SUNNY)
        p1 = fmt.prompt_ids(conv)
        req = sched.submit(p1, max_tokens=3)
        text1, info1, _ = collect(req)
        calls1 = dev.forward_calls
        assert info1["finish_reason"] == "length" and calls1 == len(p1) + 2, (info1, calls1)
        assert layers.positions == list(range(calls1)) and layers.resets == 1
        emitted = req.emitted
        conv = conv + [dict(role="assistant", content=text1), dict(role="user", content="More?")]
        p2 = fmt.prompt_ids(conv)
        req2 = sched.submit(p2, max_tokens=2)
        _, info2, _ = collect(req2)
        cached = info2["usage"]["prompt_tokens_details"]["cached_tokens"]
        calls2 = dev.forward_calls - calls1
        assert p2[:len(p1) + 2] == p1 + emitted[:2], "turn 2 does not extend the resident history"
        assert cached == len(p1) + 2 and layers.resets == 1, (cached, layers.resets)
        assert calls2 == len(p2) - cached + 1, (calls2, len(p2), cached)      # suffix + 1 decode step
        return dict(turn1_prompt=len(p1), turn1_forward_calls=calls1, turn1_text=text1, turn2_prompt=len(p2),
                    turn2_cached=cached, turn2_forward_calls=calls2, resets=layers.resets)
    finally:
        sched.close()
        dev.close()


# ---- HTTP end to end -----------------------------------------------------------------------

def http(base, path, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read()), dict(exc.headers)


def sse(base, body, timeout=30):
    """POST a streaming request; returns the list of `data:` payloads (parsed, or '[DONE]')."""
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    out = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        for raw in resp:
            line = raw.decode().rstrip("\n")
            if line.startswith("data: "):
                payload = line[6:]
                out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


@check
def http_end_to_end(fmt, a):
    dev = mock(fmt, slots=2)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    service = ChatService(sched, fmt, device_kind="mock")
    server = make_server(service, "127.0.0.1", 0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, health, _ = http(base, "/health")
        assert status == 200 and health["status"] == "ok" and health["scheduler"]["slots"] == 2
        status, models, _ = http(base, "/v1/models")
        assert status == 200 and models["data"][0]["id"] == service.model_name

        texts = ["First streaming user: hello there, wafer!",
                 "Second streaming user asks about 日本語 and emoji 🎉 too.",
                 "Third streaming user wants a slightly longer reply to check fairness."]
        streams = [None] * 3

        def client(i):
            streams[i] = sse(base, dict(model="x", messages=user(texts[i]), stream=True, max_tokens=100,
                                        temperature=0.7, stream_options=dict(include_usage=True)))
        threads = [threading.Thread(target=client, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        summary = []
        for i, events in enumerate(streams):
            assert events and events[-1] == "[DONE]", f"stream {i} does not end with [DONE]"
            chunks = events[:-1]
            assert all(c["object"] == "chat.completion.chunk" for c in chunks)
            assert len({c["id"] for c in chunks}) == 1
            first = chunks[0]
            assert first["choices"][0]["delta"].get("role") == "assistant"
            assert first["sampling"] == "greedy" and first["ignored_params"] == ["temperature"]
            content = [c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]]
            text = "".join(content)
            assert text == texts[i], f"stream {i}: {text!r}"
            finals = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
            assert finals == ["stop"], finals
            usage = [c for c in chunks if not c["choices"]]
            assert len(usage) == 1 and usage[0]["usage"]["completion_tokens"] == len(fmt.encode(texts[i])) + 1
            summary.append(dict(events=len(events), content_chunks=sum(1 for c in content if c)))

        status, body, headers = http(base, "/v1/chat/completions",
                                     dict(messages=user("Non streaming reply, cut at three tokens."), max_tokens=3,
                                          top_p=0.9))
        assert status == 200 and body["object"] == "chat.completion", body
        assert body["choices"][0]["finish_reason"] == "length" and body["usage"]["completion_tokens"] == 3
        assert body["choices"][0]["message"]["content"] == fmt.decode(fmt.encode("Non streaming reply, cut at three tokens.")[:3])
        assert body["ignored_params"] == ["top_p"] and headers.get("X-Sampling") == "greedy"

        status, body, _ = http(base, "/v1/chat/completions",
                               dict(messages=user("one two three four five"), stop=[" three"]))
        assert status == 200 and body["choices"][0]["message"]["content"] == "one two", body

        bad = [http(base, "/v1/chat/completions", dict(messages=[])),
               http(base, "/v1/chat/completions", dict(messages=[dict(role="system", content="only a system")])),
               http(base, "/v1/chat/completions", dict(messages=user("x"), n=2)),
               http(base, "/nope")]
        assert [s for s, _, _ in bad] == [400, 400, 400, 404], [s for s, _, _ in bad]
        assert all("error" in b for _, b, _ in bad)
        status, health, _ = http(base, "/health")
        snap = health["scheduler"]
        assert snap["active"] == 0 and snap["queued"] == 0 and snap["failed"] is None, snap
        return dict(port=server.server_address[1], streams=summary, finished=snap["finished"],
                    errors_checked=[s for s, _, _ in bad])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        sched.close()
        dev.close()


@check
def conversation_reset_mock(fmt, a):
    """POST /v1/conversation/reset on a slot device (MockDevice, 2 slots): both resident conversations are
    forgotten (the mirrors and, by ADMIT, the device's slots); the next request prefills from 0."""
    dev = mock(fmt, slots=2)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    server = make_server(ChatService(sched, fmt, device_kind="mock"), "127.0.0.1", 0, quiet=True)
    threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for text in ("Conversation one.", "Conversation two."):
            collect(sched.submit(fmt.prompt_ids(user(text)), max_tokens=16))
        assert all(s.tokens for s in sched.slots)
        status, r, _ = http(base, "/v1/conversation/reset", {})
        assert status == 200 and r["status"] == "cleared" and r["context"]["used"] == 0, (status, r)
        assert not any(s.tokens for s in sched.slots) and sched.snapshot()["resets"] == 1
        end = time.monotonic() + 5
        while any(s.history for s in dev._slots) and time.monotonic() < end:
            time.sleep(0.01)
        assert not any(s.history for s in dev._slots), [len(s.history) for s in dev._slots]
        req = sched.submit(fmt.prompt_ids(user("Conversation one.")), max_tokens=16)
        collect(req)
        assert req.cached_tokens == 0
        return dict(reset=r)
    finally:
        server.shutdown()
        server.server_close()
        sched.close()
        dev.close()


# ---- the terminal client's per-reply table -----------------------------------------------------

# Recorded `final` (the merged extensions of the last chunks, as serve/server.py's metrics() sends them) and
# usage of three turns, with the client clock (t_start, t_first, t_end): a fresh wafer turn, a resident wafer
# turn in verify mode (cached tokens, MTP E), and an older server without the wafer's numbers (host clock).
RECORDED = dict(
    fresh=(dict(timings=dict(ttft_s=0.162, queue_s=0.001, total_s=0.41, host_decode_tok_s=480.2, prompt_cached=0,
                             clock="wafer corner TSC (749 MHz)", prompt_positions=31, prefill_s=0.083,
                             prefill_tok_s=373.494, generated=120, decode_s=0.229, decode_tok_s=519.651, finish="eos"),
                context=dict(used=150, max=18496, left=18346), server=dict(device="wafer", hold_left_s=5400)),
           dict(prompt_tokens=31, completion_tokens=120, total_tokens=151,
                prompt_tokens_details=dict(cached_tokens=0)), (100.0, 100.2, 100.45)),
    resident_mtp=(dict(timings=dict(ttft_s=0.21, queue_s=0.0, total_s=2.05, host_decode_tok_s=2135.0,
                                    prompt_cached=5120, clock="wafer corner TSC (749 MHz)", prompt_positions=1286,
                                    prefill_s=0.0957, prefill_tok_s=13437.827, generated=3929, decode_s=1.867,
                                    decode_tok_s=2103.910, finish="eos", mtp_tokens_per_pass=2.667),
                       context=dict(used=10334, max=44032, left=33698), server=dict(device="wafer", hold_left_s=1500)),
                  dict(prompt_tokens=6406, completion_tokens=3929, total_tokens=10335,
                       prompt_tokens_details=dict(cached_tokens=5120)), (200.0, 200.25, 202.21)),
    host_clock=(dict(timings=dict(ttft_s=0.5, queue_s=0.1, total_s=2.4, host_decode_tok_s=52.105, prompt_cached=40),
                     context=dict(used=239, max=4096, left=3857)),
                dict(prompt_tokens=140, completion_tokens=100, total_tokens=240,
                     prompt_tokens_details=dict(cached_tokens=40)), (300.0, 300.55, 302.5)),
)
TABLES = dict(
    fresh=["                    INPUT   OUTPUT   TOTAL",
           "Tokens                 31      120     151",
           "Inference time (s)   0.08     0.23    0.31",
           "Speed (t/s)           373      520     484",
           "Round trip time: 0.45 s",
           "Context: 150 of 18,496 positions used, 18,346 left"],
    resident_mtp=["                     INPUT                  OUTPUT    TOTAL",
                  "Tokens               6,406 (5,120 cached)    3,929   10,335",
                  "Inference time (s)    0.10                    1.87     1.96",
                  "Speed (t/s)         66,938                   2,104    5,266",
                  "Round trip time: 2.21 s",
                  "MTP: E 2.67 tokens per verify pass",
                  "Context: 10,334 of 44,032 positions used, 33,698 left",
                  "CS-3 hold: 25 min left"],
    host_clock=["                                INPUT               OUTPUT   TOTAL",
                "Tokens                            140 (40 cached)      100     240",
                "Inference time (s, host clock)   0.40                 1.90    2.30",
                "Speed (t/s, host clock)           350                   52     104",
                "Round trip time: 2.50 s",
                "Context: 239 of 4,096 positions used, 3,857 left"],
)


def chat_args(**kw):
    return argparse.Namespace(**dict(dict(model="x", system=None, max_tokens=None, think=False, script=None,
                                          transcript=None, compact=False, verbose=False), **kw))


def chat_run(base, lines, **kw):
    """serve/client.py's Chat over a script of lines (as --script); returns (its output, its Markdown)."""
    import io
    from serve.client import Chat, Client, Style
    out = io.StringIO()
    chat = Chat(Client(base), chat_args(**kw), Style(False), out=out)
    chat.run(list(lines))
    return out.getvalue(), chat.markdown()


def tables_of(output):
    """The per-reply tables in a chat's output: lists of lines from the INPUT header to the last footer."""
    tables, cur = [], None
    for line in output.splitlines():
        if line.strip().startswith("INPUT"):
            cur = [line]
            tables.append(cur)
        elif cur is not None and line and not line.startswith(("you> ", "[")):
            cur.append(line)
        else:
            cur = None
    return tables


@check
def client_stats_table(fmt, a):
    """The table from recorded responses (fresh, resident with cached tokens and MTP E, host-clock fallback,
    client-clock fallback), and the wafer's MTP field from session_device.timings through server.metrics."""
    from types import SimpleNamespace
    from serve.client import stats_line, stats_table
    from serve.session_device import SessionDevice
    out = {}
    for name, (final, usage, (t_start, t_first, t_end)) in RECORDED.items():
        lines = stats_table(final, usage, t_first, t_end, t_start, n_chunks=usage["completion_tokens"])
        assert lines == TABLES[name], f"{name}:\n" + "\n".join(lines)
        assert len({len(l) for l in lines[:4]}) == 1, f"{name}: columns not right-aligned"
        out[name] = lines
    # --compact: the one line as before
    final, usage, (t_start, t_first, t_end) = RECORDED["resident_mtp"]
    line = stats_line(final, usage, t_first, t_end, t_start, 3929)
    assert line.startswith("[wafer 2103.9 tok/s | first token 0.25 s (prefill 1286 tok, 0.10 s, 5,120 resident)"), line
    # no timings at all (a plain OpenAI server): this client's clock
    lines = stats_table({}, dict(prompt_tokens=20, completion_tokens=11), 10.5, 11.5, 10.0, 11)
    assert lines[2].startswith("Inference time (s, client clock)") and lines[2].split()[-3:] == ["0.50", "1.00", "1.50"]
    assert lines[3].split()[-3:] == ["40", "10", "21"], lines
    out["client_clock"] = lines
    # a missing value (a one-token reply has no decode time) shows "-"
    t = dict(RECORDED["fresh"][0]["timings"], generated=1, decode_s=None, decode_tok_s=None)
    lines = stats_table(dict(timings=t), dict(prompt_tokens=31, completion_tokens=1), 100.2, 100.21, 100.0, 1)
    assert lines[2].split()[-3:] == ["0.08", "-", "0.08"] and lines[3].split()[-3:] == ["373", "-", "386"], lines

    # session_device.timings: mtp_tokens_per_pass from a verify turn's acceptance E only; metrics passes it on
    sess = SimpleNamespace(info=dict(clock_hz=749e6, backend="stub"), capacity=44032, position=10334)
    fake = SimpleNamespace(session=sess)
    last = dict(n_prompt=1286, n_generated=3929, prefill_cycles=71_000_000, decode_cycles=1_398_000_000,
                finish="eos")
    plain = SessionDevice.timings(fake, last, 0.2, 2.0)
    verify = SessionDevice.timings(fake, dict(last, acceptance=dict(hist=[1, 2, 3, 4], tokens_per_pass=[3, 2], E=2.667)),
                                   0.2, 2.0)
    assert "mtp_tokens_per_pass" not in plain and verify["mtp_tokens_per_pass"] == 2.667, verify
    assert "mtp_tokens_per_pass" not in SessionDevice.timings(fake, dict(last, acceptance=None), 0.2, 2.0)
    service = ChatService(None, fmt, device_kind="stub")
    u = dict(prompt_tokens=6406, completion_tokens=3929, total_tokens=10335, prompt_tokens_details=dict(cached_tokens=5120))
    m = service.metrics(dict(timing=dict(ttft_s=0.2, queue_s=0.0, total_s=2.0, decode_tok_s=2000.0), wafer=verify, usage=u))
    assert m["timings"]["mtp_tokens_per_pass"] == 2.667 and m["timings"]["prompt_cached"] == 5120, m
    m = service.metrics(dict(timing={}, wafer=plain, usage=u))
    assert "mtp_tokens_per_pass" not in m["timings"], m
    out["mtp_field"] = verify["mtp_tokens_per_pass"]
    return out


@check
def client_stats_end_to_end(fmt, a):
    """serve/client.py's Chat against a live server: the stub session (wafer numbers from the rc1 timing model)
    for a fresh turn, a resident turn (cached tokens) and a /new turn, as the table and --compact; MockDevice
    (no wafer numbers) for the host-clock fallback."""
    from host.session import open_session
    from serve.session_device import SessionDevice
    script = ["Turn one from the client.", "Turn two, resident.", "/new", "A new conversation."]
    out = {}
    session = open_session("stub", reply=echo_reply(fmt.encode("<|im_start|>user\n"), fmt.eos_ids[0]), speed=0.0,
                           load_s=0.0, eos_ids=fmt.eos_ids)
    device = SessionDevice(session, heartbeat_s=0)
    sched = Scheduler(device, fmt.detokenizer, eos_ids=fmt.eos_ids)
    service = ChatService(sched, fmt, device_kind="stub")
    server = make_server(service, "127.0.0.1", 0, quiet=True)
    http_thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
    http_thread.start()
    runner = threading.Thread(target=device.run, kwargs=dict(poll_s=0.02), daemon=True)   # the session's one thread
    runner.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        text, md = chat_run(base, script)
        tables = tables_of(text)
        assert len(tables) == 3, text
        for t in tables:
            assert [l.split()[0] for l in t[:4]] == ["INPUT", "Tokens", "Inference", "Speed"], t
            assert "clock" not in "".join(t[:4]), t              # the wafer's numbers, not a fallback
            assert t[4].startswith("Round trip time: ") and t[-1].startswith("Context: "), t
            assert len({len(l) for l in t[:4]}) == 1, t
            assert not any(l.startswith("MTP:") for l in t), t   # the stub has no verify mode
        assert "cached)" in tables[1][1] and "cached" not in tables[0][1] and "cached" not in tables[2][1], text
        assert md.count("```") == 6 and "INPUT" in md, md
        out["table_turn2"] = tables[1]
        text, md = chat_run(base, script, compact=True)
        lines = [l for l in text.splitlines() if l.startswith("[wafer")]
        assert len(lines) == 3 and "resident" in lines[1] and "resident" not in lines[2] and not tables_of(text), text
        assert md.count("`[wafer") == 3, md
        out["compact_turn2"] = lines[1]
    finally:
        server.shutdown()
        server.server_close()
        sched.close()
        device.close()
        runner.join(timeout=10)
        session.close()

    dev = mock(fmt, slots=1)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    server = make_server(ChatService(sched, fmt, device_kind="mock"), "127.0.0.1", 0, quiet=True)
    http_thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
    http_thread.start()
    try:
        text, _ = chat_run(f"http://127.0.0.1:{server.server_address[1]}", script[:2])
        tables = tables_of(text)
        assert len(tables) == 2 and all("Inference time (s, host clock)" in t[2] for t in tables), text
        assert "cached)" in tables[1][1], text
        out["host_clock_turn2"] = tables[1]
    finally:
        server.shutdown()
        server.server_close()
        sched.close()
        dev.close()
    return out


# ---- real CPU reference (optional) ---------------------------------------------------------

def available_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


@check
def reference_device(fmt, a):
    if not (a.reference and a.tensors):
        return dict(skipped="no --reference/--tensors given")
    gb = available_gb()
    if gb < 30:
        return dict(skipped=f"only {gb:.1f} GB available (needs >= 30 GB)")
    dev = ReferenceSlotDevice.load(a.model, a.reference, a.tensors, threads=4)
    sched = Scheduler(dev, fmt.detokenizer, eos_ids=fmt.eos_ids)
    try:
        req = sched.submit(WORKLOAD["prompt_ids"], max_tokens=3)
        text, info, _ = collect(req, timeout=3600)
        assert req.emitted == WORKLOAD["expected_ids"][:3], (req.emitted, WORKLOAD["expected_ids"][:3])
        return dict(text=text, ids=req.emitted, timing=info["timing"])
    finally:
        sched.close()
        dev.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True, help="dir with tokenizer.json, chat_template.jinja, ...")
    p.add_argument("--reference", type=Path, help="optional: real CPU reference dir")
    p.add_argument("--tensors", type=Path, help="optional: tensors.json for the reference")
    p.add_argument("--only", nargs="*", help="run only these checks")
    p.add_argument("--out", type=Path, default=ROOT / "tests/result-serve.json")
    a = p.parse_args()
    fmt = ChatFormatter(a.model)
    records = []
    for fn in CHECKS:
        if a.only and fn.__name__ not in a.only:
            continue
        t0 = time.monotonic()
        try:
            details = fn(fmt, a)
            status = "skipped" if "skipped" in details else "passed"
        except Exception as exc:
            details = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=4))
            status = "failed"
        records.append(dict(check=fn.__name__, status=status, seconds=round(time.monotonic() - t0, 3), **details))
        print(f"{status:7s} {fn.__name__:28s} {records[-1]['seconds']:7.2f} s  "
              + (details.get("error") or details.get("skipped") or ""), flush=True)
    passed = all(r["status"] != "failed" for r in records)
    counts = {s: sum(1 for r in records if r["status"] == s) for s in ("passed", "failed", "skipped")}
    result = dict(passed=passed, counts=counts, checks=records)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(all_passed=passed, **counts)))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
