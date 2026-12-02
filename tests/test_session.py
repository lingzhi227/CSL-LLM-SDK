#!/usr/bin/env python3
"""host/session.py on the corner model (StubSession): the session's bookkeeping and the closed loop's host
protocol (host/closed_loop.py) without hardware. Every check compares the model's KV (its inputs, one per
position) with the conversation the session says it fed.

    python3 tests/test_session.py
"""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host.session import (PROGRESS_EVERY, ContextFull, ResetUnsupported, SessionClosed,  # noqa: E402
                          StubSession)

EOS = 248046


def run(s, ids, max_new, **kw):
    toks = [t for t in s.turn(ids, max_new, **kw)]
    return [t.id for t in toks if t.id is not None], toks


def expect_inputs(conv, s):
    got = s.dev.inputs
    assert got == conv, f"model KV {len(got)} != conversation {len(conv)}: first diff at " \
        f"{next((i for i, (a, b) in enumerate(zip(got, conv)) if a != b), min(len(got), len(conv)))}"
    assert s.position == len(conv), (s.position, len(conv))


def test_turns():
    reply = lambda ids: [ids[-1] + 1, ids[-1] + 2, ids[-1] + 3]       # noqa: E731
    s = StubSession.open(speed=0, load_s=0, reply=reply)
    conv = []
    gen, toks = run(s, [10, 11, 12], 16)
    assert gen == [13, 14, 15, EOS] and s.last_turn["finish"] == "eos", (gen, s.last_turn)
    assert [t.index for t in toks] == [0, 1, 2, 3] and toks[0].position == 2
    conv += [10, 11, 12] + gen[:-1]                    # the EOS is made but not fed back
    expect_inputs(conv, s)
    assert s.pending_token == EOS
    gen2, _ = run(s, [20, 21], 16)                       # fed: EOS, 20, 21
    assert gen2 == [22, 23, 24, EOS], gen2
    conv += [EOS, 20, 21] + gen2[:-1]
    expect_inputs(conv, s)
    lt = s.last_turn
    assert lt["n_prompt"] == 3 and lt["n_generated"] == 4 and lt["passes"] == 6, lt
    gen3, _ = run(s, [], 2)                             # max_new 2: no EOS, finish length
    assert len(gen3) == 2 and s.last_turn["finish"] == "length", (gen3, s.last_turn)
    conv += [EOS] + gen3[:-1]
    expect_inputs(conv, s)
    assert s.pending_token == gen3[-1]
    s.close()
    try:
        run(s, [1], 1)
        raise AssertionError("a closed session ran a turn")
    except SessionClosed:
        pass
    print("turns: ok")


def test_context():
    s = StubSession.open(speed=0, load_s=0, capacity=40, reply=list(range(100, 200)))
    try:
        run(s, list(range(41)), 4)
        raise AssertionError("ContextFull expected")
    except ContextFull:
        pass
    gen, _ = run(s, list(range(30)), 64)                # 30 fed, 11 fit: finish context
    assert len(gen) == 11 and s.last_turn["finish"] == "context" and s.position == 40, (len(gen), s.last_turn)
    assert s.context_left == 0
    try:
        run(s, [1], 1)
        raise AssertionError("ContextFull expected at a full cache")
    except ContextFull:
        pass
    print("context: ok")


def test_streamed_prompt_and_progress():
    s = StubSession.open(speed=0, load_s=0, rings=(64, 64), reply=[7, 8])
    prompt = [1000 + i for i in range(3 * PROGRESS_EVERY + 5)]
    gen, toks = run(s, prompt, 8)
    assert gen == [7, 8, EOS], gen
    prog = [t.position for t in toks if t.id is None]
    assert prog == [PROGRESS_EVERY - 1, 2 * PROGRESS_EVERY - 1, 3 * PROGRESS_EVERY - 1], prog
    assert s.last_turn["refills"] > 0
    expect_inputs(prompt + [7, 8], s)
    print(f"streamed prompt: ok ({s.last_turn['refills']} refills)")


def test_stop():
    s = StubSession.open(rate_tok_s=2000, load_s=0, reply=list(range(10, 5000)))
    gen, n = [], 0
    for t in s.turn([1, 2, 3], 4000):
        if t.id is None:
            continue
        gen.append(t.id)
        n += 1
        if n == 20:
            s.stop_turn()
    # the stop is seen at the next log read: a poll's passes (2 ms / 0.5 ms) plus the one in flight, plus jitter
    assert s.last_turn["finish"] == "stopped" and 20 <= len(gen) <= 32, (len(gen), s.last_turn)
    expect_inputs([1, 2, 3] + gen[:-1], s)
    assert s.pending_token == gen[-1]
    gen2, _ = run(s, [], 3)                              # the conversation goes on from the pending token
    expect_inputs([1, 2, 3] + gen + gen2[:-1], s)
    print(f"stop: ok ({len(gen)} tokens)")


def test_stop_from_thread_and_early_close():
    s = StubSession.open(rate_tok_s=2000, load_s=0, reply=list(range(10, 5000)))
    threading.Timer(0.02, s.stop_turn).start()
    gen, _ = run(s, [1, 2, 3], 4000)
    assert s.last_turn["finish"] == "stopped" and len(gen) < 200, (len(gen), s.last_turn)
    conv = [1, 2, 3] + gen[:-1]
    expect_inputs(conv, s)
    it = s.turn([5], 4000)                               # close the generator early: stopped and drained
    first = [next(it) for _ in range(5)]
    it.close()
    assert s.last_turn["finish"] == "stopped" and s.state == "idle", s.last_turn
    assert s.position == len(conv) + s.last_turn["passes"]
    assert s.dev.inputs[len(conv):len(conv) + 2] == [gen[-1], 5] and len(first) == 5
    print("stop from a thread, early close: ok")


def test_hold_and_reset():
    s = StubSession.open(speed=0, load_s=0, max_hold_s=0.2, reply=[5, 6])
    a, _ = run(s, [1, 2], 8)
    s.new_conversation()                                 # the stub resets in place (onchip)
    assert s.position == 0 and s.pending_token is None
    b, _ = run(s, [1, 2], 8)
    assert a == b and s.dev.inputs == [1, 2, 5, 6], (a, b, s.dev.inputs)
    print(s.heartbeat())
    time.sleep(0.25)
    try:
        run(s, [3], 2)
        raise AssertionError("max_hold_s did not close the session")
    except SessionClosed:
        assert s.state == "closed"
    r = StubSession.open(speed=0, load_s=0, reload_s=0.01)
    run(r, [1, 2], 4)
    try:
        r.new_conversation()
        raise AssertionError("ResetUnsupported expected (rc1-like stub)")
    except ResetUnsupported:
        pass
    r.new_conversation(allow_reload=True)
    assert r.position == 0 and r.pending_token is None
    print("hold, reset, reload: ok")


def test_timing():
    s = StubSession.open(speed=1.0, load_s=0, reply=list(range(100, 140)))
    t = time.monotonic()
    gen, toks = run(s, list(range(28)), 64)
    wall = time.monotonic() - t
    lt = s.last_turn
    tok_s = (lt["n_generated"] - 1) / (lt["decode_cycles"] / 749e6)
    assert 520 < tok_s < 540, tok_s                      # the rc1 wafer's 530 tok/s at short context
    assert wall > 0.9 * lt["passes"] * 1_415_003 / 749e6, wall
    print(f"timing: ok ({tok_s:.0f} tok/s by the TSC, {wall:.3f} s wall for {lt['passes']} passes)")


def test_pipelined():
    """Region pipelining (gen/wafer.py --pipeline, docs/pipeline.md): the prompt's passes run up to the window at a
    time; the conversation, the progress events, the streamed ring and the reset are as without it."""
    reply = lambda ids: [ids[-1] + 1, ids[-1] + 2]       # noqa: E731
    s = StubSession.open(speed=0, load_s=0, rings=(64, 64), window=6, reply=reply)
    assert s.info["window"] == 6
    prompt = [1000 + i for i in range(2 * PROGRESS_EVERY + 7)]
    gen, toks = run(s, prompt, 8)
    assert gen == [prompt[-1] + 1, prompt[-1] + 2, EOS], gen
    assert [t.position for t in toks if t.id is None] == [PROGRESS_EVERY - 1, 2 * PROGRESS_EVERY - 1]
    assert s.last_turn["refills"] > 0 and s.last_turn["window"] == 6, s.last_turn
    expect_inputs(prompt + gen[:-1], s)
    gen2, _ = run(s, [5, 6, 7], 8)                       # the next turn: EOS, 5, 6, 7 pipelined
    assert gen2 == [8, 9, EOS], gen2
    expect_inputs(prompt + gen[:-1] + [EOS, 5, 6, 7] + gen2[:-1], s)
    s.new_conversation()
    gen3, _ = run(s, prompt[:10], 8, record=True)
    assert gen3 == [prompt[9] + 1, prompt[9] + 2, EOS] and len(s.last_turn["tokens_all"]) == 12, s.last_turn
    print("pipelined: ok")


def test_pipelined_timing():
    """The model's speeds: the prompt ~4x the unpipelined rate (one region pass per position), decode unchanged;
    window 1 (window_override) is the unpipelined protocol on the same program."""
    rates = {}
    for w in (6, 1):
        s = StubSession.open(speed=0, load_s=0, window=6, reply=list(range(100, 140)))
        s.dev.window_override = w
        run(s, list(range(400)), 16)
        lt = s.last_turn
        rates[w] = (lt["n_prompt"] - 1) / (lt["prefill_cycles"] / 749e6), (lt["n_generated"] - 1) / (lt["decode_cycles"] / 749e6)
    assert 3.9 < rates[6][0] / rates[1][0] < 4.1 and abs(rates[6][1] - rates[1][1]) < 1, rates
    print(f"pipelined timing: ok (prompt {rates[6][0]:.0f} vs {rates[1][0]:.0f} positions/s, decode {rates[6][1]:.0f} tok/s)")


if __name__ == "__main__":
    test_turns()
    test_context()
    test_streamed_prompt_and_progress()
    test_stop()
    test_stop_from_thread_and_early_close()
    test_hold_and_reset()
    test_timing()
    test_pipelined()
    test_pipelined_timing()
    print("all session tests pass")
