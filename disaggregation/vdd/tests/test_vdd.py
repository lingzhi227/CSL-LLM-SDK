"""python3 -m unittest discover -s vdd/tests -t .        numpy and the standard library only."""
import json
import os
import shlex
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from vdd.clock import Item, Log, Stage, read_log, replay, union
from vdd.mockwafer import Wafer
from vdd.send import LiveSource, Source, send
from vdd.state import CHUNK, Spec, State, StateError, bf16_to_f32, to_f16
from vdd.tiny import Gpu, Model
from vdd.wire import ACK, DATA, HAVE, HELLO, Conn, LoopbackServer, Sink, WireError

ROOT = str(Path(__file__).resolve().parents[2])
RNG = np.random.default_rng(3)


def some_state(T=50, seed=0):
    r = np.random.default_rng(seed)
    e = []
    for l in range(3):
        e += [("kv_k", l, "f16", r.normal(size=(T, 2, 8)).astype("<f2"), 0), ("kv_v", l, "f16", r.normal(size=(T, 2, 8)).astype("<f2"), 0)]
    e += [("win_k", 3, "f16", r.normal(size=(5, 2, 8)).astype("<f2"), T - 5), ("win_v", 3, "f16", r.normal(size=(5, 2, 8)).astype("<f2"), T - 5),
          ("rnn", 4, "f32", r.normal(size=(2, 64, 64)).astype("<f4"), 0)]
    return State.build("m", "rev", "test", r.integers(0, 1000, T), e)


def same(a: State, b: State):
    return a.header == b.header and all(np.array_equal(np.asarray(a.arrays[k]), np.asarray(b.arrays[k])) for k in a.arrays)


class Tmp(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.dir = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()


class TestState(Tmp):
    def test_save_load(self):
        s = some_state()
        s.save(self.dir / "a")
        self.assertTrue(same(s, State.load(self.dir / "a")))

    def test_damage_is_found(self):
        s = some_state()
        s.save(self.dir / "a")
        f = self.dir / "a" / "0003.bin"
        b = bytearray(f.read_bytes()); b[10] ^= 1; f.write_bytes(b)
        with self.assertRaisesRegex(StateError, "manifest"):
            State.load(self.dir / "a")
        (self.dir / "a" / "manifest.json").unlink()
        with self.assertRaisesRegex(StateError, "incomplete"):
            State.load(self.dir / "a")

    def test_wrong_shapes_and_positions(self):
        T, a = 10, np.zeros((10, 1, 4), "<f2")
        ok = [("kv_k", 0, "f16", a, 0), ("kv_v", 0, "f16", a, 0)]
        State.build("m", "r", "n", range(T), ok)
        for bad in ([("kv_k", 0, "f16", a[:9], 0), ("kv_v", 0, "f16", a[:9], 0)],                 # a position is missing
                    [("kv_k", 0, "f16", a, 0)],                                                    # no values
                    ok + ok[:1],                                                                   # twice
                    [("win_k", 0, "f16", a[:4], 5), ("win_v", 0, "f16", a[:4], 5)],                # window ends too early
                    [("kv_k", 0, "f32", a, 0), ("kv_v", 0, "f16", a, 0)]):                         # tag and array disagree
            with self.assertRaises(StateError):
                State.build("m", "r", "n", range(T), bad)

    def test_not_finite(self):
        s = some_state()
        s.arrays["rnn.4"] = s.arrays["rnn.4"].copy()
        s.arrays["rnn.4"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(StateError, "finite"):
            s.check()

    def test_expect(self):
        s = some_state()
        s.expect("m", "rev", s["tokens"])
        for a in (("m", "other"), ("x", "rev"), ("m", "rev", s["tokens"][::-1])):
            with self.assertRaises(StateError):
                s.expect(*a)

    def test_delta(self):
        s = some_state(50)
        short = [(x.kind, x.layer, x.dtype, s.arrays[x.name][:30] if x.kind.startswith("kv") else s.arrays[x.name],
                  0 if not x.kind.startswith("win") else 25) for x in s.header.specs if x.kind != "tokens"]
        old = State.build("m", "rev", "test", s["tokens"][:30], short)
        d = s.delta(30)
        self.assertLess(d.nbytes, s.nbytes)
        self.assertTrue(same(old.extend(d), s))
        with self.assertRaises(StateError):
            some_state(30, seed=9).extend(d)            # another conversation

    def test_formats(self):
        x = np.array([1.0, -2.5, 3.140625, 1e-3], "<f4")
        b = (x.view("<u4") >> 16).astype("<u2")
        np.testing.assert_allclose(bf16_to_f32(b), x, rtol=1e-2)
        y, info = to_f16(b, "bf16")
        self.assertEqual(info["overflow"], 0)
        np.testing.assert_array_equal(y[:3], bf16_to_f32(b)[:3])
        with self.assertRaisesRegex(StateError, "fit"):
            to_f16(np.array([1e6], "<f4"), "f32")


class Breaks:
    """Let a connection die after so many bytes."""

    def __init__(self, f, left):
        self.f, self.left = f, left

    def write(self, b):
        self.left[0] -= len(b)
        if self.left[0] < 0:
            self.f.flush()
            raise BrokenPipeError("test")
        return self.f.write(b)

    def flush(self): self.f.flush()


class TestWire(Tmp):
    def server(self, name="out"):
        s = LoopbackServer(self.dir / name)
        self.addCleanup(s.close)
        return s

    def test_streams_and_chunks(self):
        s = some_state()
        for k, (n, chunk, window) in enumerate([(1, CHUNK, 1 << 20), (1, 100, 100), (4, 333, 1000), (8, 64, 10000)]):
            v = self.server(f"o{k}")
            r = send(Source(s), v.connect, n, chunk, window)
            self.assertEqual(r["payload_bytes"], s.nbytes)
            got = State.load(self.dir / f"o{k}")
            self.assertTrue(same(s, got))
            self.assertEqual(r["digest"], json.loads((self.dir / f"o{k}" / "manifest.json").read_text())["digest"])

    def test_again_costs_nothing(self):
        s, v = some_state(), self.server()
        a = send(Source(s), v.connect, 2)
        b = send(Source(s), v.connect, 2)
        self.assertEqual((b["payload_bytes"], b["digest"]), (0, a["digest"]))

    def test_broken_connections_resume(self):
        s, v = some_state(), self.server()
        budget = iter([[6000], [9000], [20000], [1 << 40], [1 << 40], [1 << 40], [1 << 40]])
        lock = threading.Lock()

        def connect():
            c = v.connect()
            with lock:
                c.w = Breaks(c.w, next(budget))
            return c
        r = send(Source(s), connect, 2, chunk=500, window=2000, pause=0.01)
        self.assertGreaterEqual(r["reconnects"], 2)
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_resume_after_the_sender_died(self):
        s, v = some_state(), self.server()
        c = v.connect()
        c.w = Breaks(c.w, [15000])
        with self.assertRaises(OSError):
            send(Source(s), lambda: c, 1, chunk=500, retries=0)
        self.assertFalse((self.dir / "out").exists())
        with self.assertRaisesRegex(StateError, "manifest"):
            State.load(self.dir / "out.partial")
        time.sleep(0.1)
        r = send(Source(s), v.connect, 1, chunk=500)
        self.assertLess(r["payload_bytes"], s.nbytes)
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_lost_writes_are_sent_again(self):
        s = some_state()
        k = Sink(self.dir / "out", s.header, 500)
        src = Source(s)
        for c in range(4):
            k.write(1, c, bytes(src.read(1, 500 * c, 500)))
        k.journal.write("1 9 123")                      # torn line: the process died while writing it
        k.close()
        f = self.dir / "out.partial" / "0001.bin"
        b = bytearray(f.read_bytes()); b[700] ^= 255; f.write_bytes(b)          # chunk 1 never reached the disk
        k = Sink(self.dir / "out", s.header, 500)
        self.assertEqual(sorted(k.have()), [(1, 0), (1, 2), (1, 3)])
        k.close()
        r = send(src, self.server().connect, 2, chunk=500)
        self.assertEqual(r["payload_bytes"], s.nbytes - 1100)                  # chunks of 500, 500 and 100 bytes were good
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_flipped_bit_on_the_wire(self):
        s, v = some_state(), self.server()
        c = v.connect()
        real, n = c.w.write, [0]

        class Flip:
            def write(self, b):
                n[0] += 1
                if n[0] == 12:
                    b = bytes([b[0] ^ 1]) + bytes(b[1:])
                return real(b)
            flush = staticmethod(c.w.flush)
        c.w = Flip()
        conns = iter([c])
        r = send(Source(s), lambda: next(conns, None) or v.connect(), 1, chunk=500, pause=0.01)
        self.assertEqual(r["reconnects"], 1)
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_other_state_is_refused(self):
        v = self.server()
        send(Source(some_state()), v.connect)
        with self.assertRaisesRegex(WireError, "another state"):
            send(Source(some_state(seed=5)), v.connect)

    def test_commit_needs_everything_and_the_right_hash(self):
        s = some_state()
        src = Source(s)
        v = self.server()
        with self.assertRaisesRegex(WireError, "missing"):
            send(src, v.connect, 1, chunk=500, part=(0, 2))
        real = src.sha
        src.sha = lambda i: real(i) if i else "0" * 64
        with self.assertRaisesRegex(WireError, "hashed"):
            send(src, v.connect, 1, chunk=500)
        src.sha = real
        send(src, v.connect, 1, chunk=500)
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_bad_chunk_numbers(self):
        s, v = some_state(), self.server()
        c = v.connect()
        c.send(HELLO, dict(header=s.header.to_json(), chunk=500))
        self.assertEqual(c.recv()[0], HAVE)
        c.send(DATA, dict(i=0, c=10 ** 6), b"x" * 500)
        with self.assertRaisesRegex(WireError, "chunk"):
            c.recv()
        c.close()

    def test_over_a_process_with_noise(self):
        """What ssh looks like: another process on standard input and output, with a chatty login shell in front."""
        s = some_state()
        s.save(self.dir / "in")
        cmd = f"{shlex.quote(sys.executable)} -m vdd recv {shlex.quote(str(self.dir / 'out'))}"
        sh = ["sh", "-c", f"echo 'Welcome to the cluster'; cd {shlex.quote(ROOT)} && exec {cmd}"]
        r = send(Source(State.load(self.dir / "in")), lambda: Conn.command(sh), 3, chunk=700)
        self.assertEqual(r["payload_bytes"], s.nbytes)
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_relay(self):
        """GPU host -> this machine -> wafer host, three processes in a row, three streams."""
        from vdd.__main__ import relay
        s = some_state()
        s.save(self.dir / "in")
        py, cwd = shlex.quote(sys.executable), os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(ROOT)
        r = relay(f"{py} -m vdd push {self.dir / 'in'} --chunk 600 {{part}}", f"{py} -m vdd recv {self.dir / 'out'}", 3)
        self.assertTrue(r["ok"], r)
        self.assertTrue(same(s, State.load(self.dir / "out")))

    def test_live(self):
        """Layers leave while later ones do not exist yet."""
        s, v = some_state(), self.server()
        src, order = LiveSource(s.header), []

        def produce():
            for x in s.header.specs:
                time.sleep(0.01)
                order.append((x.name, time.monotonic()))
                src.put(x.name, s.arrays[x.name])
        t = threading.Thread(target=produce)
        log = Log()
        t.start()
        send(src, v.connect, 2, chunk=500, log=log)
        t.join()
        self.assertTrue(same(s, State.load(self.dir / "out")))
        first = min(e["t0"] for e in log.events if e["stage"] == "network")
        self.assertLess(first, order[-1][1])
        bad = LiveSource(s.header)
        bad.fail("out of memory")
        with self.assertRaisesRegex(StateError, "out of memory"):
            send(bad, self.server("o2").connect, 1)


class TestClock(Tmp):
    def test_by_hand(self):
        it = [Item("a", 100), Item("b", 100)]
        net = dict(bandwidth=50, latency=0.5)
        self.assertEqual(replay([Stage("x", per_item=1), Stage("n", **net), Stage("y", per_item=1)], it)["seconds"], 6.5)
        self.assertEqual(replay([Stage("x", per_item=1), Stage("n", barrier=True, **net), Stage("y", per_item=1)], it)["seconds"], 7.5)
        r = replay([Stage("x", seconds=dict(a=1, b=3)), Stage("y", seconds=dict(a=2, b=2))], it)
        self.assertEqual((r["seconds"], r["stages"]), (6, dict(x="measured", y="measured")))
        self.assertEqual(union([(0, 2), (1, 3), (5, 6)]), 4)

    def test_log_file(self):
        g = Log(self.dir / "l")
        with g.stage("export", "layer.0", 10):
            time.sleep(0.02)
        g.close()
        self.assertGreaterEqual(read_log(self.dir / "l").durations("export")["layer.0"], 0.02)

    def test_prediction_against_a_real_pipeline(self):
        """Three stages as threads with sleeps in place of work and wire: the replay must predict the wall clock.  15 % because sleeps run late."""
        import queue
        items = [Item(f"l{i}", n) for i, n in enumerate([300, 100, 500, 200, 400, 100])]
        work = dict(zip((x.name for x in items), (0.03, 0.05, 0.01, 0.04, 0.02, 0.06)))
        bw, lat, load = 10_000.0, 0.03, 8_000.0
        q1, q2 = queue.Queue(), queue.Queue()
        t0 = time.monotonic()

        def export():
            for x in items:
                time.sleep(work[x.name]); q1.put(x)
            q1.put(None)

        def net():
            while (x := q1.get()) is not None:
                time.sleep(x.nbytes / bw)
                q2.put((time.monotonic() + lat, x))     # in flight while the wire already sends the next
            q2.put((0, None))
        for f in (export, net):
            threading.Thread(target=f, daemon=True).start()
        while True:
            due, x = q2.get()
            if x is None:
                break
            time.sleep(max(0, due - time.monotonic()))
            time.sleep(x.nbytes / load)
        wall = time.monotonic() - t0
        want = replay([Stage("export", seconds=work), Stage("net", bandwidth=bw, latency=lat), Stage("load", bandwidth=load)], items)["seconds"]
        self.assertAlmostEqual(wall / want, 1, delta=0.15)


class TestEndToEnd(Tmp):
    """Read a prompt on one side, move the state, decode on the other.  Logits must be the same bits as in one uninterrupted run."""

    def move(self, st, name="out", **kw):
        v = LoopbackServer(self.dir / name)
        try:
            send(Source(st), v.connect, 3, chunk=777, window=3000, **kw)
        finally:
            v.close()
        return State.load(self.dir / name)

    def test_continue_on_the_wafer(self):
        for layers, n in (("gfwgf", 40), ("f", 3), ("w", 4), ("g", 25), ("wfwf", 33), ("gfwgf", 2)):
            m = Model(layers)
            P = RNG.integers(0, m.vocab, n).tolist()
            want, logits = Gpu(m).generate(P, 25)
            g = Gpu(m)
            g.read(P[:-1])
            w = Wafer(m)
            w.load(self.move(g.export(), f"s-{layers}-{n}"))
            got, l2 = w.turn(P[-1:], 25)
            self.assertEqual(got, want, layers)
            np.testing.assert_array_equal(l2, logits)
            self.assertEqual(w.position, n + 25 - 1)

    def test_one_wrong_value_shows(self):
        """The comparison can fail: any layer's state changed in one place gives other logits."""
        m = Model()
        P = RNG.integers(0, m.vocab, 30).tolist()
        _, logits = Gpu(m).generate(P, 3)
        g = Gpu(m)
        g.read(P[:-1])
        st = g.export()
        for s in st.header.specs:
            if s.kind == "tokens":
                continue
            bad = {k: np.array(v) for k, v in st.arrays.items()}
            x = bad[s.name].reshape(-1)
            x[len(x) // 2] += 0.5
            w = Wafer(m)
            w.load(State(st.header, bad))
            self.assertFalse(np.array_equal(w.turn(P[-1:], 3)[1], logits), s.name)

    def test_turns_send_only_what_is_new(self):
        """Agent: the GPU reads, the wafer answers, the tool result comes, the GPU reads the answer and the result, only the delta moves."""
        m, g = Model(), None
        talk, g, w = [], Gpu(m), Wafer(m)
        full = []
        for turn, n in enumerate((60, 12, 20)):
            new = RNG.integers(0, m.vocab, n).tolist()
            talk += new
            g.read(talk[len(g.tokens):-1])                                     # the wafer's answer of the last turn is in `talk`: tokens came back, not KV
            st = g.export()
            since = w.position if turn else 0
            moved = self.move(st.delta(since) if turn else st, f"t{turn}")
            full.append((moved.nbytes, st.nbytes))
            w.load(moved)
            ans, l2 = w.turn(talk[-1:], 15)
            want, logits = Gpu(m).generate(talk, 15)
            self.assertEqual(ans, want)
            np.testing.assert_array_equal(l2, logits)
            talk += ans
        self.assertLess(full[2][0], full[2][1] / 1.5)

    def test_refusals(self):
        m = Model()
        g = Gpu(m)
        g.read(range(1, 20))
        st = g.export()
        with self.assertRaises(StateError):
            Wafer(Model(seed=8)).load(st)                                      # other weights
        with self.assertRaises(StateError):
            Wafer(m, capacity=10).load(st)
        with self.assertRaises(StateError):
            Wafer(m).load(st.delta(5))                                         # a delta on nothing
        w = Wafer(m)
        g2 = Gpu(m)
        g2.read(range(30, 45))
        w.load(g2.export())
        with self.assertRaises(StateError):
            w.load(st.delta(5))                                                # a delta on another conversation


class TestSpec(unittest.TestCase):
    def test_chunks(self):
        s = Spec("x", "rnn", 0, "f32", (10, 3))
        self.assertEqual(s.chunks(50), [(0, 50), (50, 50), (100, 20)])
        self.assertEqual(Spec("x", "kv_k", 0, "f16", (0, 2, 2)).chunks(), [])
        self.assertEqual(ACK, 4)


if __name__ == "__main__":
    unittest.main()
