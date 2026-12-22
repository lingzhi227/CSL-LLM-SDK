#!/usr/bin/env cs_python
"""The vocabulary alone (head, embedding, token loop) in a closed loop (gen/strip.py alone, csl/vocab/stub.csl) against
its twin, token for token and bit for bit in the stubs' states: turns without and with proposed tokens, wrong ones
taken back, stop tokens, equal logits, a full context, a new conversation.

    cs_python models/qwen4/tests/test_strip.py --dir build/vocab --new 24
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen.strip import Host, alone                                # noqa: E402
from models.qwen4.ref import strip_engine as ref                              # noqa: E402

U32, F32, F16 = np.uint32, np.float32, np.float16
T0 = time.monotonic()


def log(m): print(f"[{time.monotonic() - T0:7.1f} s] {m}", flush=True)


class Device:
    """32-bit transfers, data [height][width][words]"""

    def __init__(self, out, threads):
        # pylint: disable=import-error,no-name-in-module
        from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType as DT, MemcpyOrder as ORD, SdkRuntime, SdkTarget, SimfabConfig, get_platform
        self.rt = SdkRuntime(str(out), get_platform(None, SimfabConfig(num_threads=threads, suppress_trace=True,
            dump_core=False), SdkTarget.WSE3))
        self.rt.load()
        self.rt.run()
        self.kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)

    def stop(self): self.rt.stop()
    def launch(self, f, *args): self.rt.launch(f, *(np.int16(v) for v in args), nonblock=False)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1).view(U32)
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **self.kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, -1)


class Model:
    """csl/vocab/stub.csl: s(p) = s(p - 1) / 2 + embedding, s(0) = 0, x = f16(s wn), with the twin's tables. All
    positions of a conversation, certain tokens only."""

    def __init__(self, twin, wn): self.twin, self.wn, self.s, self.p = twin, wn, np.zeros(len(wn), F32), 0

    def feed(self, token):
        self.s = self.s * F32(0.5) + self.twin.embedding(token) if self.p else np.zeros_like(self.s)
        self.p += 1
        return self.twin.next_token((self.s * self.wn).astype(F16))

    def turn(self, prompt, max_new, stops, limit):
        """[tokens], why"""
        out = []
        for t in prompt: n = self.feed(t)
        while True:
            out.append(n)
            if n in stops: return out, 1
            if len(out) >= max_new: return out, 2
            if self.p >= limit: return out, 3
            n = self.feed(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--wait", type=float, default=600, help="seconds a turn may take")
    ap.add_argument("--short", action="store_true", help="two turns only")
    ap.add_argument("--poll", type=float, default=0.5,
        help="seconds between two looks at the counters. The simulator dies when the host says nothing for 20,000 to 40,000 simulated cycles (docs/vocab.md section 7): small layouts simulate thousands of cycles a second")
    ap.add_argument("--first-look", type=float, default=0,
        help="seconds after the start of a turn before the host reads anything. A diagnosis of 12 December: the simulator dies at that read (docs/vocab.md section 7)")
    a = ap.parse_args()
    d = Path(a.dir)
    j = json.loads((d / "plan.json").read_text())
    plan = alone(j)
    H = j["H"]
    HID, V = 16 * H, plan.tokens - 5
    rng = np.random.default_rng(5)
    wh, we = rng.normal(0, 0.02, (V, HID)), rng.normal(0, 0.015, (V, HID))
    # every token of the upper half has a double in the lower half,
    wh[V // 2:] = wh[(7 * np.arange(V - V // 2) + 3) % (V // 2)]
    # some have one beside them: equal logits in a batch, in other batches, rows, blocks and parts
    wh[1:V // 2:6] = wh[0:V // 2 - 1:6]
    head, embed = ref.Table.fitted(wh, j["bits"], ref.HEAD_PIECE), ref.Table.fitted(we, j["ebits"], ref.EMBED_PIECE)
    twin = ref.Twin(plan, head, embed)
    wn = rng.normal(0, 1, HID).astype(F32)
    stubs = [(H, y) for y in range(H)]
    G = plan.GMAX
    N = a.new
    ok = True
    res = []
    dev = Device(d / "out", a.threads)
    s = Host(dev, plan)
    h0, em = plan.heads[0], plan.embed

    def state():
        """who has done what: for a turn that does not end"""
        for q in plan.heads:
            for b in q.blocks:
                print("head", q.name, "block at", b.x, "positions",
                    s.get(q.at, "stats", b.x, q.y0, plan.TC, q.rows, 3)[:, :, 2].tolist(), "roots [from the bus, sent]",
                    s.get(q.at, "stats", b.x, q.yr, plan.TC, 1, 3)[0, :, :2].tolist())
            for P in q.P: print("pick", P, s.get(q.at, "stats", P, q.y0, 1, q.rows, 3)[:, 0, 2].tolist())
        print("gate", s.get(h0.at, "stats", h0.gate, h0.yr, 1, 1, 1)[0, 0].tolist(), "embedding roots",
            s.get(em.at, "stats", 0, em.yr, em.w, 1, 3)[0, :, 2].tolist(), "embedding PEs, tokens seen",
            s.get(em.at, "stats", 0, em.yt[0], em.w, 1, 3)[0, :, 0].tolist())
        print("stubs [passes, most waiting]", [dev.get("stats", *p, 1, 1, 2, U32)[0, 0].tolist() for p in stubs],
            flush=True)

    try:
        s.load(head, embed)
        # M's stubs (--draft)
        X, _, W_, _ = h0.at.rect(0, 0, h0.w, h0.h)
        xm = X + W_
        for x in (H, xm) if plan.draft else (H,): dev.put("wn", wn.reshape(H, 1, 16), x, 0, 1, H)
        s.barrier()
        for x in (H, xm) if plan.draft else (H,): dev.get("wn", x, 0, 1, H, 16)
        dev.launch("f_init", 0)
        log(f"loaded: {V} tokens x {HID}; head {[(q.w, q.h, q.NT, q.NB, q.BITS) for q in plan.heads]}, embedding {em.w} x {em.h}, {em.NT} tokens a PE, {em.BITS} bits; pieces of the head's columns {h0.blocks[0].pieces}")
        m = Model(twin, wn)
        conv = []
        turns = [dict(prompt=[3, 1, 4, 1, 5], new=N), dict(prompt=[9, 2, 6], new=N, guesses=G)]
        if not a.short:
            turns += [dict(prompt=[7, 7, 7], new=N), dict(prompt=[11, 12], new=N, guesses=G, stop="middle"),
                dict(prompt=[int(v) for v in rng.integers(0, V, 12)], new=N, guesses=3),
                dict(fresh=True, prompt=[int(v) for v in rng.integers(0, V, 9)], new=2 * N, guesses=G, gap=3500),
                dict(prompt=[2], new=1, guesses=G), dict(prompt=[5], new=10 ** 6, guesses=G)]
        for t in turns:
            if t.get("fresh"):
                dev.launch("f_init", 1)
                m = Model(twin, wn)
                conv = []
            stops = ()
            if t.get("stop"):
                import copy  # pylint: disable=import-outside-toplevel
                w = copy.deepcopy(m).turn(t["prompt"], t["new"], (), plan.limit)[0]
                stops = (w[len(w) // 2],)
            base = m.p
            want, why = m.turn(t["prompt"], t["new"], stops, plan.limit)
            s.start_turn(t["prompt"], t["new"], stops, t.get("guesses", 0), t.get("gap", 0))
            time.sleep(a.first_look)
            t0 = t1 = time.time()
            while not (c := s.counters())["done"]:
                if time.time() - t1 > 30:
                    t1 = time.time()
                    log(f"results {c['results']} generated {c['generated']} proposals fed {c['fed_guesses']} taken back {c['taken_back']}")
                # pylint: disable=multiple-imports
                if time.time() - t0 > a.wait:
                    log(f"no end: {c}")
                    state()
                    sys.stdout.flush()
                    import os
                    os._exit(1)
                time.sleep(a.poll)
            n = min(c["generated"], 2048)
            got = s.read_log(n)
            conv = conv[:base] + list(t["prompt"]) + want
            good = dict(tokens=got[:, 0].tolist() == want, why=c["why"] == why, position=c["position"] == base
                and c["next_position"] == m.p)
            back = 0
            # (a host read costs thousands of simulated cycles: once per conversation)
            if t is turns[-1] or turns[turns.index(t) + 1].get("fresh"):
                if not t.get("guesses"):
                    good["last embedding"] = bool((dev.get("h", H, 0, 1, H, 17)[:,
                        0, :16].reshape(-1) == twin.embedding(conv[m.p - 1])).all())
                if plan.look:
                    # pylint: disable=protected-access
                    k = min(m.p, plan.look[0] * plan.look[1])
                    lk = s.get(h0.at, "vlook", *s._lookup(), plan.look[1] + 3).reshape(plan.look[0], -1)[:,
                        2:-1].reshape(-1)[:k]
                    good["lookup memory"] = lk.tolist() == conv[:k]
                if plan.draft:
                    ms = dev.get("stats", xm, 0, 1, H, 3, U32)[:, 0]
                    good["M's certain messages in order, every one once"] = (ms[:,
                        1] == 0).all() and (ms == ms[0]).all()
                if j["ids"]:
                    p = (H, plan.driver[1] + 2)
                    h = dev.get("vlook", *p, 1, 1, min(m.p, 1024), U32)[0, 0]
                    back = int(dev.get("stats", *p, 1, 1, 2, U32)[0, 0, 1])
                    good["hash PE's tokens"] = h.tolist() == conv[:min(m.p, 1024)] and back < G
            ties = sum(bool((twin.head.u[np.arange(V) != w_] == twin.head.u[w_]).all((1, 2)).any()) for w_ in want)
            dt = np.diff(got[:, 1].astype(np.int64))
            if plan.draft:
                good["no message lost"] = c["lost"] == 0
                mm = dict(questions=c["questions"], answers=c["answers"], for_an_old_end=c["old"],
                    went_on_over_a_certain_token=c["chained"], under_way_at_the_end=c["questions"] - c["answers"])
            res.append(dict(prompt=len(t["prompt"]), guesses=t.get("guesses", 0), gap=t.get("gap", 0),
                generated=len(want), why=why, fed=c["fed_guesses"], right=c["right"], taken_back=c["taken_back"],
                most_steps_back=back, cycles_per_token=int(np.median(dt)) if len(dt) else 0, winners_with_a_double=ties,
                **(mm if plan.draft else {}), good=all(good.values())))
            log(json.dumps(res[-1]))
            if not all(good.values()):
                log(f"{good}\ngot  {got[:, 0].tolist()}\nwant {want}\n{c}")
                ok = False
        log(f"stubs: most positions behind each other {int(dev.get('stats', H, 0, 1, H, 2, U32)[:, 0, 1].max())}")
        u = s.get(h0.at, "stats", 0, h0.y0, plan.TC, 1, 3)[0, 0]
        log(f"last head, PE (0, {h0.y0}): x in -> last batch made {int(u[1]) - int(u[0])} cycles")
    finally: dev.stop()
    print("ALL EQUAL" if ok else "WRONG", json.dumps(dict(turns=len(res),
        positions_fed=sum(r["generated"] + r["prompt"] - 1 + r["taken_back"] for r in res),
        **{k: j.get(k) for k in ("H", "shape", "rows", "nt", "nb", "bits", "parts", "transpose", "ent", "ebits",
        "draft")})))
    sys.exit(not ok)


if __name__ == "__main__": main()
