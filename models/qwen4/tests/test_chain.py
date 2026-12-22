#!/usr/bin/env cs_python
"""Regions behind each other, positions in flight behind each other: bit-exact against the chained twins
(ref/region_engine.py).

    cs_python models/qwen4/tests/test_chain.py --dir build/chain --positions 0 1 2 3 2 3 4 [--slow 30000 | --gap
      30000]                    simulator, random small layers (gen/wafer.py --slots .. --compile)
    .. --mode hw --artifact .. --data DIR
      CS-3, real layers (DIR: tests/export_chain.py)

The looped chain g s g with a tester as pool that answers after 30,000 cycles, built and run in the simulator of a
node:
    python3 framework/tools/sim.py run loop --node NODE --seconds 28000 --build "models.qwen4.gen.wafer --N 16 --ex 2
      --V 4 --model SIM --channels 8 --looped --kinds gsg --slots 0,1 0,0 2,0 1,0 1,1 --pools 2,1"
        --test "models/qwen4/tests/test_chain.py --positions 0 1 2 3 2 3 4 --delay 30000 --threads 8"
The final mixer behind a GDN region, with the embedding lane: --build "models.qwen4.gen.wafer --N 16 --ex 2 --V 4
--model SIM --channels 8 --embed --test-lanes --kinds gf --slots 0,1 0,0 1,0 2,0 --pools 1,1"
--test "models/qwen4/tests/test_chain.py --positions 0 1 2 3 2 3 4 --burst 2 --threads 8".

The source sends the positions as fast as the first region takes them; the sink keeps what the last one sends.
--slow: the sink does nothing for so many cycles after every position, so every region is faster than what follows it
and has to wait with its streams; --gap: the source waits between two positions, so every region waits for its input.
Both must not change a bit. A position that comes again is a rollback with the wrong ones still in flight. Compared:
the streams at the sink, their position, and at the end all versions of every region's GDN state, the last one also
with a twin that never saw the wrong positions. A sparse layer's pool is a row of testers that knows its answers
(--delay: cycles it takes), the words it was asked are compared; the n-gram block's words come from a tester, as fast
as the region takes them. The final mixer's x (last region of kind f) is compared at a tester one column east of the
sink. With --embed the source sends embedding messages [16 values | tag], before every second position one for the
drafting layer (bit 31; fewer if the source cannot hold them all), which the first region has to drop.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import pack                                         # noqa: E402
from framework.gen.emit import Place                                      # noqa: E402
from models.qwen4.gen.wafer import plan_from_json                         # noqa: E402
from models.qwen4.ref.region_engine import Region                         # noqa: E402
# noqa: E402
from models.qwen4.tests.test_region import At, Device, OnDevice, Stub, counters, differ, log, stages, words

U32, F32 = np.uint32, np.float32


def rows(h, t):
    """streams [n][4][D] and positions -> words [row][n][66] of a stream column"""
    n, _, D = h.shape
    N = D // 16
    d = np.zeros((N, n, 66), F32)
    d[:, :, :64] = h.reshape(n, 4, N, 16).transpose(2, 0, 1, 3).reshape(N, n, 64)
    d[:, :, 64] = np.asarray(t, U32).view(F32)
    return d.view(U32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--positions", type=int, nargs="+", default=[0, 1, 2, 1, 2])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data")
    p.add_argument("--mode", default="sim")
    p.add_argument("--artifact")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--slow", type=int, default=0)
    p.add_argument("--gap", type=int, default=0)
    p.add_argument("--delay", type=int, default=2000)
    p.add_argument("--burst", type=int, nargs="+", default=[], help="lengths of the first runs; the rest is one run")
    p.add_argument("--dump", action="store_true",
        help="at the end every PE's stamps of every region into DIR/stats-<region>.npz (tools/timeline.py)")
    a = p.parse_args()
    d = Path(a.dir)
    w = plan_from_json(json.loads((d / "plan.json").read_text()))
    N, R, plan = w.N, len(w.slots) - 2, w.region
    kinds = w.kinds[1:-1]
    rng = np.random.default_rng(a.seed + 100)
    if a.data:
        E = np.load(Path(a.data) / "expect.npz")
        pos = E["positions"].tolist()
        h_in, h_out = E["h_in"], E["h_out"]
        S, clean, ans, asked, idx = ([E[f"{k}/{r}"] if f"{k}/{r}" in E.files else None for r in range(R)]
            for k in ("S", "S_clean", "ans", "asked", "idx"))
        data = []
        for r in range(R):
            D, q = np.load(Path(a.data) / f"data-{r}.npz"), {}
            for k in D.files:
                part, n = k.split("/")
                q.setdefault(part, {})[n] = D[k]
            q["cells"]["rt_cols"] = q["cells"]["rt_cols"].tolist()
            data.append(q)
    else:
        pos = a.positions
        last = {t: i for i, t in enumerate(pos)}
        n = len(pos)
        h_in = rng.normal(0, .7, (n, 4, 16 * N)).astype(F32)
        h_out = np.empty_like(h_in)
        now = [0]
        asked = [[] if c in "sf" else None for c in kinds]
        ans = [rng.normal(0, .3, (n, N, 32)).astype(np.float16) if c in "sf" else None for c in kinds]
        idx = [rng.integers(0, 256, (n, N, 4)).astype(np.uint8) if c == "n" else None for c in kinds]
        L, tw, cl = [], [], []
        for r, c in enumerate(kinds):
            P = pack.prepare(pack.random_layer(N, a.seed + 10 * r, plan.ex, c in "sf", c == "f"), (4, 2))
            P.ng = pack.prepare_ngram(pack.random_ngram(N, a.seed)) if c == "n" else None
            L.append(P)
            tw.append(Region(w.type[c], P, lambda t, link, r=r: (asked[r].append(words(t, link)), ans[r][now[0]])[1]))
            cl.append(Region(w.type[c], P, lambda t, link, r=r: ans[r][now[0]]))
        # the embedding lane: all four streams the same
        if w.embed: h_in = np.tile(h_in[:, :1].reshape(n, 1, N, 16)[:, :, :, :], (1, 4, 1, 1)).reshape(n, 4, 16 * N)
        head = np.zeros((n, N, 16), np.float16)
        for i, t in enumerate(pos):
            h = g = h_in[i]
            now[0] = i
            for r in range(R):
                e = None if idx[r] is None else idx[r][i]
                h, q = tw[r].step(h, t, e)
                if "head" in q: head[i] = q["head"]
                if last[t] == i: g, _ = cl[r].step(g, t, e)
            h_out[i] = h
        S = [x.S for x in tw]
        clean = [x.S[pos[-1] % plan.V] for x in cl]
        asked = [None if q is None else np.stack(q) for q in asked]
        data = [dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P)) for P in L]
    n = len(pos)
    assert n <= w.P
    log(f"{R} regions, {n} positions, expected results ready")
    dev = Device(a.artifact if a.mode == "hw" else d / "out", a.threads, a.mode)
    log("runtime up")
    reg = [OnDevice(At(dev, at), w.type[c]) for at, c in zip(w.at[1:-1], kinds)]
    stubs = {k - 1: Stub(dev, plan, l.y, w.at[k].x0) for k, l in w.links.items()}
    last = w.at[-1]
    hd = OnDevice(At(dev, Place(last.x0 + 1, last.y0, last.height, last.flip)), plan) if w.lanes else None
    src, snk = (OnDevice(At(dev, w.at[k]), plan) for k in (0, -1))
    res = dict(positions=pos, regions=R, slow=a.slow, gap=a.gap)
    bad = 0
    try:
        for r, x in enumerate(reg):
            x.load_packed(data[r], bands=8 if N > 64 else 1)
            log(f"region {r}: weights uploaded, every PE has answered")
        for r, x in stubs.items(): x.load(ans[r], a.delay)
        feeds = [(w.width - 1, w.at[k].xy(0, plan.YC)[1], idx[k - 1]) for k in w.words]
        for x, y, q in feeds:
            q = np.ascontiguousarray(q).view(U32).reshape(1, 1, -1)
            dev.put("hs", q, x, y)
            assert (dev.get("hs", x, y, 1, 1, q.shape[2], U32) == q).all()
        dev.launch("f_init", 1)  # regions: passes follow the hand-offs, not the launches
        for x in reg: x.settle()
        # message k of the source: its position, or -1 for one that the first region drops
        want, put = rows(h_out, pos), rows(h_in, pos)
        msg = list(range(n))
        if w.embed:
            # a message for M before every second position, fewer if the source would not hold them all
            m, msg, every = [], [], 2
            while sum(i % every == 1 for i in range(n)) > w.P - n: every += 1
            for i in range(n):
                if i % every == 1:
                    m.append(np.concatenate([rng.normal(0, 9, (N, 16)).astype(F32).view(U32),
                        np.full((N, 1), 0xE0000000 | pos[i], U32), np.zeros((N, 1), U32)], 1))
                    msg.append(-1)
                m.append(np.concatenate([put[:, i, :16], np.full((N, 1), (0x20000000 if i % 3 == 0 else 0) | pos[i],
                    U32), np.zeros((N, 1), U32)], 1))
                msg.append(i)
            put = np.stack(m, 1)
            assert put.shape[1] <= w.P
        src.put_stream("hs", put.reshape(N, -1))
        snk.put_stream("hs", np.zeros((N, 66 * n), U32))
        assert (src.get_stream("hs", put[0].size, U32) == put.reshape(N, -1)).all()
        runs, k = [], 0
        for b in a.burst:
            runs.append((k, b))
            k += b
        if k < n: runs.append((k, n - k))
        log("ready")
        for k, b in runs:
            # the source sends the messages of these positions, the dropped ones among them
            m0, m1 = msg.index(k), msg.index(k + b - 1)
            m0 -= int(m0 > 0 and msg[m0 - 1] == -1)
            for x, wait, c0, cn in ((src, a.gap, m0, m1 + 1 - m0), (snk, a.slow, k, b)) + (((hd, 0, k, b),) if hd
                    else ()):
                c = np.tile(np.array([cn, wait, c0, 0], U32), (N, 1))
                x.put_stream("ctl", c)
                assert (x.get_stream("ctl", 4, U32) == c).all()
            for x, y, _ in feeds:
                c = np.array([[[b, 0, k, 0]]], U32)
                dev.put("ctl", c, x, y)
                assert (dev.get("ctl", x, y, 1, 1, 4, U32) == c).all()
            # (the sink answers after its last arrival)
            dev.launch("f_run")
            got = snk.get_stream("hs", 66 * n, U32).reshape(N, n, 66)
            wrong = [int((got[:, i, :65] != want[:, i, :65]).sum()) for i in range(k, k + b)]
            bad += sum(wrong)
            tm = snk.get_stream("tm", max(2, n), U32).astype(np.int64)[:, k:k + b]
            step = np.median(np.diff(tm, axis=1) & 0xFFFFFFFF, axis=0).astype(int).tolist() if b > 1 else []
            if hd:
                x = hd.get_stream("hs", 8 * n, U32).reshape(N, n, 8)[:, k:k + b]
                hw = [int((x[:, j] != np.ascontiguousarray(head[k + j]).view(U32)).sum()) for j in range(b)]
                bad += sum(hw)
            rec = dict(positions=pos[k:k + b], wrong_words=wrong, of=N * 65,
                **(dict(head_words_wrong=hw, of_head=N * 8) if hd else {}), cycles_between_arrivals=step)
            log(json.dumps(rec))
            res.setdefault("runs", []).append(rec)
            if any(wrong):
                i = next(i for i, x in enumerate(wrong) if x) + k
                y, j = (int(v[0]) for v in np.nonzero(got[:, i, :65] != want[:, i, :65]))
                log(f"first wrong: run {i}, position {pos[i]}, row {y}, word {j}: {got[y, i, j]:#x}, expected {want[y, i, j]:#x}; rows with differences {int((got[:, i, :65] != want[:, i, :65]).any(1).sum())}")
        res["state"] = []
        for r, x in enumerate(reg):
            q = dict(region=r, kind=kinds[r], counters=counters(x))
            if kinds[r] in "sf":
                g = stubs[r].questions(n)
                q["link_words_wrong"] = int((g != asked[r]).sum())
                q["link_words"] = g.size
            else:
                s = x.get_cells("s", 32 * plan.V).reshape(N, N, plan.V, 32).transpose(2, 3, 0, 1)
                q.update(all_versions=differ(s, S[r]),
                    against_a_twin_without_the_wrong_positions=differ(s[pos[-1] % plan.V], clean[r]))
            bad += q.get("all_versions", 0) + q.get("against_a_twin_without_the_wrong_positions",
                0) + q.get("link_words_wrong", 0) + sum(q["counters"])
            log(json.dumps(q))
            res["state"].append(q)
            if not plan.looped:
                st = x.get_stream("stats", 10, U32).astype(np.int64)
                res.setdefault("cycles", []).append(int(np.median((st[:, 9] - st[:, 0]) & 0xFFFFFFFF)))
                res["stages"] = stages(x)
        if a.dump:
            for r, x in enumerate(reg):  # every PE's stamps: a timeline of the last pass (tools/timeline.py)
                np.savez(d / f"stats-{r}.npz", cells=x.get_cells("stats", 12, U32),
                    stream=x.get_stream("stats", 16, U32), mid=x.get_mid("stats", 16, U32),
                    router=x.get_router("stats", 16, U32), at=np.array([x.dev.at.x0, x.dev.at.y0, x.dev.at.height,
                    int(x.dev.at.flip)]), xs=np.array(plan.cell_x), ys=np.array(plan.cell_y), XC=plan.XC, YC=plan.YC)
                log(f"region {r}: stamps saved")
    finally: dev.stop()
    res["exact"] = bad == 0
    (d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    print("ALL EQUAL" if bad == 0 else f"{bad} WRONG")
    sys.exit(bad != 0)


if __name__ == "__main__": main()
