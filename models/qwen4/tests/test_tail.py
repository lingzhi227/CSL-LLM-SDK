#!/usr/bin/env python3
"""The end of the model on the wafer: a chain of regions that ends with the last layer (kind f) and the drafting layer M
(kind m), built by gen/wafer.py --test-lanes (the lanes of f and M run to testers east of the grid).

    python3 framework/tools/sim.py run tail --node NODE --seconds 28000 --build "models.qwen4.gen.wafer --N 16 --ex 2
      --V 4 --model SIM --channels 8 --layers 38 39 40 --test-lanes"
        --test "models/qwen4/tests/test_tail.py --positions 0 1 2 3 2 3 4 5"
          (simulator, random small layers)
    python models/qwen4/tests/test_tail.py --dir hw/tail --mode hw --artifact A --data DIR
      (CS-3, real layers: tests/export_chain.py with layer 40)

One position a launch. The source sends that position's streams into the first region; layer 39's x arrives at its
head tester and its streams go on into M's ring. A tester sends M a message for layer 0 (M drops it) and, --wait
cycles later, M's message for the same position: bit 29 every second launch and in the last one (an answer: M's x
arrives at its head tester), bit 30 in every fourth launch after an answer (M takes the streams it kept). Compared: x
of the last layer every position, M's x of every answer; at the end M's streams, the slots of its ring (layer 39's
hand-offs as they arrived), all state versions of the GDN regions (the last one also against twins that never ran the
wrong positions), the questions of every link, counters.
--late C: all positions in one launch, as fast as the chain takes them, M's messages C cycles after each other (each
second one is for layer 0): with a large C M falls behind by more than its ring holds, and layer 39 has to wait for
it (csl/stream.csl, ring_take). Every M pass must still find the streams of its own position. For positions that only
grow.
DIR/expect.npz for --data: positions, h_in [n][4][D], tags [n], emb [n][N][16], drop [n][N][16], x39 [n][N][16] f16,
xm [n][N][16] f16 (zero without an answer), h_m [4][D], ring [8][4][D], ring_pos [8], S/<r>, S_clean/<r> (GDN),
ans/<r>, asked/<r> (sparse, f, m); DIR/data-<r>.npz: gen/pack.py's arrays."""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.emit import Place                                      # noqa: E402
from models.qwen4.gen import pack                                         # noqa: E402
from models.qwen4.gen.wafer import plan_from_json                         # noqa: E402
from models.qwen4.ref.region_engine import Region                         # noqa: E402
from models.qwen4.tests.test_chain import rows                            # noqa: E402
from models.qwen4.tests.test_region import At, Device, OnDevice, Stub, counters, differ, log, words  # noqa: E402

U32, F32, F16 = np.uint32, np.float32, np.float16


def tags_of(pos):
    """M's message per launch: an answer every second launch and in the last one, the kept streams in every fourth
    launch after an answer"""
    out, kept = [], False
    for i, p in enumerate(pos):
        ans = i % 2 == 1 or i == len(pos) - 1
        keep = kept and i % 4 == 3
        out.append(0x80000000 | (0x40000000 if keep else 0) | (0x20000000 if ans else 0) | p)
        kept = kept or ans
    return out


def expected(tw, kinds, pos, h_in, tags, emb, now):
    """the chained twins: x of the last layer, M's x and streams, the ring as M has it at the end"""
    N = tw[0].N
    n = len(pos)
    x39, xm = np.zeros((n, N, 16), F16), np.zeros((n, N, 16), F16)
    ring_pos = np.full(8, -1)
    m = tw[-1]
    m.ring, m.kept = np.zeros((8, 4, 16 * N), F32), np.zeros((4, 16 * N), F32)
    for i, t in enumerate(pos):
        h = h_in[i]
        now[0] = i
        for r, c in enumerate(kinds[:-1]):
            h, q = tw[r].step(h, t)
            if c == "f": x39[i] = q["head"]
        m.ring[t % 8], ring_pos[t % 8] = h, t  # layer 39 hands on to M's ring whatever M does
        h_m, q = m.draft(emb[i], tags[i])
        if tags[i] & 0x20000000: xm[i] = q["head"]
    return x39, xm, h_m, m.ring.copy(), ring_pos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--data")
    p.add_argument("--mode", default="sim")
    p.add_argument("--artifact")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--positions", type=int, nargs="+", default=[0, 1, 2, 3, 2, 3, 4, 5])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--delay", type=int, default=2000, help="cycles a pool's stand-in takes")
    p.add_argument("--wait", type=int, default=60000,
        help="cycles between M's two messages of a launch: layer 39's streams are in the ring by then")
    p.add_argument("--late", type=int, default=0, help="everything in one launch, M's messages so many cycles apart")
    p.add_argument("--diag", action="store_true", help="at the end, also what host/diag.py reads")
    a = p.parse_args()
    d = Path(a.dir)
    w = plan_from_json(json.loads((d / "plan.json").read_text()))
    N, plan = w.N, w.region
    kinds = w.kinds[1:-1]
    R = len(kinds)
    rng = np.random.default_rng(a.seed + 100)
    assert kinds[-2:] == "fm" and w.east, "a chain that ends with f and m, built with --test-lanes"
    if a.data:
        E = np.load(Path(a.data) / "expect.npz")
        pos = E["positions"].tolist()
        h_in, tags, emb, drop = E["h_in"], E["tags"].tolist(), E["emb"], E["drop"]
        x39, xm, h_m, ring, ring_pos = (E[k] for k in ("x39", "xm", "h_m", "ring", "ring_pos"))
        S, clean, ans, asked = ([E[f"{k}/{r}"] if f"{k}/{r}" in E.files else None for r in range(R)]
            for k in ("S", "S_clean", "ans", "asked"))
        data = []
        for r in range(R):
            D, q = np.load(Path(a.data) / f"data-{r}.npz"), {}
            for k in D.files:
                part, nm = k.split("/")
                q.setdefault(part, {})[nm] = D[k]
            q["cells"]["rt_cols"] = q["cells"]["rt_cols"].tolist()
            data.append(q)
    else:
        pos = a.positions
        n = len(pos)
        last = {t: i for i, t in enumerate(pos)}
        h_in = rng.normal(0, .7, (n, 4, 16 * N)).astype(F32)
        tags = tags_of(pos)
        emb = rng.normal(0, .7, (n, N, 16)).astype(F32)
        drop = rng.normal(0, 9, (n, N, 16)).astype(F32)
        now = [0]
        sp = [c in "sfm" for c in kinds]
        asked = [[] if s else None for s in sp]
        ans = [rng.normal(0, .3, (n, N, 32)).astype(F16) if s else None for s in sp]
        L, tw, cl = [], [], []
        for r, c in enumerate(kinds):
            P = pack.prepare(pack.random_layer(N, a.seed + 10 * r, plan.ex, c in "sfm", c in "fm", c == "m"), (4, 2))
            L.append(P)
            tw.append(Region(w.type[c], P, lambda t, link, r=r: (asked[r].append(words(t, link)), ans[r][now[0]])[1]))
            cl.append(Region(w.type[c], P, lambda t, link, r=r: ans[r][now[0]]))
        x39, xm, h_m, ring, ring_pos = expected(tw, kinds, pos, h_in, tags, emb, now)
        for i, t in enumerate(pos):  # GDN regions without the wrong positions
            if last[t] != i: continue
            g = h_in[i]
            now[0] = i
            for r, c in enumerate(kinds[:-1]): g, _ = cl[r].step(g, t)
        S = [x.S if c in "gn" else None for x, c in zip(tw, kinds)]
        clean = [x.S[pos[-1] % plan.V] if c in "gn" else None for x, c in zip(cl, kinds)]
        asked = [None if q is None else np.stack(q) for q in asked]
        data = [dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P)) for P in L]
    n = len(pos)
    assert n <= w.P
    log(f"{R} regions, {n} positions, expected results ready")
    # M: place R of the chain
    dev = Device(a.artifact if a.mode == "hw" else d / "out", a.threads, a.mode)
    log("runtime up")
    km = R
    reg = [OnDevice(At(dev, at), w.type[c]) for at, c in zip(w.at[1:-1], kinds)]
    stubs = {k - 1: Stub(dev, plan, l.y, w.at[k].x0) for k, l in w.links.items()}
    src = OnDevice(At(dev, w.at[0]), plan)
    # testers in the stream rows of their region
    east = {name: OnDevice(At(dev, Place((w.E1 + name.startswith("embed")) - plan.XC, w.at[k].y0, w.at[k].height,
        w.at[k].flip)), plan) for name, k, _, _ in w.east}
    res = dict(positions=pos, tags=[hex(g) for g in tags], regions=R, kinds=kinds, runs=[])
    bad = 0
    try:
        for r, x in enumerate(reg):
            x.load_packed(data[r], bands=8 if N > 64 else 1)
            log(f"region {r}: weights uploaded, every PE has answered")
        for r, x in stubs.items(): x.load(ans[r], a.delay)
        dev.launch("f_init", 1)  # regions: passes follow what arrives, not the launches
        for x in reg: x.settle()
        put = rows(h_in, pos).reshape(N, -1)
        src.put_stream("hs", put)
        assert (src.get_stream("hs", put.shape[1], U32) == put).all()
        # (bits 29 .. 20 count for nobody)
        msg = np.zeros((N, 2 * n, 18), U32)
        msg[:, 0::2, :16] = drop.transpose(1, 0, 2).view(U32)
        msg[:, 0::2, 16] = [(0x20000000 if i % 3 else 0) | t for i, t in enumerate(pos)]
        msg[:, 1::2, :16] = np.ascontiguousarray(emb.transpose(1, 0, 2)).view(U32)
        msg[:, 1::2, 16] = tags
        east["embed_m"].put_stream("hs", msg.reshape(N, -1))
        assert (east["embed_m"].get_stream("hs", 36 * n, U32) == msg.reshape(N, -1)).all()
        answers = [i for i, g in enumerate(tags) if g & 0x20000000]
        for x in (east["head"], east["head_m"]): x.put_stream("hs", np.zeros((N, 8 * n), U32))
        if a.late:
            assert pos == sorted(set(pos)), "--late: positions that only grow"
            for x, c in ((src, [n, 0, 0, 0]), (east["embed_m"], [2 * n, a.late, 0, 0]), (east["head"], [n, 0, 0, 0]),
                    (east["head_m"], [len(answers), 0, 0, 0])):
                c = np.tile(np.array(c, U32), (N, 1))
                x.put_stream("ctl", c)
                assert (x.get_stream("ctl", 4, U32) == c).all()
            dev.launch("f_run")
            g = east["head"].get_stream("hs", 8 * n, U32).reshape(N, n, 8)
            q = east["head_m"].get_stream("hs", 8 * n, U32).reshape(N, n, 8)
            came = east["head"].get_stream("tm", n, U32).astype(np.int64)[0]
            gone = east["embed_m"].get_stream("tm", 2 * n, U32).astype(np.int64)[0]
            rec = dict(x39_words_wrong=[int((g[:, i] != np.ascontiguousarray(x39[i]).view(U32)).sum())
                for i in range(n)], xm_words_wrong=[int((q[:, k] != np.ascontiguousarray(xm[i]).view(U32)).sum())
                for k, i in enumerate(answers)], cycles_between_results_of_layer_39=np.diff(came).tolist(),
                cycles_between_messages=int(np.median(np.diff(gone[1::2]))))
            bad += sum(rec["x39_words_wrong"]) + sum(rec["xm_words_wrong"])
            log(json.dumps(rec))
            res["runs"].append(rec)
        for i, t in enumerate(() if a.late else pos):
            ans_i = i in answers
            for x, c in ((src, [1, 0, i, 0]), (east["embed_m"], [2, a.wait, 2 * i, 0]), (east["head"], [1, 0, i, 0]),
                    (east["head_m"], [int(ans_i), 0, answers.index(i) if ans_i else 0, 0])):
                c = np.tile(np.array(c, U32), (N, 1))
                x.put_stream("ctl", c)
                assert (x.get_stream("ctl", 4, U32) == c).all()
            dev.launch("f_run")  # (returns when layer 39's x and, for an answer, M's x have arrived)
            g = east["head"].get_stream("hs", 8 * n, U32).reshape(N, n, 8)[:, i]
            rec = dict(position=t, tag=hex(tags[i]),
                x39_words_wrong=int((g != np.ascontiguousarray(x39[i]).view(U32)).sum()))
            if ans_i:
                g = east["head_m"].get_stream("hs", 8 * n, U32).reshape(N, n, 8)[:, answers.index(i)]
                rec["xm_words_wrong"] = int((g != np.ascontiguousarray(xm[i]).view(U32)).sum())
            bad += rec["x39_words_wrong"] + rec.get("xm_words_wrong", 0)
            log(json.dumps(rec))
            res["runs"].append(rec)
        mm = reg[km - 1]
        got = mm.get_stream("h", 66)[:, :64]
        want = h_m.reshape(4, N, 16).transpose(1, 0, 2).reshape(N, 64)
        res["m_streams_wrong"] = differ(got, want)
        rg = mm.get_stream("mring", 8 * 66).reshape(N, 8, 66)
        live = [s for s in range(8) if ring_pos[s] >= 0]
        res["ring_words_wrong"] = int(sum((rg[:, s, :64].view(U32) != np.ascontiguousarray(ring[s].reshape(4, N,
            16).transpose(1, 0, 2).reshape(N, 64)).view(U32)).sum() + (rg[:, s, 64].view(U32) != ring_pos[s]).sum()
            for s in live))
        res["ring_slots"] = live
        bad += res["m_streams_wrong"] + res["ring_words_wrong"]
        log(f"M's streams: {res['m_streams_wrong']} wrong; its ring: {res['ring_words_wrong']} words wrong in slots {live}")
        # host/diag.py on this chain: every region at the last position, nothing empty, M's ring as the twins have it
        if a.diag:
            from types import SimpleNamespace
            from models.qwen4.host import diag
            ls = w.par["layers"] or list(range(R))
            ds = diag.regions(dev, SimpleNamespace(at={l: w.at[1 + r] for r, l in enumerate(ls)}, region=w.type), ls,
                kind=lambda l: kinds[ls.index(l)])
            dw = sum(d["position"] != pos[-1] or len(d["rows"]) != 1 or d["empty"] or any(d["counters"])
                for d in ds) + int(ds[-1]["answer"] != bool(tags[-1] & 0x20000000)) + sum(r != (int(ring_pos[s]), 0)
                for s, r in enumerate(ds[-1]["ring"]))
            res["diag"] = ds
            res["diag_wrong"] = dw
            bad += dw
            log(f"host/diag.py: {json.dumps(ds)}; {dw} wrong; falls {diag.drops(ds)}")
        res["state"] = []
        for r, x in enumerate(reg):
            q = dict(region=r, kind=kinds[r], counters=counters(x))
            if kinds[r] in "sfm":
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
    finally: dev.stop()
    res["exact"] = bad == 0
    (d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    print("ALL EQUAL" if bad == 0 else f"{bad} WRONG")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
