#!/usr/bin/env python3
"""What the end of the model is tested with on the CS-3 (tests/test_tail.py --data DIR): consecutive real layers up to
39 and the drafting layer M (layer 40 of gen/wafer.py --layers), their packed weights with the 4-bit codes of
tools/quantize.py, the streams that go into the first one, what the chained twins make of them.

    python models/qwen4/tests/export_tail.py --plan hw/tail/plan.json --out DIR --model M --texts texts2.json --q4
      data/q4 --layers 37 38 39 40          (nice, OMP_NUM_THREADS set)

Positions and texts as in tests/export_region.py: every position is taken from the text once more after a rollback;
the runs before it from a second text. M's message for a position carries the embedding of the token after it in the
same text, and bits 29 and 30 as tests/test_tail.tags_of says. Sparse layers (39, M) ask a pool of exact arithmetic
(tests/real.py); its answers go into the testers on the wafer.
DIR/data-<region>.npz: gen/pack.py's arrays; DIR/expect.npz: as tests/test_tail.py reads it."""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import pack                                  # noqa: E402
from models.qwen4.gen.wafer import plan_from_json                  # noqa: E402
from models.qwen4.tests import real                                # noqa: E402
from models.qwen4.tests.export_region import RUN, log, streams     # noqa: E402
from models.qwen4.tests.test_region import words                   # noqa: E402
from models.qwen4.tests.test_tail import tags_of                   # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--text", default="chat_lisbon")
    p.add_argument("--wrong-text", default="python_docs")
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--positions", type=int, nargs="+", default=RUN)
    p.add_argument("--q4", required=True)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    w = plan_from_json(json.loads(Path(a.plan).read_text()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pos = a.positions
    n = len(pos)
    last = {t: i for i, t in enumerate(pos)}
    N = w.N
    assert list(w.par["layers"]) == a.layers and a.layers[-2:] == [39,
        40] and n <= w.P and w.kinds[1:-1] == "".join(real.kind(l if l < 40 else -1) for l in a.layers)
    W = real.Weights(a.model)
    a.layer = a.layers[0]
    H, T = streams(a, W)
    src = [0 if last[t] == i else 1 for i, t in enumerate(pos)]
    h_in = np.stack([H[s][t] for s, t in zip(src, pos)])
    tags = tags_of(pos)
    ids = [json.loads(Path(a.texts).read_text())[k]["ids"] for k in (a.text, a.wrong_text)]
    assert [x[:len(y)] for x, y in zip(ids, T)] == [list(y) for y in T]
    emb = np.stack([W.embed_rows(np.array([ids[s][t + 1]])).numpy().reshape(N, 16)
        for s, t in zip(src, pos)]).astype(np.float32)
    drop = np.random.default_rng(a.seed).normal(0, 9, (n, N, 16)).astype(np.float32)
    o = dict(positions=np.array(pos), h_in=h_in, tags=np.array(tags, np.uint32), emb=emb, drop=drop)
    tw, cl = [], []
    for r, l in enumerate(a.layers):
        q = l if l < 40 else -1
        P = real.numbers(W, q, pack.codes_q4(a.q4, q, w.region.ex))
        d = dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P))
        np.savez(out / f"data-{r}.npz", **{f"{k}/{nm}": v for k, x in d.items() for nm, v in x.items()})
        tw.append(real.twin(W, q, P, w.region.V, w.region.ex))
        cl.append(real.twin(W, q, P, w.region.V, w.region.ex))
        log(f"layer {l}: packed")
    x39, xm = np.zeros((n, N, 16), np.float16), np.zeros((n, N, 16), np.float16)
    ring_pos = np.full(8, -1)
    m = tw[-1]
    m.ring, m.kept = np.zeros((8, 4, 16 * N), np.float32), np.zeros((4, 16 * N), np.float32)
    for i, t in enumerate(pos):
        h = h_in[i]
        for r in range(len(a.layers) - 1):
            h, rec = tw[r].step(h, t)
            if "head" in rec: x39[i] = rec["head"]
        m.ring[t % 8], ring_pos[t % 8] = h, t
        h_m, rec = m.draft(emb[i], tags[i])
        if tags[i] & 0x20000000: xm[i] = rec["head"]
        if last[t] == i:                                                    # twins that never ran the wrong positions
            g = h_in[i]
            for r in range(len(a.layers) - 1): g, _ = cl[r].step(g, t)
        log(f"position {t}: done, finite {bool(np.isfinite(h).all() and np.isfinite(h_m).all())}")
    o.update(x39=x39, xm=xm, h_m=h_m, ring=m.ring, ring_pos=ring_pos)
    for r, l in enumerate(a.layers):
        if real.kind(l if l < 40 else -1) in "sfm":
            o[f"ans/{r}"] = np.stack(tw[r].pool.given)
            o[f"asked/{r}"] = np.stack([words(t, x) for t, x in zip([q & 0xFFFFF for q in (pos if l < 40 else tags)],
                tw[r].pool.asked)])
        else: o[f"S/{r}"], o[f"S_clean/{r}"] = tw[r].S, cl[r].S[pos[-1] % w.region.V]
    np.savez(out / "expect.npz", **o)
    log("expect.npz written")
    print("EXPORT-DONE")
