#!/usr/bin/env python3
"""What a chain of regions is tested with on the CS-3 (tests/test_chain.py --data DIR): the packed weights of
consecutive real layers, the streams that go into the first one, what the chained twins make of them.

    python models/qwen4/tests/export_chain.py --plan build/hw/plan.json --out DIR --model M --texts texts2.json
      --layers 4 5 6 [--table data/table]          (nice, OMP_NUM_THREADS set; a layer takes 3 minutes)

Weights, streams and the order of the positions as in tests/export_region.py. Layer 1 takes the rows of the text's
n-grams from the 2-bit table; a sparse layer's pool is exact arithmetic (tests/real.py), what it answers goes into
the testers on the wafer. DIR/data-<region>.npz: gen/pack.py's arrays; DIR/expect.npz: positions, h_in, h_out
[run][4][D], S/<region> (all versions at the end), S_clean/<region> (the last position's state of a twin that never
ran the wrong positions), idx/<region> u8 [run][column][4], ans/<region> f16 [run][column][32], asked/<region> u32
[run][column][52]."""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import pack                                  # noqa: E402
from models.qwen4.gen.wafer import plan_from_json                  # noqa: E402
from models.qwen4.ref import ngram                                 # noqa: E402
from models.qwen4.tests import real                                # noqa: E402
from models.qwen4.tests.export_region import RUN, codes_of, log, streams          # noqa: E402
from models.qwen4.tests.test_region import words                   # noqa: E402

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
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--table")
    p.add_argument("--q4", help="the codes of tools/quantize.py (data/q4)")
    a = p.parse_args()
    w = plan_from_json(json.loads(Path(a.plan).read_text()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pos = a.positions
    last = {t: i for i, t in enumerate(pos)}
    t1 = pos[-1]
    o = dict(positions=np.array(pos))
    assert list(w.par["layers"]) == a.layers and len(pos) <= w.P and w.kinds[1:-1] == "".join(map(real.kind, a.layers))
    W = real.Table(a.model, a.table) if a.table else real.Weights(a.model)
    a.layer = a.layers[0]
    H, T = streams(a, W)
    h = np.stack([H[0 if last[t] == i else 1][t] for i, t in enumerate(pos)])
    g = h.copy()
    o["h_in"] = h
    for r, l in enumerate(a.layers):
        a.layer = l
        P = real.numbers(W, l, codes_of(a, w.region.ex), getattr(W, "books", None))
        d = dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P))
        np.savez(out / f"data-{r}.npz", **{f"{k}/{n}": v for k, x in d.items() for n, v in x.items()})
        twin, clean = (real.twin(W, l, P, w.region.V, w.region.ex) for _ in range(2))
        h2, g2 = h.copy(), g.copy()
        e = [None] * len(pos)
        if l == 1:
            c = [W.codes(ngram.rows(T[k], [])).reshape(-1, 128, 4) for k in (0, 1)]
            e = np.stack([c[0 if last[t] == i else 1][t] for i, t in enumerate(pos)])
            o[f"idx/{r}"] = e
        for i, t in enumerate(pos):
            h2[i], _ = twin.step(h[i], t, e[i])
            if last[t] == i: g2[i], _ = clean.step(g[i], t, e[i])
        if real.kind(l) in "sf":
            o[f"ans/{r}"] = np.stack(twin.pool.given)
            o[f"asked/{r}"] = np.stack([words(t, q) for t, q in zip(pos, twin.pool.asked)])
        else: o[f"S/{r}"], o[f"S_clean/{r}"] = twin.S, clean.S[t1 % w.region.V]
        log(f"layer {l}: changes the streams by {np.linalg.norm(h2 - h) / np.linalg.norm(h):.3f}; finite: {bool(np.isfinite(h2).all())}")
        h, g = h2, g2
    assert all((h[i] == g[i]).all() for t, i in last.items()), "the wrong positions left a trace in the twins"
    np.savez(out / "expect.npz", h_out=h, **o)
    log("expect.npz written")
    print("EXPORT-DONE")
