"""What the host can read of every region after a run of the whole wafer that hung or went wrong: the stream column and
the router PE of each region, nothing else (production build, gen/engine.py).

    from models.qwen4.host import diag
    for d in diag.regions(dev, engine): print(d)                   # dev: host/device.Device (get(symbol, x, y, w, h,
      n, dtype) -> [h][w][n]); engine: gen/engine.Engine

Per region (layer 0 .. 39, 40 = M), a dict:
  position   the position most of its stream PEs hold: word 64 of `h`, bits 19 .. 0 (M: bit 20 = the pass has an
        answer, in `answer`). That is the pass the PE is in, or the last one it finished if nothing has arrived
        since: a region takes the next hand-off into `h` as soon as it has handed on its own. So along a chain stuck
        in pass p of region k: the regions before k show later positions (their hand-offs wait), k shows p, the
        regions behind it p - 1 or less.
  rows       {position: number of stream PEs}; more than one entry: the rows disagree (a hand-off that arrived in
    some rows only, a pass stuck in some rows)
  empty      stream PEs whose `h` is all zero: they have never received anything (a position 0 with real streams is
    not empty)
  counters   [streams whose f16 form got too small, streams that are not finite], since the start (router PE, words 9
    and 15 of `stats`; csl/router.csl)
  ring       (M only, ring=True) per slot of its ring the position of the layer-39 hand-off in it, as most rows have
    it (-1: none yet), and the number of rows that differ from that
Cost per region: 65 words per stream PE (no word before the position in `h` says more, and a production build keeps
no cheaper one), 16 words of the router PE; M's ring 528 words per stream PE.
"""
from collections import Counter

import numpy as np

U32 = np.uint32


def _column(dev, plan, at, sym, n):
    """[N][n] u32 of the stream PEs, in the order of the region's rows (mirrored regions read upside down)"""
    out = []
    for y, h in ((0, plan.XC), (plan.XC + 1, plan.N - plan.XC)):
        v = dev.get(sym, at.x0 + plan.XC, at.xy(0, y + h - 1 if at.flip else y)[1], 1, h, n, U32)[:, 0]
        out.append(v[::-1] if at.flip else v)
    return np.concatenate(out)


def regions(dev, engine, layers=None, ring=True, kind=None):
    """one dict per region; layers: which (default all of engine.at); kind: layer -> g s n f m (default
    gen/wafer.LAYER_KIND, the same as gen/engine.kind)"""
    if kind is None:
        from models.qwen4.gen.wafer import LAYER_KIND as kind
    out = []
    for l in (range(len(engine.at)) if layers is None else layers):
        k = kind(l)
        plan, at = engine.region[k], engine.at[l]
        h = _column(dev, plan, at, "h", 65)
        p = h[:, 64]
        empty = int((h == 0).all(1).sum())
        rows = Counter(int(x) & 0xFFFFF for x in p)
        top = rows.most_common(1)[0][0]
        st = dev.get("stats", *at.xy(plan.XC, plan.YC), 1, 1, 16, U32)[0, 0]
        d = dict(layer=l, kind=k, position=top, rows=dict(rows), empty=empty, counters=[int(st[9]), int(st[15])])
        if k == "m":
            d["answer"] = bool(Counter(int(x) >> 20 & 1 for x in p).most_common(1)[0][0])
            if ring:
                r = _column(dev, plan, at, "mring", 8 * 66).reshape(-1, 8, 66)[:, :, 64].astype(np.int64)
                r[r == 0xFFFFFFFF] = -1
                d["ring"] = [(int(Counter(r[:, s]).most_common(1)[0][0]),
                    int((r[:, s] != Counter(r[:, s]).most_common(1)[0][0]).sum())) for s in range(8)]
        out.append(d)
    return out


def drops(ds):
    """where the position falls along the chain (ds in the chain's order): [(layer, its position, the next layer, its
    position)]. In a run of one position at a time, a region stuck in its pass is the last one before the first fall;
    with several positions in flight the positions fall along the chain anyway"""
    return [(a["layer"], a["position"], b["layer"], b["position"]) for a, b in zip(ds, ds[1:])
        if b["position"] < a["position"]]
