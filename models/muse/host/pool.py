"""Constants and configuration of the attention band and the KV pool of a region on the wafer (gen/pool.py, csl/{band,cache,softmax,fill}.csl). The caches start empty: nothing is uploaded for them."""
import numpy as np

from models.muse.gen.pool import CM, NLM, NSEG
from models.muse.host.device import F32, U32
from models.muse.ref import rope
from models.muse.ref.attention import band_constants


def check(pool, fill):
    """The programs were compiled for at most so much (gen/pool.py); the PEs compute addresses from `conf` and do not check them: a fill that asks for more would write behind their arrays."""
    chunks = max([1, -(-fill.SF // CM)])
    for what, need, have in (("words of keys and values", fill.words, pool.kvw), ("words kept of the window layers", fill.kinds.count("w") * fill.S * 32 if pool.keep else 0, pool.keep), ("page rows", fill.rows, pool.R),
                             ("pages of a row", fill.ranks, pool.PG), ("chunks of a page", chunks, pool.mc), ("layers", len(fill.kinds), NLM), ("segments", len(fill.segs), NSEG)):
        if need > have: raise ValueError(f"fill order and compiled pool do not fit: {need} {what} needed, {have} there (ring {fill.ring}, {fill.SF} slots, layers {fill.kinds})")


def configure(rg, pool, fill, z, t0=0):
    """rg: host/device.Region (its plan has the band row at y = RH), fill: ref/pool_engine.Fill, z: gen/pack.Scales. f_init(0) makes the PEs take it."""
    check(pool, fill)
    s, y0, nl, mask = pool.shape, rg.plan.RH, len(fill.kinds), int(fill.conf()[1])
    QC, BW = s.qcols, s.qcols + 2
    step = 128 // (16 * s.ns)                                              # a small head takes frequencies from the whole range
    fac = band_constants(s, z, nl)                                         # [layer][q, k, v]
    for g, c in pool.slices:
        x = pool.band_x(g, c, 0)
        c32 = np.zeros((BW, 8 + NLM), F32)
        for u in range(QC): c32[u, :4] = rope.INV_FREQ[(8 * c + 4 * (u & 1) + np.arange(4)) * step]
        c32[QC, :8] = rope.INV_FREQ[(8 * c + np.arange(8)) * step]
        for u in range(BW): c32[u, 8:8 + nl] = fac[:, 0 if u < QC else u - QC + 1]
        rg.put("c32", c32, x, y0, BW, 1)
        rg.put("ctl", np.stack([np.full(BW, t0), np.arange(BW) | nl << 8 | mask << 16], 1).astype(U32), x, y0, BW, 1)
    conf = np.tile(fill.conf(), (pool.PG, 1))
    for g in range(s.groups):
        for k in range(pool.R):
            page = np.stack([np.full(pool.PG, t0), (k << 16) | np.array(pool.rank[g])], 1).astype(U32)
            y = y0 + pool.y_of(k, 0)
            rg.put("conf", np.broadcast_to(conf[None], (pool.PR, *conf.shape)), g * pool.PG, y, pool.PG, pool.PR)
            rg.put("ctl", np.broadcast_to(page[None], (pool.PR, *page.shape)), g * pool.PG, y, pool.PG, pool.PR)
