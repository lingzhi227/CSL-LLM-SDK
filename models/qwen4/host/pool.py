"""The host side of the pools of the sparse layers (gen/qsa.py, csl/qsa), wherever they lie on the wafer.

The production build (LOOP, no HOST, no FILL) takes from the host, before the first step, per pool, in the pool's own
rows (row 0 = band row A; a mirrored pool has them from the bottom up):
  ctl   slices: [column, index group]; softmax rows: [column]
    u32
  c32   row 0, band PEs and the norm PE: norm weights, rope frequencies, the scale of V, the histogram's lo, 1 /
    width, eps (ref/qsa_engine.Band.constants);
        row 1, back PEs: the link up's factor
          f32 [16]
  lim   the middle softmax PE: [blocks in the boundary bin above which a second histogram divides it, width of a bin
    of the first one]     f32
Nothing else: slots, rings and lists need no clearing for a conversation that starts at position 0 (docs/qsa.md
section 5). load() writes these words, barrier() reads every one of them back and compares (docs/design.md rule 8).
The production build has no step times (its stamps are compiled out), so there is no stats().

The device is anything with put(symbol, data [h][w][n], x, y, w, h), get(symbol, x, y, w, h, n, dtype) -> [h][w][n]
(32-bit words) and launch (host/device.py).
"""
import numpy as np

U32, F32 = np.uint32, np.float32


def constants(plan, norms, freq, width, limit=1e9, lo=0.0, eps=1e-6):
    """one pool's host words. norms: {q, k: [2 N], iq, ik: [N]} 1 + the layer's norm weights; freq: the rope
    frequencies; width: of a bin of the first histogram, which covers lo .. lo + 64 width; limit: see lim. Both
    decide which blocks near the threshold are chosen (production_constants)"""
    from ..ref.qsa_engine import Band
    return dict(c32=Band(plan, norms, freq, lo, F32(1 / F32(width)), eps).constants(),
        lim=np.array([limit, width], F32))


def from_model(plan, weights, prefix, width, limit=1e9):
    """the constants of the layer whose attention weights are under `prefix` ("layers.3.self_attn.",
    "mtp.layers.0.self_attn."); weights: ref/model.Weights"""
    from ..ref import model as M
    n = {k: 1 + weights(prefix + s).float().numpy() for k, s in (("q", "q_norm.weight"), ("k", "k_norm.weight"),
        ("iq", "indexer.q_layernorm.weight"), ("ik", "indexer.k_layernorm.weight"))}
    return constants(plan, n, M.INV.numpy(), width, limit, eps=M.C.norm_eps)


# The selection's histogram per layer (docs/qsa.md section 2, "Selection"). The threshold is interpolated inside the bin
# where the 512th block lies, so the width of a bin decides how many blocks near the threshold come out differently from
# the exact top 512 (one histogram: 2 .. 3 in the median, at most about 15; with a second one inside that bin, 0 .. 1):
# an output error of 2e-4 .. 1e-3, a tenth of FP8's. Scores above the range all count in the top bin; if the threshold
# itself lies there, far more than 512 blocks are chosen: so the range must cover the largest threshold at the longest
# context. Thresholds grow with the context (2 K .. 6 K quickly, then slowly), so the range is 2 x the largest threshold
# seen on the 16 K calibration text (positions 2,052 .. 16,383, exact model; 24 positions in each of 6 ranges, and 40
# positions for layers 3 .. 15: the larger of the two), / 64 bins.
# limit 1e9: never a second histogram (as in every CS-3 run; a second one costs a round trip of the selection for an
# error that FP8 hides).
LARGEST_THRESHOLD = {3: 78.9, 7: 97.4, 11: 102.5, 15: 128.0, 19: 111.5, 23: 103.3, 27: 93.5, 31: 105.5, 35: 102.2,
    39: 126.6, "M": 118.5}
LIMIT = 1e9


def production_constants(layer):
    """(width, limit) of a sparse layer's pool: layer 3, 7, .., 39, or "M" (the drafting layer; also 40, its number in
    gen/engine.py)"""
    return F32(2 * LARGEST_THRESHOLD["M" if layer == 40 else layer] / 64), LIMIT


class Pools:
    """places [(plan, (x0, y0), flip)] as for gen/qsa.pools_body; consts: one dict of constants() per place"""

    def __init__(self, dev, places, consts):
        self.dev, self.places, self.consts = dev, list(places), list(consts)
        assert len(self.places) == len(self.consts)

    def words(self, k):
        """[(symbol, x, first row, data [h][w][n])] of pool k, in the pool's own coordinates"""
        p = self.places[k][0]
        W, HR, GR, XC = p.W, p.HR, p.GR, p.XC
        c = self.consts[k]
        o = []
        for half in (0, 1):
            r0 = min(p.y(half, 0), p.y(half, HR - 1))
            a = np.zeros((HR, W, 2), U32)
            a[..., 0] = np.arange(W)
            for h in range(HR): a[p.y(half, h) - r0, :, 1] = h // GR + 2 * half
            o.append(("ctl", 0, r0, a))
        assert p.y_s[1] == p.y_s[0] + 1
        o.append(("ctl", 0, p.y_s[0], np.broadcast_to(np.arange(W, dtype=U32)[None, :, None], (2, W, 1))))
        o.append(("lim", XC, p.y_s[0], np.asarray(c["lim"], F32).reshape(1, 1, 2)))
        c32 = np.asarray(c["c32"], F32)
        # (row 1 has no PE at the norm's column)
        o += [("c32", 0, 0, c32[0][None]), ("c32", 0, 1, c32[1, :XC][None]), ("c32", XC + 1, 1, c32[1, XC + 1:][None])]
        return o

    def _at(self, k, row, h):
        """wafer x0 and the first wafer row of rows row .. row + h - 1 of pool k"""
        p, (x0, y0), flip = self.places[k]
        return x0, (y0 + p.H - row - h if flip else y0 + row)

    def load(self):
        for k, (_p, _a, flip) in enumerate(self.places):
            for sym, x, row, d in self.words(k):
                d = np.ascontiguousarray(d)
                x0, y = self._at(k, row, d.shape[0])
                self.dev.put(sym, d[::-1] if flip else d, x0 + x, y, d.shape[1], d.shape[0])

    def barrier(self):
        """reads back every word load() wrote"""
        for k, (_p, _a, flip) in enumerate(self.places):
            for sym, x, row, d in self.words(k):
                h, w, n = d.shape
                x0, y = self._at(k, row, h)
                v = np.asarray(self.dev.get(sym, x0 + x, y, w, h, n, U32))
                assert ((v[::-1] if flip
                    else v) == np.ascontiguousarray(d).view(U32)).all(), f"pool {k}: {sym} at ({x}, row {row}) read back differs"

