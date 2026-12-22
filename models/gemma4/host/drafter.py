"""The drafter's array on the device: its matrices cut up and packed for the cells, the scales that keep its f16 numbers in range, uploads (gen/drafter.py, csl/d*.csl)."""
import math

import numpy as np

from models.gemma4.ref.drafter_array import FULL, LAYERS, Shape

U16, U32, F16, F32 = np.uint16, np.uint32, np.float16, np.float32


def two(x): return 2. ** round(math.log2(x))
def rms(x): return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) or 1.


class Grid:
    """A matrix [outputs, inputs] as 4-bit integers times a step per output and block of 32 inputs"""

    def __init__(self, codes, steps): self.codes, self.steps = codes.astype(np.int8), steps

    @property
    def full(self): return self.codes * np.repeat(self.steps, 32, 1).astype(np.float64)[:, :self.codes.shape[1]]


def words(codes):
    """[.., 4 planes, 64] codes -> [.., 64] words, plane 0 in the top bits"""
    return np.bitwise_or.reduce([(codes[..., p, :].astype(np.int16) & 15).astype(U16) << (12 - 4 * p) for p in range(4)])


def indices(n_in, n_out):
    """input and output of (chunk, plane, word) as csl/dweights.csl reads them"""
    c, p, m = np.meshgrid(np.arange(n_in * n_out // 256), np.arange(4), np.arange(64), indexing="ij")
    if n_in > 16: return 16 * c + 4 * p + m // 16, m % 16
    return {32: (8 * c + 2 * p + m // 32, m % 32), 64: (4 * c + p, m), 128: (4 * (c // 2) + p, 64 * (c % 2) + m)}[n_out]


def outputs(shape, g, rows, mult):
    """Inputs from the column, rows[r]: the outputs of row r (None: none). -> u16 [ROWS, COLS, words]"""
    n = next(len(r) for r in rows if r is not None)
    I, O = indices(16, n)
    out = np.zeros((shape.ROWS, shape.COLS, 64 * len(I) + max(n, 64)), U16)
    for r, o in enumerate(rows):
        if o is None: continue
        c = g.codes[o].reshape(n, shape.COLS, 16)                                        # [output, column, input]
        out[r, :, :64 * len(I)] = words(c[O, :, I].transpose(3, 0, 1, 2)).reshape(shape.COLS, -1)
        m = mult if np.isscalar(mult) else mult[:, None]
        st = (g.steps[o][:, np.arange(shape.COLS) // 2] * m).astype(F16).T.view(U16)
        out[r, :, 64 * len(I):] = np.tile(st, 64 // n) if n < 64 else st
    return out


def inputs(shape, g, rows, mult):
    """Outputs to the column, rows[r]: the inputs of row r; mult: a number, or one per row"""
    n = next(len(r) for r in rows if r is not None)
    I, O = indices(n, 16)
    out = np.zeros((shape.ROWS, shape.COLS, 96 * len(I)), U16)
    for r, i in enumerate(rows):
        if i is None: continue
        assert (i.reshape(-1, 8) // 32 == i.reshape(-1, 8)[:, :1] // 32).all()
        c = g.codes[:, i].reshape(shape.COLS, 16, n)
        out[r, :, :64 * len(I)] = words(c[:, O, I]).reshape(shape.COLS, -1)
        st = (g.steps[:, i[::8] // 32].reshape(shape.COLS, 16, -1) * (mult if np.isscalar(mult) else mult[r])).astype(F16)          # [column, output, eighth of the inputs]
        out[r, :, 64 * len(I):] = st.transpose(0, 2, 1).reshape(shape.COLS, -1).view(U16)
    return out


def as_held(cells):
    """[.., words] a cell's matrices, 4 bits per weight, in the order PRE, (Q, O, DN) x 4, GU x 4, HEAD, NEXT -> as csl/dcell.csl holds them: those of the window layers and the full layer's O as f16 numbers behind the others, those with inputs from the column ready for masked codes"""
    def numbers(m, n_in, n_out):
        I, O = indices(n_in, n_out)
        c, st = m[..., :64 * len(I)].reshape(*m.shape[:-1], len(I), 1, 64), m[..., 64 * len(I):].view(F16)
        codes = ((c >> (12 - 4 * np.arange(4, dtype=U16))[:, None].astype(U16) & 15).astype(np.int8) ^ 8) - np.int8(8)
        ci = np.arange(len(I))[:, None, None]
        of = 32 * ci + 16 * (np.arange(4)[:, None] // 2) + O if n_in > 16 else O                        # which of the steps
        out = np.zeros((*m.shape[:-1], n_in, n_out), F16)
        out[..., I, O] = codes.astype(F32) * st[..., np.broadcast_to(of, I.shape)].astype(F32)
        return out.reshape(*m.shape[:-1], -1).view(U16)
    def masked(m, n_out):
        n = 4 * n_out
        return np.concatenate([m[..., :n] ^ U16(0x8888), (m[..., n:].view(F16).astype(F32) * 2 ** 14).astype(F16).view(U16)], -1)
    size = [384] + [192, 192, 384] * 3 + [320, 384, 384]                                                # PRE, Q O DN of the window layers, of the full one
    at = np.cumsum([0] + size)
    part = [cells[..., a:b] for a, b in zip(at, at[1:])]
    held = [numbers(part[1 + 3 * l + k], *(((16, 32), (32, 16), (64, 16))[k])) for l in range(3) for k in range(3)]
    held.append(numbers(part[11], 64, 16))
    gu = [masked(cells[..., at[-1] + 640 * l:at[-1] + 640 * (l + 1)], 128) for l in range(4)]
    last = [masked(cells[..., at[-1] + 2560 + 320 * k:at[-1] + 2560 + 320 * (k + 1)], 64) for k in range(2)]                    # HEAD, NEXT
    out = np.concatenate([part[0], masked(part[10], 64), part[12], *gu, *last, *held], -1)
    assert np.isfinite(out[..., 384 + 256:384 + 320].view(F16)).all() and all(np.isfinite(g[..., 512:].view(F16)).all() for g in gu) and all(np.isfinite(g[..., 256:].view(F16)).all() for g in last)
    return out


def sizes(v, e, h):
    """The rms of the numbers in a step (v: ref Array.step): all that the choice of the scales needs to know"""
    return dict(e=rms(e), h=rms(h), x=rms(v["x"][0]), o=[rms(o) for o in v["o"]], y=rms(v["y"]), head=rms(v["head"]), next=rms(v["next"]), **{k: [rms(a) for a in v[k]] for k in ("q", "gate", "act")})


class Weights:
    """T: the drafter's tensors as in ref/drafter_array.py, matrices as Grid; z: the sizes of a step's numbers, for the scales"""
    PARTS = ("cells", "relay", "hidden", "scalar", "score", "freq", "at")

    def __init__(self, shape, T, z, target=4., column=.125, head_rms=None):
        """target, column: size of the sums of the rows and of the columns. The hidden PEs add 16 squares of the latter in f16, and the drafter's vectors have values 30 times their rms.
        head_rms: size of the numbers that HEAD's rows send (None: as they are)"""
        s, R = shape, range(shape.ROWS)
        def mult(g, out, target=target):                                                              # so that the sums come out near `target`, and no step leaves the range of f16
            m = two(target / out)
            while float(np.abs(g.steps).max()) * m > 3e4: m /= 2
            return m
        ys = [None] * 9                                                                # rms of the x that goes to the cells after round r
        before = [T["in_norm"][0]] + [v for l in range(LAYERS) for v in (T["before_norm"][l], T["in_norm"][l + 1] if l + 1 < LAYERS else T["norm"])]
        behind = [None] + [v for l in range(LAYERS) for v in (T["after_norm"][l], T["behind_norm"][l])]
        ax = [two(1 / rms(b)) for b in before]
        ce, ch = two(1 / z["e"]), two(1 / z["h"])
        self.relay = np.zeros((s.ROWS, 9), F32)
        self.hidden = np.zeros((s.COLS, 9, 2, 16), F32)
        w0, w1 = [], []
        mp = mult(T["pre"], z["x"], column)
        w0.append(inputs(s, T["pre"], [s.pre_in(r) for r in R], [mp / (ce if s.lane_e(r) is not None else ch) for r in R]))
        for l, full in enumerate(FULL):
            w0.append(outputs(s, T["q"][l], [s.q_out(full, r) for r in R], mult(T["q"][l], z["q"][l] * ax[2 * l])))
            w0.append(inputs(s, T["o"][l], [s.o_in(full, r) for r in R], mult(T["o"][l], z["o"][1 + 2 * l], column)))
            a = ax[1 + 2 * l]
            mg, mu = mult(T["gate"][l], z["gate"][l] * a), two(1 / z["act"][l]) / a
            gu = Grid(np.concatenate([T["gate"][l].codes, T["up"][l].codes]), np.concatenate([T["gate"][l].steps * mg, T["up"][l].steps * mu]))
            w1.append(outputs(s, gu, [np.r_[64 * r:64 * r + 64, s.C + 64 * r:s.C + 64 * r + 64] for r in R], 1.))
            self.relay[:, l] = 1 / (a * mg)
            w0.append(inputs(s, T["down"][l], [np.arange(64 * r, 64 * r + 64) for r in R], mult(T["down"][l], z["o"][2 + 2 * l] * a * mu, column)))
        lane = [None if s.lane_h(r) is None else np.arange(64 * s.lane_h(r), 64 * s.lane_h(r) + 64) for r in R]
        mh, mn = mult(T["head"], z["head"] * ax[8], 1.), mult(T["next"], z["next"] * ax[8])
        w1.append(outputs(s, T["head"], lane, mh)); w1.append(outputs(s, T["next"], lane, mn))
        self.cells = np.concatenate(w0 + w1, -1)
        self.head_scale = (two(head_rms / z["y"]) if head_rms else 1.) / (ax[8] * mh)            # HEAD's sums times this: the numbers themselves
        self.relay[:, 4], self.relay[:, 5], self.relay[:, 6], self.relay[:, 7], self.relay[:, 8] = ce, ch, ch / (ax[8] * mn), self.head_scale, 1.
        col = lambda v: np.asarray(v, F32).reshape(s.COLS, 16)
        self.hidden[:, 0, 0] = 1 / mp
        for r in range(9):
            if r: self.hidden[:, r, 0] = col(behind[r])
            self.hidden[:, r, 1] = col(before[r]) * ax[r]
        self.scalar = np.array([1.] + [v for l in range(LAYERS) for v in (1., float(T["scalar"][l]))], F32)
        self.score = np.array([float(q) for q in T["q_norm"]], F32) * F32(math.log2(math.e))
        self.freq = np.zeros((s.ROWS, 12), F32)
        self.at = np.zeros((s.ROWS, 6), U32)
        for r in R:
            k = r % 16; self.freq[r, :8] = s.freq(False)[8 * k:8 * k + 8]
            n, k = s.rotated(True) // 4, r % (s.ROWS // 2)
            if k < n: self.freq[r, 8:] = s.freq(True)[4 * k:4 * k + 4]


class DrafterArray:
    """The array on the device; at: where its cell (0, 0) lies"""

    def __init__(self, dev, plan, shape, at=(0, 0)): self.dev, self.plan, self.s, self.at = dev, plan, shape, at

    def _runs(self, c):
        out = []
        for i, v in enumerate(c):
            if out and out[-1][0] + out[-1][1] == v: out[-1][1] += 1
            else: out.append([v, 1, i])
        return out

    def put_cells(self, sym, a):
        for y, h, r in self._runs(self.plan.cell_y):
            for x, w, c in self._runs(self.plan.cell_x): self.dev.put(sym, a[r:r + h, c:c + w], self.at[0] + x, self.at[1] + y, w, h)

    def put_relays(self, sym, a):
        for y, h, r in self._runs(self.plan.cell_y): self.dev.put(sym, a[r:r + h], self.at[0] + self.plan.xr, self.at[1] + y, 1, h)

    def put_hidden(self, sym, a):
        for x, w, c in self._runs(self.plan.cell_x): self.dev.put(sym, a[c:c + w], self.at[0] + x, self.at[1] + self.plan.yx, w, 1)

    def get_relays(self, sym, n, dtype=F32): return np.concatenate([self.dev.get(sym, self.at[0] + self.plan.xr, self.at[1] + y, 1, h, n, dtype)[:, 0] for y, h, _ in self._runs(self.plan.cell_y)])
    def get_hidden(self, sym, n, dtype=F32): return np.concatenate([self.dev.get(sym, self.at[0] + x, self.at[1] + self.plan.yx, w, 1, n, dtype)[0] for x, w, _ in self._runs(self.plan.cell_x)])

    def controls(self, unpack=True):
        s = self.s
        ctl = np.zeros((s.ROWS, s.COLS, 2), U32); ctl[..., 0] = np.arange(s.COLS); ctl[s.ROWS // 2:, :, 1] = 1
        self.put_cells("ctl", ctl if unpack else ctl + np.array([0, 2], U32))

    def get_cells(self, sym, n, dtype=F32):
        return np.concatenate([np.concatenate([self.dev.get(sym, self.at[0] + x, self.at[1] + y, w, h, n, dtype) for x, w, _ in self._runs(self.plan.cell_x)], 1) for y, h, _ in self._runs(self.plan.cell_y)])

    def load(self, w, matrices=True):
        s = self.s
        if matrices: self.put_cells("w", as_held(w.cells))
        self.put_cells("c32", np.broadcast_to(w.score[:3], (s.ROWS, s.COLS, 3)))
        self.controls()
        self.put_relays("c32", w.relay); self.put_relays("freq", w.freq); self.put_relays("at", w.at)
        self.put_hidden("wh", w.hidden.reshape(s.COLS, -1).astype(F16).view(U32))
        self.put_hidden("c32", np.broadcast_to(np.r_[w.scalar, w.score[3]].astype(F32), (s.COLS, 10)))
        self.dev.put("c2", np.square(w.scalar).astype(F32), self.at[0] + self.plan.xr, self.at[1] + self.plan.yx, 1, 1)
        self.put_hidden("ctl", np.arange(s.COLS, dtype=U32)[:, None])

    def put_kv(self, kv, positions, first=0):
        """Keys and values {full: (K, V) [positions, KV heads, dim]}, normalised, of the positions first .. positions - 1 straight into the cells"""
        for name, a in self.pack_kv(kv, positions, first).items(): self.put_cells(name, a.view(U32))

    def pack_kv(self, kv, positions, first=0):
        """-> {symbol: f16 [ROWS, COLS, values]}"""
        s, packed = self.s, {}
        for full, name in ((False, "kw"), (True, "kf")):
            S, n = self.plan.slots[int(full)], 8 if full else 16
            out = np.zeros((s.ROWS, s.COLS, 2, S * n), F16)
            t = np.arange(max(first, positions - S * s.COLS), positions)
            at = t % s.COLS, t // s.COLS % S                             # column, slot
            for r in range(s.ROWS):
                g, k = divmod(r, s.head_rows(full))
                part = np.zeros((s.COLS, S, n), F16)
                part[at] = kv[full][0][t - first, g][:, s.kdims(full)[k]]; out[r, :, 0] = part.swapaxes(1, 2).reshape(s.COLS, -1)
                part[at] = kv[full][1][t - first, g][:, s.vdims(full)[k]]; out[r, :, 1] = part.reshape(s.COLS, -1)
            packed[name] = out.reshape(s.ROWS, s.COLS, -1)
        return packed


def places(shape):
    """[ROWS, 6] where a row's part lies in the trains of keys and values from the last region's pools (csl/tap.csl): [window k, window v, window factors, full k, full v, full factor], in words.
    A train: per KV head, from the west to the east, the words of the pool's columns: [k | v] of a slice, or, from the softmax column, the position and the factors"""
    from models.gemma4.gen import pool
    out = np.zeros((shape.ROWS, 6), U32)
    for full, of, soft, n, more in ((False, pool.U_OF, pool.SC, 16, 3), (True, pool.FU_OF, pool.FC, 8, 2)):
        rows = shape.head_rows(full)
        assert len(of) == rows
        for r in range(shape.ROWS):
            g, u = r // rows, of[r % rows]
            base = g * (n * rows + more)
            k = base + (n * u if u < soft else n * (u - 1) + more)
            out[r, 3 * full:3 * full + 3] = k, k + n // 2, base + n * soft
    return out


def head_grid(shape):
    """HEAD when the drafter's own head lies in the vocabulary PEs: it brings values 24 c .. 24 c + 23 of its hidden vector to column c (gen/strip.py), as the first of the column's 64"""
    codes, d = np.zeros((shape.IN, shape.D), np.int8), np.arange(min(shape.D, 24 * shape.LANES))
    codes[64 * (d // 24) + d % 24, d] = 1
    return Grid(codes, np.ones((shape.IN, -(-shape.D // 32))))


class Packed:
    """Weights as they were written by tools/pack_drafter.py, with the drafter's own head: 4-bit codes and steps per token"""

    def __init__(self, path):
        d = np.load(path)
        for k in Weights.PARTS: setattr(self, k, d[k])
        self.at = places(SHAPE)
        self.own_codes, self.own_steps, self.own_mult = d["own_codes"], d["own_steps"], float(d["own_mult"])

    def for_target(self, window, full):
        """The scales of the target's keys, which its pools leave out: k_norm of its last window layer and of its last full layer"""
        self.score = self.score * np.array([window] * 3 + [full], F32)
        return self

    def own(self, lo, hi):
        """of tokens lo .. hi - 1; rows past the vocabulary are copies of token 0"""
        t = np.arange(lo, hi); t[t >= len(self.own_steps)] = 0
        c = self.own_codes[t]
        c = np.stack([c & 15, c >> 4], 2).reshape(len(t), -1).astype(np.int8)
        return np.where(c > 7, c - 16, c).astype(np.int8), self.own_steps[t]


SHAPE = Shape()
