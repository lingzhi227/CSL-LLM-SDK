"""The drafter as its array on the wafer computes it (gen/drafter.py), in floating point without the device's roundings, for any size of the array: what every relay and hidden PE should hold.

Shape: COLS x ROWS cells; 16 COLS hidden values, 64 ROWS channels, ROWS / 16 KV heads of the window layers (2 query heads of 256 dims each), 2 KV heads of the full layer (8 query heads of 4 ROWS dims each),
64 LANES values of embedding and hidden vector. The real drafter is 64 x 128 with 44 lanes.
"""
from dataclasses import dataclass

import numpy as np

FULL = (False, False, False, True)
LAYERS = 4


@dataclass(frozen=True)
class Shape:
    COLS: int = 64
    ROWS: int = 128
    LANES: int = 44

    @property
    def D(self): return 16 * self.COLS
    @property
    def C(self): return 64 * self.ROWS
    @property
    def IN(self): return 64 * self.LANES
    def kv_heads(self, full): return 2 if full else self.ROWS // 16
    def per(self, full): return 8 if full else 2                             # query heads of a KV head
    def dim(self, full): return 4 * self.ROWS if full else 256
    def rotated(self, full): return self.dim(1) // 8 if full else 128        # pairs (i, i + dim / 2) that rotate
    def head_rows(self, full): return self.ROWS // 2 if full else 16

    def kdims(self, full):
        """[rows of a KV head][dims of q and k the row holds]: the first half are the a of the pairs (a, b), the second half their b"""
        d, h = self.dim(full), self.dim(full) // 2
        if not full: return np.array([np.r_[8 * s:8 * s + 8, h + 8 * s:h + 8 * s + 8] for s in range(16)])
        n = self.rotated(True)
        u = np.r_[n:h, h + n:d]
        return np.array([np.r_[4 * s:4 * s + 4, h + 4 * s:h + 4 * s + 4] if s < n // 4 else u[8 * (s - n // 4):8 * (s - n // 4) + 8] for s in range(d // 8)])

    def vdims(self, full):
        """the same for v and o: eight neighbours lie in one block of 32"""
        k = self.kdims(full)
        if not full: return k
        n, h = self.rotated(True) // 4, self.dim(True) // 2
        return np.array([np.r_[8 * s:8 * s + 8] if s < n // 2 else np.r_[h + 8 * (s - n // 2):h + 8 * (s - n // 2) + 8] if s < n else k[s] for s in range(self.dim(True) // 8)])

    def freq(self, full):
        d = self.dim(full)
        return (1e6 if full else 1e4) ** (-np.arange(0, 2 * self.rotated(full), 2) / d)

    # ---- the matrices as the rows of cells hold them: the outputs (Q, GU, HEAD, NEXT) or inputs (PRE, O, DN) of row r, in the cells' order ----
    def q_out(self, full, r):
        g, s, n, d = r // self.head_rows(full), r % self.head_rows(full), self.per(full), self.dim(full)
        return np.concatenate([d * (n * g + h) + self.kdims(full)[s] for h in range(n)])

    def o_in(self, full, r):
        g, s, n, d = r // self.head_rows(full), r % self.head_rows(full), self.per(full), self.dim(full)
        return np.concatenate([d * (n * g + h) + self.vdims(full)[s] for h in range(n)])

    def lane_e(self, r): return r if r < self.LANES else None
    def lane_h(self, r): return self.ROWS - 1 - r if r >= self.ROWS - self.LANES else None         # (the lanes of columns nearer to the array turn off first: gen/strip.py)

    def pre_in(self, r):
        i = self.lane_e(r)
        if i is None and self.lane_h(r) is not None: i = self.LANES + self.lane_h(r)
        return None if i is None else np.arange(64 * i, 64 * i + 64)


def gelu(x): return .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x ** 3)))
def rsqrt(x): return 1 / np.sqrt(x)


class Array:
    """T: the drafter's tensors: pre [D, 2 IN], q o gate up down in_norm q_norm after_norm before_norm behind_norm scalar per layer, norm [D], head [IN, D], next [IN, D]"""

    def __init__(self, shape, T): self.s, self.T = shape, T

    def step(self, e, h, p, kv, seen):
        """kv {full: (K, V) [positions, KV heads, dim]}, normalised as the target makes them; seen {full: positions a step at p may see}. Returns a dict of everything between"""
        s, T = self.s, self.T
        out = dict(x=[], o=[], f=[], g=[], q=[], v=[], act=[], gate=[])
        x = T["pre"] @ np.r_[e, h]
        def norm(v): return rsqrt((v * v).mean() + 1e-6)
        def keep(o, f): out["x"].append(x.copy()); out["o"].append(o); out["f"].append(f); out["g"].append(norm(x))
        keep(np.zeros(s.D), 0.)
        for l, full in enumerate(FULL):
            K, V = (a[seen[full]].astype(np.float64) for a in kv[full])
            G, n, d = s.kv_heads(full), s.per(full), s.dim(full)
            y = x * norm(x) * T["in_norm"][l]
            q0 = (T["q"][l] @ y).reshape(G, n, d)
            q = q0 * rsqrt((q0 ** 2).mean(-1, keepdims=True)) * T["q_norm"][l]
            m, r = d // 2, s.rotated(full)
            a = p * s.freq(full)
            c, z = np.cos(a), np.sin(a)
            qa, qb = q[..., :r].copy(), q[..., m:m + r].copy()
            q[..., :r], q[..., m:m + r] = qa * c - qb * z, qb * c + qa * z
            o = np.zeros((G, n, d))
            for g in range(G):
                if len(K):
                    t = q[g] @ K[:, g].T
                    w = np.exp(t - t.max(-1, keepdims=True))
                    o[g] = w / w.sum(-1, keepdims=True) @ V[:, g]
            out["q"].append(q0); out["v"].append(o)
            u = T["o"][l] @ o.reshape(-1)
            f = norm(u)
            wo = u * T["after_norm"][l]
            x = x + f * wo
            keep(u, f)
            y = x * norm(x) * T["before_norm"][l]
            gate = T["gate"][l] @ y
            act = gelu(gate) * (T["up"][l] @ y)
            out["gate"].append(gate); out["act"].append(act)
            u = T["down"][l] @ act
            f = norm(u)
            x = x + f * u * T["behind_norm"][l]
            keep(u, f)
            x = x * T["scalar"][l]
        y = x * norm(x) * T["norm"]
        out["y"], out["head"], out["next"] = y, T["head"] @ y, T["next"] @ y
        return out


def seen(shape_cols, slots, p):
    """The positions a step at p sees: the last ones before p, but for those in the slot that every column's next position will take (csl/dslots.csl)"""
    n = shape_cols * slots
    return np.array([t for t in range(max(0, p - n), p) if t // shape_cols + slots > (p - 1 - t % shape_cols) // shape_cols + 1], np.int64)
