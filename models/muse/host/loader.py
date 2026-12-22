"""Weights and constants of the packed model (tools/pack_wafer.py) onto the wafer."""
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from models.muse.gen import pack
from models.muse.gen.shape import FEATURES, REGIONS, is_global
from models.muse.host.device import F32, U32, log


class Packed:
    """DIR of tools/pack_wafer.py. The powers of two (gen/pack.Scales) are applied here."""

    def __init__(self, path, z=None):
        self.d, self.z = Path(path), z or pack.Scales()
        self.m = np.load(self.d / "meta.npz")

    def info(self, r):
        """The region's layers without matrices: bits and norms"""
        a = REGIONS[r][0]
        n = self.m[f"norms{r}"]
        M = lambda b: pack.Mat(int(b), None, None, None)
        return [pack.Layer(is_global(a + l), *(M(v) for v in self.m[f"bits{r}"][l][[0, 1, 2, 3, 4, 6, 7, 5]]), *n[l]) for l in range(len(n))]          # (fields: gate up down q ag k v o)


def put_words(rg, words, rows=16, ahead=4):
    """cell words [H, W, nw] u16 (a memory map), some rows at a time; the file is read ahead by threads, the SDK is called from this one"""
    t0, H = time.monotonic(), words.shape[0]
    jobs = []
    for i in range(0, H, rows):
        for y, n, k in rg.ys:
            lo, hi = max(i, k), min(i + rows, k + n)
            if lo < hi: jobs += [(lo, hi, x, m, j, y + lo - k) for x, m, j in rg.xs]
    read = lambda q: np.array(words[q[0]:q[1], q[4]:q[4] + q[3]])
    with ThreadPoolExecutor(ahead) as pool:
        todo, wait = deque(), 0.0
        it = iter(jobs)
        for q in it:
            todo.append((q, pool.submit(read, q)))
            if len(todo) >= ahead: break
        while todo:
            q, f = todo.popleft()
            t = time.monotonic(); data = f.result(); wait += time.monotonic() - t
            rg.put("w", data, q[2], q[5], q[3], q[1] - q[0])
            n = next(it, None)
            if n is not None: todo.append((n, pool.submit(read, n)))
    s = time.monotonic() - t0
    log(f"region words: {words.nbytes / 2**30:.2f} GiB in {s:.0f} s ({words.nbytes / 1e6 / s:.0f} MB/s; {wait:.0f} s of it waiting for the file)")


def load_region(rg, packed, r, words=None):
    """Region r of the wafer; its plan is rg.plan"""
    p, s, z, m = rg.plan, rg.plan.shape, packed.z, packed.m
    info = packed.info(r)
    at = pack.head_size(p.head) if p.head else 0
    put_words(rg, np.load(packed.d / f"r{r}.npy", mmap_mode="r") if words is None else words)
    role = np.array([pack.role_of(s, j) for j in range(s.W)])
    f = np.stack([pack.fmt_of(info, int(q), at)[0] for q in role])
    rg.put_cells("fmt", np.broadcast_to(f[None], (s.H, *f.shape)))
    rg.put_cells("role", np.broadcast_to(role.astype(U32)[None, :, None], (s.H, s.W, 1)))
    c = pack.stream_constants(s, info, z).reshape(s.H, -1)
    if p.head:
        c = np.concatenate([c, np.ldexp(m["out_norm"].astype(np.float64), -z.XS).astype(F32).reshape(s.H, 32)], 1)
        rg.put_row("ctl", pack.head_columns(s, p.head, int(m["vocab"])), p.YC)
    if p.lane >= 0: c = np.concatenate([c, pack.lane_constant(s, FEATURES[r] - REGIONS[r][0])], 1)
    rg.put_stream("c32", c)
    rg.put("c32", pack.norm_constants(info, z), p.XC, p.YC, 1, 1)
    rg.put_row("tab", np.tile(pack.sigma_table(), (s.W, 1)), p.YC)
    rg.put_row("k32", np.tile(pack.mid_constants(info, z), (s.W, 1)), p.YC)
    log(f"region {r} loaded")
