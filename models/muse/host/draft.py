"""The drafter on the device: weights and constants in (docs/drafter.md). Used by the tests of the drafter alone and by host/engine.Engine.load. Everything must be there before the first f_init: the cells begin to decode then."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from framework.gen.emit import HERE, runs
from models.muse.gen.draft_pack import Scales
from models.muse.host.device import F32, Device, log


class DraftOnDevice:
    """plan: gen/draft.DraftPlan; at: where its block stands (gen/draft.Drafter.at)"""

    def __init__(self, dev: Device, plan, at=HERE):
        self.dev, self.p, self.at, s = dev, plan, at, plan.s
        by_y = sorted(range(s.rows), key=lambda R: plan.row_y[R])
        self.rows, k = [], 0                                                  # (first y, rows R from there on)
        for a, b in runs(plan.row_y): self.rows.append((a, by_y[k:k + b - a])); k += b - a
        self.cols, k = [], 0                                                  # (first x, first column j, columns)
        for a, b in runs(plan.cell_x): self.cols.append((a, k, b - a)); k += b - a

    # ---- data per row PE or lane PE [R, ..], per mid PE [W, ..], per cell [R, W, ..]
    def put_rows(self, sym, data, x):
        for y, rs in self.rows: self.dev.put(sym, data[rs], *self.at.xy(x, y), 1, len(rs))

    def get_rows(self, sym, x, n, dtype=F32, rows=None):
        out = None
        for y, rs in self.rows:
            v = self.dev.get(sym, *self.at.xy(x, y), 1, len(rs), n, dtype)[:, 0]
            if out is None: out = np.zeros((self.p.s.rows, v.shape[1]), v.dtype)
            out[rs] = v
        return out

    def put_mid(self, sym, data):
        for x, j, n in self.cols: self.dev.put(sym, data[j:j + n], *self.at.xy(x, self.p.YM), n, 1)

    def get_mid(self, sym, n, dtype=F32): return np.concatenate([self.dev.get(sym, *self.at.xy(x, self.p.YM), w, 1, n, dtype)[0] for x, _, w in self.cols])

    def put_cells(self, sym, words, rows):
        """words of the rows `rows` (consecutive R)"""
        at = {R: i for i, R in enumerate(rows)}
        for y, rs in self.rows:
            on = [(y + k, at[R]) for k, R in enumerate(rs) if R in at]
            if on:
                assert [q for q, _ in on] == list(range(on[0][0], on[0][0] + len(on)))
                for x, j, n in self.cols: self.dev.put(sym, words[[i for _, i in on], j:j + n], *self.at.xy(x, on[0][0]), n, len(on))

    # ---- everything
    def load(self, words, up, step=52):
        """words [rows, W, cell_size + 2] u16 (an array, a memory map or a function of a list of rows: gen/draft_pack.cell_words), up: gen/draft_pack.uploads"""
        s, p = self.p.s, self.p
        for a in range(0, s.rows, step):
            rows = list(range(a, min(a + step, s.rows)))
            self.put_cells("w", words(rows) if callable(words) else np.asarray(words[rows[0]:rows[-1] + 1]), rows)
        self.put_rows("c32", up["lane"], 0)
        self.put_rows("c32", up["row"], s.XR)
        self.put_mid("c32", up["mid"])
        self.dev.put("c32", up["centre"], *self.at.xy(s.XR, p.YM), 1, 1)
        log("drafter: weights and constants uploaded")


def load_packed(dev: Device, drafter, d):
    """The real weights into the drafter of a wafer (gen/draft.Drafter). d: directory of tools/pack_draft.py's files draft.npy and draft.npz (they lie beside the target's)"""
    up = np.load(Path(d) / "draft.npz")
    for name, here in (("shape", drafter.plan.s), ("scales", Scales())):
        if json.loads(str(up[name])) != json.loads(json.dumps(asdict(here))): raise ValueError(f"{d}: the drafter was packed for another {name}: {up[name]}, this program has {here}")
    DraftOnDevice(dev, drafter.plan, drafter.at).load(np.load(Path(d) / "draft.npy", mmap_mode="r"), up)
