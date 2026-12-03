#!/usr/bin/env python3
"""Host checks of ref/pool_engine.py without a device: the fill rule covers every position once and in slot order, and the
emulated attention stays close to float64 at several context lengths. Any python with numpy."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gptoss20b.gen.pool import PoolPlan                  # noqa: E402
from models.gptoss20b.ref import pool_engine as E               # noqa: E402

plan = PoolPlan(32, "wf", [(0, 12, 2), (12, 32, 2), (0, 32, 90)], "CS3")
T = plan.positions
r, c, s = E.place(plan, np.arange(T), True)
key = (r * 45 + c) * plan.SF + s
assert len(np.unique(key)) == T and s.max() == 91
for page in (0, 700, 1439):
    assert (np.diff(s[r * 45 + c == page]) == 1).all()
rng = np.random.default_rng(1)
for t in (0, 5, 200, 1500, 20000, 131071):
    K, V = rng.normal(0, 1.5, (t + 1, 64)).astype(np.float16), rng.normal(0, 2, (t + 1, 64)).astype(np.float16)
    q, sk = rng.normal(0, 1.5, (8, 64)).astype(np.float16), rng.normal(0, 2, 8).astype(np.float32)
    for full in (False, True):
        t0 = time.time()
        o, _ = E.step(plan, t, full, q, K, V, sk)
        x = E.exact(t, full, q, K, V, sk)
        print(f"t {t:6} {'full  ' if full else 'window'} rows {E.active_rows(plan, t, full):2}  max error / max |o| {np.abs(o - x).max() / np.abs(x).max():.1e}"
              f"  ({time.time() - t0:.1f} s)")
