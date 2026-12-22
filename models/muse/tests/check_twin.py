"""The twin's fast path (all cells at once) against the simple one, bit for bit.   python3 models/muse/tests/check_twin.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.region import RegionPlan                            # noqa: E402
from models.muse.gen.shape import Shape                                  # noqa: E402
from models.muse.ref import region_engine as ref                         # noqa: E402
from models.muse.tests.make_inputs import random_layers                  # noqa: E402
s = Shape(H=8, W=28, nh=2, ns=2, spare=1)
L = random_layers(s, 3, 4); p = RegionPlan(3, 6000, s); z = pack.Scales(); rng = np.random.default_rng(1)
fake = lambda l, sums, r: (np.tanh(sums[:, :8]) * 0.5).astype(np.float16)
h = rng.normal(0, 3, (8, 32)).astype(np.float32)
for att in (None, fake):
    a, ra = ref.run_region(p, L, h, z, att); b, rb = ref.run_region(p, L, h, z, att, lambda l: pack.layer_cells(s, L[l]))
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), "h"
    for x, y in zip(ra, rb):
        for k in ("sums", "packet", "total"): assert np.array_equal(x[k], y[k]), k
print("equal, without and with attention output")
from models.muse.tests.make_inputs import random_mat                     # noqa: E402
q = RegionPlan(1, 6000, s, head=70); V = 28 * 70 - 5; m = pack.head_mat(random_mat(rng, V, 256, 5), s, 70); w = np.ones(256, np.float32); v = pack.head_columns(s, 70, V)[:, 1].astype(int)
a, b = ref.head_block(q, m, w, h, v), ref.head_block(q, m, w, h, v, fast=True)
assert a[0] == b[0] and np.array_equal(a[2], b[2]); print("head equal, token", a[0])
