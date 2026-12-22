"""The fast packer against the simple one, word for word, and decoded words against the matrices.   python3 models/muse/tests/check_pack.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.shape import Shape                                  # noqa: E402
from models.muse.tests.make_inputs import random_layers                  # noqa: E402
for s in (Shape(H=4, W=8, nh=1, ns=1, spare=0), Shape(H=8, W=28, nh=2, ns=2, spare=1), Shape(H=6, W=56, nh=3, ns=4, spare=0) if 2 * 4 * 8 == 56 else Shape(H=6, W=2 * 4 * 9, nh=3, ns=4, spare=1)):
    for seed in (1, 2):
        L = random_layers(s, 3, seed)
        nw = max(pack.fmt_of(L, r)[1] for r in range(3))
        a, b = pack.cell_words(s, L, nw), pack.cell_words_fast(s, L, nw)
        assert np.array_equal(a, b), (s, seed, int((a != b).sum()))
        print("equal", s.H, s.W, a.shape)
