"""The loader of the drafter in the whole wafer without a wafer: every upload goes to PEs whose program has the symbol, with the number of words it has there, and every PE gets all of its symbols exactly once.

    python models/muse/tests/check_draft_load.py DIR(with draft.npy and draft.npz)          (about a minute; numpy)"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen.draft_shape import cell_size                                          # noqa: E402
from models.muse.gen.shape import PROD, REGIONS                                            # noqa: E402
from models.muse.gen.wafer import WAFER, WaferPlan                                         # noqa: E402
from models.muse.host.draft import load_packed                                             # noqa: E402
from models.muse.tests.check_draft_routes import execute                                   # noqa: E402

w = WaferPlan(PROD, [b - a for a, b, _ in REGIONS], [17104] * 4 + [15904], 324, (125, 1617), (64, 2048), [n for *_, n in REGIONS], 377, "CS3", WAFER, None, dict(kind="dflash"))
s = w.drafter.plan.s
tiles = execute("\n".join(l for l in w.drafter.body("csl") if "@set_color_config" not in l))[1]
NL = s.NL
WORDS = dict(dcell=dict(w=(cell_size(s) + 2) // 2), dlane=dict(c32=1), dctl=dict(c32=4), dmid=dict(c32=32 * (2 * NL + 2) + 64 + 2), drow=dict(c32=None))
have = Counter()


class Mock:
    def put(self, sym, data, x, y, w_, h):
        n = np.asarray(data).nbytes // 4 // (w_ * h)
        for yy in range(y, y + h):
            for xx in range(x, x + w_):
                p = tiles[xx, yy]
                assert sym in WORDS[p] and WORDS[p][sym] in (n, None), (sym, p, (xx, yy), n)
                have[xx, yy] += 1


load_packed(Mock(), w.drafter, Path(sys.argv[1]))
assert have == Counter({q: 1 for q, p in tiles.items() if p in WORDS}), "a PE without its data, or twice"
print(f"{len(have)} PEs of the drafter loaded once each, all symbols and lengths right; centre PE {w.drafter.centre}, first lane PE {w.drafter.at.xy(0, 0)}")
