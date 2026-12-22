"""The whole engine on one device (gen/engine.py): every part loaded and read back, then turns of a conversation.

The parts and who loads them:
  regions 0 .. 39 and the drafting layer M      host/region.Region     words of tools/pack_wafer.py (DIR/L00.npz ..
    L39.npz, M.npz)
  pools of the sparse layers                   host/pool.Pools        their constants from DIR/pools.npz
    (tools/pack_wafer.py)
  n-gram table                                 host/table.py          data/table (tools/table.py)
  vocabulary, driver                           gen/strip.Host         data/vocab (tools/pack_vocab.py)
Nothing is launched before every part has been read back (docs/design.md, rule 8).
"""
import time
from pathlib import Path

import numpy as np

from . import table
from .device import log
from .region import Region

U32 = np.uint32


class Wafer:
    def __init__(self, dev, engine):
        from ..gen.engine import kind
        self.dev, self.e = dev, engine
        self.regions = [Region(dev, engine.region[kind(l)], at) for l, at in enumerate(engine.at)]
        self.pools = self.vocab = None

    def load(self, packed, table_dir, vocab_dir, embed="embed16"):
        from ..gen.strip import Host
        from ..ref.strip_engine import Table
        from ..tools.pack_wafer import read
        t0 = time.time()
        self._hd = []
        for l, r in enumerate(self.regions):
            d = read(Path(packed) / (f"L{l:02}.npz" if l < 40 else "M.npz"))
            r.load(d, name=f"layer {l}" if l < 40 else "M")
            self._hd.append(d["cells"]["hd"])
        from .pool import Pools
        z = np.load(Path(packed) / "pools.npz")
        ls = sorted(self.e.pools)
        self.pools = Pools(self.dev, [(self.e.pool_far if self.e.far[l] else self.e.pool,
            (self.e.pools[l].x0, self.e.pools[l].y0), self.e.pools[l].flip) for l in ls],
            [dict(c32=z[f"c32/{l}"], lim=z[f"lim/{l}"]) for l in ls])
        self.pools.load()
        table.load(self.dev, self.e.ngram, table_dir)
        self.vocab = Host(self.dev, self.e.vocab)
        self.vocab.load(Table.load(vocab_dir, "head"), Table.load(vocab_dir, embed))
        log(f"all parts sent: {self.dev.bytes_up / 2 ** 30:.1f} GiB in {time.time() - t0:.0f} s")
        self._tables = (table_dir,)

    def barrier(self):
        """read back from every part; only then f_init"""
        for r, hd in zip(self.regions, self._hd): r.barrier(dict(cells=dict(hd=hd)))
        if self.pools: self.pools.barrier()
        table.barrier(self.dev, self.e.ngram, *self._tables)
        self.vocab.barrier()
        log("every part read back")
        self.dev.launch("f_init", 0)

    def new_conversation(self): self.dev.launch("f_init", 1)

    # cycles between two tokens fed, at least. Only for speed: a region takes about 23,300, so a faster feed would only
    # make tokens wait in front of layer 0; no result depends on it (docs/vocab.md, section 5)
    PACE = 26000
