#!/usr/bin/env python3
"""Corner of real layers as a region's test blocks (any python with numpy that sees the checkpoint).

    python models/deepseek_v2_lite/tests/make_inputs.py --model MODEL --W 32 --H 8 --blocks mm --layer0 0 --out build/in-mm-32x8.pkl

--blocks as gen/region.py (comma separated: the regions of a wafer); an attention block and the MLP block after it are one layer, starting at
--layer0. Layer 0's MLP is the dense one.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.config import DSV2LITE as CFG              # noqa: E402
from models.deepseek_v2_lite.gen import pack                             # noqa: E402
from models.deepseek_v2_lite.gen.shape import PROD, Shape                # noqa: E402
from models.deepseek_v2_lite.ref.checkpoint import Checkpoint            # noqa: E402


def load_wafer(ck, regions, W, H, V=CFG.vocab, layer0=0, shape=PROD):
    """Blocks of every region of a wafer, layers numbered on from region to region."""
    out, l = [], layer0
    for b in regions:
        out.append(load_blocks(ck, b, l, W, H, V, shape))
        l += max(b.count("m"), b.count("a"))
    return out


def load_blocks(ck, blocks, layer0, W, H, V=CFG.vocab, shape=PROD):
    """The region's blocks in order. A region without attention blocks takes one MLP layer per block, one without MLP blocks one layer per
    attention block."""
    out, l = [], layer0
    for i, b in enumerate(blocks):
        if b in "eh":
            out.append(pack.load_vocab(ck, b, V, H))
        elif b == "m":
            out.append(pack.load_moe(ck, l, W, H))
            l += 1
        else:
            l += i > 0 and blocks[i - 1] == "a"
            out.append(pack.load_attn(ck, l, H, shape))
    return out


def dump(regions, path):
    """Arrays as (type, shape, bytes): the numpy versions of the writer and the reader (cs_python) differ."""
    pk = lambda v: ("array", np.asarray(v).dtype.str, v.shape, np.ascontiguousarray(v).tobytes()) if isinstance(v, np.ndarray) else v
    b = [[(type(x).__name__, {k: pk(v) for k, v in vars(x).items() if k[0] != "_"}) for x in r] for r in regions]
    Path(path).write_bytes(pickle.dumps(b if len(b) > 1 else b[0]))        # one region: its list alone


def read(path):
    """The list of blocks of a region, or the list of these lists of a wafer."""
    un = lambda v: np.frombuffer(v[3], v[1]).reshape(v[2]) if isinstance(v, tuple) and v[:1] == ("array",) else v
    make = lambda r: [getattr(pack, n)(**{k: un(v) for k, v in f.items()}) for n, f in r]
    d = pickle.loads(Path(path).read_bytes())
    return [make(r) for r in d] if isinstance(d[0], list) else make(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--W", type=int, required=True)
    p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", required=True)
    p.add_argument("--layer0", type=int, default=0)
    p.add_argument("--nl", type=int, default=PROD.nl)
    p.add_argument("--nr", type=int, default=PROD.nr)
    p.add_argument("--vocab", type=int, default=CFG.vocab, help="first tokens of the vocabulary ('e', 'h')")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    b = load_wafer(Checkpoint(Path(a.model).expanduser()), a.blocks.split(","), a.W, a.H, a.vocab, a.layer0, Shape(a.nl, a.nr))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    dump(b, a.out)
    print(a.out, [[type(x).__name__ for x in r] for r in b])
