#!/usr/bin/env cs_python
"""Corner of real layers as a region's test blocks (cs_python, from a directory above both this repository and the checkpoint: its container only sees the working directory).

    cs_python CSL-LLM-SDK/models/gptoss20b/tests/make_inputs.py --model gpt-oss-20b --W 48 --H 16 --blocks wmfm --layer0 2 --out CSL-LLM-SDK/build/in.pkl

--blocks as gen/region.py (comma separated: the regions of a wafer); an attention block and the MoE block after it are one layer, starting at --layer0 (even: 'w' first).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gptoss20b.gen import pack                             # noqa: E402
from models.gptoss20b.ref.checkpoint import Checkpoint            # noqa: E402


def load_wafer(ck, regions, W, H, V=201088, layer0=0):
    """Blocks of every region of a wafer, layers numbered on from region to region."""
    out, l = [], layer0
    for b in regions:
        out.append(load_blocks(ck, b, l, W, H, V))
        l += max(b.count("m"), b.count("w") + b.count("f"))
    return out


def load_blocks(ck, blocks, layer0, W, H, V=201088):
    """The region's blocks in order. A region without attention blocks takes one MoE layer per block, one without MoE blocks one layer per
    attention block."""
    out, l = [], layer0
    for i, b in enumerate(blocks):
        if b in "eh":
            out.append(pack.load_vocab(ck, b, V, H))
        elif b == "m":
            out.append(pack.load_moe(ck, l, W, H))
            l += 1
        else:
            l += i > 0 and blocks[i - 1] in "wf"
            out.append(pack.load_attn(ck, l, W, H))
            assert out[-1].full == (b == "f"), f"block {i}: layer {l} is not '{b}'"
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--W", type=int, required=True)
    p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", required=True)
    p.add_argument("--layer0", type=int, default=2)
    p.add_argument("--vocab", type=int, default=201088, help="first tokens of the vocabulary ('e', 'h')")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    b = load_wafer(Checkpoint(a.model), a.blocks.split(","), a.W, a.H, a.vocab, a.layer0)
    b = [[(type(x).__name__, {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in vars(x).items()}) for x in r] for r in b]
    Path(a.out).write_bytes(pickle.dumps(b if "," in a.blocks else b[0]))          # one region: its list alone
    print(a.out, [[n for n, _ in r] for r in b])
