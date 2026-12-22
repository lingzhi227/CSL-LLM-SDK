"""Would another reading of the drafter's inputs accept more? Matching drafts in a row on some anchors outside the echo, official conventions against variations of them.

    python models/muse/experiments/A1-acceptance/conventions.py MODEL_DIR/gguf TRANSCRIPTS [--only chat,code] [--anchors 80]

The numpy drafter equals the official code on random weights (tests/check_official.py), but no reference output with the real drafter exists here: if a convention were wrong, one of these would win.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accept import LOOK, kinds, texts                                                # noqa: E402
from models.muse.ref.dflash import Drafter, config                                   # noqa: E402
from models.muse.ref.model import GGUFWeights, Model, rms                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("gguf"); ap.add_argument("transcripts"); ap.add_argument("--only", default="chat,code"); ap.add_argument("--anchors", type=int, default=80)
a = ap.parse_args()
target = GGUFWeights(Path(a.gguf) / "KQuant-Dynamic-Q4_K_XL.gguf")
w = GGUFWeights(Path(a.gguf) / "dflash-Q4_K_M.gguf", drafter=True)
layers = config().target_layer_ids


class Normed:
    """the target's weights with its own embedding norm left in"""
    def embedding(self, ids): return rms(target.embedding(ids), config().rms_norm_eps)
    product = staticmethod(target.product)


T, F, score = texts(a.transcripts, a.only), {}, {}
for name, (ids, p, n) in T.items():
    F[name, 0] = np.load(Path(a.transcripts) / f"{name}.features.npy")[:len(ids) - 1]
    for s in (-1, 1):
        m = Model(target)
        F[name, s] = m.forward([(m.new(len(ids)), ids[:-1].tolist())], logits=None, features=[l + s for l in layers]).features
        print(f"{name}: features of layers {[l + s for l in layers]}", flush=True)


def run(what, t=target, feature_shift=0, move=0, read=0, head_norm=False):
    """move: block positions moved by so many; read: the hidden state `read` places after a mask's own gives its token"""
    start, res = time.time(), []
    for name, (ids, p, n) in T.items():
        free = [p + i for i in range(n - LOOK) if kinds(ids, p)[i] != "echo"]
        anchors = [free[int(i)] for i in np.linspace(0, len(free) - 1, a.anchors)]
        d = Drafter(w, t)
        ctx = d.context(F[name, feature_shift])
        rot = d.rot
        d.rot = lambda pos: rot(pos + move)
        lead = []
        for i in range(0, len(anchors), 16):
            h = d.hidden([(ctx, P, ids[P]) for P in anchors[i:i + 16]])
            if head_norm: h = rms(h, config().rms_norm_eps) * target.scale("norm.weight")
            h = h[:, 1 + read:16 + min(read, 0)]
            z = target.product("lm_head.weight", np.ascontiguousarray(h).reshape(-1, h.shape[-1])).argmax(-1).reshape(len(h), -1)
            lead += [int(np.cumprod(row == ids[P + 1:P + 1 + len(row)]).sum()) for P, row in zip(anchors[i:i + 16], z)]
        res.append(np.array(lead))
    score[what] = res
    print(f"| {what} | " + " | ".join(f"{r.mean():.2f}" for r in res) + f" | {np.concatenate(res).mean():.2f} | {(np.concatenate(res) >= 1).mean():.2f} |   {time.time() - start:.0f} s", flush=True)


print("| conventions | " + " | ".join(T) + " | all | first draft right |\n|---|" + "---|" * (len(T) + 2))
run("official")
run("mask and anchor embeddings with the target's norm", t=Normed())
run("features one layer earlier", feature_shift=-1)
run("features one layer later", feature_shift=1)
run("block positions one lower", move=-1)
run("block positions one higher", move=1)
run("token read one place earlier (next-token convention)", read=-1)
run("target's final norm before the head as well", head_norm=True)
