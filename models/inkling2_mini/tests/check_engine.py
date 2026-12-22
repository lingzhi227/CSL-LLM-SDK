"""Is ref/engine.py the same model? On a small random one: without its roundings it must give the golden chain's numbers (f32 noise) through all 48 applications, in chunks and after a step back; with them, and with
every option, it must be closer to golden than the BF16 chain is (after the 6 layers before the loop; a random model amplifies every difference later). Its activation, choice and exponential against the bit-exact
twins of the device's kernels.

    python -m models.inkling2_mini.tests.check_engine
"""
from dataclasses import replace

import numpy as np
import torch

from models.inkling2_mini.host import arith
from ..config import MINI
from ..gen import pack, region
from ..ref import region_engine
from ..ref.engine import Engine, exp2
from ..ref.model import Model, Trace, Weights
from .small import SMALL, RandomCheckpoint


def main():
    c = replace(SMALL, CLIP=2 * SMALL.HD ** .5)                   # (heads of 8 dims: so that 2^score stays in f32, as it does with the real model's 128)
    w = Weights(RandomCheckpoint(c), c)
    ids = torch.randint(0, c.TOKENS, (90,), generator=torch.Generator().manual_seed(1)).tolist()

    def run(num, parts=((0, 90),), **o):
        tr = Trace(("h",)); m = Model(w, num, tr, **o)
        for i, (a, b) in enumerate(parts):
            m.hidden(ids[a:b])
            if i == 0 and len(parts) > 1: m.hidden([3, 1, 2]); m.back(3); [x.pop() for x in tr.got.values()]          # three wrong positions, forgotten
        return torch.stack([tr.cat("h", a) for a in range(len(c.APPS) + 1)])
    gold = run("golden")
    dist = lambda h, a: ((h[a] - gold[a]).norm(dim=-1) / gold[a].norm(dim=-1)).median().item()
    plain = run("engine", ((0, 37), *((i, min(i + 9, 90)) for i in range(37, 90, 9))), plain=True)
    print(f"without roundings: after one application {dist(plain, 1):.1e}, after 48 {dist(plain, 48):.1e}")
    ok = dist(plain, 1) < 2e-6 and dist(plain, 48) < 2e-3
    off = dist(run("official"), 6)
    for name, o in dict(engine={}, score16=dict(score="f16"), acc16=dict(acc="f16"), hist16=dict(hist="f16"), int8=dict(old="int8"), e4m3=dict(old="e4m3"), table=dict(tanh="table")).items():
        d = dist(run("engine", **o), 6)
        print(f"{name:8} after 6 applications {d:.1e}   (official {off:.1e})"); ok &= d < off / 3
    # kernels
    r = np.random.default_rng(1)
    sums = (r.standard_normal((20, 8, 8)) * 6).astype(np.float32); one = np.ones(8, np.float32)
    e = Engine(Weights(RandomCheckpoint(MINI), MINI)); t = torch.from_numpy(sums)
    want = region_engine.activation(sums, one, one.astype(np.float16), pack.act_tables()).transpose(0, 2, 1)
    ok &= arith.differ(e.activation(t[..., :4], t[..., 4:]).numpy().astype(np.float16), want) == 0
    z = torch.from_numpy((r.standard_normal((50, 128)) * 3).astype(np.float32)); bias = torch.from_numpy((r.standard_normal(128) * .05).astype(np.float32))
    got, score = e.choose(z, bias)
    ok &= all((got[i].numpy() == arith.top8(score[i].numpy())).all() for i in range(50))
    y = torch.linspace(-12, 12, 20001)
    ok &= bool((e.tanh(y).numpy() == -arith.tanh16(y.numpy() * region.FG, 1 / region.FG)).all())
    x = torch.linspace(-60, 60, 10001)
    ok &= float((exp2(x) / torch.exp2(x) - 1).abs().max()) < 1.1e-4
    print("OK" if ok else "DIFFERENT"); raise SystemExit(not ok)


if __name__ == "__main__": main()
