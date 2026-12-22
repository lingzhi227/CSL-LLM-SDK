"""What a wafer WITHOUT pools (attention output zero) must generate from one token: the twin over the five regions with the real weights, bit for bit. About 10 minutes per token, 25 GB.

    python models/muse/tests/export_loop.py --gguf KQuant-Dynamic-Q4_K_XL.gguf --data DIR(pack_wafer) --token 12345 --new 2 --out expect.json"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.region import RegionPlan                            # noqa: E402
from models.muse.gen.shape import PROD, REGIONS                          # noqa: E402
from models.muse.host.loader import Packed                               # noqa: E402
from models.muse.ref import region_engine as ref                         # noqa: E402
from models.muse.ref.gguf import GGUF                                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--gguf", required=True); p.add_argument("--data", required=True); p.add_argument("--token", type=int, required=True); p.add_argument("--new", type=int, default=2); p.add_argument("--out", required=True)
p.add_argument("--scales", default="", help="XS:CA:CV, as tests/run_wafer.py")
a = p.parse_args()
g, s, pk, t0 = GGUF(a.gguf), PROD, Packed(a.data, pack.Scales(*(int(v) for v in a.scales.split(":"))) if a.scales else None), time.time()
emb = np.load(pk.d / "emb.npy", mmap_mode="r")
m = pack.head_mat(pack.mat(g, "output.weight"), s, int(pk.m["head"]))
tok, out = a.token, dict(tokens=[], logit_bits=[])
for n in range(a.new):
    h = pack.embed(np.asarray(emb), int(pk.m["nt"]), tok)
    for r, (first, end, _) in enumerate(REGIONS):
        last = r == len(REGIONS) - 1
        plan = RegionPlan(end - first, int(pk.m[f"nw{r}"]), s, "CS3", looped=True, head=int(pk.m["head"]) if last else 0)
        info = pk.info(r)
        c = dict(stream=pack.stream_constants(s, info, pk.z), norm=pack.norm_constants(info, pk.z), mid=pack.mid_constants(info, pk.z))
        rp = ref.first_r(plan, h)
        for l in range(end - first):
            L = pack.layer_from(g, first + l)
            cells = pack.layer_cells(s, L)
            for kind in "am": h, rp, _ = ref.block(plan, l, L, kind, h, pk.z, rp, c, None, cells)
        print(f"[{time.time() - t0:6.0f} s] token {n} region {r}: |h| max {np.abs(h).max():.1f}", flush=True)
    tok, M, y = ref.head_block(plan, m, pk.m["out_norm"] * np.float32(2.0 ** -pk.z.XS), h, pack.head_columns(s, plan.head, int(pk.m["vocab"]))[:, 1].astype(int), fast=True)
    out["tokens"].append(tok); out["logit_bits"].append(int(np.float32(M).view(np.uint32)))
    print(f"[{time.time() - t0:6.0f} s] token {n}: {tok}, logit {float(M):.5f}", flush=True)
    Path(a.out).write_text(json.dumps({"loop": out}) + "\n")
