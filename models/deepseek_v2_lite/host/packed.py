"""A model's weights in the wafer's own layout on disk: packed once, uploaded as they are.

Packing the 27 layers (int8 codes, fused attention matrices, transposes into cells) takes numpy many minutes; a CS-3 should not wait for it.

    python3 models/deepseek_v2_lite/host/packed.py --dir hw/deepseek_v2_lite --model MODEL --out PACKED [--regions 0 1 2 3]       # one process per region is fine
    python3 models/deepseek_v2_lite/host/packed.py --region-plan hw/deepseek_v2_lite-region1/plan.json --first-layer 7 --model MODEL --out PACKED      # a region alone

PACKED/region<k>.<name>.npy: cells [H, W, words] u16, then what the other PEs hold. PACKED/key.json: what it was made for (the parts of the plan that the packing depends on).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.config import DSV2LITE as C                    # noqa: E402
from models.deepseek_v2_lite.gen import pack                                # noqa: E402
from models.deepseek_v2_lite.ref import rope                                # noqa: E402

VERSION = 3                                                                 # raise it when gen/pack.py changes what it writes


def key(wafer) -> dict:
    a = wafer.args
    return dict(version=VERSION, model=C.revision, W=a["W"], H=a["H"], blocks=a["blocks"], shape=a["shape"], vc=a["vc"])


def region_key(p, first) -> dict:
    """The same for a program of one region (tests/test_region.py)."""
    return dict(version=VERSION, model=C.revision, W=p.W, H=p.H, blocks=p.blocks, shape=[p.shape.nl, p.shape.nr], vc=p.vc, first_layer=first)


def first_layers(wafer):
    """The first layer of each region."""
    n = [b.count("m") for b in wafer.args["blocks"]]
    return [sum(n[:k]) for k in range(4)]


def load_blocks(ck, wafer, k):
    """A region's blocks from the checkpoint. A layer is an `a` block and the `m` block behind it."""
    return region_blocks(ck, wafer.regions[k], first_layers(wafer)[k])


def region_blocks(ck, p, layer):
    out = []
    for b in p.blocks:
        if b in "eh":
            out.append(pack.load_vocab(ck, b, min(C.vocab, p.W * p.vc), p.H))
        elif b == "a":
            out.append(pack.load_attn(ck, layer, p.H, p.shape))
        else:
            out.append(pack.load_moe(ck, layer, p.W, p.H))
            layer += 1
    return out


def arrays(p, blocks) -> dict:
    """What every kind of PE of region plan p holds (host/device.Region.load, without the device)."""
    out = dict(cells=pack.region_cells(blocks, p.W, p.H, p.vc, p.shape))
    out["stream_c32"], out["stream_w"] = pack.stream_consts(blocks)
    out["mid_c32"] = pack.mid_consts(blocks, p.W)
    vocab = [b for b in blocks if isinstance(b, (pack.Embedding, pack.Head))]
    if vocab:
        out["mid_ctl"] = pack.column_tokens(vocab[0].w.shape[0], p.W, p.vc)
    if p.LM:
        out["router_c32"] = pack.router_consts(blocks)
    if p.pool:
        out["band_c32"] = pack.band_consts([b for b in blocks if isinstance(b, pack.AttnLayer)], p.W, p.shape, rope.INV_FREQ)
    return out


def upload(region, a, log, bands=12):
    """Region.load from packed arrays (memory maps are read band by band)."""
    p, cells = region.plan, a["cells"]
    step = max(1, -(-p.H // bands))
    for y, ny, i in region.ys:
        for q in range(0, ny, step):
            n = min(step, ny - q)
            for x, nx, j in region.xs:
                region.put("w", np.array(cells[i + q:i + q + n, j:j + nx]), x, y + q, nx, n)
        log(f"cell rows up to {i + ny} of {p.H} uploaded")
    region.put_stream("c32", a["stream_c32"])
    region.put_stream("w", a["stream_w"])
    region.put_row("c32", a["mid_c32"], p.YC)
    region.put_row("tab", np.tile(pack.sigma_table(), (p.W, 1)), p.YC)
    if "mid_ctl" in a:
        region.put_row("ctl", a["mid_ctl"], p.YC)
    if "router_c32" in a:
        region.put("c32", a["router_c32"], p.XC, p.YC, 1, 1)
    if "band_c32" in a:
        region.put_row("c32", a["band_c32"], p.RH)


class Packed:
    """what: a WaferPlan, or region_key(plan, first layer) of a region packed alone (region 0)."""

    def __init__(self, root, what):
        self.root = Path(root)
        want = what if isinstance(what, dict) else key(what)
        have = json.loads((self.root / "key.json").read_text())
        if have != json.loads(json.dumps(want)):
            raise SystemExit(f"{root} was packed for {have}, the program needs {want}")

    def region(self, k) -> dict:
        return {f.stem.split(".", 1)[1]: np.load(f, mmap_mode="r") for f in sorted(self.root.glob(f"region{k}.*.npy"))}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dir", help="directory of the wafer's plan.json")
    a.add_argument("--region-plan", help="or: the plan.json of one region's program, with --first-layer")
    a.add_argument("--first-layer", type=int, default=0)
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--regions", type=int, nargs="*", default=[0, 1, 2, 3])
    a = a.parse_args()
    from models.deepseek_v2_lite.ref.checkpoint import Checkpoint
    ck, out = Checkpoint(Path(a.model).expanduser()), Path(a.out)
    if a.region_plan:
        from models.deepseek_v2_lite.gen.region import plan_from_json
        p = plan_from_json(json.loads(Path(a.region_plan).read_text()))
        todo, want = [(0, p, a.first_layer)], region_key(p, a.first_layer)
    else:
        from models.deepseek_v2_lite.gen.wafer import plan_from_json
        wafer = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
        todo, want = [(k, wafer.regions[k], first_layers(wafer)[k]) for k in a.regions], key(wafer)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for k, p, first in todo:
        blocks = region_blocks(ck, p, first)
        print(f"region {k}: {len(blocks)} blocks read, {time.time() - t:.0f} s", flush=True)
        for n, v in arrays(p, blocks).items():
            np.save(out / f"region{k}.{n}.npy", v)
        del blocks
        print(f"region {k}: written, {time.time() - t:.0f} s", flush=True)
    (out / "key.json").write_text(json.dumps(want, indent=1) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
