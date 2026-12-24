#!/usr/bin/env python3
"""Is ref/vision.py the official image processor and encoder? Against Hugging Face Transformers itself, with the checkpoint's weights, on pictures of awkward sizes and kinds (needs the Transformers of THIRD-PARTY.md, torch,
torchvision, Pillow):

    python -m models.inkling2_mini.tests.check_vision MODEL_DIR [--only NAME,..] [--threads 8]

Prepared tiles must be equal bit for bit, and so must the number of tokens. The vectors: largest relative difference per token, for f32 (ours "golden" against the official code run in f32): this decides. For BF16 (ours "official"
against the official code as it is published) it is only reported: the published arithmetic itself is up to 0.3 away from its exact result (last column), so two orders of the same sums differ as much.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.images import prepare                         # noqa: E402
from models.inkling2_mini.ref import vision                             # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402

LIMIT = 1e-4                                                            # of f32


def pictures():
    rng = np.random.default_rng(5)

    def drawn(w, h, mode="RGB"):
        y, x = np.mgrid[:h, :w]
        a = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), (x + y) % 256, np.where((x // 30 + y // 30) % 3 == 0, 60, 255)], -1).astype(np.uint8)
        a[..., :3] ^= rng.integers(0, 32, (h, w, 3), np.uint8)
        im = Image.fromarray(a, "RGBA")
        g = ImageDraw.Draw(im)
        g.ellipse([w // 5, h // 4, w // 2, h * 3 // 4], fill=(200, 30, 30, 255)); g.text((w // 3, h // 3), "INVOICE 4711  total 38.20", fill=(0, 0, 0, 255))
        return im.convert(mode)
    p = dict(square=drawn(400, 400), small=drawn(37, 23), wide=drawn(803, 121), tall=drawn(90, 641), photo=drawn(640, 480), transparent=drawn(333, 250, "RGBA"), grey=drawn(200, 160, "L"))
    q = drawn(200, 120).convert("P", palette=Image.Palette.ADAPTIVE); q.info["transparency"] = 3
    return p | dict(palette=q)


def official(root, kind):
    from transformers import AutoConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
    m = Inkling2VisionModel(AutoConfig.from_pretrained(root).vision_config).to(kind).eval()
    ck, sd = Checkpoint(root, prefix=vision.PREFIX), {}
    t = lambda n: torch.from_numpy(np.ascontiguousarray(ck.f32(n))).to(kind)
    e = "backbone.embeddings."
    for a, b in (("patch_embedding.weight",) * 2, ("position_embedding.weight", "position_embedding"), ("class_embedding",) * 2, ("cls_position_embedding",) * 2): sd["embeddings." + a] = t(e + b)
    sd["merger.linear_1.weight"], sd["merger.linear_2.weight"] = t("proj_in.weight"), t("proj_out.weight")
    pairs = [("pre_layernorm", "ln_pre")]
    for l in range(vision.LAYERS):
        i = f"layers.{l}."
        sd[i + "lambda_1"], sd[i + "lambda_2"] = t(f"backbone.{i}ls_1.gamma"), t(f"backbone.{i}ls_2.gamma")
        pairs += [(i + "layernorm_before", i + "ln_1"), (i + "layernorm_after", i + "ln_2"), (i + "mlp.fc1", i + "mlp.c_fc"), (i + "mlp.fc2", i + "mlp.c_proj"), *((i + f"self_attn.{s}",) * 2 for s in ("q_proj", "k_proj", "v_proj", "out_proj"))]
    for a, b in pairs:
        for s in (".weight", ".bias"): sd[a + s] = t("backbone." + b + s)
    m.load_state_dict(sd, strict=True)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("--only", default=""); p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    ip, ck = Inkling2ImageProcessor(), Checkpoint(a.model, prefix=vision.PREFIX)
    ours = {"f32": vision.Encoder(ck, "golden"), "bf16": vision.Encoder(ck, "official")}
    theirs = {"f32": official(a.model, torch.float32), "bf16": official(a.model, torch.bfloat16)}
    far = lambda x, y: float(((x - y).norm(dim=-1) / y.norm(dim=-1)).max())
    ok = True
    for name, im in pictures().items():
        if a.only and name not in a.only.split(","): continue
        x = ip(images=[im], return_tensors="pt")
        tiles, (r, c) = prepare(im)
        same = x["image_grid_thw"].tolist() == [[1, r, c]] and np.array_equal(x["pixel_values"].numpy(), tiles)
        out, took = {}, {}
        with torch.inference_mode():
            for k in ours:
                t0 = time.time(); mine = ours[k].encode(tiles, r, c); took[k] = time.time() - t0
                out[k] = mine, theirs[k](pixel_values=x["pixel_values"], image_grid_thw=x["image_grid_thw"]).pooler_output.float()
        d = {k: far(*v) for k, v in out.items()}
        good = same and d["f32"] < LIMIT
        ok &= good
        print(f"{name:12} {im.mode:5}{im.width:5} x{im.height:4}  {r * c:4} tokens  tiles {'equal' if same else 'DIFFERENT'}   f32 {d['f32']:.1e}   BF16 {d['bf16']:.1e}   official BF16 from exact {far(out['bf16'][1], out['f32'][1]):.1e}"
              f"   |v| up to {float(out['f32'][0].abs().max()):.1f}   {took['f32']:.2f} s", flush=True)
    print("OK" if ok else "DIFFERENT"); raise SystemExit(not ok)


if __name__ == "__main__": main()
