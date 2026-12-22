"""Is ref/model.py the model? The checkpoint's own modeling_deepseek.py (eager attention) against it, on the first layers, in f32 and in BF16.

    python check_official.py --model MODEL [--layers 3]
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.deepseek_v2_lite.ref.model import Model, Trace, Weights   # noqa: E402


def load_official(root: Path):
    """Import the repository's two python files as a package (read with care: they are the checkpoint's, revision pinned in config.py)."""
    import transformers.utils.import_utils as iu
    import transformers.pytorch_utils as pu
    if not hasattr(iu, "is_torch_fx_available"):
        iu.is_torch_fx_available = lambda: False
    if not hasattr(pu, "is_torch_greater_or_equal_than_1_13"):
        pu.is_torch_greater_or_equal_than_1_13 = True
    pkg = types.ModuleType("dsv2"); pkg.__path__ = [str(root)]
    sys.modules["dsv2"] = pkg
    for n in ("configuration_deepseek", "modeling_deepseek"):
        spec = importlib.util.spec_from_file_location(f"dsv2.{n}", root / f"{n}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"dsv2.{n}"] = m
        spec.loader.exec_module(m)
    return sys.modules["dsv2.configuration_deepseek"], sys.modules["dsv2.modeling_deepseek"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--layers", type=int, default=3)
    a = a.parse_args()
    torch.set_num_threads(14)
    root = Path(a.model).expanduser()
    cfg_m, mod = load_official(root)
    d = json.loads((root / "config.json").read_text())
    d.pop("auto_map", None)
    cfg = cfg_m.DeepseekV2Config(**d)
    cfg._attn_implementation = "eager"
    w = Weights(root, range(a.layers))
    ids = [100000, 5726, 25, 3353, 360, 254, 10180, 280, 12234, 30, 185, 185, 77398, 25] * 20      # 280 positions: beyond one 128 slice
    from safetensors import safe_open
    idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for num, dtype in (("golden", torch.float32), ("official", torch.bfloat16)):
        torch.set_default_dtype(dtype)
        h = w.embed[torch.tensor(ids)].to(dtype)[None]
        torch.set_default_dtype(torch.float32)
        tr = Trace(keep_hidden=True)
        m = Model(w, num)
        with torch.inference_mode():
            m.forward(ids, tr, last_only=True)
        T = len(ids)
        mask = torch.full((T, T), torch.finfo(dtype).min, dtype=dtype).triu(1)[None, None]
        pos = torch.arange(T)[None]
        for l in range(a.layers):
            layer = mod.DeepseekV2DecoderLayer(cfg, l).to(dtype).eval()
            sd = {}
            for k in (k for k in idx if k.startswith(f"model.layers.{l}.")):
                with safe_open(root / idx[k], "pt") as f:
                    sd[k[len(f"model.layers.{l}."):]] = f.get_tensor(k).to(dtype)
            miss = layer.load_state_dict(sd, strict=False)
            assert not miss.unexpected_keys and not [k for k in miss.missing_keys if "rotary" not in k], miss
            # the cos / sin tables are made in the default dtype at construction: rebuild them in f32 and let the module cast
            layer.self_attn.rotary_emb._set_cos_sin_cache(163840, "cpu", torch.float32)
            with torch.inference_mode():
                h = layer(h, attention_mask=mask, position_ids=pos)[0]
            g = h[0].float()
            x = tr.hidden[l]
            print(f"{num:9} layer {l}: rel L2 {float((g - x).norm() / g.norm()):.2e}  equal {float((g == x).float().mean()):.4f}  max |diff| {float((g - x).abs().max()):.3g}  max |h| "
                  f"{float(g.abs().max()):.4g}", flush=True)


if __name__ == "__main__":
    main()
