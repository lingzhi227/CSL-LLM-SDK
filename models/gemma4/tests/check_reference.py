"""Is ref/model.py the official model? Hugging Face's text model, the first layers, real weights, against our golden (f32) and official (bf16) chains.

    python models/gemma4/tests/check_reference.py MODEL_DIR Q4_DIR [--first 5 --layers 1]

f32: differences must be rounding only. bf16: the same formulas with the same rounding points, so equal up to the order of sums inside a product.
"""
import argparse, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gemma4.ref.checkpoint import Checkpoint            # noqa: E402
from models.gemma4.ref.model import Model, Trace, Weights      # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig      # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("q4"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--layers", type=int, default=1); ap.add_argument("--tokens", type=int, default=24)
a = ap.parse_args()
cfg = json.loads((Path(a.model) / "config.json").read_text())["text_config"]
cfg["num_hidden_layers"] = a.layers; cfg["layer_types"] = cfg["layer_types"][a.first:a.first + a.layers]; types = list(cfg["layer_types"])
tc = Gemma4TextConfig(**cfg); tc.layer_types = types; tc._attn_implementation = "eager"
ck = Checkpoint(a.model)
w = Weights(a.model, a.q4, layers=range(a.first, a.first + a.layers))
def src(n):                                             # parameter of the cut-out stack -> tensor of the checkpoint
    if not n.startswith("layers."): return n
    i, rest = n[7:].split(".", 1)
    return f"layers.{int(i) + a.first}.{rest}"
ids = [2] + [int(x) for x in torch.randint(1000, 200000, (a.tokens - 1,), generator=torch.Generator().manual_seed(1))]
for dtype, num in ((torch.bfloat16, "official"), (torch.float32, "golden")):
    with torch.device("meta"): m = Gemma4TextModel(tc)
    sd = {n: ck.tensor(src(n)).to(dtype) for n, _ in m.named_parameters() if n != "norm.weight"}
    sd["norm.weight"] = ck.tensor("norm.weight").to(dtype)
    for n, b in list(m.named_buffers()):
        if n.endswith("layer_scalar"): sd[n] = ck.tensor(src(n)).to(dtype)
    miss = m.load_state_dict(sd, strict=False, assign=True)
    print(num, "missing", [x for x in miss.missing_keys][:4], "unexpected", miss.unexpected_keys[:4])
    # buffers that are not in the checkpoint are rebuilt outside the meta device
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    m.rotary_emb = Gemma4TextRotaryEmbedding(tc)
    m.embed_tokens.embed_scale = torch.tensor(53.0)
    m.eval()
    seen = []
    for lay in m.layers: lay.register_forward_hook(lambda mod, i, o: seen.append((o[0] if isinstance(o, tuple) else o).detach().float()[0]))
    t = time.time()
    with torch.inference_mode(): m(input_ids=torch.tensor([ids]), use_cache=False)
    tr = Trace(keep_hidden=True)
    r = Model(w, num)
    r.forward(ids[:10], tr, want_logits=False); first = tr.hidden; tr = Trace(keep_hidden=True)
    for i in ids[10:]: r.forward([i], tr, want_logits=False)
    L = a.layers
    for l in range(L):
        mine = torch.cat([first[l]] + [tr.hidden[l + L * i] for i in range(len(ids) - 10)])
        d = (mine - seen[l]).norm(dim=-1) / seen[l].norm(dim=-1)
        print(f"{num:9} layer {a.first + l}: relative difference median {d.median():.2e} largest {d.max():.2e}", flush=True)
    print(f"  {time.time() - t:.0f} s"); del m, sd
