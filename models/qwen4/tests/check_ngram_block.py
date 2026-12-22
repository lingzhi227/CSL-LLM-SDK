"""The n-gram block's twin (ref/region_engine.Region.ngram) with the real weights against ref/model.py (`ple`, the
    exact arithmetic), both with the 2-bit table of tools/table.py. Needs torch, the model and the table.

    python models/qwen4/tests/check_ngram_block.py --model M --table data/table --texts texts2.json [--text chat_lisbon]
    [--positions 24]"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.gen import pack                                  # noqa: E402
from models.qwen4.gen.region import RegionPlan                     # noqa: E402
from models.qwen4.ref import ngram                                 # noqa: E402
from models.qwen4.ref.model import Model                           # noqa: E402
from models.qwen4.ref.region_engine import Region                  # noqa: E402
from models.qwen4.tests.real import Table                          # noqa: E402


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--text", default="chat_lisbon")
    ap.add_argument("--positions", type=int, default=24)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    w = Table(a.model, a.table)
    m = Model(w)
    ids = json.loads(Path(a.texts).read_text())[a.text]["ids"][:a.positions]
    st = m.new_state()
    st["ids"] = list(ids)
    h = m.layer(0, m.embed(ids), st["layers"][0], ids, st, 0)
    want = m.ple(h, ids, {}, st).numpy()
    h = h.numpy()
    idx = w.codes(ngram.rows(ids, [])).reshape(len(ids), 128, 4)
    G = pack.prepare_ngram(pack.load_ngram(w, w.books))
    twin = Region(RegionPlan(128, 8, 256, "CS3", ngram=True), SimpleNamespace(N=128, ng=G, ain=None))
    rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
    worst = 0.
    for t in range(len(ids)):
        rec = {}
        got = twin.ngram(h[t].reshape(4, 128, 16).astype(np.float32), idx[t], t, rec).reshape(4, 2048)
        e = rel(got - h[t], want[t] - h[t])
        worst = max(worst, e if np.isfinite(e) else np.inf)
        print(f"position {t} token {ids[t]}: the block adds {np.linalg.norm(want[t] - h[t]) / np.linalg.norm(h[t]):.2f} of the streams, that differs by {e:.1e}, the streams by {rel(got, want[t]):.1e}; a, c {np.round(rec['ng'] / G.c[3], 3).tolist()}",
            flush=True)
    print(f"worst {worst:.1e}")
