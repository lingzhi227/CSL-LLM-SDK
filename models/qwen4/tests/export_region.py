"""What a region is tested with on the CS-3: its packed weights, and for every run of a position the streams that go in
and everything the twin gives. numpy; torch for a real layer.

    python models/qwen4/tests/export_region.py --plan hw/region/plan.json --out DIR --model M --texts texts2.json
      [--layer 2]        (nice, OMP_NUM_THREADS set)
    python models/qwen4/tests/export_region.py --plan build/p/plan.json --out DIR --random 3
      a random small layer, to try tests/run_region.py in the simulator

A real layer: the checkpoint's weights, the experts as 4-bit codes of gen/pack.quantize (--q4: those of
tools/quantize.py), the streams of two texts in front of the layer, from the exact model (ref/model.py). --positions:
the order in which positions run; a position that comes again later takes its first input from the second text (a
wrong draft), its last one from the first. DIR/data.npz: gen/pack.py's arrays; DIR/expect.npz: positions, h_in
[run][4][D], tag arrays of tests/test_region.of_twin per run, S (all versions of the state at the end), S_clean (the
last position's state of a twin that never ran the wrong ones).
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import pack                                  # noqa: E402
from models.qwen4.gen.region import plan_from_json                 # noqa: E402
from models.qwen4.ref.region_engine import Region                  # noqa: E402
from models.qwen4.tests.test_region import of_twin                 # noqa: E402

# back by two after position 12 (in a chat 11 is <|im_end|>, 13 <|im_start|>); past the state's 8 versions and the
# convolution's 16 positions
RUN = [*range(13), 11, 12, 13, 14, 15, 16, 17]
t0 = time.time()
def log(s): print(f"{time.time() - t0:6.0f} s  {s}", flush=True)
_w = None
def _one(a):
    """codes and scales of one expert (-1: the shared one)"""
    global _w
    root, l, e = a
    if _w is None:
        import torch
        torch.set_num_threads(1)
        from models.qwen4.ref.model import Weights
        _w = Weights(root)
    g, u, d = (_w(f"layers.{l}.mlp.shared_expert.{k}_proj.weight")
        for k in ("gate", "up", "down")) if e < 0 else _w.expert(l, e)
    return pack.quantize(np.stack([g.numpy(), u.numpy()]), 4, 16) + pack.quantize(d.numpy(), 16, 4)


def streams(a, w):
    """streams in front of layer a.layer of the two texts, [T][4][D] each, from the exact model with the weights w, and
    the texts' tokens"""
    import torch
    from models.qwen4.ref.model import Model
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.set_grad_enabled(False)
    m = Model(w)
    T = max(a.positions) + 1
    H, I = [], []
    for name in (a.text, a.wrong_text):
        ids = json.loads(Path(a.texts).read_text())[name]["ids"][:T]
        st = m.new_state()
        st["ids"] = list(ids)
        h = m.embed(ids)
        I.append(ids)
        for l in range(a.layer): h = m.layer(l, h, st["layers"][l], ids, st, 0)
        H.append(h.numpy())
        log(f"{name}: streams before layer {a.layer}, rms {float(h.pow(2).mean().sqrt()):.3f}, largest {float(h.abs().max()):.1f}")
    return H, I


def codes_of(a, ex):
    """4-bit codes and scales of the shared expert and the first ex experts of layer a.layer, as gen/pack.load_layer
    takes them: those of tools/quantize.py if --q4 names their directory (data/q4), else gen/pack.quantize's"""
    if getattr(a, "q4", None):
        c = pack.codes_q4(a.q4, a.layer, ex)
        log(f"layer {a.layer}: codes of {ex + 1} slices from {a.q4}")
        return c
    n = ex + 1
    c = [np.empty((n, 2, 512, 2048), np.int8), np.empty((n, 2, 128, 128), np.float32),
        np.empty((n, 2048, 512), np.int8), np.empty((n, 128, 128), np.float32)]
    with ProcessPoolExecutor(a.workers) as pool:
        for e, r in enumerate(pool.map(_one, [(a.model, a.layer, e) for e in range(-1, ex)], chunksize=4)):
            for x, y in zip(c, r): x[e] = y
    log(f"layer {a.layer}: codes of {n} slices")
    return tuple(c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model")
    p.add_argument("--texts")
    p.add_argument("--text", default="chat_lisbon")
    p.add_argument("--wrong-text", default="python_docs")
    p.add_argument("--layer", type=int, default=2)
    p.add_argument("--positions", type=int, nargs="+", default=RUN)
    p.add_argument("--random", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--q4", help="the codes of tools/quantize.py (data/q4)")
    a = p.parse_args()
    plan = plan_from_json(json.loads(Path(a.plan).read_text()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.random is None:
        from models.qwen4.ref.model import Weights
        w = Weights(a.model)
        H, _ = streams(a, w)
        L = pack.load_layer(w, a.layer, codes_of(a, plan.ex))
    else:
        rng = np.random.default_rng(a.random)
        L = pack.random_layer(plan.N, a.random, plan.ex)
        H = [rng.normal(0, .7, (max(a.positions) + 1, 4, 16 * plan.N)).astype(np.float32) for _ in range(2)]
    P = pack.prepare(L, **(pack.ranges(a.layer) if a.random is None else dict(shift=(4, 2))))
    d = dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P))
    np.savez(out / "data.npz", **{f"{k}/{n}": v for k, x in d.items() for n, v in x.items()})
    log(f"data.npz {(out / 'data.npz').stat().st_size / 2 ** 20:.0f} MiB; powers of two: x to the experts {P.cx[1] * 4}, down scales {P.co[1] / 2}, streams {1 / P.rs[0]} and {1 / P.rs[1]}")
    twin, clean = Region(plan, P), Region(plan, P)
    last = {t: i for i, t in enumerate(a.positions)}
    rows = []
    h_in = []
    for i, t in enumerate(a.positions):
        h = H[0 if last[t] == i else 1][t]
        e, r = twin.step(h, t)
        q = of_twin(r, e)
        rows.append(q)
        h_in.append(h)
        if last[t] == i: clean.step(h, t)
        log(f"run {i}: position {t}{'' if last[t] == i else ' (wrong input)'}, experts {r['ids'].tolist()}, the layer changes the streams by {np.linalg.norm(e - h) / np.linalg.norm(h):.3f}; finite: {bool(np.isfinite(e).all())}")
    t = a.positions[-1]
    np.savez(out / "expect.npz", positions=np.array(a.positions), h_in=np.stack(h_in), S=twin.S,
        S_clean=clean.S[t % plan.V], **{f"q/{k}": np.stack([r[k] for r in rows]) for k in rows[0]})
    log("expect.npz written")
    print("EXPORT-DONE")
