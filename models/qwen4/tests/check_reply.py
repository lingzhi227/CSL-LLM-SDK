"""Does the wafer do what its programs say? The twins of all its parts (ref/region_engine.py, ref/qsa_engine.py,
ref/strip_engine.py) in one chain, bit for bit the device's arithmetic, on a reply that the wafer gave: its token at
every step must be the wafer's. tests/gate.py compares with the exact model instead: a token that fails there and is
the same here comes from the engine's number formats, not from a fault.

    python models/qwen4/tests/check_reply.py --model M --q4 data/q4 --table data/table --vocab data/vocab --runs
      runs/wafer-hw-011/result.json --name math_trains@0 --work DIR [--steps 200] [--procs 8]

The reply's tokens are known, so the layers work as a pipeline: a process per layer, --procs at a time, position by
position on the streams in DIR/h.npy. A layer that is complete there is not run again.
About 3 GB and one core per process. Writes DIR/result.json. Needs torch, the model, and the files that
tools/pack_wafer.py takes.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Process
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np                                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.gen import pack                                   # noqa: E402
from models.qwen4.gen.engine import Engine, kind                    # noqa: E402
from models.qwen4.host.pool import production_constants             # noqa: E402
from models.qwen4.ref import ngram, qsa_engine                      # noqa: E402
from models.qwen4.ref.region_engine import Region                   # noqa: E402

F32 = np.float32
LAYERS, STREAMS, HIDDEN, N = 40, 4, 2048, 128


class Files:
    """What the processes share: h [layer][position][stream][hidden], the streams in front of a layer (the last one:
    behind layer 39), done [layer] positions, x [position][hidden] for the head."""

    def __init__(self, work, positions):
        def shared(name, shape, dtype):
            f = Path(work) / name
            if not f.exists():
                np.lib.format.open_memmap(f, "w+", dtype, shape).flush()
            a = np.load(f, mmap_mode="r+")
            assert a.shape == shape, f"{f} is of another run: {a.shape}"
            return a
        self.h = shared("h.npy", (LAYERS + 1, positions, STREAMS, HIDDEN), F32)
        self.x = shared("x.npy", (positions, HIDDEN), np.float16)
        self.done = shared("done.npy", (LAYERS + 1,), np.int64)


def pool_twin(plan, weights, layer):
    """The pool of a sparse layer behind the words of its link: f(position, link [column][50]) -> f16 [column][32], as
    in tests/test_region_pool.py."""
    from models.qwen4.ref import model as M
    prefix = f"layers.{layer}.self_attn."
    names = dict(q="q_norm.weight", k="k_norm.weight", iq="indexer.q_layernorm.weight", ik="indexer.k_layernorm.weight")
    norms = {k: 1 + weights(prefix + n).float().numpy() for k, n in names.items()}
    width, limit = production_constants(layer)
    band = qsa_engine.Band(plan, norms, M.INV.numpy(), 0.0, F32(1 / F32(width)), M.C.norm_eps)
    pool = qsa_engine.Pool(plan, limit, width)

    def answer(t, link):
        w = np.asarray(link, F32)
        iq, ik = np.zeros((4, N), F32), np.zeros(N, F32)
        q, k, v = np.zeros((16, 2 * N), F32), np.zeros((2, 2 * N), F32), np.zeros((2, 2 * N), F32)
        iq[:, band.xd] = w[band.ev, :8].reshape(-1, 4, 2).transpose(1, 0, 2)
        ik[band.xd] = w[band.ev, 8:10]
        q[:, band.kd] = w[:, 10:42].reshape(N, 16, 2).transpose(1, 0, 2)
        k[:, band.kd] = w[:, 42:46].reshape(N, 2, 2).transpose(1, 0, 2)
        v[:, band.kd] = w[:, 46:50].reshape(N, 2, 2).transpose(1, 0, 2)
        out = band.up(*pool.step(t, *band.down(t, q, k, v, iq, ik)))
        return out[:, band.kd].transpose(1, 0, 2).reshape(N, 32)
    return answer


def run_layer(a, layer, ids, files):
    """One layer over all positions, each as soon as the layer before has made it."""
    import torch
    from models.qwen4.tests import real
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    t0 = time.time()
    weights, engine = real.Table(a.model, a.table), Engine()
    numbers = real.numbers(weights, layer, pack.codes_q4(a.q4, layer), weights.books)
    pool = pool_twin(engine.pool, weights, layer) if numbers.ain is not None else None
    twin = Region(engine.region[kind(layer)], numbers, pool)
    table = weights.codes(ngram.rows(ids, [])).reshape(len(ids), N, 4) if layer == 1 else None
    loaded = time.time() - t0
    for t in range(len(ids)):
        while files.done[layer] <= t:
            time.sleep(0.05)
        h, rec = twin.step(np.array(files.h[layer, t]), t, None if table is None else table[t])
        assert np.isfinite(h).all(), f"layer {layer}, position {t}: not finite"
        files.h[layer + 1, t] = h
        if layer == LAYERS - 1:
            files.x[t] = rec["head"].reshape(-1)
        files.done[layer + 1] = t + 1
    print(f"layer {layer}: loaded in {loaded:.0f} s, complete after {time.time() - t0:.0f} s", flush=True)


def run_layers(a, first, ids):
    files = Files(a.work, len(ids))
    for layer in range(first, LAYERS, a.procs):
        if files.done[layer + 1] < len(ids):
            run_layer(a, layer, ids, files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("model", "q4", "table", "vocab", "runs", "name", "work"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--steps", type=int, default=10 ** 6, help="tokens of the reply to check")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    from models.qwen4.gen.strip import placed
    from models.qwen4.gen.engine import VOCAB
    from models.qwen4.ref.strip_engine import Table, Twin
    from models.qwen4.tests.gate import load_runs

    run = load_runs(a.runs)[a.name]
    prompt, reply = run["prompt"], run["generated"][:a.steps]
    ids = prompt + reply[:-1]                                       # the last token is not fed
    Path(a.work).mkdir(parents=True, exist_ok=True)
    files = Files(a.work, len(ids))
    vocab = Twin(placed(VOCAB), Table.load(a.vocab, "head"), Table.load(a.vocab, "embed16"))
    files.h[0] = np.stack([vocab.embedding(i) for i in ids])[:, None]
    files.done[0] = len(ids)
    print(f"{a.name}: {len(prompt)} + {len(reply)} tokens", flush=True)

    ps = [Process(target=run_layers, args=(a, k, ids)) for k in range(a.procs)]
    for p in ps:
        p.start()
    while any(p.is_alive() for p in ps):
        time.sleep(1)
        if any(p.exitcode for p in ps):                             # the others would wait for its positions for ever
            for p in ps:
                p.terminate()
            sys.exit("a layer failed")

    steps = []
    for s, token in enumerate(reply):
        z = vocab.logits(files.x[len(prompt) - 1 + s])
        best = np.argsort(-z, kind="stable")[:2]
        steps.append(dict(step=s, wafer=token, twin=int(best[0]), second=int(best[1]), same=bool(best[0] == token)))
    other = [s for s in steps if not s["same"]]
    Path(a.work, "result.json").write_text(json.dumps(dict(name=a.name, steps=steps, other=len(other)), indent=1)
        + "\n")
    for s in other:
        print("another token:", s)
    print(f"{'SAME' if not other else 'DIFFERENT'}: {len(steps) - len(other)} of {len(steps)} tokens are the wafer's")
    sys.exit(bool(other))


if __name__ == "__main__":
    main()
