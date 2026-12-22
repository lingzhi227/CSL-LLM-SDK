#!/usr/bin/env python3
"""The real embedding and head in the formats of the wafer (docs/vocab.md): codes and scales of embed_tokens.weight and
lm_head.weight, from the BF16 checkpoint.

    python models/qwen4/tools/pack_vocab.py --model MODEL --out VOCAB [--processes 8] [--embed-piece 16]

Per matrix NAME (head: 8 bits; embed: 4 bits; one scale per token and 64 hidden values): NAME.u.npy codes u = code +
2^(bits - 1), one byte each or, up to 4 bits, two in a byte (the first in the low half);
NAME.s.npy f16 scales times 2^k; NAME.json k, bits, shapes, the rounding error, the checkpoint's shard.
`ref/strip_engine.Table.load` reads them. The scale is the least-squares one of ref/quant.c, then rounded to f16 and
the codes made for it. --embed-piece 16 writes a third table, embed16, with a scale per 16 values: what an embedding
PE holds anyway, so it costs the wafer nothing.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref import strip_engine as ref                       # noqa: E402
from models.qwen4.ref.checkpoint import Checkpoint                     # noqa: E402

CHUNK = 2048


def scales(job):
    root, name, a, b, half, piece = job
    w = Checkpoint(root).f32(name, slice(a, b))
    return ref.fit(w.reshape(b - a, -1, piece), half)


def codes(job):
    root, name, a, b, bits, piece, s, k = job
    w = Checkpoint(root).f32(name, slice(a, b))
    t = ref.Table.from_scales(w.reshape(b - a, -1, piece), s, bits, k)
    d = (t.values().astype(np.float64) - w) ** 2
    return t.u, t.s16, float(d.sum()), float((w.astype(np.float64) ** 2).sum()), float(np.sqrt(d.sum(1) / np.maximum((w.astype(np.float64) ** 2).sum(1),
        1e-30)).max())


def pack(pool, root, name, out, label, bits, piece, tokens):
    t0 = time.time()
    ck = Checkpoint(root)
    V, D = ck.raw(name).shape
    half = 1 << (bits - 1)
    assert tokens <= V
    cuts = [(a, min(a + CHUNK, tokens)) for a in range(0, tokens, CHUNK)]
    s = np.concatenate(list(pool.map(scales, [(root, name, a, b, half, piece) for a, b in cuts])))
    k = int(np.floor(np.log2(60000.0 / float(np.abs(s).max()))))          # one power of two for the whole matrix
    r = list(pool.map(codes, [(root, name, a, b, bits, piece, s[a:b], k) for a, b in cuts]))
    u = np.concatenate([x[0] for x in r]).reshape(tokens, D)
    s16 = np.concatenate([x[1] for x in r])
    ref.Table(u.reshape(tokens, -1, piece), s16, k, bits).save(out, label)
    m = json.loads((out / f"{label}.json").read_text())
    m.update(source=name, checkpoint_rows=V, rms_error=float(np.sqrt(sum(x[2] for x in r) / sum(x[3] for x in r))),
        worst_row_error=max(x[4] for x in r), stored_scales=[float(np.abs(s16).min()), float(np.abs(s16).max())])
    (out / f"{label}.json").write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps(dict(table=label, seconds=round(time.time() - t0), **m)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--processes", type=int, default=8)
    p.add_argument("--head-bits", type=int, default=8)
    p.add_argument("--embed-bits", type=int, default=4)
    p.add_argument("--embed-piece", type=int, default=0, help="16: also the embedding with a scale per 16 values")
    p.add_argument("--tokens", type=int, default=248077)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.processes) as pool:
        pack(pool, a.model, "embed_tokens.weight", out, "embed", a.embed_bits, 64, a.tokens)
        if a.embed_piece:
            pack(pool, a.model, "embed_tokens.weight", out, f"embed{a.embed_piece}", a.embed_bits, a.embed_piece,
                a.tokens)
        pack(pool, a.model, "lm_head.weight", out, "head", a.head_bits, 64, a.tokens)


if __name__ == "__main__": main()
