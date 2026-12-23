"""The packer's int8cb against ref/formats.int8cb (the format measured on the gate's yardstick), and the cells' MLP words decoded as csl/cell.csl decodes them.

    python3 models/deepseek_v2_lite/tests/check_pack.py --model MODEL --layers 0 1 13 26 [--experts 0 31 63]

For every matrix of the slices chosen: codes, scales and k equal in numpy and torch (CPU); then the words of moe_cell_words, decoded with the cell's
operations (high byte & 0xFF00, low byte << 8, i16 -> f16 for codes; the factor's bits as they are; f16 product), equal code 2^8 2^-k exactly.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v2_lite.config import DSV2LITE as CFG                    # noqa: E402
from models.deepseek_v2_lite.gen import pack                                 # noqa: E402
from models.deepseek_v2_lite.ref import formats                              # noqa: E402
from models.deepseek_v2_lite.ref.checkpoint import Checkpoint                # noqa: E402

F16 = np.float16


def halves(w):
    """The cell's decode of u16 words: (high byte & 0xFF00, low byte << 8) as u16."""
    return w & 0xFF00, (w << 8) & 0xFFFF


def as_f16(bits):
    return bits.astype(np.uint16).view(F16)


def code_f16(bits):
    """i16 -> f16 (exact for code 2^8)."""
    return bits.astype(np.uint16).view(np.int16).astype(np.float32).astype(F16)


def decode_cells(L):
    """[slices, 3 matrices, channels, hidden] f32 of the cells' words: what the cells multiply with."""
    words = pack.moe_cell_words(L).astype(np.uint32)
    H, W, n = L.H, L.W, L.nsl
    X, C = pack.X, pack.C
    out = np.zeros((n, 3, W * C, H * X), np.float32)
    for s in range(n):
        a = words[:, :, pack.A_SLICE * s:pack.A_SLICE * (s + 1)]
        codes = a[:, :, :pack.A_CODES].reshape(H, W, X, C)                   # [h, j, c, q]
        fac = a[:, :, pack.A_CODES:]                                         # [h, j, q]
        for n_, (cw, fw) in enumerate(zip(halves(codes), halves(fac))):
            v = (code_f16(cw) * as_f16(fw)[:, :, None, :]).astype(np.float32)        # f16 x f16, rounded to f16 as fmulh does
            out[s, n_] = v.transpose(1, 3, 0, 2).reshape(W * C, H * X)
        b = words[:, :, n * pack.A_SLICE + pack.B_SLICE * s:][:, :, :pack.B_SLICE]
        codes = b[:, :, :pack.B_CODES].reshape(H, W, C // 2, X)              # [h, j, p, o]
        fac = b[:, :, pack.B_CODES:]                                         # [h, j, p]
        for n_, (cw, fw) in enumerate(zip(halves(codes), halves(fac))):      # channel 2 p + n_
            v = (code_f16(cw) * as_f16(fw)[..., None]).astype(np.float32)
            out[s, 2, n_::2] = v.transpose(1, 2, 0, 3).reshape(W * C // 2, H * X)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 1, 13, 26])
    p.add_argument("--experts", type=int, nargs="+", default=[0, 31, 63])
    a = p.parse_args()
    ck = Checkpoint(a.model)
    torch.set_num_threads(8)
    worst = dict(code_differs=0, scale_differs=0, k_differs=0, decode_differs=0, k_max=0, k15_nonzero=0, matrices=0)
    for l in a.layers:
        L = pack.load_moe(ck, l)
        sl = list(range(pack.KA)) if L.dense else [0, 1] + [pack.SHARED + e for e in a.experts]
        dec = decode_cells(L)
        for s in sl:
            for i, k in enumerate(("gate", "up", "down")):
                q, sc, e = getattr(L, k)[s], getattr(L, k + "_s")[s], getattr(L, k + "_e")[s]
                name, rows = pack.mlp_names(l)[s]                          # the same matrix through ref/formats (torch, CPU), hidden last
                n = CFG.intermediate
                rows = slice(rows.start, rows.start + n)
                m = ck.f32(name + f"{k}_proj.weight", slice(None), rows).T if k == "down" else ck.f32(name + f"{k}_proj.weight", rows, slice(None))
                tq, ts, tk, pad = formats.int8cb_codes(torch.from_numpy(np.ascontiguousarray(m)), 1)
                tq = tq.reshape(tq.shape[0], -1)[:, :m.shape[1]].numpy()
                r = m.shape[0]                                             # (the dense layer's last slice has 1,088 channels)
                worst["code_differs"] += int((tq != q[:r, :m.shape[1]]).sum())
                worst["scale_differs"] += int((ts.numpy() != sc[:r]).sum())
                worst["k_differs"] += int((tk.numpy() != e[:r]).sum())
                want = (q.astype(np.float32) * np.float32(256.0) * L.factor(k, s)[:, :, 0].repeat(pack.X, 1)).astype(np.float32)
                worst["decode_differs"] += int((dec[s, i] != want).sum())
                worst["k_max"] = max(worst["k_max"], int(e.max()))
                blocks = q.reshape(q.shape[0], -1, pack.X)
                worst["k15_nonzero"] += int(((e == 15) & (blocks != 0).any(-1)).sum())
                worst["matrices"] += 1
        print(json.dumps(dict(layer=l, **worst)), flush=True)
    ok = not any(worst[k] for k in ("code_differs", "scale_differs", "k_differs", "decode_differs"))
    print(json.dumps(dict(ok=ok, **worst)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
