"""The drafter's GGUF (and the target's vocabulary matrix) as the wafer's weights: numpy only, a few minutes, 2.7 GB on disk.

    python models/muse/tools/pack_draft.py --gguf DIR_OF_THE_GGUFS --out DIR [--list ids.npy] [--procs 6] [--check]
DIR/draft.npy [832, 104, words] u16 (gen/draft_pack.cell_words), DIR/draft.npz: lane, row, mid, centre (gen/draft_pack.uploads), ids (the short list), shape and scales (host/draft.py loads them and refuses files of another shape or other scales).
--check: reads words back, decodes them as csl/dtile.csl does and compares with the GGUF's values (one row of every kind)."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import draft_pack as dp                             # noqa: E402
from models.muse.gen.draft_shape import PROD, cell_size                  # noqa: E402
from models.muse.ref.dflash import config                                # noqa: E402
from models.muse.ref.gguf import GGUF                                    # noqa: E402

E_RMS = 0.0625                                                           # of every row of the embedding table (0.0622 .. 0.0628)
t0 = time.time()
def say(m): print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)


def block(rows):
    out = np.load(PATH, mmap_mode="r+")
    out[rows[0]:rows[-1] + 1] = dp.cell_words(PROD, MODEL, SCALES, rows)
    return rows


def unpack(w, b, n):
    """csl/dtile.csl: words of codes -> codes [.., n]"""
    if b < 6:
        k = {4: 4, 5: 3}[b]
        t = np.concatenate([w[..., :n // k] << np.uint16(b * i) for i in range(k)], -1)
    else:
        m = n // 8
        c, hi = w[..., 2 * m:3 * m], w[..., :2 * m] << np.uint16(12)
        t = np.concatenate([w[..., :3 * m], w[..., :3 * m] << np.uint16(6), hi | np.concatenate([c << np.uint16(s) >> np.uint16(4) & np.uint16(0x0C00) for s in (12, 14)], -1)], -1)
    return (t & np.uint16(0xFFFF << (16 - b) & 0xFFFF)).astype(np.int16) >> (16 - b)


def check(path):
    """the MLP and down tiles of four rows against the matrices"""
    out = np.load(path, mmap_mode="r")
    for R in (0, 20, 300, 831):
        at = 2 * 320 * len(PROD.sources_of(R)) + (544 + 256 if PROD.head(R) else 0)
        ch = PROD.channels(R)
        L = MODEL.layers[0]
        for h in (0, 1):
            c = unpack(out[R, :, at + 480 * h:at + 480 * h + 384], 4, 1536).reshape(PROD.W, 32, 48)
            for k, m in enumerate((L.gate, L.up)):
                assert np.array_equal(c[..., 24 * k:24 * k + 24], m.c[ch].reshape(24, PROD.W, 2, 32)[:, :, h].transpose(1, 2, 0)), (R, h, k)
        c = unpack(out[R, :, at + 960:at + 960 + 576], 6, 1536).reshape(PROD.W, 24, 64)
        assert np.array_equal(c, L.down.c[:, ch].reshape(PROD.W, 64, 24).transpose(0, 2, 1)), R
    say("gate, up and down of four rows read back from the packed words: equal")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gguf", required=True); p.add_argument("--out", required=True); p.add_argument("--list", default=""); p.add_argument("--procs", type=int, default=6); p.add_argument("--check", action="store_true")
    a = p.parse_args()
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    s, SCALES, PATH = PROD, dp.Scales(), d / "draft.npy"
    target, draft = GGUF(Path(a.gguf) / "KQuant-Dynamic-Q4_K_XL.gguf"), GGUF(Path(a.gguf) / "dflash-Q4_K_M.gguf")
    ids = np.load(a.list) if a.list else dp.short_list(s)
    MODEL = dp.model_from(target, draft, ids, config().mask_token_id, E_RMS)
    say(f"matrices read; {len(ids)} tokens")
    np.savez(d / "draft.npz", ids=ids, shape=json.dumps(asdict(s)), scales=json.dumps(asdict(SCALES)), **dp.uploads(s, MODEL, SCALES))
    np.lib.format.open_memmap(PATH, "w+", np.uint16, (s.rows, s.W, cell_size(s) + 2)).flush()
    jobs = [list(range(r, min(r + 26, s.rows))) for r in range(0, s.rows, 26)]
    with mp.get_context("fork").Pool(a.procs) as pool:                   # (the children share the matrices)
        for n, r in enumerate(pool.imap_unordered(block, jobs)):
            if n % 8 == 7: say(f"{n + 1} of {len(jobs)} blocks of rows")
    if a.check: check(PATH)
    say("done")
