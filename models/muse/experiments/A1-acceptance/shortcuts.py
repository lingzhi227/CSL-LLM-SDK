"""What the drafter loses with shortcuts for the wafer. Block of 6 (5 drafts), rounds following each other, the texts of A1.

    python models/muse/experiments/A1-acceptance/shortcuts.py run MODEL_DIR/gguf TRANSCRIPTS OUT --variants base,w512,rms [--rounds]
    python models/muse/experiments/A1-acceptance/shortcuts.py table MODEL_DIR/gguf TRANSCRIPTS OUT

Variants (joined with +):
    base     the official drafter in f32. The vocabulary limits are read from the same logits: v64, v96, v112, v128 = only ids below 64, 96, 112, 128 x 1,024, and all ids >= 200,000
    w1024, w512, w256     context of the newest so many positions instead of 2,048
    rms      anchor embedding = the table's row divided by its RMS, times the mean RMS of the rows of the whole table; the mask token keeps its own
    cell     the wafer's arithmetic: features and every value between products in f16, steps, mins and means as in the cells with SUM16: f16 sums inside a block of 32 inputs (16 at 6 bits) on x' = f16(x / 8), f32 across blocks, also in the head
--rounds: only the anchors that the rounds visit are computed (a third of them; the same accepted drafts per round, but no comparison at every anchor).
Files: OUT/<variant>/<text>.npz: drafts [anchors, vocabularies, 5] (-1: not computed), largest score |q k| / sqrt(128).
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3]), str(HERE), str(HERE.parent / "E1-numerics")]
from accept import LOOK, context, kinds, texts                                        # noqa: E402
from models.muse.ref import dflash                                                    # noqa: E402
from models.muse.ref.dflash import Drafter, f16, same                                 # noqa: E402
from models.muse.ref.model import F32, GGUFWeights                                    # noqa: E402

BLOCK = 6
LIMITS = dict(full=None, v64=64 * 1024, v96=96 * 1024, v112=112 * 1024, v128=128 * 1024)
SPECIAL = 200000
ORDER = ("chat", "code", "json", "math", "tool", "chinese")


def rms_rows(target):
    """RMS of every row of the embedding table"""
    n = target.g.shape("token_embd.weight")[0]
    return np.concatenate([np.sqrt((target.g.f32("token_embd.weight", a, min(a + 8192, n)) ** 2).mean(1)) for a in range(0, n, 8192)])


class Target:
    """the target's table and head as the drafter sees them"""

    def __init__(self, w, constant=None, cells=None, mask=None):
        self.w, self.constant, self.cells, self.mask = w, constant, cells, mask

    def embedding(self, ids):
        e = self.w.embedding(ids)
        if self.constant is None: return e
        r = np.sqrt((e * e).mean(-1, keepdims=True))
        return np.where(np.asarray(ids)[:, None] == self.mask, e, e * (F32(self.constant) / r))

    def head(self, h):
        return self.w.product("lm_head.weight", h) if self.cells is None else in_cells(self.cells, "lm_head.weight", h)


def in_cells(cells, name, x):
    """a product of the wafer's cells, with the scale of x that their f16 sums need"""
    return cells.product(name, cells.f16(x * F32(2.0 ** -3), "x 2^-3")) * F32(8)


class Cells:
    """a drafter's weights with the products of the wafer's cells"""

    def __init__(self, w):
        from emulate import Wafer
        self.w, self.cells = w, Wafer(w, "steps+tile")

    def product(self, name, x): return in_cells(self.cells, name, x)
    def scale(self, name): return self.w.scale(name)


def build(gguf, target, variant):
    on = variant.split("+")
    assert all(v in ("base", "rms", "cell") or v[0] == "w" for v in on), variant
    c = SimpleNamespace(**vars(dflash.config()))
    for v in on:
        if v[0] == "w": c.sliding_window = int(v[1:])
    w = GGUFWeights(gguf / "dflash-Q4_K_M.gguf", drafter=True)
    cells = None
    if "cell" in on:
        from emulate import Wafer
        w, cells = Cells(w), Wafer(target, "steps+tile")
    constant = float(rms_rows(target).mean()) if "rms" in on else None
    return Drafter(w, Target(target, constant, cells, c.mask_token_id), c, f16 if "cell" in on else same)


def drafts(d, jobs):
    """[jobs, vocabularies, 5]"""
    h = d.hidden(jobs, BLOCK)[:, 1:]
    out = []
    z = d.t.head(np.ascontiguousarray(h).reshape(-1, h.shape[-1]))
    for n in LIMITS.values():
        if n is None: out.append(z.argmax(-1)); continue
        a, b = z[:, :n].argmax(-1), SPECIAL + z[:, SPECIAL:].argmax(-1)
        r = np.arange(len(z))
        out.append(np.where(z[r, a] >= z[r, b], a, b))
    return np.stack(out, 1).reshape(len(jobs), BLOCK - 1, -1).transpose(0, 2, 1)


def lead(row, ids, P): return int(np.cumprod(row == ids[P + 1:P + 1 + len(row)]).sum())


def run(a):
    gguf = Path(a.gguf)
    target = GGUFWeights(gguf / "KQuant-Dynamic-Q4_K_XL.gguf")
    T = texts(a.transcripts, a.only)
    for variant in a.variants.split(","):
        d = build(gguf, target, variant)
        out = Path(a.out) / variant
        out.mkdir(parents=True, exist_ok=True)
        todo = {}
        for name in T:
            ids, p, n = T[name]
            window = min([int(v[1:]) for v in variant.split("+") if v[0] == "w"] or [2048])
            if variant.startswith("w") and "+" not in variant and len(ids) <= window + 1: print(f"{variant} {name}: {len(ids)} tokens, nothing changes", flush=True); continue
            if not (out / f"{name}.npz").exists(): todo[name] = (ids, p, n)
        t, done = time.time(), 0
        ctx = {name: context(d, a.transcripts, name, len(ids) - 1) for name, (ids, p, n) in todo.items()}
        res = {name: np.full((n - LOOK + 1, len(LIMITS), BLOCK - 1), -1) for name, (_, _, n) in todo.items()}
        if a.rounds:                                                                 # the texts side by side, each with the round of every vocabulary limit
            at = {(name, v): 0 for name in todo for v in [list(LIMITS).index(x) for x in a.limits.split(",")]}
            while live := {k: i for k, i in at.items() if i < len(res[k[0]])}:
                want = sorted({(name, i) for (name, _), i in live.items() if res[name][i, 0, 0] < 0})[:32]
                if want:
                    for (name, i), r in zip(want, drafts(d, [(ctx[n], todo[n][1] + i, todo[n][0][todo[n][1] + i]) for n, i in want])): res[name][i] = r
                    done += len(want)
                for (name, v), i in live.items():
                    if res[name][i, 0, 0] >= 0: at[name, v] = i + lead(res[name][i, v], todo[name][0], todo[name][1] + i) + 1
        else:
            for name, (ids, p, n) in todo.items():
                for i in range(0, len(res[name]), 32):
                    js = range(i, min(i + 32, len(res[name])))
                    res[name][js] = drafts(d, [(ctx[name], p + j, ids[p + j]) for j in js])
                done += len(res[name])
        for name in todo: np.savez(out / f"{name}.npz", drafts=res[name])
        over = {} if "cell" not in variant.split("+") else {"drafter": (d.w.cells.over, max(d.w.cells.peak.values())), "head": (d.t.cells.over, max(d.t.cells.peak.values()))}
        print(f"{variant}: {list(todo)}, {done} blocks in {time.time() - t:.0f} s" + (f"; values outside f16 and largest partial sum: {over}" if over else ""), flush=True)


def accepted(D, ids, p, v, kind):
    """[(accepted, kind)] of the rounds; D [anchors, vocabularies, 5]"""
    i, out = 0, []
    while i < len(D):
        assert D[i, v, 0] >= 0, "an anchor of the rounds was not computed"
        a = lead(D[i, v], ids, p + i)
        out.append((a, kind[i])); i += a + 1
    return out


def table(a):
    T = texts(a.transcripts)
    names = [n for n in ORDER if n in T]
    kind = {n: kinds(T[n][0], T[n][1]) for n in names}
    base = Path(a.out) / "base"
    line = lambda c: print("| " + " | ".join(c) + " |")

    def D(variant, n):
        f = Path(a.out) / variant / f"{n}.npz"
        if not f.exists() and variant != "base":                                     # only a text shorter than the window has no file of its own: there the drafts are the official ones
            if not (variant[0] == "w" and variant[1:].isdigit() and len(T[n][0]) <= int(variant[1:]) + 1): raise FileNotFoundError(f)
            f = base / f"{n}.npz"
        return np.load(f)["drafts"]
    line(["variant", "all", "without echo"] + names + ["every anchor, without echo: matching drafts in a row, change against base (standard error)"])
    line(["---"] * (len(names) + 4))
    rows = [("base", "full", "official drafter")] + [("base", v, f"ids below {LIMITS[v]:,} and specials") for v in LIMITS if v != "full"]
    for v in sorted(x.name for x in Path(a.out).iterdir() if x.is_dir() and x.name != "base"):
        rows.append((v, "full", v))
        if "+" in v: rows += [(v, "v112", f"{v}, ids below {LIMITS['v112']:,} and specials")]
    for variant, limit, label in rows:
        v = list(LIMITS).index(limit)
        try: R = {n: accepted(D(variant, n), T[n][0], T[n][1], v, kind[n]) for n in names}
        except AssertionError: continue                                              # (rounds of this limit were not computed)
        except FileNotFoundError: print(f"| {label} | not finished |" + " |" * (len(names) + 2)); continue
        mean = lambda x: f"{np.mean(x):.2f}" if len(x) else "-"
        delta = ""
        if (variant, limit) != ("base", "full"):
            d = []
            for n in names:
                x, b = D(variant, n), D("base", n)
                m = [i for i in range(len(x)) if x[i, v, 0] >= 0 and kind[n][i] != "echo"]
                d += [lead(x[i, v], T[n][0], T[n][1] + i) - lead(b[i, 0], T[n][0], T[n][1] + i) for i in m]
            delta = f"{np.mean(d):+.3f} ({np.std(d) / len(d) ** .5:.3f}), {len(d)} anchors"
        line([label, f"**{mean([c for n in names for c, _ in R[n]])}**", f"**{mean([c for n in names for c, k in R[n] if k != 'echo'])}**"] + [mean([c for c, _ in R[n]]) for n in names] + [delta])
    g = GGUFWeights(Path(a.gguf) / "KQuant-Dynamic-Q4_K_XL.gguf")
    r = rms_rows(g)
    ids = np.concatenate([T[n][0][T[n][1]:] for n in names])
    q = lambda x: ", ".join(f"{v:.4f}" for v in np.quantile(x, [0, .01, .1, .5, .9, .99, 1]))
    print(f"\nRMS of the embedding table's rows (smallest, 1 %, 10 %, median, 90 %, 99 %, largest): whole table {q(r)}; mean {r.mean():.4f}. Tokens of the generated texts: {q(r[ids])}; mean {r[ids].mean():.4f}; "
          f"mask token {r[dflash.config().mask_token_id]:.4f}")
    print("\nGenerated tokens outside the short lists (they can never be drafted):\n")
    line(["ids below"] + names)
    line(["---"] * (len(names) + 1))
    for lim in filter(None, LIMITS.values()):
        gen = {n: T[n][0][T[n][1]:] for n in names}
        line([f"{lim:,}"] + [f"{((x >= lim) & (x < SPECIAL)).mean():.1%}" for x in gen.values()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what")
    for what in ("run", "table"):
        s = sub.add_parser(what)
        s.add_argument("gguf"); s.add_argument("transcripts"); s.add_argument("out")
        if what == "run": s.add_argument("--variants", required=True); s.add_argument("--only", default=",".join(ORDER)); s.add_argument("--rounds", action="store_true"); s.add_argument("--limits", default="full", help="with --rounds: the vocabulary limits whose rounds are followed (full,v64,v96,v112,v128)")
    a = ap.parse_args()
    globals()[a.what](a)
