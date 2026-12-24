#!/usr/bin/env python3
"""The reference's own greedy answers to texts (golden model, exact weights, f32, CPU), to set beside the wafer's (tests/bench_images.py score).

    python models/inkling2_mini/tests/answer.py MODEL TEXTS_DIR --images DIR --out OUT_DIR [--only mm] [--new 1500] [--workers 8]
    python models/inkling2_mini/tests/answer.py --join OUT_DIR --out FILE.json

One process with one thread per worker, each with a text of its own: a single text gains little from more threads. The weights are in memory once: the parent loads them (8 GB, and the experts' file, mapped), then the workers are forked.
OUT_DIR/NAME.json: {prompt, generated}. A name that exists is somebody's: several runs share the work, and a run that was stopped goes on (its unfinished files are empty: remove them).
--images: the pictures with their exact vectors beside them, NUMBER.npy (bench_images.py encode).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def begin(a):
    global args, weights, stops
    import torch
    from models.inkling2_mini import images
    from models.inkling2_mini.ref.checkpoint import Checkpoint
    from models.inkling2_mini.ref.model import Model, Weights
    torch.set_num_threads(1)
    eos = json.loads((Path(a.model) / "generation_config.json").read_text())["eos_token_id"]
    args, weights, stops = a, Weights(Checkpoint(a.model)), tuple(eos) if isinstance(eos, list) else (eos,)
    if a.images: weights.vector = images.Files(Path(a.images)).vector
    m = Model(weights); m.logits(m.hidden([0]))                          # loads all tensors but the experts


def own_threads():
    """threads do not survive a fork: the pool that multiplies the experts is made again"""
    from models.inkling2_mini.ref import checkpoint
    checkpoint._pool = None


def answer(file):
    from models.inkling2_mini.ref.model import Model
    f, out = Path(file), Path(args.out) / Path(file).name
    try: out.touch(exist_ok=False)
    except FileExistsError: return None
    t, prompt = time.time(), json.loads(f.read_text())["prompt"]
    got = Model(weights).generate(prompt, args.new, stops)
    out.write_text(json.dumps(dict(prompt=prompt, generated=got)) + "\n")
    return f"{f.stem}: {len(prompt)} + {len(got)} tokens ({time.time() - t:.0f} s)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?"); p.add_argument("texts", nargs="?"); p.add_argument("--images", default=""); p.add_argument("--only", default=""); p.add_argument("--new", type=int, default=1500); p.add_argument("--workers", type=int, default=8); p.add_argument("--back", action="store_true", help="from the other end of the list: a second machine")
    p.add_argument("--join", default=""); p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.join:
        d = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.join).glob("*.json")) if f.stat().st_size}
        Path(a.out).write_text(json.dumps(d) + "\n"); print(f"{len(d)} answers"); return
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    files = sorted((f for f in Path(a.texts).glob("*.json") if a.only in f.stem), key=lambda f: -f.stat().st_size)[::-1 if a.back else 1]          # (long prompts first)
    begin(a)
    with get_context("fork").Pool(a.workers, own_threads) as pool:
        for line in pool.imap_unordered(answer, map(str, files)):
            if line: print(line, flush=True)
    print("done")


if __name__ == "__main__": main()
