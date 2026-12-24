#!/usr/bin/env python3
"""Questions about pictures for the whole model: a fixed random part of MMStar (1,500 questions with four options each, huggingface.co/datasets/Lin-Chen/MMStar), and the score of answers.

    python models/inkling2_mini/tests/bench_images.py make MODEL mmstar.parquet DIR --count 200 [--effort low] [--name mm]     DIR/NAME.json {prompt: ids, answer, category}, DIR/images/NUMBER: the picture files (needs pyarrow, Pillow)
        --recorded FILE: the wafer's answers of an earlier run beside the questions (evidence/images/answers.json.gz), for tests/run_model.py --recorded
    python .../bench_images.py encode MODEL DIR --part 0/4 --threads 4                                             DIR/images/NUMBER.npy: their vectors, so that a run on the wafer need not wait for them (needs torch)
    python .../bench_images.py score MODEL DIR RESULTS.json ..                                                     how many answers are right, per kind of question. RESULTS: as tests/run_model.py or tests/answer.py write them, or answers.json.gz
"""
import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini import images                                 # noqa: E402
from models.inkling2_mini.serve.chat import Chat                        # noqa: E402

ASK = "\nAnswer with the option's letter from the given choices directly."          # as the benchmark's authors ask


def results(f):
    """{name: {generated, logits}} of a run, or of the shipped, packed ones"""
    return json.loads(gzip.decompress(Path(f).read_bytes()) if str(f).endswith(".gz") else Path(f).read_text())


def make(a):
    import pyarrow.parquet as pq
    rows = pq.read_table(a.source).to_pylist()
    random.Random(a.seed).shuffle(rows)
    out, chat, old = Path(a.dir), Chat(a.model), results(a.recorded) if a.recorded else {}
    (out / "images").mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(rows[:a.count]):
        b = r["image"] if isinstance(r["image"], bytes) else r["image"]["bytes"]
        (out / "images" / str(k)).write_bytes(b)
        rs, cs = images.shape(images.read(b))
        chat.image = lambda part: images.ids(k, rs * cs)               # pylint: disable=cell-var-from-loop
        ids = chat.prompt([dict(role="user", content=[dict(type="image_url"), dict(type="text", text=r["question"] + ASK)])], None, a.effort)
        name = f"{a.name}{r['index']:04}"
        (out / f"{name}.json").write_text(json.dumps(dict(prompt=ids, generated=[], answer=r["answer"], category=r["category"]) | old.get(name, {})))
    print(f"{a.count} questions, {len(list(out.glob('*.json')))} files")


def encode(a):
    import torch
    from models.inkling2_mini.ref.checkpoint import Checkpoint
    from models.inkling2_mini.ref.vision import PREFIX, Encoder
    torch.set_num_threads(a.threads)
    i, n = (int(v) for v in a.part.split("/"))
    e, files = Encoder(Checkpoint(a.model, prefix=PREFIX)), sorted(f for f in (Path(a.dir) / "images").iterdir() if f.suffix == "")
    for f in files[i::n]:
        if f.with_suffix(".npy").exists(): continue
        t, (r, c) = images.prepare(images.read(f.read_bytes()))
        np.save(f.with_suffix(".tmp.npy"), e.encode(t, r, c).numpy()); f.with_suffix(".tmp.npy").rename(f.with_suffix(".npy"))
    print(f"part {a.part}: {len(files[i::n])} pictures")


def choice(text):
    """the letter that an answer gives: the last one that stands alone"""
    m = re.findall(r"\b([A-D])\b", text)
    return m[-1] if m else None


def score(a):
    chat, want = Chat(a.model), {f.stem: json.loads(f.read_text()) for f in Path(a.dir).glob("*.json")}
    said = {}                                                           # kind -> per result file {name: letter}
    for f, kind in [(f, k) for f in a.results for k in sorted({n[:2] for n in want})]:
        right, all_, none, cut, letters = Counter(), Counter(), 0, 0, {}
        for name, r in results(f).items():
            if name not in want or name[:2] != kind: continue
            reply = chat.reply(); reply.push(r["generated"])
            got = letters[name] = choice(reply.text("final"))
            c = want[name]["category"]; all_[c] += 1; right[c] += got == want[name]["answer"]; none += got is None; cut += reply.finish != "stop"
        n = sum(all_.values())
        if n: print(f"{f} {kind}: {sum(right.values())} of {n} right ({100 * sum(right.values()) / max(n, 1):.1f} %), {none} without a letter, {cut} cut; " + ", ".join(f"{c} {right[c]}/{all_[c]}" for c in sorted(all_)))
        if n: said.setdefault(kind, []).append(letters)
    for kind, (x, *others) in said.items():                             # the first file against every other one
        for y in others:
            both = x.keys() & y.keys(); ok = lambda z: {k for k in both if z[k] == want[k]["answer"]}
            print(f"{kind}, first file and another: {len(both)} questions, the same letter in {sum(x[k] == y[k] for k in both)}; right in both {len(ok(x) & ok(y))}, only in the first {len(ok(x) - ok(y))}, only in the other {len(ok(y) - ok(x))}")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
s = p.add_subparsers(required=True)
q = s.add_parser("make"); q.set_defaults(f=make); q.add_argument("model"); q.add_argument("source"); q.add_argument("dir"); q.add_argument("--count", type=int, default=200); q.add_argument("--effort", default="low"); q.add_argument("--name", default="mm", help="the names' beginning: a second set, with another --effort, may lie beside the first"); q.add_argument("--seed", type=int, default=1); q.add_argument("--recorded")
q = s.add_parser("encode"); q.set_defaults(f=encode); q.add_argument("model"); q.add_argument("dir"); q.add_argument("--part", default="0/1"); q.add_argument("--threads", type=int, default=8)
q = s.add_parser("score"); q.set_defaults(f=score); q.add_argument("model"); q.add_argument("dir"); q.add_argument("results", nargs="+")
a = p.parse_args(); a.f(a)
