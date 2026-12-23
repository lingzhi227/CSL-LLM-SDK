"""Long prompts with facts to find again, for tests/run_model.py --texts: files one after the other as one user message, cut to a number of tokens, and a question about sentences hidden between them.

    python models/inkling2_mini/tests/make_prompts.py MODEL_DIR OUT_DIR --lengths 8000,32000,64000,130000,200000 FILES_OR_DIRS ..

Every prompt hides a code word at 2, 25, 50, 75 and 98 % of its length; the answer has to name all five (OUT_DIR/NAME.json: {prompt: ids, generated: [], words: [..]}). What is right says that the caches of the full-attention
layers give back what was written long ago; what tests/gate.py says about the tokens is the stricter check.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.serve.chat import Chat                       # noqa: E402

WORDS = "heron amber violin glacier saffron lantern walnut comet harbor velvet meadow copper falcon ginger marble orchid pepper quartz raven silver tulip umbrella willow zephyr".split()
CITIES = "Oslo Lima Quito Hanoi Dakar".split()
p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("out"); p.add_argument("files", nargs="+"); p.add_argument("--lengths", default="8000,32000,64000,130000,200000"); p.add_argument("--effort", default="low"); p.add_argument("--seed", type=int, default=1)
a = p.parse_args()
chat, rng = Chat(a.model), random.Random(a.seed)
files = [g for f in map(Path, a.files) for g in (sorted(x for x in f.rglob("*") if x.suffix in (".md", ".py", ".csl", ".txt") and not x.name.startswith("._")) if f.is_dir() else [f])]
rng.shuffle(files)
text = "".join(f"\n\n===== {f.name} =====\n{f.read_text(errors='replace')}" for f in files)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for n in (int(v) for v in a.lengths.split(",")):
    words = rng.sample(WORDS, len(CITIES))
    frame = ["Read these files. Between them are five notes with a code word for a city.\n", "\n\nWhat are the code words of " + ", ".join(CITIES[:-1]) + f" and {CITIES[-1]}? Answer with one line per city, then say in one sentence what most of the files are about."]

    def build(chars):
        t, o, last = text[:chars], frame[0], 0
        for q, (c, w) in zip((.02, .25, .5, .75, .98), zip(CITIES, words)):
            k = int(chars * q)
            o += t[last:k] + f"\n\nNOTE: the code word for {c} is {w}.\n\n"; last = k
        return chat.prompt([dict(role="user", content=o + t[last:] + frame[1])], None, a.effort)
    lo, hi = 0, len(text)
    assert len(build(hi)) >= n, f"the files give only {len(build(hi))} tokens"
    for _ in range(12):                                                # (tokens are nearly proportional to characters)
        mid = (lo + hi) // 2
        if len(build(mid)) > n: hi = mid
        else: lo = mid
    ids = build(lo)
    (out / f"needles{n // 1000}k.json").write_text(json.dumps(dict(prompt=ids, generated=[], words=dict(zip(CITIES, words)))))
    print(f"needles{n // 1000}k: {len(ids)} tokens, {dict(zip(CITIES, words))}", flush=True)
