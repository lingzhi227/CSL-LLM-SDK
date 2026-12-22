#!/usr/bin/env python3
"""framework/accept without a model: python3 framework/tests/test_accept.py   (numpy)

Results with known faults, in all forms that are read; the gate driver with a small stand-in for an exact model, killed in the middle and started again.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from framework.accept import gate as G                                       # noqa: E402
from framework.accept import results                                         # noqa: E402
from framework.accept.check import check, fewest_different, longest_run      # noqa: E402
from framework.accept.long_prompts import CODES, NOTES, build                # noqa: E402
from framework.accept.results import Run, digest, increases, key_of          # noqa: E402

rng = np.random.default_rng(1)
good = rng.integers(0, 5000, 300).tolist()
quiet = lambda m: None


class Letters:
    """A stand-in for check.Text: an id is a character code."""
    def unknown(self, ids): return [i for i in sorted(set(ids)) if i >= 9000]
    def decode(self, ids): return "".join(map(chr, ids))


ids = lambda t: [ord(c) for c in t]
fails = lambda runs, **k: [q.fails for q in check(runs, **k)[0]]
warns = lambda runs, **k: [q.warns for q in check(runs, **k)[0]]

# ---- the checks, one fault each
assert fails([Run("a", [1], good), Run("a", [1], good, 12)]) == [[], []] and check([Run("a", [1], good), Run("a", [1], good, 12)])[0][1].same
assert "repeated" in fails([Run("a", [1], [7] * 700)])[0][0] and "repeated" in fails([Run("a", [1], good[:100] + [5, 6, 7] * 30 + good[:100])])[0][0]
assert "repeated" in fails([Run("a", [1], good[:5] + [7] * 20)])[0][0] and fails([Run("a", [1], good[:40])]) == [[]]
assert fewest_different([1, 2] * 40 + list(range(64))) == 2 and fewest_different([1] * 63) is None and longest_run([1, 2, 2, 2, 1]) == 3
brute = [int(v) for v in rng.integers(0, 9, 400)]
assert fewest_different(brute, 20) == min(len(set(brute[i:i + 20])) for i in range(381))
assert fails([Run("a", [1], [])]) == [["no tokens"]]
other = good[:50] + [good[50] + 1] + good[51:]
assert fails([Run("a", [1], good, 0), Run("a", [1], other, 12)])[1] == ["the tokens differ from those of the first decoding: from token 50 on"]
assert "lengths" in warns([Run("a", [1], good, 0), Run("a", [1], good[:200], 12)])[1][0]
assert "3 values" in fails([Run("a", [1], good, range_errors=3)])[0][0] and "logit" in fails([Run("a", [1], good, logits=[1.0, float("nan")])])[0][0]
assert check([Run("a", [1] * 10, good)], context=100)[1] and not check([Run("a", [1] * 100, good)], context=100)[1] and check([])[1]
assert "9001" in fails([Run("a", ids("hello"), ids("abcdefgh") + [9001])], text=Letters())[0][0]

prompt, names = ids("text " + " ".join(CODES) + " list them"), ids("They are " + ", ".join(CODES) + ".")
missing = ids("There are no codes in this text, as far as I can see")
assert warns([Run("long", prompt, names)], text=Letters()) == [[]] and check([Run("long", prompt, names)], Letters())[0][0].codes == "3 of 3"
assert len(warns([Run("long", prompt, missing)], text=Letters())[0]) == 1 and fails([Run("long", prompt, missing)], text=Letters()) == [[]]           # the wafer or the model?
assert "the exact model names them" in fails([Run("long", prompt, missing)], text=Letters(), reference=[Run("x", prompt, names)])[0][0]
assert check([Run("long", prompt, missing)], Letters(), [Run("x", prompt, missing)])[0][0].warns == []
verdict = lambda f: dict(complete=True, runs={key_of(prompt, missing): dict(tokens=9, fails=f)})
assert check([Run("long", prompt, missing)], Letters(), gate=verdict(0))[0][0].warns == [] and "gate" in fails([Run("long", prompt, missing)], text=Letters(), gate=verdict(4))[0][0]

# ---- forms of result files
assert increases([0, 0, 259, 600]) == [0, 0, 259, 341] and increases([4403, 4403, 4500]) == [None, 0, 97] and increases([None, 5]) == [None, None]
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)

    def form(x, name="t.json", **k):
        (d / name).write_text(x if isinstance(x, str) else json.dumps(x))
        return [(r.name, r.prompt, r.tokens, r.guesses, r.range_errors) for r in results.read(d / name, **k)]
    assert form(dict(a=dict(prompt=[1], generated=[2, 3], overflows=0), b=dict(prompt=[4], generated=[5], overflows=2))) == [("a", [1], [2, 3], None, 0), ("b", [4], [5], None, 2)]
    two = dict(prompt=[1], generated=[2], overflows=0, plain=dict(generated=[2]), guesses=dict(generated=[3], guesses=dict(fed=1)))
    assert form(dict(a=two)) == [("a", [1], [2], 0, 0), ("a", [1], [3], 1, 0)]
    assert form(dict(runs=[dict(text="a", guesses=12, prompt=1, tokens=[2], prompt_ids=[9])])) == [("a", [9], [2], 12, None)]
    (d / "p.json").write_text(json.dumps([dict(name="a", tokens=[9, 8])]))
    assert form([dict(name="a", guesses=0, prompt=2, tokens=[2])], prompts=d / "p.json") == [("a", [9, 8], [2], 0, None)]
    for wrong in (dict(), dict(prompts=d / "p.json")):                        # no prompt ids; a prompt of another length
        try:
            form([dict(name="a", guesses=0, prompt=3, tokens=[2])], **wrong)
            raise AssertionError("must not be read")
        except SystemExit:
            pass
    assert form('{"prompt": [1], "generated": [2]}\n{"prompt": [3], "generated": []}\n', "r.jsonl") == [("request 1", [1], [2], None, None), ("request 2", [3], [], None, None)]
    runs = [Run("a", [1, 2], [3], 0, 7, [0.5], dict(tokens_per_s=9.0)), Run("b", [1], [])]
    results.write(d / "std.json", runs)
    assert results.read(d / "std.json") == runs and not (d / "std.json.part").exists()


# ---- the gate driver
V, reads = 50, []


class Toy:
    """Logits from the last three ids; the state is the ids read. `die`: killed after so many tokens."""
    name = "toy-f32"
    die = None

    def reset(self): self.ids = []
    def read(self, x):
        self.ids += x; reads.append(len(x))
        if self.die and len(self.ids) >= self.die: raise KeyboardInterrupt
    def logits(self, x):
        out = []
        for t in x:
            self.ids.append(t)
            out.append(np.random.default_rng(self.ids[-3:]).normal(0, 3, V))
        return np.array(out, np.float32)
    def save(self, f): Path(f).write_text(json.dumps(self.ids))
    def load(self, f): self.ids = json.loads(Path(f).read_text())


def answer(p, n, choice=lambda step: 0):
    t = Toy(); t.reset(); t.read(p[:-1])
    out, last = [], p[-1]
    for k in range(n):
        last = int(np.argsort(-t.logits([last])[0])[choice(k)])
        out.append(last)
    return out


long = rng.integers(0, V, 40000).tolist()
short = rng.integers(0, V, 30).tolist()
runs = [Run("short", short, answer(short, 40), 0), Run("short", short, answer(short, 40), 12), Run("long", long, answer(long, 30))]
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    out, keep, done = d / "gate.json", d / "states", Path(f"{d}/gate.json.done")
    t = Toy(); t.die = 36000                                                  # the machine kills the job while it reads the long prompt
    try:
        G.gate(runs, t, out, keep, say=quiet)
        raise AssertionError("should have died")
    except KeyboardInterrupt:
        pass
    r = json.loads(out.read_text())
    assert not done.exists() and not r["complete"] and not r["passed"] and r["total"]["tokens"] == 40, "a killed job claims nothing, and keeps what it has"
    states = [f.name for f in keep.iterdir()]
    assert len(states) == 1 and states[0].startswith("toy-f32-32") and states[0].endswith(".mid"), states
    (keep / "toy-f32-39000-0000000000000000.part").write_text("half")         # a half-written state is not a state
    (keep / f"toy-f32-34000-{digest([1, 2, 3])}.state").write_text("[]")    # one of another text
    reads.clear()
    assert G.gate(runs, Toy(), out, keep, say=quiet) == 0 and done.read_text() == "PASS\n"
    assert sum(reads) < 8000, f"only what was missing is read, not {sum(reads)} tokens"
    r = json.loads(out.read_text())
    assert r["complete"] and r["passed"] and r["total"] == dict(tokens=70, equal=70, ties=0, fails=0) and len(r["runs"]) == 2
    assert sorted(f.name.split("-")[2] for f in keep.iterdir()) == ["34000", "39000", "39999"], "the state after the prompt stays, the one before it goes"
    reads.clear()
    assert G.gate(runs, Toy(), out, keep, say=quiet) == 0 and not reads, "judged before"

    # second choices are ties only if they are near, third choices never; a fail is a fail, and the marker says so
    bad = answer(short, 40, lambda k: {10: 1, 20: 2}.get(k, 0))
    assert G.gate([Run("short", short, bad)], Toy(), out, keep, say=quiet) == 1 and done.read_text() == "FAIL\n"
    v = next(iter(json.loads(out.read_text())["runs"].values()))
    assert [x["step"] for x in v["differences"]] == [10, 20] and [x["choice"] for x in v["differences"]] == [2, 3] and not v["differences"][1]["ok"]
    assert v["differences"][0]["ok"] == (v["differences"][0]["below"] <= 0.5) and v["equal"] == 38
    assert G.gate([Run("short", short, bad[:11])], Toy(), out, keep, margin=99, say=quiet) == 0, "with a wide margin the second choice is a tie"
    # nothing judged, not everything judged, a run without tokens: no pass and no marker
    for some, k in (([], {}), (runs, dict(only=["short"])), (runs + [Run("empty", short, [])], {})):
        out.unlink(missing_ok=True)
        assert G.gate(some, Toy(), out, keep, say=quiet, **k) == 2 and not done.exists() and not json.loads(out.read_text())["passed"]
    assert check(runs, gate=json.loads(out.read_text()))[1] == ["the gate has not judged everything"]



class Tensor:
    """What the driver uses of a tensor on a GPU, which numpy cannot read by itself."""
    def __init__(self, z, at="gpu"): self.z, self.at = z, at
    def detach(self): return self
    def float(self): return self
    def to(self, at): return Tensor(self.z, at)
    def numpy(self):
        assert self.at == "cpu"
        return self.z


class OnGpu(Toy):
    where = "gpu, some version"
    def logits(self, x): return Tensor(super().logits(x))


with tempfile.TemporaryDirectory() as tmp:
    assert G.gate(runs[:1], OnGpu(), Path(tmp) / "g.json", say=quiet) == 0
    assert next(iter(json.loads((Path(tmp) / "g.json").read_text())["runs"].values()))["where"] == "gpu, some version"

# ---- long prompts
enc = lambda s: s.encode().split(b" ")                                        # a word is a token
p = build(enc, "<user> ", " <answer>", [3000, 20000])
for size, x in p.items():
    t = b" ".join(x).decode()
    assert abs(len(x) - size) <= 2 and t.startswith("<user> ") and t.endswith(" <answer>") and all(t.count(c) == 1 and room in t for room, c in NOTES)
    where = [t.index(c) / len(t) for c in CODES]
    assert where[0] < 0.2 < where[1] < 0.8 < where[2], where
print("accept: all as expected")
