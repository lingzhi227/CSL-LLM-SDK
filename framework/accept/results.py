"""What a whole-wafer run generated, in one form for every model.

    runs = read("tokens.json")            the standard form, and the forms that the engines' run scripts have written so far
    write("tokens.json", runs)            the standard form: a new run script writes this, after every prompt

A `Run` is one greedy decoding of one prompt. Two runs with the same name are the same prompt decoded in two ways (guesses 0: plain).
"""
import hashlib
import json
import os
from array import array
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

FORMAT = "csl-llm-runs-1"


@dataclass
class Run:
    name: str
    prompt: List[int]                                  # token ids
    tokens: List[int]                                  # generated ids
    guesses: Optional[int] = None                      # most guesses fed per step, 0: plain decoding, None: not said
    range_errors: Optional[int] = None                 # values that left their number range while THIS run was read and decoded; None: not counted
    logits: Optional[List[float]] = None               # of the generated tokens, if the wafer logs them
    info: Dict = field(default_factory=dict)           # speed and whatever else the run script wants to keep


def digest(ids) -> str:
    return hashlib.sha256(array("q", [int(i) for i in ids]).tobytes()).hexdigest()[:16]


def key_of(prompt, tokens) -> str:
    """The identity of an output: a verdict of the gate is about exactly this prompt and these tokens."""
    return f"{digest(prompt)}-{digest(tokens)}"


def write(path, runs: List[Run]):
    """A killed job leaves the file of the prompt before."""
    tmp = Path(f"{path}.part")
    tmp.write_text(json.dumps(dict(format=FORMAT, runs=[{k: v for k, v in asdict(r).items() if v is not None} for r in runs])) + "\n")
    os.replace(tmp, path)


def increases(after: List[Optional[int]]) -> List[Optional[int]]:
    """A counter that nobody resets, read after every run -> how much every run added. What was there before the first run is not known unless the first value is 0."""
    out = []
    for k, v in enumerate(after):
        before = after[k - 1] if k else (0 if v == 0 else None)
        out.append(None if v is None or before is None else v - before)
    return out


def by_name(d) -> List[Run]:
    """{name: {prompt, generated, overflows}}, or with the decodings as {plain: {generated}, guesses: {generated}} (guesses: 1 stands for `some`)."""
    out, added = [], increases([r.get("overflows") for r in d.values()])
    for (name, r), n in zip(d.items(), added):
        ways = {k: v["generated"] for k, v in r.items() if isinstance(v, dict) and "generated" in v} or {"": r["generated"]}
        for k, (way, tokens) in enumerate(ways.items()):
            out.append(Run(name, r["prompt"], tokens, {"": None, "plain": 0}.get(way, 1), n if k == 0 else 0 if n is not None else None, None, {x: r[x] for x in ("tokens_per_s",) if x in r}))
    return out


def as_list(d, prompts) -> List[Run]:
    """[{name or text, guesses, tokens, prompt_ids}]; without the ids of the prompt: from `prompts`, [{name, tokens}]."""
    ids = {p["name"]: p["tokens"] for p in json.loads(Path(prompts).read_text())} if prompts else {}
    out = []
    for r in d:
        name = r.get("name", r.get("text"))
        prompt = r.get("prompt_ids") or ids.get(name)
        if prompt is None:
            raise SystemExit(f"{name}: the result has no prompt ids; give the file with the prompts")
        if isinstance(r.get("prompt"), int) and r["prompt"] != len(prompt):
            raise SystemExit(f"{name}: the run read {r['prompt']} tokens, the prompt given has {len(prompt)}")
        out.append(Run(name, prompt, r["tokens"], r.get("guesses"), r.get("range_errors"), r.get("logits"), {x: r[x] for x in ("tokens_per_s",) if r.get(x)}))
    return out


def read(path, prompts=None) -> List[Run]:
    """path: a result file, a service's record (.jsonl: one request per line), or a directory of transcripts {prompt, generated} (the exact model's answers)."""
    f = Path(path)
    if f.is_dir():
        return by_name({g.stem: d for g in sorted(f.glob("*.json")) for d in [json.loads(g.read_text())] if "generated" in d})
    if f.suffix == ".jsonl":
        return [Run(f"request {k + 1}", r["prompt"], r["generated"]) for k, r in enumerate(map(json.loads, f.read_text().splitlines()))]
    d = json.loads(f.read_text())
    if isinstance(d, dict) and d.get("format") == FORMAT:
        return [Run(**r) for r in d["runs"]]
    if isinstance(d, dict) and not isinstance(d.get("runs"), list):
        return by_name(d)
    return as_list(d["runs"] if isinstance(d, dict) else d, prompts)
