"""Long prompts with hidden facts: a log of routine entries, some of which hold a code; the question at the end asks for four of them. For contexts beyond what the golden model can follow on a CPU.

    python models/muse/tests/make_long_prompts.py MODEL_DIR/bf16 OUT.json 8000 32000 64000 130600 [--new 220]          (needs transformers, tokenizers, jinja2)
    python models/muse/tests/make_long_prompts.py check MODEL_DIR/bf16 OUT.json RESULT.json                             (RESULT: out.json of tests/run_wafer.py)
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
PLACES = ["Kestrel", "Harrow", "Lindqvist", "Ostrava", "Pelican", "Quarry", "Rowan", "Sable", "Tamarind", "Umber", "Viola", "Wexford", "Yarrow", "Zephyr"]
PEOPLE = ["Ines", "Tomasz", "Aiko", "Bertrand", "Dalia", "Emeka", "Farid", "Greta", "Hiroshi", "Ivana"]
DEPTHS = (0.03, 0.31, 0.64, 0.93)


def entry(rng, n):
    a, b = rng.choice(PLACES), rng.choice(PEOPLE)
    return rng.choice([
        f"Entry {n}: station {a}, pressure {rng.uniform(2, 6):.2f} bar, flow {rng.randint(120, 480)} litres per minute. Checked by {b}.",
        f"Entry {n}: {b} replaced filter {rng.randint(10, 99)} at station {a} and reset the counter to zero.",
        f"Entry {n}: temperature at station {a} was {rng.uniform(11, 31):.1f} degrees. No action needed, signed {b}.",
        f"Entry {n}: the pump at station {a} ran for {rng.randint(3, 22)} hours; {b} noted a slight vibration."])


def facts(rng): return [(v, f"{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGH')}{rng.randint(10, 99)}") for v in rng.sample(["blue", "copper", "northern", "cellar", "roof", "harbour"], 4)]


def build(tok, fast, size, seed):
    rng = random.Random(seed)
    fs, n, lines = facts(rng), 0, []
    ask = "Which codes open the " + ", the ".join(f"{v} vault" for v, _ in fs) + "? Answer with one line per vault, in this order: name, then code. Nothing else."
    def text(m):
        ls = lines[:m]
        for (v, c), d in zip(fs, DEPTHS): ls.insert(int(d * m), f"Note: the code of the {v} vault is {c}.")
        return "Here is a maintenance log.\n\n" + "\n".join(ls) + "\n\n" + ask
    def ids(m):
        t = fast.apply_chat_template([{"role": "user", "content": text(m)}], tokenize=False, add_generation_prompt=True, tools=None, reasoning_strength="low", current_date="2026-12-03")
        return tok.encode(t, add_special_tokens=False).ids
    while len(lines) < size // 20: n += 1; lines.append(entry(rng, n))
    lo, hi = 10, len(lines)
    while lo + 1 < hi:                                  # the longest log that fits
        m = (lo + hi) // 2
        if len(ids(m)) <= size: lo = m
        else: hi = m
    return ids(lo), fs


def main():
    from tokenizers import Tokenizer
    a = sys.argv[1:]
    if a[0] == "check":
        tok, jobs = Tokenizer.from_file(str(Path(a[1]) / "tokenizer.json")), {j["name"]: j for j in json.loads(Path(a[2]).read_text())}
        for r in json.loads(Path(a[3]).read_text()):
            j = jobs.get(r["name"])
            if not j or "facts" not in j: continue
            t = tok.decode(r["tokens"], skip_special_tokens=False)
            print(f"{r['name']:>8} prompt {r['prompt']:6} guesses {r['guesses']:2}: {sum(c in t for _, c in j['facts'])} of 4 codes; {r['tokens_per_s'] or 0:.0f} tokens/s, {r['cycles_per_token']:.0f} cycles; {t[-260:]!r}")
        return
    from transformers import PreTrainedTokenizerFast
    new = int(a[a.index("--new") + 1]) if "--new" in a else 220
    d, sizes = Path(a[0]), [int(v) for v in a[2:] if v.isdigit() and v != str(new)]
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    special = json.loads((d / "tokenizer_config.json").read_text())
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=special["bos_token"], eos_token=special["eos_token"])
    fast.chat_template = (d / "chat_template.jinja").read_text()
    out = []
    for k, n in enumerate(sizes):
        t, fs = build(tok, fast, n, 100 + k)
        out.append(dict(name=f"long{n // 1000}k", tokens=t, new=new, stop=[200001, 200008], facts=fs))
        print(out[-1]["name"], len(t), fs)
    Path(a[1]).write_text(json.dumps(out))


if __name__ == "__main__": main()
