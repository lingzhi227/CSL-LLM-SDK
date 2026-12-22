"""Greedy transcripts of the golden model with the official chat template.

    python -m models.muse.ref.make_transcripts prompts MODEL_DIR/bf16 prompts.json                        # renders and tokenises (needs transformers, tokenizers, jinja2)
    python -m models.muse.ref.make_transcripts run GGUF prompts.json OUT_DIR --only chat,code --new 512    # numpy only; OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = threads
    python -m models.muse.ref.make_transcripts show MODEL_DIR/bf16 OUT_DIR                                 # the texts

OUT_DIR/<name>.npz: prompt, generated (ids; ends with an end token or after --new tokens), top_ids and top_values [steps, 5] (output_multiplier * lm_head, before the soft cap),
margin [steps] (first minus second logit after the cap, as the official logits are). <name>.features.npy [positions, 5, 6656] f32: hidden states after the drafter's target layers for
every position the model has processed (prompt and generated, all but the last token).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATE = "2026-12-03"                                                  # the template prints a date; fixed, so that the ids are reproducible

TOOLS = [
    {"type": "function", "function": {"name": "flights.search", "description": "Search direct flights between two airports on a date.", "parameters": {
        "type": "object", "properties": {"origin": {"type": "string", "description": "IATA code"}, "destination": {"type": "string", "description": "IATA code"},
                                         "date": {"type": "string", "description": "YYYY-MM-DD"}, "max_price_usd": {"type": "number"}}, "required": ["origin", "destination", "date"]}}},
    {"type": "function", "function": {"name": "weather.forecast", "description": "Daily forecast for a city.", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "start": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "start", "days"]}}},
    {"type": "function", "function": {"name": "calendar.create_event", "description": "Create a calendar event.", "parameters": {
        "type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}, "notes": {"type": "string"},
                                         "attendees": {"type": "array", "items": {"type": "string"}}}, "required": ["title", "start", "end"]}}},
]


def messages(card, code):
    """name -> (messages, reasoning strength, tools). card: the model card, code: the official modeling file, both cut to the wanted length by the caller"""
    u = lambda t: {"role": "user", "content": t}
    return {
        "chat": ([u("My flight was cancelled and I have about seven hours in Lisbon, starting from the airport at 9 in the morning, with one small backpack. I like old neighbourhoods, "
                    "good coffee and views, and I do not want to rush. What would you do with the day?")], "low", None),
        "code": ([u("Write a Python function `parse_duration(text)` that parses ISO 8601 durations such as `P3DT4H30M`, `PT0.5S` and `-P2W` into a `datetime.timedelta`. Reject years and months "
                    "with a clear error, and malformed strings too. Then write pytest tests for the normal cases and the errors.")], "low", None),
        "json": ([{"role": "system", "content": "You turn messages into JSON. Answer with one JSON object and nothing else."},
                  u("Make an order record from this e-mail. Fields: customer {name, company, email, phone}, ship_to {street, city, postal_code, country}, lines [{sku, description, quantity, "
                    "unit_price, currency, line_total}], subtotal, discount_percent, total, requested_delivery, notes [strings].\n\n"
                    "Hi, Marta Oliveira from Nordlicht Instrumente here (marta.oliveira@nordlicht.example, +49 30 5550 0142). We need 12 of the PT-100 probes with the 3 m cable, art. no. NL-4410-3, at 48.50 EUR, "
                    "4 of the DIN rail transmitters NL-7002 for 129 EUR each and 25 of the M12 connectors (NL-0312), 6.20 EUR apiece. As agreed with Jonas you give us 7.5 % on everything. Please send it "
                    "to our workshop, not the office: Hafenstrasse 18, 18055 Rostock, Germany, and it should arrive by 15 January 2027. The gate closes at 15:00, and the driver should call Pavel, "
                    "extension 17, before arriving. One of the last probes had a bent tip, so please pack them separately. Thanks!")], "low", None),
        "math": ([u("A cylindrical tank with radius 1.5 m and height 4 m is full of water. A round hole of 2 cm diameter is opened at the bottom. With Torricelli's law and a discharge coefficient of 0.6, "
                    "how long does it take until the tank is half empty, and how long until it is empty? Derive the formula, then put the numbers in.")], "medium", None),
        "tool": ([u("I need to be in Zurich for a workshop on 14 and 15 January 2027, coming from Chicago (ORD). Find flights that arrive on the 13th at the latest and cost less than 900 dollars, "
                    "check what the weather will be like there from the 13th for three days, and then put the workshop into my calendar, 9:00 to 17:00 on both days, and invite dana@example.com.")], "medium", TOOLS),
        "chinese": ([u("请用通俗的语言解释一下，为什么晶圆级芯片要把内存放在每个计算核心旁边，而不是像显卡那样用外部的高带宽内存？请比较两种做法的优点和缺点，并举一个生活中的类比。")], "low", None),
        "doc2k": ([u("Here is part of a model card.\n\n<document>\n" + card + "\n</document>\n\nSummarise for an engineer who has to decide whether to run this model on a workstation with a 32 GB GPU: which "
                     "variant to take, what speed to expect, what the drafter does and which settings to use. Then list what the document does not tell.")], "low", None),
        "doc8k": ([u("Read this PyTorch code.\n\n```python\n" + code + "\n```\n\nDescribe what one decoder layer of the text model computes, step by step, with the formulas and the sizes as symbols. Point out "
                     "everything that differs from a standard Llama layer, and quote the line of code for each difference.")], "medium", None),
    }


def make_prompts(bf16, out):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer.from_file(str(bf16 / "tokenizer.json"))
    template, special = (bf16 / "chat_template.jinja").read_text(), json.loads((bf16 / "tokenizer_config.json").read_text())
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=special["bos_token"], eos_token=special["eos_token"])
    fast.chat_template = template
    ids = lambda t: tok.encode(t, add_special_tokens=False).ids
    cut = lambda t, n: tok.decode(ids(t)[:n], skip_special_tokens=False)
    card, code = (bf16 / "README.md").read_text(), (HERE / "official" / "modeling_muse_glimmer.py").read_text()
    card, code = card[card.index("# Muse Glimmer Model Card"):], code[code.index("from collections.abc"):]
    res = {}
    for name, (msgs, strength, tools) in messages(cut(card, 2350), cut(code, 7800)).items():
        kw = dict(add_generation_prompt=True, tools=tools, reasoning_strength=strength, current_date=DATE)
        text = fast.apply_chat_template(msgs, tokenize=False, **kw)
        assert text.startswith(special["bos_token"]) and text.endswith("<|start|>assistant")
        i = ids(text)
        assert i == list(fast.apply_chat_template(msgs, tokenize=True, return_dict=False, **kw)), name
        assert tok.decode(i, skip_special_tokens=False) == text, name
        res[name] = dict(reasoning=strength, text=text, ids=i)
        print(f"{name:8s} {len(i):5d} tokens, reasoning {strength}; ends {tok.decode(i[-6:], skip_special_tokens=False)!r}")
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=0))


def run(a):
    from models.muse.ref.dflash import config as drafter_config
    from models.muse.ref.model import GGUFWeights, Model, cap, top
    m, layers = Model(GGUFWeights(a.gguf)), drafter_config().target_layer_ids
    eos = json.loads((HERE / "official" / "generation_config.json").read_text())["eos_token_id"]
    prompts = json.loads(Path(a.prompts).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for name in a.only.split(",") if a.only else prompts:
        p = prompts[name]["ids"]
        t = time.time()
        s = m.new(len(p) + a.new)
        o = m.forward([(s, p)], features=layers, chunk=a.chunk)
        runs.append(dict(name=name, s=s, prompt=p, gen=[], z=[o.logits[0]], f=np.empty((len(p) + a.new, len(layers), o.features.shape[2]), np.float32), done=False, ids=[], val=[]))
        runs[-1]["f"][:len(p)] = o.features
        print(f"{name}: prompt of {len(p)} in {time.time() - t:.0f} s", flush=True)

    def save(r):
        ids, val = np.array(r["ids"]), np.array(r["val"], np.float32)
        z = cap(val, m.c.final_logit_softcapping)
        np.savez(out / f"{r['name']}.npz", prompt=np.array(r["prompt"]), generated=np.array(r["gen"]), top_ids=ids, top_values=val, margin=z[:, 0] - z[:, 1], finished=r["done"])
        np.save(out / f"{r['name']}.features.npy", r["f"][:r["s"].n])

    t, n = time.time(), 0
    while live := [r for r in runs if not r["done"]]:
        for r in live:
            i, v = top(r["z"][-1][None])
            r["ids"].append(i[0]); r["val"].append(v[0]); r["gen"].append(int(i[0, 0]))
            r["z"] = []
            if r["gen"][-1] in eos or len(r["gen"]) == a.new:
                r["done"] = True
                save(r)
                print(f"{r['name']}: {len(r['gen'])} tokens, end token {r['gen'][-1] in eos}, {time.time() - t:.0f} s", flush=True)
        live = [r for r in live if not r["done"]]
        if not live: break
        o = m.forward([(r["s"], r["gen"][-1:]) for r in live], features=layers)
        for j, r in enumerate(live):
            r["z"] = [o.logits[j]]
            r["f"][r["s"].n - 1] = o.features[j]
        n += 1
        if n % 50 == 0:
            for r in live: save(r)
            print(f"step {n}: {len(live)} texts, {(time.time() - t) / n:.2f} s a step", flush=True)


def show(bf16, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(bf16 / "tokenizer.json"))
    for f in sorted(Path(out).glob("*.npz")):
        z = np.load(f)
        m = z["margin"]
        print(f"==== {f.stem}: prompt {len(z['prompt'])}, generated {len(z['generated'])}, finished {bool(z['finished'])}, margins below 0.1: {(m < 0.1).sum()}, below 0.5: {(m < 0.5).sum()}")
        print(tok.decode(z["generated"].tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    if sys.argv[1] == "prompts": make_prompts(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "show": show(Path(sys.argv[2]), sys.argv[3])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("what")
        ap.add_argument("gguf")
        ap.add_argument("prompts")
        ap.add_argument("out")
        ap.add_argument("--only")
        ap.add_argument("--new", type=int, default=512)
        ap.add_argument("--chunk", type=int, default=512)
        run(ap.parse_args())
