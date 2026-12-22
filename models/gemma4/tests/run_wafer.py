#!/usr/bin/env python3
"""The whole model on the CS-3 with the closed token loop: prompts in, tokens and speed out (framework/tools/alcf_job.py adds --mode hw --artifact).

    --dir hw/gemma4 --data DIR --model M --q4 Q --prompts DIR --max-new 400 --guesses 0,12 --out tokens.json [--probe hidden.npz]

DIR of --data: tools/pack_wafer.py. --prompts: directories of json files with `prompt` (token ids). Every prompt is a conversation of its own. --guesses: every prompt is run once per value.
--probe FILE: the hidden vectors of all regions at the last position of a prompt, for tests/score_probe.py (where do the layers leave the exact model?): of the first prompt, and of the beginnings of
a long one (--cuts TEXT:LENGTHS; --slow: these lengths once more, token by token, so that only one position is under way at a time).
--chat: a conversation of several turns through the service's session (serve/main.py): the wafer keeps it between the turns, and goes back over thoughts that are not part of the history. Every turn
is written like a prompt of its own, so the gate sees whether the wafer's memory was that of the whole prompt.
tests/gate.py compares the tokens with the exact model's.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.config import G                                     # noqa: E402
from models.gemma4.host.device import log                              # noqa: E402
from models.gemma4.host.engine import CLOCK, Engine, open_wafer        # noqa: E402

p = argparse.ArgumentParser()
for k in ("dir", "data", "model", "q4", "prompts", "out"): p.add_argument("--" + k, required=True)
p.add_argument("--max-new", type=int, default=400); p.add_argument("--guesses", default="0"); p.add_argument("--texts", type=int, default=99); p.add_argument("--probe")
p.add_argument("--cuts", default="long_8000:200,500,1000,1030,1070,1500,2500,4000,4200,6000,8000"); p.add_argument("--slow", default="1500")
p.add_argument("--chat", action="store_true"); p.add_argument("--pylib", help="a directory with jinja2, if Python has none (--chat)")
p.add_argument("--mode", default="hw"); p.add_argument("--artifact"); p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
texts = {f.stem: json.loads(f.read_text())["prompt"] for q in a.prompts.split(",") for f in sorted(Path(q).glob("*.json"), key=lambda f: f.stat().st_size)[:a.texts]}
res = []
w = open_wafer(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.dir, a.data, a.model, a.q4, a.mode, a.threads, log)
try:
    e = Engine(w)
    if a.probe:                                                        # the first prompt alone, one result; the same comes again below
        got, e.most = {}, 0                                            # no guesses: the regions would hold a guess's vector when they are read

        def look(name, prompt, slow=False):
            e.new_conversation()
            if slow:
                for t in prompt[:-1]: e.feed([t])
            tok, _, _ = e.turn(prompt[-1:] if slow else prompt, 1, G.eos)
            got[f"{name}:{len(prompt)}{':slow' if slow else ''}"] = dict(hidden=w.hidden(), prompt=np.array(prompt), token=tok[0])
            log(f"{name}, {len(prompt)} tokens{', one by one' if slow else ''}: first token {tok}, hidden vectors read")
            np.savez(a.probe, **{f"{k}/{f}": v for k, d in got.items() for f, v in d.items()})
        look(*next(iter(texts.items())))
        text, cuts = a.cuts.split(":")
        for n in [int(v) for v in cuts.split(",")] if text in texts else []: look(text, texts[text][:n])
        for n in [int(v) for v in a.slow.split(",") if v] if text in texts else []: look(text, texts[text][:n], True)
    for name, prompt in texts.items():
        for g in [int(v) for v in a.guesses.split(",")]:
            e.new_conversation(); e.most = g
            t0 = time.time()
            toks, tsc, first = e.turn(prompt, a.max_new, G.eos)
            dt = np.diff(tsc) & 0xFFFFFFFF
            r = dict(text=name, guesses=g, prompt=len(prompt), tokens=toks, seconds=time.time() - t0, prompt_tokens_per_s=CLOCK * len(prompt) / first, cycles_per_token=float(dt.mean()) if len(dt) else 0.0,
                     cycles_median=float(np.median(dt)) if len(dt) else 0.0, guesses_fed=e.guesses[0], guesses_right=e.guesses[1])
            r["tokens_per_s"] = CLOCK / r["cycles_per_token"] if len(dt) else 0.0
            res.append(r)
            log(json.dumps({k: v for k, v in r.items() if k != "tokens"}))
            log(f"vocabulary {w.strip.vocabulary_cycles()}")
            if len(prompt) > 2000 or g == 0: log(f"cycles per region, last position {w.stage_cycles()}")
            Path(a.out).write_text(json.dumps(dict(runs=[{**q, "prompt_ids": texts[q["text"]]} for q in res])) + "\n")
    if a.chat:
        if a.pylib: sys.path.insert(0, a.pylib)
        from models.gemma4.serve.chat import Chat
        from models.gemma4.serve.main import TailSession
        ch = Chat(a.model); e.most = max(int(v) for v in a.guesses.split(","))
        ses, msgs = TailSession(e, G.eos, CLOCK, ch.tail), [dict(role="system", content="You are a precise assistant.")]
        ses.reset()
        for k, (text, think) in enumerate((("Name three rivers in Europe and where each one ends.", "none"), ("Which of them is the longest? Compare their lengths.", "high"),
                                           ("Write a Python dictionary with the three names and lengths in km.", "none"), ("Now sort it by length, longest first, in one line of code.", "high"),
                                           ("What was the first question I asked you?", "none"))):
            msgs.append(dict(role="user", content=text))
            ids, rep = ch.prompt(msgs, None, think), ch.reply()
            info = ses.generate(ids, 700, rep.push)
            msgs.append(dict(role="assistant", content=rep.text("final")))
            r = dict(text=f"chat_turn{k}", guesses=e.most, prompt=len(ids), tokens=info.tokens, cached=info.cached, finish=info.finish, thoughts=len(rep.text("analysis")), answer=rep.text("final")[:300],
                     tokens_per_s=info.decode_tok_s, prefill_s=info.prefill_s, guesses_fed=info.guesses[0], guesses_right=info.guesses[1])
            res.append(r); texts[r["text"]] = ids
            log(json.dumps({k: v for k, v in r.items() if k != "tokens"}, ensure_ascii=False))
            Path(a.out).write_text(json.dumps(dict(runs=[{**q, "prompt_ids": texts[q["text"]]} for q in res])) + "\n")
finally:
    w.dev.stop()
print(json.dumps([{k: v for k, v in r.items() if k not in ("tokens", "seconds")} for r in res]))
