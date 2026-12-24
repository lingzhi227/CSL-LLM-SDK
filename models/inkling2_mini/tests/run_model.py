#!/usr/bin/env python
"""The whole model on the CS-3 (gen/wafer.py --strip): prompts in, greedy tokens out; speeds. tests/gate.py then judges the tokens.  (framework/tools/alcf_job.py adds --mode hw --artifact)

    ... --test "models/inkling2_mini/tests/run_model.py --dir hw/inkling2_mini --packed PACKED --model MODEL --texts DIR --new 256 --guesses 0,7 --out tokens.json"

--texts: directories (a comma between them) of {prompt: ids, ..} files (experiments/E1-numerics/make_transcripts.py, tests/make_prompts.py: with code words to find again); and --lengths N,.. of --long FILE.json's text as prompts of these many tokens. --new: tokens per answer.
--guesses: each prompt is answered once per number (0: plain). A plain answer and one with guesses must be the same.
--recorded: the files of --texts hold a run's answers (tests/texts, tests/long: `generated` and `logits`); every answer must be the recorded one, bit for bit.
--waves N,..: and once more, plain, for every N: the prompt fed in waves of N positions instead of --wave. All answers to a prompt must have the same tokens and logits, bit for bit.
--talks: a --record file of the chat service (.jsonl, one request per line). Its requests are fed in their order as the service does it, so follow-ups go back to the wafer's snapshot (docs/pool.md, the way back), and then
each one again as a new conversation: the same tokens and logits, bit for bit. --far N: one more talk, the longest text of --texts with an answer of N tokens that does not stop, then a follow-up that drops it.
The answers go to the output file as well (names talk/..), with the logits of every token and of its runner-up.
--images: directory of the pictures that image tokens in the texts mean (images.Files, tests/bench_images.py): files named by the picture's number. If the program has the image encoder it makes their vectors; for pictures that are too large for it
(or without it) --encoder is the command that makes them, or they lie beside the files as NUMBER.npy; --stored: those files' vectors for all pictures. The rows of the output then have the parts of the time to the first token (ttft_ms): tiles from the
picture's file, pixels to the wafer, encoder, results (vectors to the host), vectors (into the slots), prompt (reading it and the first token; the wafer's clock).
--unwaited N: a trial, not a test: texts with 800 image tokens and more are answered N more times without the wait for the vectors to land (Strip.landed); how many answers change is reported, and is no fault.
"""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.device import Device, log                                       # noqa: E402
from framework.serve.session import Session                                   # noqa: E402
from models.inkling2_mini.gen.wafer import plan_from_json                     # noqa: E402
from models.inkling2_mini.host import engine                                  # noqa: E402
from models.inkling2_mini.host.wafer import WaferOnDevice                     # noqa: E402
from models.inkling2_mini.encoder import OnWafer                              # noqa: E402
from models.inkling2_mini.images import FIRST, Files, Worker                  # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint                    # noqa: E402
from models.inkling2_mini.serve.chat import Chat                              # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--packed", required=True); p.add_argument("--model", required=True); p.add_argument("--texts", default=""); p.add_argument("--long", default=""); p.add_argument("--lengths", default="")
p.add_argument("--new", type=int, default=256); p.add_argument("--guesses", default="0,7"); p.add_argument("--wave", type=int, default=6); p.add_argument("--waves", default=""); p.add_argument("--only", default=""); p.add_argument("--out", default="tokens.json")
p.add_argument("--recorded", action="store_true"); p.add_argument("--talks", default=""); p.add_argument("--far", type=int, default=0); p.add_argument("--images", default=""); p.add_argument("--encoder", default=""); p.add_argument("--stored", action="store_true"); p.add_argument("--unwaited", type=int, default=0)
p.add_argument("--mode", default="hw"); p.add_argument("--artifact"); p.add_argument("--limit", type=float, default=600)
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
ck = Checkpoint(a.model)
texts = {f.stem: json.loads(f.read_text()) for d in a.texts.split(",") if d for f in sorted(Path(d).glob("*.json")) if a.only in f.stem}
prompts = dict(sorted(((k, t["prompt"]) for k, t in texts.items()), key=lambda q: len(q[1])))
chat = Chat(a.model)
if a.long:
    d = json.loads(Path(a.long).read_text())
    ids = d["prompt"] + d.get("generated", [])
    prompts |= {f"long{n}": ids[:n] for n in (int(v) for v in a.lengths.split(","))}
eos = json.loads((Path(a.model) / "generation_config.json").read_text())["eos_token_id"]
stops = tuple(eos) if isinstance(eos, list) else (eos,)
other = Worker(shlex.split(a.encoder)) if a.encoder else lambda data: None
on = OnWafer(other) if w.encoder and not a.stored else None
vector = Files(Path(a.images), on or other, ready=not on).vector
talks = {}
if a.talks: talks["service"] = ([json.loads(x)["prompt"] for x in Path(a.talks).read_text().splitlines() if x.strip()], stops[:4], a.new)
if a.far:
    ids = max(prompts.values(), key=len)
    talks["far"] = ([ids, ids + ids[-40:]], (), a.far)


def apart(x, y):
    """the first token whose logits differ in two answers (0, 0: the log ran over before the host read it, only the token is known)"""
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v and [0.0, 0.0] not in (u, v)), None)


def talk(name, requests, ends, new):
    """rows of the requests' answers on the way back, compared with new conversations"""
    ses, got, new_rows = Session(engine.Engine(s, 1 << 18, wave=a.wave, guesses=7, vector=vector), ends, engine.CLOCK), [], []
    for ids in requests:
        had = len(ses.resident)
        r = ses.generate(ids, new)
        got.append((r, had, ses.e.logits))
    for i, (ids, (r, had, logits)) in enumerate(zip(requests, got)):
        ses.reset()
        q = ses.generate(ids, new)
        lost = [0.0, 0.0]                                              # (the log ran over before the host read it: only the token is known)
        first = next((k for k, (x, y, u, v) in enumerate(zip(r.tokens, q.tokens, logits, ses.e.logits)) if x != y or (u != v and lost not in (u, v))), None)
        if first is None and len(r.tokens) != len(q.tokens): first = min(len(r.tokens), len(q.tokens))
        same = first is None
        new_rows.append(dict(talk=name, request=i, prompt=len(ids), on_the_wafer=r.cached, dropped=max(0, had - r.cached) if r.cached else 0, tokens=len(r.tokens), same_as_new_conversation=same, first_difference=None if same else first))
        out[f"talk/{name}/{i}"] = dict(prompt=ids, generated=r.tokens, logits=logits)
        log(json.dumps(new_rows[-1]))
    return new_rows


dev, out, rows = Device(a.artifact, a.mode), {}, []
try:
    wf, s = WaferOnDevice(dev, w), engine.Strip(dev, w.vocab)
    wf.load(a.packed, ck)
    engine.Tables(ck).load_to(s)
    wf.start()
    if on: on.region = wf.encoder
    log("loaded")
    for name, ids in prompts.items():
        large = sum(x >= FIRST for x in ids) >= 800
        for g, wave, landed in [(int(v), a.wave, True) for v in a.guesses.split(",")] + [(0, int(v), True) for v in a.waves.split(",") if v] + [(0, a.wave, False)] * (a.unwaited * large):
            s.landed = landed
            e = engine.Engine(s, 1 << 18, wave=wave, guesses=g, vector=vector)
            if on: on.seconds = {}
            t = time.time()
            tokens, tsc, first = e.turn(ids, a.new, stops[:4])
            d = np.diff(tsc) & 0xFFFFFFFF
            speed = engine.CLOCK * len(d) / max(1, int(d.sum()))
            r = dict(text=name, prompt=len(ids), tokens=len(tokens), guesses=g, wave=wave, fed=e.guesses[0], right=e.guesses[1], prompt_tokens_per_s=round(engine.CLOCK * len(ids) / max(1, first)), tokens_per_s=round(speed, 1), seconds=round(time.time() - t, 2))
            if not landed: r["unwaited"] = True
            if n := sum(x >= FIRST for x in ids):
                r["image_tokens"], ms = n, dict(vectors=e.upload_s, prompt=first / engine.CLOCK)
                if on and on.seconds: r["encoder_cycles"] = on.seconds.pop("cycles"); ms = on.seconds | ms          # (made in this turn: one picture per text)
                r["ttft_ms"] = {k: round(1e3 * v, 2) for k, v in ms.items()}
            if name in out and out[name]["generated"] != tokens: r["differs_from_plain_at"] = next((i for i, (x, y) in enumerate(zip(tokens, out[name]["generated"])) if x != y), min(len(tokens), len(out[name]["generated"])))
            if name in out and (k := apart(out[name]["logits"], e.logits)) is not None: r["logits_differ_from"] = k; r.setdefault("differs_from_plain_at", k)          # (from the first token on: the prompt was read differently)
            if "differs_from_plain_at" in r: out[f"{name}/pass{sum(x['text'] == name for x in rows)}"] = dict(prompt=ids, generated=tokens, logits=e.logits)          # (for the gate)
            if a.recorded and texts.get(name, {}).get("generated"):
                t = texts[name]
                r["as_recorded"] = tokens == t["generated"] and ("logits" not in t or apart(t["logits"], e.logits) is None)
            if name not in out:
                reply = chat.reply(); reply.push(tokens)
                answer = reply.text("final")
                words = texts.get(name, {}).get("words", {})
                if words: r["words_found"] = f"{sum(x in answer for x in words.values())} of {len(words)}"
                log(f"{name}: {answer[:700]!r}")
            out.setdefault(name, dict(prompt=ids, generated=tokens, logits=e.logits))
            rows.append(r); log(json.dumps(r))
            if g == 0 and len(rows) == 1: log(f"cycles of the blocks of the last visits, per region (the loop's: last pass): {wf.visit_times()}")
            Path(a.out).write_text(json.dumps(out) + "\n")
    for name, t in talks.items():
        rows += talk(name, *t)
        Path(a.out).write_text(json.dumps(out) + "\n")
finally: dev.stop()
Path(a.out).with_suffix(".speeds.json").write_text(json.dumps(rows, indent=1) + "\n")
print(json.dumps(rows))
trial = [r for r in rows if r.get("unwaited")]
if trial: print(f"without the wait: {sum('differs_from_plain_at' in r for r in trial)} of {len(trial)} answers changed")
wrong = [r for r in rows if not r.get("unwaited") and (not r.get("same_as_new_conversation", True) or not r.get("as_recorded", True) or "differs_from_plain_at" in r)]
print("OK" if not wrong else f"WRONG: {json.dumps(wrong)}")
sys.exit(bool(wrong))
