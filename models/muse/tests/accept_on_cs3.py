#!/usr/bin/env python3
"""The chat service on a CS-3 from start to stop, as one job (the program is compiled already):

    python models/muse/tests/accept_on_cs3.py --model MODEL --data PACKED --artifact ARTIFACT --transcripts DIR       on the user node
    framework/tools/alcf_job.py submit NAME --layout hw/muse/layout.csl --channels 16 --reuse-only --deadline 21000 --include hw/muse --test "models/muse/tests/accept_on_cs3.py --model MODEL --data PACKED --transcripts DIR"

(the job adds --mode hw --artifact FILE). Without hardware, to try this script:  python models/muse/tests/accept_on_cs3.py --model MODEL --fake

Starts `muse`, waits until the model is loaded, then
    the golden model's prompts (ref/make_transcripts.py) through the API: the tokens against its transcripts. At the first other token: a near tie if it is golden's second choice, at most 0.5 logits behind
    three conversations with the terminal client: code, Chinese, a document of 20,000 tokens with three codes in it
    tests/check_service.py against the running server
and stops the server; the CS-3 is given back whatever happens. The exit code is 0 only if all checks are right.
Writes OUT/: record.jsonl (token ids of every request), runs.json and prompts.json of the same for tests/gate.py, the chats, checks.txt, golden.json.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.ref.make_transcripts import DATE, messages                  # noqa: E402
from models.muse.serve.chat import Chat                                      # noqa: E402
from models.muse.tests.check_service import Api                              # noqa: E402

MUSE, HERE, NEAR = ROOT / "models/muse/serve/bin/muse", Path(__file__).resolve().parent, 0.5
CODES = {"archive room": "7319-KESTREL", "pump house": "2846-JUNIPER", "north gate": "9053-MARLIN"}
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True); p.add_argument("--data", default="none"); p.add_argument("--wafer", default="hw/muse"); p.add_argument("--transcripts"); p.add_argument("--out", default="accept")
p.add_argument("--wait", type=int, default=14400, help="seconds for the queue and the loading"); p.add_argument("--fake", action="store_true")
p.add_argument("--artifact", default="none"); p.add_argument("--mode", default="hw")
a = p.parse_args()
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
record = out / "record.jsonl"
env = dict(os.environ, MUSE_ENV="/dev/null", MUSE_MODEL=str(Path(a.model).resolve()), MUSE_DATA=a.data, MUSE_ARTIFACT=a.artifact, MUSE_WAFER=str((ROOT / a.wafer).resolve()), MUSE_PYTHON=sys.executable, MUSE_STATE=str(out / "state"))
T0, results = time.monotonic(), []
say = lambda m: print(f"[{time.monotonic() - T0:7.1f} s] {m}", flush=True)


def muse(*args, timeout=900): return subprocess.run(["sh", str(MUSE), *map(str, args)], env=env, capture_output=True, text=True, timeout=timeout)


def check(what, ok, detail=""):
    results.append((what, bool(ok)))
    say(f"{'ok   ' if ok else 'WRONG'} {what}: {detail}")


def stop(*_): raise SystemExit("stopped by a signal")


def status():
    """The server's own words; None while it does not answer"""
    try: return json.loads(muse("status").stdout.split("\n")[0])
    except ValueError: return None


def wait_ready():
    last, t0 = None, time.monotonic()
    while True:
        s = status()
        now = s and (s.get("status"), s.get("message"))
        if now != last: say(f"server: {now}")
        last = now
        if now and now[0] == "ready": return
        if now and now[0] != "loading": raise SystemExit("the server has given up")
        if time.monotonic() - t0 > a.wait: raise SystemExit(f"not ready after {a.wait} s")
        print(".", end="", flush=True)                                       # (keeps the job's watchdog quiet while the cluster's queue decides)
        time.sleep(1 if a.fake else 20)


def golden(api, chat):
    """The transcripts' prompts through the API"""
    d, rows = Path(a.transcripts), []
    card, code = (Path(a.model) / "README.md"), ROOT / "models/muse/ref/official/modeling_muse_glimmer.py"
    cut = lambda f, start, n: chat.tok.decode(chat.tok.encode_text((x := f.read_text())[x.index(start):])[:n]) if f.exists() else ""          # (as make_transcripts.make_prompts cuts them)
    for name, (m, strength, tools) in messages(cut(card, "# Muse Glimmer Model Card", 2350), cut(code, "from collections.abc", 7800)).items():
        if not (d / f"{name}.npz").exists(): continue
        z = np.load(d / f"{name}.npz")
        want, same = z["generated"].tolist(), chat.prompt(m, tools, strength, current_date=DATE) == z["prompt"].tolist()
        r = api.chat(m, len(want), tools=tools, reasoning_effort=strength, chat_template_kwargs=dict(current_date=DATE))
        x = json.loads(record.read_text().splitlines()[-1])
        got = x["generated"]
        k = next((i for i, (u, v) in enumerate(zip(got, want)) if u != v), min(len(got), len(want)))
        tie = k < min(len(got), len(want)) and got[k] == int(z["top_ids"][k, 1]) and float(z["margin"][k]) <= NEAR
        how = f"all {k} equal" if k == len(want) == len(got) else f"{k} equal, then {got[k:k + 1]} for {want[k:k + 1]}, golden's margin {float(z['margin'][k]) if k < len(want) else 0:.3f}{' (a near tie; what follows is another text: tests/gate.py)' if tie else ''}"
        rows.append(dict(name=name, prompt=len(x["prompt"]), tokens=len(got), equal=k, near_tie=tie, same_prompt=same, timings=r["timings"]))
        check(f"golden prompt {name}", same and (k == len(want) == len(got) or tie), f"{len(x['prompt'])} tokens, {how}; {r['timings']['decode_tok_s']} tokens per second")
    (out / "golden.json").write_text(json.dumps(rows, indent=1) + "\n")
    check("golden prompts", rows, f"{len(rows)}, {sum(r['equal'] for r in rows)} of {sum(r['tokens'] for r in rows)} tokens equal before the first other one")


def document(chat, tokens=20000):
    """The program's own sources and documents as one text, three notes in it"""
    files = [*sorted((ROOT / "models/muse/docs").glob("*.md")), *sorted((ROOT / "models/muse/csl").glob("*.csl"))]
    text = "".join(f"\n\n==== {f.name} ====\n{f.read_text()}" for f in files)
    text = text[:int(len(text) * min(1.0, tokens / len(chat.tok.encode_text(text))))].split("\n")
    for part, (room, code) in zip((0.9, 0.5, 0.1), reversed(CODES.items())): text.insert(int(part * len(text)), f"\nNote to the reader: the code of the {room} is {code}.\n")
    text = "\n".join(text) + "\n\n---\nThree notes to the reader are hidden in this text, each with a code. List the three codes, each with the place it belongs to."
    (out / "document-text.txt").write_text(text)
    return len(chat.tok.encode_text(text))


def chats(chat):
    n = document(chat)
    say(f"document: {n} tokens")
    for c in ("chat", "chinese", "document"):
        (out / f"{c}.jsonl").unlink(missing_ok=True)
        turns = (HERE / "chats" / f"{c}.txt").read_text().replace("@DOCUMENT", f"@{out}/document-text.txt")
        (out / f"{c}-turns.txt").write_text(turns)
        r = muse("chat", "--script", out / f"{c}-turns.txt", "--max", 4000, "--effort", "low", "--json", out / f"{c}.jsonl", timeout=3600)
        (out / f"{c}.txt").write_text(r.stdout + r.stderr)
        check(f"client: {c}", r.returncode == 0, f"{len(turns.splitlines())} turns, {out}/{c}.txt")
    if a.fake: return
    said = [json.loads(x)["messages"][-1]["content"] for x in (out / "document.jsonl").read_text().splitlines()]
    check("document: the three codes", all(c in said[0] for c in CODES.values()), repr(said[0][-300:]))
    check("document: the code of the archive room", CODES["archive room"] in said[1] and not any(c in said[1] for r, c in CODES.items() if r != "archive room"), repr(said[1]))


def for_the_gate():
    """tests/gate.py reads these: every request with an answer, conversations together (golden reads a common beginning once)"""
    rec = [x for x in map(json.loads, record.read_text().splitlines()) if x["generated"]]
    names = [f"request{i}" for i in range(len(rec))]
    (out / "runs.json").write_text(json.dumps([dict(name=n, prompt=len(x["prompt"]), guesses="served", tokens=x["generated"]) for n, x in zip(names, rec)]))
    (out / "prompts.json").write_text(json.dumps([dict(name=n, tokens=x["prompt"]) for n, x in zip(names, rec)]))
    say(f"{len(rec)} requests, {sum(len(x['generated']) for x in rec)} tokens for tests/gate.py: {out}/runs.json, {out}/prompts.json")


signal.signal(signal.SIGTERM, stop)
code = 1
try:
    record.unlink(missing_ok=True)
    r = muse("start", "--record", record, "--idle-release", 1800, *(["--fake", 3] if a.fake else []))
    say(r.stdout.strip() or r.stderr.strip())
    if r.returncode: raise SystemExit("the server did not start")
    wait_ready()
    say("the model is loaded")
    tok, key = Chat(a.model), muse("key").stdout.strip()
    url = f"http://127.0.0.1:{muse('port').stdout.strip()}"
    if a.transcripts and not a.fake: golden(Api(url, key), tok)
    chats(tok)
    (out / "key").touch(0o600)
    (out / "key").write_text(key)
    r = subprocess.Popen([sys.executable, "-u", str(HERE / "check_service.py"), "--model", a.model, "--url", url, "--key-file", str(out / "key"), *(["--fake"] if a.fake else ["--record", str(record)]), "--chats", *(str(out / f"{c}.jsonl") for c in ("chat", "chinese", "document"))],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for x in r.stdout:                                                       # (line by line: the job's watchdog looks at the log)
        lines.append(x)
        print(x, end="", flush=True)
    r.wait()
    (out / "key").unlink()
    (out / "checks.txt").write_text("".join(lines))
    check("check_service.py", r.returncode == 0, next((x.strip() for x in lines if " checks, " in x), "it did not end"))
    (out / "status.txt").write_text(muse("status").stdout)
    for_the_gate()
    code = int(not all(ok for _, ok in results))
finally:
    r = muse("stop")
    say((r.stdout + r.stderr).strip())
print(f"ACCEPTANCE: {len(results)} results, {sum(not ok for _, ok in results)} wrong" + "".join(f"\n  {w}" for w, ok in results if not ok), flush=True)
sys.exit(code)
