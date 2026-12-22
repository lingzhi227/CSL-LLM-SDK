#!/usr/bin/env python3
"""Qwen4-35B-A3B on one CS-3 behind an OpenAI-compatible API (framework/serve/server.py).

    python models/qwen4/serve/main.py --model MODEL --artifact ARTIFACT --packed DIR --table DIR --vocab DIR --port
      8000 --key-file KEY
    python models/qwen4/serve/main.py --model MODEL --stub DIR       # no hardware: replays recorded replies (*.json
      with "generated", or run results), to try API and clients

MODEL: the checkpoint's directory; only tokenizer-compat/tokenizer.json is read. The other directories as for
  tests/run_wafer.py.
--effort: the reasoning effort of requests that name none (xhigh, high, low, off; "high" as in the checkpoint). A
request names it with reasoning_effort (OpenAI's values too: none and minimal are off, medium is this default) or
with chat_template_kwargs.enable_thinking; chat_template_kwargs.preserve_thinking false drops earlier turns'
reasoning.

One conversation stays on the wafer. A request continues it when its prompt starts with the tokens the wafer holds;
otherwise the wafer starts again at position 0 and reads the whole prompt (the engine has no checkpoint,
host/service.py), at 17,000 to 19,000 tokens a second. Where the history is the text the
wafer holds but encodes to other tokens (the model does not always write the canonical BPE), the wafer's tokens stay
(Chat.own_tokens; --canonical: not). A turn of the history is that text only if the client returns the reasoning
(field `reasoning` or `reasoning_content`) with the answer: the format keeps both (models/qwen4/serve/chat.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.serve.server import ApiError, Job, Service, Session, log, serve     # noqa: E402
from models.qwen4.serve.chat import Chat                                        # noqa: E402

CLOCK = 749e6
NAME = "qwen4-35b-a3b"
STOPS = (248046, 248044)  # <|im_end|>, <|endoftext|> (gen/strip.STOPS)
POSITIONS = 212 * 129 * 4                                                        # host/service.Engine.max_positions


class Qwen4Service(Service):
    """Service with Qwen4's messages: they reach chat.prompt as the client sent them (framework's clean() would drop the
    reasoning, the calls' ids and tool_call_id), with chat_template_kwargs; the reply's parser knows the prompt's end
    and the tools. own: keep the wafer's tokens of a history that is the same text (Chat.own_tokens)."""

    def __init__(self, chat, name, own=True, **kw):
        super().__init__(chat, name, **kw)
        self.own = own

    def job(self, body) -> Job:
        self.check_ready()
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ApiError(400, "messages must be a non-empty list")
        n = body.get("max_completion_tokens") or body.get("max_tokens") or self.default_max
        if not isinstance(n, int) or n < 1:
            raise ApiError(400, "max_tokens must be a positive integer")
        kw = body.get("chat_template_kwargs") or {}
        try:
            ids = self.chat.prompt(msgs, body.get("tools"), body.get("reasoning_effort") or kw.get("reasoning_effort"),
                kw.get("enable_thinking"), kw.get("preserve_thinking", True))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ApiError(400, f"cannot render the messages: {e}") from e
        if len(ids) >= self.session.e.max_positions:
            raise ApiError(400, f"the prompt has {len(ids)} tokens, the wafer holds {self.session.e.max_positions}",
                "context_length_exceeded")
        j = Job("chat", ids, n, self.chat.reply(ids, body.get("tools")))
        self.jobs.put(j)
        return j

    def run(self, job: Job):
        """on the device's thread: where the history is the text the wafer holds, its own tokens stay (Chat.own_tokens;
        the record has the ids the wafer was given)"""
        if job.kind == "chat" and self.own and self.session.clean:
            job.ids = self.chat.own_tokens(self.session.resident, job.ids)
        super().run(job)
        if not getattr(self.session.e, "finite", True):
            log("the model's numbers left the engine's formats: the reply ends there, the next request starts at position 0")
            self.session.clean = False


class StubEngine:
    """Answers with recorded replies, one after the other, at the wafer's pace (no checkpoint, as the wafer's
    engine)."""
    max_positions, has_checkpoint, guesses = POSITIONS, False, (0, 0)

    def __init__(self, replies): self.replies, self.n = replies, 0
    def new_conversation(self): pass
    def feed(self, ids): return 45_000 * len(ids)

    def turn(self, ids, max_new, stops, on_tokens=None, cancelled=None):
        toks = list(self.replies[self.n % len(self.replies)])
        toks = toks[:next((i + 1 for i, t in enumerate(toks) if t in stops), len(toks))][:max_new]
        self.n += 1
        for i in range(0, len(toks), 20):
            time.sleep(0.02)
            if cancelled and cancelled():
                toks = toks[:i + 1]
                break
            if on_tokens: on_tokens(toks[i:i + 20])
        return toks, np.arange(len(toks), dtype=np.int64) * 1_060_000, 45_000 * len(ids) + 1_400_000


def recorded(d):
    """replies of DIR: files *.json, each {"generated": ids} (cpu references) or {name: {"generated": ids}}
    (tests/run_wafer.py)"""
    out = []
    for f in sorted(Path(d).glob("*.json")):
        if f.name[0] == ".": continue
        v = json.loads(f.read_text())
        out += [v["generated"]] if "generated" in v else [x["generated"] for x in v.values() if isinstance(x, dict)
            and "generated" in x]
    if not out: raise SystemExit(f"{d}: no recorded replies")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--artifact")
    p.add_argument("--packed")
    p.add_argument("--table")
    p.add_argument("--vocab")
    p.add_argument("--stub", help="directory of recorded replies to answer with instead of a CS-3")
    p.add_argument("--effort", default="high")
    p.add_argument("--drafts", type=int, default=7, help="drafts of the drafting layer under way at most (0: none)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--key-file")
    p.add_argument("--idle-release", type=float, default=1800,
        help="release the CS-3 after this many seconds without use (0: never)")
    p.add_argument("--max-hold", type=float, default=0,
        help="release it this many seconds after it was ready (0: no limit)")
    p.add_argument("--record",
        help="append every request's token ids to this file (tests/gate.py and gate_long.py read it as --runs)")
    p.add_argument("--canonical", action="store_true",
        help="feed the history as the encoder makes it, even where the wafer holds the same text in other tokens (then the wafer reads the conversation again)")
    a = p.parse_args()
    if not a.stub and not (a.artifact and a.packed and a.table and a.vocab):
        p.error("--artifact, --packed, --table and --vocab, or --stub")
    chat = Chat(a.model, a.effort)

    def open_session(note):
        if a.stub: return Session(StubEngine(recorded(a.stub)), STOPS, CLOCK), lambda: None
        from models.qwen4.gen.engine import Engine as Plan
        from models.qwen4.host.device import Device
        from models.qwen4.host.service import Engine
        from models.qwen4.host.wafer import Wafer
        note("planning the wafer")
        plan = Plan()
        note("starting the device")
        dev = Device(a.artifact, "hw", a.threads)
        try:
            w = Wafer(dev, plan)
            note("loading")
            w.load(a.packed, a.table, a.vocab)
            note("reading back")
            w.barrier()
        except BaseException:
            dev.stop()
            raise
        return Session(Engine(w, a.drafts), STOPS, CLOCK), dev.stop
    key = Path(a.key_file).read_text().strip() if a.key_file else None
    sys.exit(serve(Qwen4Service(chat, NAME, own=not a.canonical, record=a.record), open_session, host=a.host,
        port=a.port, key=key, idle_release=a.idle_release, max_hold=a.max_hold))


if __name__ == "__main__":
    main()
