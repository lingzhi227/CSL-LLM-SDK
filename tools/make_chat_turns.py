#!/usr/bin/env python3
"""Build a multi-turn chat workload for the session tests (tests/session_hw.py): the first turn's prompt ids
and, for each later user message, only that turn's new ids, i.e. the chat template's text after the last
assistant <|im_end|>: "\\n<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n".
The session feeds the <|im_end|> the wafer stopped at, then these ids, so the KV holds the rendered chat.

    python3 tools/make_chat_turns.py --model MODEL_DIR --out host/workloads/chat_turns.json

Needs the `tokenizers` and `jinja2` modules (the SDK's cs_python has both); see tools/make_workload.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_workload import ChatTemplate, dumps  # noqa: E402

FIRST = ("Write two short sentences about a sunny morning, mentioning warm sunlight and birds singing.")
LATER = [("Now rewrite them as a haiku.", 96),
         ("Translate the haiku into French.", 96),
         ("Explain in detail how songbirds produce their songs.", 512),
         ("Thanks. Summarize our conversation in one sentence.", 96)]
REPLY = "PLACEHOLDER"            # a stand-in assistant reply: only the text after its <|im_end|> is used


def turn_suffix(chat, messages):
    """The rendered text after the last assistant message's <|im_end|>, for the next user message."""
    full = chat.render(messages)
    cut = full.rindex(REPLY) + len(REPLY)            # the last assistant message
    end = full.index("<|im_end|>", cut) + len("<|im_end|>")
    return full[end:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    chat = ChatTemplate(a.model)
    msgs = [dict(role="user", content=FIRST)]
    first = chat.render(msgs)
    turns = [dict(user=FIRST, text=first, ids=chat.encode(first), max_new=64)]
    for text, max_new in LATER:
        msgs += [dict(role="assistant", content=REPLY), dict(role="user", content=text)]
        suffix = turn_suffix(chat, msgs)
        turns.append(dict(user=text, text=suffix, ids=chat.encode(suffix), max_new=max_new))
    sunny = json.loads((Path(__file__).resolve().parents[1] / "host/workloads/sunny_morning.json").read_text())
    assert turns[0]["ids"] == sunny["prompt_ids"], "turn 1 must be sunny_morning's prompt"
    work = dict(name="chat_turns", source="tools/make_chat_turns.py (chat_template.jinja, enable_thinking false)",
                eos_note="each later turn starts after the <|im_end|> the wafer stopped at (fed by the session)",
                turns=turns)
    a.out.write_text(dumps(work))
    for t in turns:
        print(len(t["ids"]), repr(t["text"][:80]))


if __name__ == "__main__":
    main()
