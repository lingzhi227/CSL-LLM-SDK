#!/usr/bin/env python3
"""Acceptance of the running service: send the recorded prompts of host/workloads/ and compare the tokens with those of
the released program on CS-3 (evidence/rc3-tokens.json). Greedy decoding on one program is deterministic, so a correct
installation answers with exactly these tokens.

    bin/csl-llm qwen38 start --record DIR             # wait for `status` to say ready
    python3 tests/accept_service.py --record DIR [--long long_44k.json] [--out result.json]

It sends a chat of four turns as one conversation, then each single prompt as its own conversation. Only the standard
library is needed. --long adds a 40,417-token prompt (a workload file: {"rendered_prompt", "prompt_ids"}); its text is
not in the repository.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("QWEN38_STATE", Path.home() / ".qwen38"))
USER, END = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--record", type=Path, required=True, help="the --record directory the server was started with")
    p.add_argument("--expect", type=Path, default=HERE / "evidence/rc3-tokens.json")
    p.add_argument("--long", type=Path, help="the long prompt's workload file")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    base = f"http://127.0.0.1:{(STATE / 'port').read_text().strip()}"
    key = (STATE / "api_key").read_text().strip()
    expect = json.loads(a.expect.read_text())

    def post(path, body):
        r = urllib.request.Request(base + path, json.dumps(body).encode(),
                                   {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=1800) as f:
            return json.loads(f.read())

    def ask(messages, max_tokens, options):
        return post("/v1/chat/completions", dict(model="Qwen3.8-27B-FP8", messages=messages, max_tokens=max_tokens,
                                                 chat_template_kwargs=options))

    def last_turn():
        """The newest turn of the newest conversation in the server's record."""
        files = sorted(a.record.glob("conversation-*.json"), key=lambda f: int(f.stem.split("-")[1]))
        return json.loads(files[-1].read_text())["turns"][-1]

    rows = []

    def judge(name, reply, want):
        time.sleep(0.5)                      # the record is written after the reply
        turn = last_turn()
        fed, got = turn["fed"], turn["generated"]
        diff = next((i for i, (x, y) in enumerate(zip(got, want["tokens"])) if x != y), None)
        if diff is None and len(got) != len(want["tokens"]):
            diff = min(len(got), len(want["tokens"]))
        row = dict(name=name, prompt=len(fed), prompt_equal=fed == want["prompt"] if "prompt" in want else
                   len(fed) == want["prompt_length"], tokens=len(got), expected=len(want["tokens"]),
                   first_difference=diff, finish=turn["finish"], timings=reply.get("timings"))
        row["equal"] = row["prompt_equal"] and diff is None
        rows.append(row)
        t = row["timings"] or {}
        print(f"{name:18s} prompt {row['prompt']:6d} {'equal' if row['prompt_equal'] else 'DIFFERENT':9s} "
              f"tokens {len(got):5d} {'equal' if diff is None else f'DIFFERENT at {diff}':9s} "
              f"{t.get('decode_tok_s') or 0:7.0f} tokens/s", flush=True)

    post("/v1/conversation/reset", {})
    history = []
    for i, w in enumerate(expect["chat"], 1):
        history.append(dict(role="user", content=w["user"]))
        r = ask(history, w["max_tokens"], dict(enable_thinking=False))
        history.append(dict(role="assistant", content=r["choices"][0]["message"]["content"]))
        judge(f"chat turn {i}", r, w)
    for name in ("chat_lisbon", "code_palindrome", "list_planets", "reasoning_change"):
        w = json.loads((HERE / f"host/workloads/{name}.json").read_text())
        options = {k: v for k, v in w["template_flags"].items() if k != "add_generation_prompt"}
        post("/v1/conversation/reset", {})
        judge(name, ask(w["messages"], w["max_new_tokens"], options), expect[name])
    if a.long:
        text = json.loads(a.long.read_text())["rendered_prompt"]
        content = text[len(USER):text.index(END)]
        post("/v1/conversation/reset", {})
        judge("long", ask([dict(role="user", content=content)], expect["long"]["max_tokens"],
                          dict(enable_thinking=False)), expect["long"])
    ok = all(r["equal"] for r in rows)
    if a.out:
        a.out.write_text(json.dumps(dict(passed=ok, rows=rows), indent=1) + "\n")
    print("ACCEPTANCE " + ("PASS: every token as recorded" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
