#!/usr/bin/env python3
"""models/qwen4/serve/chat.py against the checkpoint's own code, without hardware. Needs `tiktoken` (`tokenizers` too if
installed) and the checkpoint's directory.

    python3 models/qwen4/tests/check_chat.py --model MODEL --data DIR [--sweep 1]

1. tokenizer: framework/serve/bpe.py on tokenizer-compat/tokenizer.json against the checkpoint's tokenizer
   (tokenization_qwen4.Qwen4Tokenizer: tiktoken with tiktoken.model, its regex, 276 special slots), on fixed texts,
   the recorded replies and every code point in three surroundings (--sweep: every n-th). Texts that differ only at
   code points the interpreter's Unicode does not know are counted apart (framework/serve/bpe.py of CSL-LLM-SDK adds
   Unicode 16's letters and numbers). `tokenizers` on the same file: a note.
2. prompts: Chat.prompt against encoding_qwen4.Qwen4ChatEncoder (render_tokens, the reference tokenizer) on fixed and
  generated message sets; the same requests must fail in both
3. replies: Reply, fed id by id and in pieces, against encoding_qwen4.parse_assistant_response_ids, on the recorded
   replies (DIR: *.json with prompt and generated, or run results) and on replies rendered from assistant messages
   with reasoning, text and tool calls
4. a conversation goes on: the prompt of the next request starts with the last prompt and the reply but its last
token, when the client sends back what the server returned Exit status 0 if all agree.
"""
import argparse
import base64
import json
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.serve.chat import Chat, as_text                               # noqa: E402

THINK_O = 248068


class Reference:
    """the checkpoint's tokenizer without its transformers wrapper (tokenization_qwen4.py), and its encoder"""

    def __init__(self, model):
        import tiktoken
        c = json.loads((Path(model) / "tokenizer_config.json").read_text())
        named = {int(k): v["content"] for k, v in c["added_tokens_decoder"].items()}
        ranks = {}
        for line in open(Path(model) / "tiktoken.model", "rb"):
            if line.strip():
                t, r = line.split()
                ranks[base64.b64decode(t)] = int(r)
        n = len(ranks)
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=c["pretokenize_regex"], mergeable_ranks=ranks,
            special_tokens={named.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 276)})
        assert self.enc.n_vocab == 248320
        sys.path.insert(0, str(Path(model)))
        import encoding_qwen4                                                   # pure Python
        self.E = encoding_qwen4
        self.chat = encoding_qwen4.Qwen4ChatEncoder(self)

    def tokenize_segment(self, text, *, allow_special=False):
        return self.enc.encode(text, allowed_special="all") if allow_special else self.enc.encode(text,
            disallowed_special=())

    def decode(self, ids, **_): return self.enc.decode([ids] if isinstance(ids, int) else list(ids))

    def prompt(self, msgs, tools, effort, thinking=None, preserve=True):
        return self.chat.render_tokens(msgs, tools, add_generation_prompt=True, reasoning_effort=effort,
            enable_thinking=thinking, preserve_thinking=preserve)


class Report:
    def __init__(self): self.bad = 0

    def __call__(self, name, ok, note=""):
        self.bad += not ok
        print(f"{'ok   ' if ok else 'WRONG'} {name}{': ' + note if note else ''}", flush=True)


# ---------------------------------------------------------------- 1. tokenizer
FIXED = ["", " ", "  ", "\n", "\n\n\n", " \n ", "\t\t x", "a  b   c", "hello world", "Hello, World!",
    "I'm, you're, they'll, he'd, IT'S, We'VE", "'s'S's", "x'sy", "1234567890", " 12 345 6789", "3.14159e-10", "a1b2c3",
    "foo_bar-baz.qux", "CamelCaseWord", "   leading", "trailing   ", "mixed\r\nline\rends\n", "<|im_start|>",
    "<|im_end|>", " <think>", "</think>", "<tool_call>\n<function=f>\n", "<|endoftext|><|im_start|>user",
    "<|reserved_token_248100|>", "丝绸之路是古代连接中国与地中海世界的贸易通道", "日本語のテキストとカタカナ", "한국어 문장입니다", "Ελληνικά κείμενο",
    "Русский текст, ёлка", "עברית", "العربية نص", "हिन्दी पाठ", "ไทยภาษา", "é café Å Å", "👋🏽👨‍👩‍👧 🇨🇭", "​‍﻿",
    "\x00\x01\x1f\x7f", "ﬁ ﬀ", "Ａ１２３", "²³ ½ ⅓ Ⅻ", "x" * 3000, "中" * 2000, "-" * 500 + "=" * 500,
    " ".join(["word"] * 200), "def f(x):\n    return x ** 2  # square\n", '{"a": [1, 2, {"b": null}], "c": "d"}']


def sweep_texts(step):
    """every step-th code point that UTF-8 can hold, in runs of 16, three ways: together, each after a space, each
    between a letter and a digit"""
    cps = [c for c in range(0x20, 0x110000, step) if not 0xD800 <= c < 0xE000]
    for i in range(0, len(cps), 16):
        run = [chr(c) for c in cps[i:i + 16]]
        yield "".join(run)
        yield "".join(" " + c for c in run)
        yield "".join("a" + c + "1" for c in run)


def check_tokenizer(chat, ref, texts, rep, step, model):
    tk = None
    try:
        from tokenizers import Tokenizer as HF, __version__ as tk_version
        tk = HF.from_file(str(Path(model) / "tokenizer-compat" / "tokenizer.json"))
    except ImportError:
        print("(no `tokenizers` here: only tiktoken)")
    bad, hf_bad, n, unknown = [], 0, 0, 0
    for t in [*FIXED, *texts, *sweep_texts(step)]:
        n += 1
        want = ref.tokenize_segment(t)
        got = chat.tok.encode_text(t)
        if got != want:
            # (characters this interpreter's Unicode does not know)
            if any(unicodedata.category(ch) == "Cn" for ch in t): unknown += 1
            bad.append(t)
        # (`tokenizers` cuts special strings out of any text)
        if tk is not None and not any(x in t for x in chat.special) and tk.encode(t,
                add_special_tokens=False).ids != want:
            hf_bad += 1
        if chat.decode(want) != t and "�" not in t: bad.append(("decode", t))
    first = [repr(x)[:80] for x in bad[:3]]
    rep(f"tokenizer: framework/serve/bpe.py = tiktoken on {n:,} texts (Python {sys.version.split()[0]}, Unicode {unicodedata.unidata_version})",
        not bad or len(bad) == unknown,
        f"{len(bad)} differ, {unknown} of them with code points this interpreter does not know {first}" if bad else "")
    if tk is not None:  # (a note on the two references, not a check of chat.py)
        print(f"note  `tokenizers` {tk_version} on the compat file and tiktoken differ in {hf_bad} of the texts without special-token strings (in the full sweep "
            "of 12 December: the Kaktovik numerals U+1D2C0 .. U+1D2D3 after a space, which tiktoken takes for digits and `tokenizers` 0.20.3 and Python 3.10 do not)",
            flush=True)


# ---------------------------------------------------------------- 2. prompts
TEXTS = ["Hello!", "  spaced out  ", "\n\nnew lines\n", "", "Contains <think> and </think> and <|im_end|> as text.",
    "<tool_call>\n<function=x>\n</function>\n</tool_call>", "丝绸之路 and émigré façade", "Tabs\tand  double  spaces",
    "1+1=2", "💡 idea", "Reasoning effort is set to off.", "multi\nline\n\ntext with trailing space "]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"},
    "days": {"type": "integer"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
    {"function": {"name": "search", "parameters": {"type": "object",
    "properties": {"q": {"type": "string"}, "filters": {"type": "object"}}}}},
    {"name": "bare_tool", "description": "a bare schema, 中文", "parameters": {"type": "object", "properties": {}}}]


def fixed_sets():
    call = lambda i, name, args: dict(id=f"call_{i}", type="function", function=dict(name=name, arguments=args))
    u, s, a = (lambda c: dict(role="user", content=c)), (lambda c: dict(role="system",
        content=c)), (lambda **k: dict(role="assistant", **k))
    return [dict(messages=[u("Hi")]),
        dict(messages=[u("Write a Python function to merge two sorted linked lists. <think>")], effort="high"),
        dict(messages=[s("You are terse."), u("Hi")], effort="off"),
        dict(messages=[dict(role="developer", content="Be kind."), u("Hi")], effort="low"),
        dict(messages=[u("Hi")], effort="xhigh", tools=TOOLS), dict(messages=[s(""), u("Hi")], tools=TOOLS[:1]),
        dict(messages=[s("sys"), u("Hi")], tools=TOOLS), dict(messages=[u("Q1"),
        a(content="  A1 \n", reasoning="  think 1\n"), u("Q2")], effort="high"),
        dict(messages=[u("Q1"), a(content="A1", reasoning_content="r1"), u("Q2"), a(content="A2", reasoning="r2"),
        u("Q3")], effort="high", preserve=False), dict(messages=[u("Q1"),
        a(content="A1", reasoning_content=[{"type": "text", "text": "part"}, " two", {"x": 1}])], effort="off"),
        dict(messages=[u("Q"), a(content=None, tool_calls=[call(1, "get_weather", '{"city": "Bern", "days": 3}'),
        call(2, "search", {"q": "x", "filters": {"a": [1, 2]}})]),
        dict(role="tool", tool_call_id="call_2", content="found"),
        dict(role="tool", tool_call_id="call_1", content="sunny")], tools=TOOLS),
        dict(messages=[u("Q"), a(content="Let me check.", tool_calls=[call(1, "get_weather",
        [{"city": "Bern"}, {"zip": "3000"}])]), dict(role="tool", tool_call_id="call_9", content="?"),
        dict(role="tool", content="no id")], tools=TOOLS),
        dict(messages=[u("Q"), a(content="", tool_calls=[dict(name="flat",
        arguments='{"n": 75001, "s": "75001", "t": "  spaced  "}')]), dict(role="tool", content={"json": True})],
        tools=TOOLS), dict(messages=[u([{"type": "text", "text": "part one "}, "two ", {"type": "text", "text": ""},
        {"type": "text", "text": "three"}])]), dict(messages=[u("Q"),
        a(content=["  list ", {"type": "text", "text": " content  "}])], effort="off"),
        dict(messages=[u(42), a(content={"k": "v"})], effort="low"), dict(messages=[u("Q")], thinking=True),
        dict(messages=[u("Q")], thinking=False), dict(messages=[u("Q")], thinking=True, effort="low"),
        dict(messages=[s("a"), s("b"), u("Q"), a(content="A"), dict(role="tool", content="late tool")], effort="high"),]


def random_sets(rng, n):
    roles = ["user", "assistant", "tool", "system"]
    out = []
    for _ in range(n):
        msgs = []
        for _ in range(rng.randint(1, 7)):
            r = rng.choice(roles)
            m = dict(role=r, content=rng.choice(TEXTS + [None]))
            if r == "assistant":
                if rng.random() < .6: m["reasoning"] = rng.choice(TEXTS)
                if rng.random() < .3:
                    m["tool_calls"] = [dict(id=f"c{k}", type="function",
                        function=dict(name=rng.choice(["get_weather", "search", "x"]),
                        arguments=json.dumps({"city": rng.choice(TEXTS), "days": rng.randint(0, 9)})))
                        for k in range(rng.randint(1, 3))]
            if r == "tool" and rng.random() < .5: m["tool_call_id"] = f"c{rng.randint(0, 3)}"
            msgs.append(m)
        out.append(dict(messages=msgs, effort=rng.choice(["xhigh", "high", "low", "off", None]),
            tools=rng.choice([None, TOOLS, TOOLS[:1]]), preserve=rng.random() < .8))
    return out


FAILING = [dict(messages=[dict(role="bogus", content="x")]),
    dict(messages=[dict(role="user", content=[{"type": "made_up", "text": "x"}])]),
    dict(messages=[dict(role="assistant", content="", tool_calls=[dict(function=dict(name="f",
    arguments="{not json"))])]), dict(messages=[dict(role="assistant", content="",
    tool_calls=[dict(function=dict(name="f", arguments="[1, 2]"))])]),
    dict(messages=[dict(role="assistant", content="", tool_calls=[dict(function=dict(name="f", arguments="null"))])]),
    dict(messages=[dict(role="user", content="x")], thinking=False, effort="high"),
    dict(messages=[dict(role="user", content="x")], thinking=True, effort="off"),
    dict(messages=[dict(role="user", content="x")], effort="extreme"),
    dict(messages=[dict(role="user", content="x")], tools=["not a tool"])]


def check_prompts(chat, ref, rep, n_random):
    cases = fixed_sets() + random_sets(random.Random(7), n_random)
    bad = []
    for c in cases:
        args = (c["messages"], c.get("tools"), c.get("effort"), c.get("thinking"), c.get("preserve", True))
        want = ref.prompt(*args)
        got = chat.prompt(*args)
        text = "".join(t for t, _ in chat.segments(c["messages"], c.get("tools"),
            chat.effort_of(c.get("effort"), c.get("thinking")), c.get("preserve", True)))
        same_text = text == ref.chat.render_string(c["messages"], c.get("tools"), add_generation_prompt=True,
            reasoning_effort=c.get("effort"), enable_thinking=c.get("thinking"),
            preserve_thinking=c.get("preserve", True))
        if got != want or not same_text: bad.append((c, same_text))
    rep(f"prompts: Chat.prompt = encoding_qwen4.py on {len(cases)} message sets ({len(fixed_sets())} written out, {n_random} generated)",
        not bad,
        f"{len(bad)} differ, the first: {json.dumps(bad[0][0], ensure_ascii=False)[:300]} (text the same: {bad[0][1]})"
        if bad else "")
    wrong = []
    for c in FAILING:
        errs = []
        for f in (lambda: ref.prompt(c["messages"], c.get("tools"), c.get("effort"), c.get("thinking")),
                  lambda: chat.prompt(c["messages"], c.get("tools"), c.get("effort"), c.get("thinking"))):
            try:
                f()
                errs.append(None)
            except (ValueError, KeyError, TypeError, AttributeError) as e: errs.append(type(e).__name__)
        if None in errs: wrong.append((c, errs))
    rep(f"prompts: {len(FAILING)} requests that encoding_qwen4.py refuses are refused", not wrong, f"{wrong[0]}"
        if wrong else "")
    try:
        chat.prompt([dict(role="user", content=[{"type": "image_url", "image_url": {"url": "x"}}])])
        no_image = False
    except ValueError: no_image = True
    rep("prompts: an image is refused (encoding_qwen4.py would render vision tokens; the wafer reads text only)",
        no_image)
    p = chat.prompt([dict(role="user", content="Hi")], reasoning_effort="medium")
    rep("prompts: OpenAI's efforts: medium = the server's default, none and minimal = off",
        p == ref.prompt([dict(role="user", content="Hi")], None, chat.effort)
        and all(chat.prompt([dict(role="user", content="Hi")],
        reasoning_effort=e) == ref.prompt([dict(role="user", content="Hi")], None, "off") for e in ("none", "minimal")))


# ---------------------------------------------------------------- 3. replies
def recorded(data):
    out = {}
    for f in sorted(Path(data).rglob("*.json")):
        try: v = json.loads(f.read_text())
        except ValueError: continue
        # (other JSON files, e.g. a checkpoint inside DIR, are skipped)
        ok = lambda x: isinstance(x, dict) and isinstance(x.get("prompt"), list) and isinstance(x.get("generated"),
            list)
        if ok(v): out[f.stem] = (v["prompt"], v["generated"])
        elif isinstance(v, dict):
            out.update({f"{f.parent.name}/{k}": (x["prompt"], x["generated"]) for k, x in v.items() if ok(x)})
    return out


def feed(reply, ids, rng):
    """the ids in random pieces, as the wafer's log delivers them; returns the streamed text per channel"""
    got, i = {}, 0
    while i < len(ids):
        k = rng.randint(1, 9)
        for c, t in reply.push(ids[i:i + k]): got[c] = got.get(c, "") + t
        i += k
    return got


def reference_parse(ref, prompt, ids):
    end = ids.index(248046) + 1 if 248046 in ids else None
    body = ([THINK_O] if prompt[-1] == THINK_O else []) + list(ids[:end])
    return ref.E.parse_assistant_response_ids(body, ref)


def check_replies(chat, ref, data, rep):
    rng, n_rec, bad = random.Random(3), 0, []
    for name, (prompt, ids) in recorded(data).items():
        n_rec += 1
        r = chat.reply(prompt)
        got = feed(r, ids, rng)
        complete = 248046 in ids
        try: want = reference_parse(ref, prompt, ids)
        except ValueError: want = None  # cut inside the reasoning: the reference parses only whole replies
        ok = got.get("final", "") == r.text("final") and got.get("analysis", "") == "".join(t for c, t in r.parts
            if c == "analysis")
        if want is not None:
            ok &= r.text("final") == (want["content"] or "") and r.text("analysis") == (want["reasoning_content"]
                or "").strip() and r.tool_calls() == []
        else:
            ok &= r.text("analysis") == ref.decode(ids).strip() and r.text("final") == ""
        ok &= (r.finish == "stop") == complete
        if not ok: bad.append(name)
    rep(f"replies: the {n_rec} recorded ones (DIR {data}) as parse_assistant_response_ids reads them, streamed in pieces",
        not bad and n_rec > 0, f"{bad}" if bad else "")

    # replies rendered from assistant messages: reasoning, text, calls of every kind of value
    cases, rng2 = [], random.Random(5)
    for k in range(60):
        calls = [dict(id=f"c{j}", type="function", function=dict(name=rng2.choice(["get_weather", "search",
            "bare_tool"]), arguments={"city": rng2.choice(["Bern", "São Paulo", "東京", "  x  "]),
            "zip": rng2.choice(["75001", "01234", "3000"]), "days": rng2.randint(0, 9),
            "filters": {"a": [1, None, True]}, "s": rng2.choice(TEXTS)})) for j in range(rng2.choice([0, 0, 1, 2, 3]))]
        cases.append(dict(role="assistant", content=rng2.choice(TEXTS) if not calls or rng2.random() < .5 else "",
            reasoning=rng2.choice(["", "Thinking about it.", "多步推理\n\nstep 2"]), tool_calls=calls))
    bad = []
    for m in cases:
        segs = ref.chat.encode([dict(role="user", content="q"), m], TOOLS)
        ids = ref.chat.to_tokens(segs)
        # the assistant turn's <think>: the prompt ends there, the reply follows
        at = len(ids) - 1 - ids[::-1].index(THINK_O)
        prompt, reply = ids[:at + 1], ids[at + 1:-1]                      # (without the "\n" after <|im_end|>)
        want = reference_parse(ref, prompt, reply)
        r = chat.reply(prompt)
        feed(r, reply, rng)
        calls = [(n, json.loads(a)) for n, a in r.tool_calls()]
        ok = (r.text("final") == (want["content"] or "") and r.text("analysis") == (want["reasoning_content"] or "")
            and calls == [(c["name"], c["arguments"]) for c in want["tool_calls"]]
            and r.finish == ("tool_calls" if m["tool_calls"] else "stop"))
        # with the schemas: string parameters stay strings
        typed = chat.reply(prompt, TOOLS)
        feed(typed, reply, rng)
        for (n, a), c in zip(typed.tool_calls(), m["tool_calls"]):
            props = next((t.get("function", t) for t in TOOLS
                if t.get("function", t)["name"] == n))["parameters"]["properties"]
            for k, v in c["function"]["arguments"].items():
                text = as_text(v)
                if props.get(k, {}).get("type") != "string":
                    try: text = json.loads(text)
                    except ValueError: pass
                ok &= json.loads(a)[k] == text
        if not ok: bad.append(m)
    rep(f"replies: {len(cases)} rendered from assistant messages with reasoning, text and tool calls, as parse_assistant_response_ids reads them; with the tools' schemas "
        "string parameters stay strings", not bad, json.dumps(bad[0], ensure_ascii=False)[:300] if bad else "")


# ---------------------------------------------------------------- 4. a conversation goes on
def check_continuation(chat, ref, data, rep):
    import ast  # (ref/chat.py imports `tokenizers`: read its PROMPTS only)
    tree = ast.parse((ROOT / "models/qwen4/ref/chat.py").read_text())
    PROMPTS = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "PROMPTS"))
    rec, n, bad, notes = recorded(data), 0, [], []
    for name, (effort, text) in PROMPTS.items():
        p = chat.prompt([dict(role="user", content=text)], reasoning_effort=effort)
        same = [k for k, (q, _) in rec.items() if k.split("/")[-1] == name and q == p]
        if not same: bad.append(f"{name}: the prompt is not the recorded one")
        for k, (q, ids) in rec.items():
            if k.split("/")[-1] != name or q != p or 248046 not in ids: continue
            n += 1
            r = chat.reply(p)
            r.push(ids)
            msgs = [dict(role="user", content=text), dict(role="assistant", content=r.text("final"),
                reasoning=r.text("analysis")), dict(role="user", content="Thanks. And in one sentence?")]
            p2 = chat.prompt(msgs, reasoning_effort=effort)
            held = p + ids[:ids.index(248046)]
            if p2 != ref.prompt(msgs, None, effort): bad.append(f"{k}: the next prompt differs from encoding_qwen4.py")
            at = next((i for i, (x, y) in enumerate(zip(p2, held)) if x != y), len(held))
            fed = chat.own_tokens(held, p2)
            if fed[:len(held)] != held or chat.decode(fed) != chat.decode(p2):
                bad.append(f"{k}: the wafer's tokens do not stay")
            notes.append(f"{k}: the encoder's next prompt parts from the wafer's tokens at {at} of {len(held)}; with own_tokens it continues them"
                if at < len(held) else f"{k}: continues")
            edited = [dict(msgs[0]), dict(msgs[1], content=msgs[1]["content"].replace("。", ".", 1)), msgs[2]]
            pe = chat.prompt(edited, reasoning_effort=effort)
            if chat.own_tokens(held, pe) != pe: bad.append(f"{k}: an edited history kept the wafer's tokens")
    rep(f"a conversation goes on: the five prompts are the recorded ones; after the {n} complete recorded turns the wafer's tokens stay (an edited history: not)",
        not bad and n > 0, "; ".join(bad + notes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sweep", type=int, default=1, help="every n-th code point")
    ap.add_argument("--random", type=int, default=400, help="generated message sets")
    a = ap.parse_args()
    chat, ref, rep = Chat(a.model), Reference(a.model), Report()
    texts = [ref.decode(ids) for _, ids in recorded(a.data).values()]
    check_tokenizer(chat, ref, texts, rep, a.sweep, a.model)
    check_prompts(chat, ref, rep, a.random)
    check_replies(chat, ref, a.data, rep)
    check_continuation(chat, ref, a.data, rep)
    print("ALL AGREE" if not rep.bad else f"{rep.bad} DISAGREE")
    sys.exit(bool(rep.bad))
