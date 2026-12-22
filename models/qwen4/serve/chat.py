"""Qwen4's chat format for the server (framework/serve/server.py): OpenAI messages to prompt ids, and the reply's ids
back to reasoning, text and tool calls.

Prompt: the format of the checkpoint's encoding_qwen4.py (Qwen4ChatEncoder), rebuilt here without its dependencies.
The conversation is a list of segments: the protocol's delimiters (<|im_start|>, <think>, <tool_call> ..) are
tokenized with special tokens recognized, everything that comes from a message (texts, reasoning, tool schemas, call
bodies) as plain text. So a message cannot inject a control token, and "<think>" in a user's text becomes ' <',
'think', '>'. Tokenizing the rendered string instead, or the compat chat_template.jinja, gives other ids in such
cases (README-tokenizer.md).
    first a system turn "Reasoning effort is set to E." (E: xhigh, high, low, off), with the tools block if there are
    tools; then the messages as they come (developer = system) assistant turns:
    <think>reasoning</think>content[calls]<|im_end|>, reasoning and content without outer white space; the reasoning
    stays in the history (preserve_thinking) the prompt ends with <|im_start|>assistant\\n<think>, and </think> if
    the effort is off
Reply:
  [reasoning]</think>text[<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n..</function>\\n</tool_call>..]<|im_end|>;
  the server stops at 248046 (<|im_end|>) and 248044.

Effort: Qwen4's own values, OpenAI's ("none" and "minimal" are off, "medium" the server's default), or
chat_template_kwargs.enable_thinking as in encoding_qwen4.py. Requests that name none get the server's default
(`effort`, "high" as in the checkpoint).

Tokenizer: tokenizer-compat/tokenizer.json with framework/serve/bpe.py. It is the checkpoint's tiktoken BPE (the same
regex, no normalizer, whole pieces looked up first); tests/check_chat.py compares it with tiktoken and `tokenizers`,
the prompts with encoding_qwen4.py and the parser with its parse_assistant_response_ids.
"""
import copy
import json
import re
from pathlib import Path

from framework.serve.bpe import Stream, Tokenizer

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_O, THINK_C, CALL_O, CALL_C = "<think>", "</think>", "<tool_call>", "</tool_call>"
EFFORTS = ("xhigh", "high", "low", "off")
OPENAI = {"none": "off", "minimal": "off"}                    # "medium": the server's default
ROLES = ("system", "user", "assistant", "tool")
TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n")
TOOLS_TAIL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
TOOLS_EXAMPLE = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
CALL_RE = re.compile(r"<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>",
    re.DOTALL)
PARAMETER_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)


class Chat:
    def __init__(self, model_dir, effort="high"):
        self.tok = Tokenizer(Path(model_dir) / "tokenizer-compat" / "tokenizer.json")
        sp = self.special = self.tok.special
        self.im_start, self.im_end, self.eos, self.think_o, self.think_c, self.call_o, self.call_c = (sp[s]
            for s in (IM_START, IM_END, "<|endoftext|>", THINK_O, THINK_C, CALL_O, CALL_C))
        assert (self.im_start, self.im_end, self.eos) == (248045, 248046, 248044), "not Qwen4's tokenizer"
        self.cut = re.compile("(" + "|".join(re.escape(s) for s in sorted(sp, key=len, reverse=True)) + ")")
        self.effort = self.check_effort(effort)

    # ---- prompt ----
    @staticmethod
    def check_effort(e):
        if e not in EFFORTS: raise ValueError(f"reasoning effort {e!r}: one of {EFFORTS}")
        return e

    def effort_of(self, reasoning_effort=None, enable_thinking=None):
        """the effort a request asks for (encoding_qwen4.Qwen4ChatEncoder.normalize_thinking_controls, with OpenAI's
        names and the server's default)"""
        e = OPENAI.get(reasoning_effort, reasoning_effort) if reasoning_effort not in (None, "", "medium") else None
        if e is not None: self.check_effort(e)
        if enable_thinking is None: return e or self.effort
        if not isinstance(enable_thinking, bool):
            raise ValueError(f"enable_thinking {enable_thinking!r}: true or false")
        if e is None: return "high" if enable_thinking else "off"
        if (e == "off") == enable_thinking:
            raise ValueError(f"enable_thinking {enable_thinking} and reasoning effort {e} contradict each other")
        return e

    def segments(self, messages, tools=None, effort="high", preserve_thinking=True):
        """[(text, special)]: the conversation as encoding_qwen4.Qwen4ChatEncoder.encode(add_generation_prompt=True)
        builds it"""
        msgs = normalize(messages, preserve_thinking)
        tools = [tool(t) for t in tools or ()]
        out = []
        sp = lambda s: out.append((s, True))
        data = lambda s: out.append((s, False))
        msgs.insert(0, dict(role="system", content=f"Reasoning effort is set to {self.check_effort(effort)}."))
        for i, m in enumerate(msgs):
            r = m["role"]
            sp(f"{IM_START}{r}\n")
            if r == "assistant":
                body = content(m.get("content"))
                trim(body, str.lstrip, range(len(body)))
                trim(body, str.rstrip, range(len(body) - 1, -1, -1))
                sp(THINK_O)
                data(reasoning(m.get("reasoning_content")).strip())
                sp(THINK_C)
                out.extend(body)
                for c in m.get("tool_calls") or ():
                    sp(f"{CALL_O}\n")
                    data(call_body(c))
                    sp(CALL_C)
                sp(IM_END)
                sp("\n")
                continue
            body = content(m.get("content"))
            out.extend(body)
            if r == "system" and i == 0 and tools:
                if any(t for t, _ in body): sp("\n\n")
                sp(TOOLS_HEAD)
                for t in tools:
                    data(json.dumps(t, ensure_ascii=False))
                    sp("\n")
                sp(TOOLS_TAIL)
                sp(f"{CALL_O}\n")
                data(TOOLS_EXAMPLE)
                sp(CALL_C)
            sp(f"\n{IM_END}\n" if r == "tool" else f"{IM_END}\n")
        sp(f"{IM_START}assistant\n")
        sp(THINK_O)
        if effort == "off": sp(THINK_C)
        return [(t, s) for t, s in out if t]

    def encode(self, segments):
        ids = []
        for text, special in segments:
            if not special:
                ids += self.tok.encode_text(text)
                continue
            for k, part in enumerate(self.cut.split(text)):
                if k % 2: ids.append(self.special[part])
                elif part: ids += self.tok.encode_text(part)
        return ids

    def prompt(self, messages, tools=None, reasoning_effort=None, enable_thinking=None, preserve_thinking=True):
        """prompt ids of an OpenAI chat request"""
        return self.encode(self.segments(messages, tools, self.effort_of(reasoning_effort, enable_thinking),
            preserve_thinking))

    def reply(self, prompt=(), tools=None): return Reply(self, prompt, tools)

    def bytes(self, ids): return b"".join(self.tok.bytes.get(i, b"") for i in ids)
    def decode(self, ids): return self.bytes(ids).decode("utf-8", "replace")

    def own_tokens(self, held, prompt):
        """The prompt with the tokens the wafer holds where the client's history is the same text. The model does not
        always write the canonical BPE (路 + 东 where the encoder makes 路东, once in a recorded reply of 240 tokens), so
        its reply, sent back and encoded again, parts from what the wafer holds; without a checkpoint the wafer would
        read the whole conversation again. Special tokens must be the same and the bytes between them the same;
        otherwise the prompt is returned unchanged (a reply cut by max_tokens, of which the wafer does not hold the
        last token, then starts the conversation again if it is not canonical BPE)."""
        n = next((i for i, (a, b) in enumerate(zip(held, prompt)) if a != b), min(len(held), len(prompt)))
        if n == len(held): return prompt
        sp, j = set(self.special.values()), n
        for piece in pieces(held[n:], sp):
            if len(piece) == 1 and piece[0] in sp:
                if j >= len(prompt) or prompt[j] != piece[0]: return prompt
                j += 1
                continue
            e = next((i for i in range(j, len(prompt)) if prompt[i] in sp), len(prompt))
            if self.bytes(piece) != self.bytes(prompt[j:e]): return prompt
            j = e
        return list(held) + list(prompt[j:])


def pieces(ids, special):
    """ids cut into runs of plain tokens and single special tokens"""
    out = []
    for t in ids:
        if t in special or not out or out[-1][-1] in special: out.append([t])
        else: out[-1].append(t)
    return out


# ---- the messages, as encoding_qwen4.py reads them ----
def normalize(messages, preserve_thinking=True):
    """a copy: developer turns are system turns, `reasoning` is `reasoning_content`, without preserve_thinking the
    reasoning before the last user turn is dropped, tool results in the order of the calls they answer (if every one
    of a run names a call of the assistant turn before it)"""
    if not isinstance(preserve_thinking, bool):
        raise ValueError(f"preserve_thinking {preserve_thinking!r}: true or false")
    msgs = copy.deepcopy(list(messages))
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m: raise ValueError("every message needs a role")
        if m["role"] == "developer": m["role"] = "system"
        if m["role"] not in ROLES: raise ValueError(f"role {m['role']!r}: one of {ROLES}")
        if "reasoning_content" not in m and "reasoning" in m: m["reasoning_content"] = m.pop("reasoning")
    if not preserve_thinking:
        last = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
        for m in msgs[:max(last, 0)]:
            if m["role"] == "assistant": m["reasoning_content"] = []
    out, calls, i = [], {}, 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] != "tool":
            if m["role"] == "assistant":
                calls = {}
                for k, c in enumerate(m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else (), 1):
                    if isinstance(c, dict) and c.get("id") is not None: calls.setdefault(str(c["id"]), k)
            out.append(m)
            i += 1
            continue
        run = []
        while i < len(msgs) and msgs[i]["role"] == "tool":
            cid = msgs[i].get("tool_call_id", msgs[i].get("id"))
            run.append((calls.get(str(cid)) if cid is not None else None, len(run), msgs[i]))
            i += 1
        out += [t[2] for t in (run if any(t[0] is None for t in run) else sorted(run, key=lambda t: t[:2]))]
    return out


def as_text(v): return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def content(c):
    """data segments of a message's content: text, or a list of text parts (the wafer reads no images)"""
    if c is None: return []
    if not isinstance(c, list): return [(as_text(c), False)]
    out = []
    for p in c:
        if isinstance(p, str):
            out.append((p, False))
            continue
        kind = p.get("type")
        if kind not in ("text", "input_text", "output_text"): raise ValueError(f"content of type {kind!r}: only text")
        out.append((p.get("text", ""), False))
    return out


def trim(body, strip, order):
    """strip the white space at one end of a content's text, piece by piece in `order` up to the first that is not empty
    then (in place)"""
    for k in order:
        t, s = body[k]
        if not t: continue
        if s: return
        t = strip(t)
        body[k] = (t, s)
        if t: return


def reasoning(r):
    if r is None: return ""
    if isinstance(r, str): return r
    if isinstance(r, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") if isinstance(p, dict)
            and p.get("type") in (None, "text") else as_text(p) for p in r)
    return as_text(r)


def tool(t):
    if isinstance(t, dict) and t.get("type") == "function" and "function" in t: return t
    if isinstance(t, dict) and "function" in t: return dict(type="function", function=t["function"])
    if isinstance(t, dict): return dict(type="function", function=t)
    raise ValueError(f"a tool must be an object: {t!r}")


def call_body(c):
    """the text between <tool_call>\\n and </tool_call> of a call in the history"""
    f = c["function"] if isinstance(c.get("function"), dict) else c
    name, args = f.get("name", ""), f.get("arguments")
    if args is None: args = {}
    elif isinstance(args, str): args = json.loads(args) if args.strip() else {}  # (json.JSONDecodeError is a ValueError: 400)
    pairs = []
    if isinstance(args, dict): pairs = list(args.items())
    elif isinstance(args, list):
        for a in args:
            if not isinstance(a, dict): raise ValueError(f"tool call arguments: a list of objects, not {a!r}")
            pairs += a.items()
    else: raise ValueError(f"tool call arguments of type {type(args).__name__}")
    return f"<function={name}>\n" + "".join(f"<parameter={as_text(k)}>\n{as_text(v)}\n</parameter>\n"
        for k, v in pairs) + "</function>\n"


# ---- the reply ----
class Reply:
    """The model's reply, id by id. push(ids) -> [(channel, new text)] with channels "analysis" (the reasoning) and
    "final"; tool calls are collected apart. The prompt's last token says where the reply starts: after <think> in
    the reasoning, after </think> in the text."""

    def __init__(self, chat: Chat, prompt=(), tools=None):
        self.h, self.tools = chat, {t["function"].get("name"): t["function"] for t in map(tool, tools or ())}
        self.channel = "analysis" if len(prompt) and prompt[-1] == chat.think_o else "final"
        # [channel, text]; [text, closed]; "stop", "tool_calls", None (cut by a limit)
        self.parts, self.calls, self.finish = [], [], None
        self._stream = Stream(chat.tok)

    def _add(self, text, out):
        if not text: return
        c = self.channel
        if c == "call": self.calls[-1][0] += text
        elif c in ("analysis", "final"):
            if not self.parts or self.parts[-1][0] != c: self.parts.append([c, ""])
            self.parts[-1][1] += text
            out.append((c, text))

    def push(self, ids):
        out, h = [], self.h
        for t in ids:
            t = int(t)
            if self.finish: break
            if t in (h.think_o, h.think_c, h.call_o, h.call_c, h.im_end, h.eos):
                self._add(self._stream.flush(), out)
                if t == h.think_o: self.channel = "analysis"
                elif t == h.think_c: self.channel = "final"
                elif t == h.call_o:
                    self.channel = "call"
                    self.calls.append(["", False])
                elif t == h.call_c:
                    if self.calls and self.channel == "call": self.calls[-1][1] = True
                    self.channel = "after"  # text after the first call is not the answer (parse_assistant_response_ids)
                else: self.finish = "tool_calls" if self.tool_calls() else "stop"
                continue
            if t in h.tok.bytes: self._add(self._stream.push([t]), out)
        return out

    def text(self, channel) -> str:
        s = "".join(t for c, t in self.parts if c == channel)
        return s.strip() if channel == "analysis" else s

    def tool_calls(self):
        """complete calls: [(name, arguments as JSON text)]. A parameter's value is JSON if it parses as such, unless
        the tool's schema says it is a string (README-tokenizer.md)."""
        out = []
        for body, closed in self.calls:
            m = CALL_RE.fullmatch(f"{CALL_O}{body}{CALL_C}") if closed else None
            if not m: continue
            props = ((self.tools.get(m["name"]) or {}).get("parameters") or {}).get("properties") or {}
            args = {}
            for p in PARAMETER_RE.finditer(m["body"]):
                k, v = p["key"], p["value"]
                if (props.get(k) or {}).get("type") == "string":
                    args[k] = v
                    continue
                try: args[k] = json.loads(v)
                except ValueError: args[k] = v
            out.append((m["name"], json.dumps(args, ensure_ascii=False)))
        return out
