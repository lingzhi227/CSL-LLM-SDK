"""Chat messages to prompt ids and back, in Gemma 4's own format, with the checkpoint's chat template and tokenizer.

Prompt: the checkpoint's chat_template.jinja renders the messages; the special tokens it writes become ids, the same strings inside a message's text do not (they are plain text there).
Reply: [<|channel>thought TEXT <channel|>] TEXT [<|tool_call>call:NAME{ARGUMENTS}<tool_call|> ..] ended by <turn|>, or by <|tool_response> after a tool call. `Reply` follows the ids one by one and says
what text belongs to which channel: "analysis" (the model's thoughts) or "final".
Thinking is on for reasoning_effort "high" and off for "low" and "none"; any other value, or none, takes the default `think` (off unless the server runs with --think).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from framework.serve.bpe import Stream
from models.gemma4.serve.bpe import Tokenizer

HIDE = ""                                         # stands for "<" in message text while the template is rendered


class Chat:
    def __init__(self, model_dir, think=False):
        import jinja2
        d = Path(model_dir)
        self.tok, self.think = Tokenizer(d / "tokenizer.json"), think
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda v, indent=None, **_: json.dumps(v, ensure_ascii=False, indent=indent)

        def fail(message): raise ValueError(message)
        env.globals.update(raise_exception=fail)
        self.template = env.from_string((d / "chat_template.jinja").read_text(encoding="utf-8"))
        self.id = self.tok.special

    def render(self, messages, tools=None, reasoning_effort="") -> str:
        def hide(v):
            if isinstance(v, str): return v.replace("<", HIDE)
            if isinstance(v, dict): return {k: hide(x) for k, x in v.items()}
            return [hide(x) for x in v] if isinstance(v, list) else v
        think = {"none": False, "low": False, "high": True}.get(reasoning_effort, self.think)
        return self.template.render(messages=hide(messages), tools=hide(tools) if tools else None, add_generation_prompt=True, enable_thinking=think, bos_token="<bos>")

    def encode(self, rendered: str) -> List[int]:
        out = []
        for k, part in enumerate(self.tok._cut.split(rendered)):
            if k % 2: out.append(self.id[part])
            elif part: out += self.tok.encode_text(part.replace(HIDE, "<"))
        return out

    def prompt(self, messages, tools=None, reasoning_effort="") -> List[int]: return self.encode(self.render(messages, tools, reasoning_effort))

    def tail(self, ids) -> int:
        """How many of the prompt's last tokens will not be in the history: without thinking the template ends with an empty thought, which it leaves out when the answer is history."""
        n = len(self.encode("<|channel>thought\n<channel|>"))
        return n if ids[-n:] == self.encode("<|channel>thought\n<channel|>") else 1

    def reply(self): return Reply(self)


@dataclass
class Reply:
    """The model's reply, id by id. push() returns (channel, new text) pieces."""
    h: Chat
    parts: List[list] = field(default_factory=list)       # [channel, text]: "analysis", "final", "call"
    finish: Optional[str] = None                          # "stop", "tool_calls"; None: cut by a limit

    def __post_init__(self): self._head, self._stream = None, Stream(self.h.tok)

    def _add(self, channel, text, out):
        if not text: return
        if not self.parts or self.parts[-1][0] != channel: self.parts.append([channel, ""])
        self.parts[-1][1] += text
        if channel != "call": out.append((channel, text))

    @property
    def channel(self): return self.__dict__.setdefault("_channel", "final")

    def push(self, ids):
        out, sp = [], self.h.id
        for t in ids:
            if t in (sp["<|channel>"], sp["<channel|>"], sp["<|tool_call>"], sp["<tool_call|>"], sp["<turn|>"], sp["<eos>"], sp["<|tool_response>"]):
                self._add(self.channel, self._stream.flush(), out)
                if t == sp["<|channel>"]: self.__dict__["_channel"], self._head = "analysis", ""
                elif t == sp["<|tool_call>"]: self.__dict__["_channel"] = "call"; self.parts.append(["call", ""])
                elif t in (sp["<channel|>"], sp["<tool_call|>"]): self.__dict__["_channel"] = "final"
                else: self.finish = "tool_calls" if self.tool_calls() else "stop"
                continue
            text = self._stream.push([t])
            if self._head is not None:                    # the channel's name, up to the line's end
                self._head += text
                if "\n" not in self._head: continue
                text, self._head = self._head.split("\n", 1)[1], None
            self._add(self.channel, text, out)
        return out

    def text(self, channel) -> str: return "".join(t for c, t in self.parts if c == channel).strip("\n" if channel == "analysis" else None)

    def tool_calls(self):
        """Complete calls: [(name, arguments as JSON text)]"""
        out = []
        for c, t in self.parts:
            if c != "call" or not t.startswith("call:") or not t.rstrip().endswith("}"): continue
            name, rest = t[5:].split("{", 1)
            out.append((name.strip(), json.dumps(arguments("{" + rest.rstrip()), ensure_ascii=False)))
        return out


def arguments(s):
    """Gemma's argument text, {key:<|"|>text<|"|>,n:3,list:[..]}, as Python values"""
    q = '<|"|>'
    at = 0

    def value():
        nonlocal at
        if s.startswith(q, at):
            e = s.index(q, at + len(q)); v = s[at + len(q):e]; at = e + len(q); return v
        if s[at] == "{":
            at += 1; d = {}
            while s[at] != "}":
                if s.startswith(q, at): k = value()
                else: e = s.index(":", at); k = s[at:e]; at = e
                at += 1                                   # the colon
                d[k.strip()] = value()
                if s[at] == ",": at += 1
            at += 1; return d
        if s[at] == "[":
            at += 1; v = []
            while s[at] != "]":
                v.append(value())
                if s[at] == ",": at += 1
            at += 1; return v
        e = at
        while e < len(s) and s[e] not in ",}]": e += 1
        w = s[at:e]; at = e
        try: return json.loads(w)
        except ValueError: return w
    return value()
