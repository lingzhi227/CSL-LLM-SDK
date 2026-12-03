"""Chat messages to prompt ids and back, in the model's own format (harmony), with the checkpoint's chat template and tokenizer.

Prompt: the checkpoint's chat_template.jinja renders the messages; the special tokens it writes become ids, the same strings inside a
message's text do not (they are plain text there).
Reply: the model writes messages `[<|start|>assistant] [to=X] <|channel|>NAME [to=X] [<|constrain|>json] <|message|> TEXT` ended by <|end|>
(another message follows), <|return|> (the answer is complete) or <|call|> (a tool call). `Reply` follows the ids one by one and says
what text belongs to which channel.
"""
import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from framework.serve.bpe import Stream, Tokenizer

HIDE = ""                                       # stands for "<|" in message text while the template is rendered


class Harmony:
    def __init__(self, model_dir):
        import jinja2
        d = Path(model_dir)
        self.tok = Tokenizer(d / "tokenizer.json")
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda v, indent=None, **_: json.dumps(v, ensure_ascii=False, indent=indent)

        def fail(message):
            raise ValueError(message)

        env.globals.update(raise_exception=fail, strftime_now=lambda f: datetime.datetime.now().strftime(f))
        self.template = env.from_string((d / "chat_template.jinja").read_text(encoding="utf-8"))
        self.id = self.tok.special

    def render(self, messages, tools=None, reasoning_effort="medium") -> str:
        def hide(v):
            if isinstance(v, str):
                return v.replace("<|", HIDE)
            if isinstance(v, dict):
                return {k: hide(x) for k, x in v.items()}
            return [hide(x) for x in v] if isinstance(v, list) else v

        kw = dict(tools=hide(tools)) if tools else {}
        return self.template.render(messages=hide(messages), add_generation_prompt=True, reasoning_effort=reasoning_effort, **kw)

    def encode(self, rendered: str) -> List[int]:
        out = []
        for k, part in enumerate(self.tok._cut.split(rendered)):
            if k % 2:
                out.append(self.id[part])
            elif part:
                out += self.tok.encode_text(part.replace(HIDE, "<|"))
        return out

    def prompt(self, messages, tools=None, reasoning_effort="medium") -> List[int]:
        return self.encode(self.render(messages, tools, reasoning_effort))


@dataclass
class Message:
    channel: str = ""
    to: Optional[str] = None                          # recipient of a tool call, e.g. functions.get_weather
    text: str = ""


@dataclass
class Reply:
    """The model's reply, id by id. push() returns (channel, new text) pieces; `messages` holds everything so far."""
    h: Harmony
    messages: List[Message] = field(default_factory=list)
    finish: Optional[str] = None                      # "stop", "tool_calls"; None: cut by a limit

    def __post_init__(self):
        self._head, self._body = [], None             # ids of the header under way; text stream of the body

    def push(self, ids):
        out, sp = [], self.h.id
        for t in ids:
            if self._body is None:                    # header
                if t == sp["<|message|>"]:
                    self.messages.append(self._header())
                    self._body = Stream(self.h.tok)
                elif t in (sp["<|return|>"], sp["<|endoftext|>"]):
                    self.finish = "stop"
                else:
                    self._head.append(t)
                continue
            m = self.messages[-1]
            if t in (sp["<|end|>"], sp["<|return|>"], sp["<|call|>"], sp["<|endoftext|>"], sp["<|start|>"]):
                text = self._body.flush()
                self._head, self._body = [], None
                if t == sp["<|call|>"]:
                    self.finish = "tool_calls"
                elif t in (sp["<|return|>"], sp["<|endoftext|>"]):
                    self.finish = "stop"
            else:
                text = self._body.push([t])
            m.text += text
            if text:
                out.append((m.channel, text))
        return out

    def _header(self) -> Message:
        sp, words, channel, section = self.h.id, [], "", []
        for t in self._head + [sp["<|message|>"]]:
            if t in (sp["<|start|>"], sp["<|channel|>"], sp["<|constrain|>"], sp["<|message|>"]):
                words.append(self.h.tok.decode(section))
                section = []
                if t == sp["<|channel|>"]:
                    words.append(None)                # the next section starts with the channel's name
            else:
                section.append(t)
        for a, b in zip(words, words[1:]):
            if a is None and b:
                channel = b.split()[0]
        to = next((w[3:] for s in words if s for w in s.split() if w.startswith("to=")), None)
        return Message(channel, to)

    def text(self, channel) -> str:
        return "".join(m.text for m in self.messages if m.channel == channel and not m.to)

    def tool_calls(self):
        """Complete calls to the caller's functions: [(name, arguments text)]."""
        ms = self.messages if self.finish else self.messages[:-1]
        return [(m.to.split(".", 1)[-1], m.text) for m in ms if m.to and m.to.startswith("functions.")]
