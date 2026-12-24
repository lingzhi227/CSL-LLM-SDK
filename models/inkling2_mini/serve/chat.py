"""Chat messages to prompt ids and back, in the format of Inkling 2 Mini. Standard library only: the checkpoint's chat_template.jinja is written out here (a checkpoint with another template is refused).

A prompt is a row of messages  <|message_ROLE|>[NAME]<|content_KIND|>TEXT<|end_message|> :
    the tools, if any      system, name "tool_declare", kind xml: their list as JSON
    system messages that come first
    the thinking effort    system: "Thinking effort level: 0.9", a number from 0 to 0.99, or one of the words of EFFORT
    the conversation       user, tool (with the tool's name) and model messages; everything that the model said in one turn ends with <|content_model_end_sampling|>
Nothing follows: the model itself starts with <|message_model|>. Its turn: a message of kind thinking, one of kind text, or calls of tools, <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>.
Special tokens are put in as ids and never looked for in a message's text: the same strings there are plain text.
An image, in a user's or a tool's message, is a message of its own of kind image; its text is one id per tile (images.py), which `Chat.image` makes of the part. Without it images are refused.

What stays of earlier thinking: as in the template, what the client sends back. A model message with `reasoning` (the server's own name for it) or `reasoning_content` keeps it, one without is put in without.

The ids of earlier replies: the next prompt has to continue exactly the ids that are on the wafer. Encoding the reply's text again can give others: the model may spell a word in other pieces than the tokenizer, speak in more
than one message, or be cut inside a character. So `Chat` remembers its replies (the last KEEP) and puts in a reply's own ids where a message has exactly its thinking, text and calls. Everything else is encoded as the template
says; if it differs from what is on the wafer, framework/serve/session.py goes back to its checkpoint before the reply and feeds only that again.
"""
import hashlib
import json
from collections import deque
from pathlib import Path
from typing import List

from framework.serve.bpe import Stream, Tokenizer

TEMPLATE = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"           # sha256 of chat_template.jinja
EFFORT = dict(none=0.0, minimal=0.1, low=0.2, medium=0.7, high=0.9, xhigh=0.99, max=0.99)
ROLE = dict(user="<|message_user|>", assistant="<|message_model|>", system="<|message_system|>", developer="<|message_system|>", tool="<|message_tool|>")
TEXT, THINKING, XML, CALL, IMAGE = "<|content_text|>", "<|content_thinking|>", "<|content_xml|>", "<|content_invoke_tool_json|>", "<|content_image|>"
IMAGES = ("image_url", "input_image", "image")
END, STOP = "<|end_message|>", "<|content_model_end_sampling|>"
STOPS = (STOP, "<|endoftext|>", "<|message_user|>")                    # the model ends with the first one; the others would mean that it has left its turn
KEEP = 1000                                                            # replies; a conversation that fits the context seldom has more


def dumps(x, sort=False): return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=sort)


def level(effort) -> str:
    """the thinking effort as the template writes it"""
    if isinstance(effort, str):
        if effort.strip() not in EFFORT: raise ValueError(f"unknown reasoning_effort {effort!r}: one of {', '.join(EFFORT)}, or a number from 0 to 0.99")
        effort = EFFORT[effort.strip()]
    x = float(effort)
    if not 0 <= x <= 0.99: raise ValueError("reasoning_effort must be from 0 to 0.99")
    return "0" if x == 0 else str(x)


def parts(content) -> list:
    """a message's content: every part becomes a message of its own; an image stays the dict that it is"""
    if content is None: return []
    if isinstance(content, str): return [content]
    if not isinstance(content, list): raise ValueError("a message's content must be text or a list of parts")
    out = []
    for p in content:
        if isinstance(p, dict) and p.get("type") in IMAGES: out.append(p); continue
        if isinstance(p, dict) and p.get("type", "text") not in ("text", "input_text", "output_text"): raise ValueError(f"this service takes text and images, not {p['type']!r}")
        out.append(p if isinstance(p, str) else p["text"])
    if not all(isinstance(t, (str, dict)) for t in out): raise ValueError("a part's text must be text")
    return out


def calls_of(m):
    """[(name, arguments as a dict)] of an assistant message"""
    out = []
    for t in m.get("tool_calls") or ():
        a = t["function"].get("arguments") or {}
        a = json.loads(a) if isinstance(a, str) else a
        if not isinstance(t["function"]["name"], str) or not isinstance(a, dict): raise ValueError("a tool call needs a name and an object of arguments")
        out.append((t["function"]["name"], a))
    return out


def key(thinking, text, calls): return thinking, text, dumps(calls, True)


class Chat:
    """image(part) -> ids of an image's tokens, from its part of the message"""

    def __init__(self, model_dir, image=None):
        self.image = image
        d = Path(model_dir)
        if hashlib.sha256((d / "chat_template.jinja").read_bytes()).hexdigest() != TEMPLATE: raise ValueError(f"{d}: not the chat template that this module writes out")
        self.tok = Tokenizer(d / "tokenizer.json")
        self.id = self.tok.special
        self.special, self.stops = set(self.id.values()), tuple(self.id[s] for s in STOPS)
        self.replies = deque(maxlen=KEEP)

    def message(self, role, kind, text, name="") -> List[int]: return [self.id[ROLE[role]], *self.tok.encode_text(name), self.id[kind], *self.tok.encode_text(text), self.id[END]]

    def picture(self, role, part, name="") -> List[int]:
        if role not in ("user", "tool"): raise ValueError("images are taken in user and tool messages only")
        if self.image is None: raise ValueError("this service was started without an image encoder: it takes text only")
        return [self.id[ROLE[role]], *self.tok.encode_text(name), self.id[IMAGE], *self.image(part), self.id[END]]

    def prompt(self, messages, tools=None, reasoning_effort=None) -> List[int]:
        """messages, tools: as the API has them. reasoning_effort: None is the template's default"""
        own = {key(r.text("analysis"), r.text("final"), r.calls()): r for r in list(self.replies) if r.ids}
        names = {t.get("id"): t["function"]["name"] for m in messages for t in m.get("tool_calls") or ()}
        out, effort = [], self.message("system", TEXT, f"Thinking effort level: {level(0.9 if reasoning_effort is None else reasoning_effort)}")
        if tools:
            f = [(t, t.get("function", t)) for t in tools]
            out += self.message("system", XML, dumps([dict(description=x.get("description") or "", name=x["name"], parameters=x.get("parameters") or {}, type=t.get("type") or "function") for t, x in f], True), "tool_declare")
        for m in messages:
            role, texts = m["role"], parts(m.get("content"))
            if role not in ROLE: raise ValueError(f"unknown role {role!r}")
            if effort and role not in ("system", "developer"): out += effort; effort = None
            if role != "assistant":
                name = (m.get("name") or names.get(m.get("tool_call_id")) or "") if role == "tool" else ""
                for t in texts: out += self.message(role, TEXT, t, name) if isinstance(t, str) else self.picture(role, t, name)
                continue
            if any(isinstance(t, dict) for t in texts): raise ValueError("images are taken in user and tool messages only")
            thinking, calls, name = m.get("reasoning") or m.get("reasoning_content") or "", calls_of(m), m.get("name") or ""
            r = own.get(key(thinking, "".join(texts), calls))
            if r: out += r.closed(); continue
            if thinking: out += self.message(role, THINKING, thinking, name)
            if isinstance(m.get("content"), list) or (texts and (texts[0] or not (thinking or calls))):
                for t in texts: out += self.message(role, TEXT, t, name)
            for n, a in calls: out += self.message(role, CALL, '{"name":' + dumps(n) + ',"args":{' + ",".join(f"{dumps(k)}:{dumps(a[k])}" for k in sorted(a)) + "}}", n)
            out.append(self.id[STOP])
        return out + (effort or [])

    def reply(self) -> "Reply":
        r = Reply(self)
        self.replies.append(r)
        return r


class Reply:
    """The model's turn, id by id. push() returns the new text as (channel, text) pieces: "analysis" (the thinking) and "final"; calls of tools are kept back until they are complete."""

    def __init__(self, chat):
        self.ids: List[int] = []                                       # without the stop token
        self.finish = None                                             # "stop"; None: cut by a limit
        self.said = []                                                 # [channel, text, name] of every message
        self._c, self._stream = chat, Stream(chat.tok)
        self._open = None                                              # the message that is coming: None between two, "head" up to its kind, then "text"
        self._head, self._name = 0, ""                                 # ids before that message; the name in its head

    def push(self, ids):
        out, sp, special = [], self._c.id, self._c.special
        for t in ids:
            if t in self._c.stops:
                self.finish = "stop"
                self._put(self._stream.flush(), out)
                break
            self.ids.append(t)
            if t not in special: self._put(self._stream.push([t]), out); continue
            self._put(self._stream.flush(), out)
            if t == sp[ROLE["assistant"]]: self._open, self._head, self._name = "head", len(self.ids) - 1, ""
            elif t == sp[END]: self._open = None
            elif self._open == "head":                                 # the message's kind
                channel = "analysis" if t == sp[THINKING] else "call" if t == sp[CALL] else "final"
                again = channel != "call" and any(c == channel for c, *_ in self.said)
                self.said.append([channel, "", self._name])
                self._open = "text"
                if again: self._put("\n\n", out)                       # (a second message of the kind)
        return out

    def _put(self, text, out):
        if self._open == "head": self._name += text; return
        if not text: return
        if not self.said: self.said.append(["final", "", ""])          # (a model that does not start with a message)
        self.said[-1][1] += text
        if self.said[-1][0] != "call": out.append((self.said[-1][0], text))

    def text(self, channel) -> str: return "".join(t for c, t, _ in self.said if c == channel)

    def calls(self):
        """complete calls of tools: [(name, arguments)]"""
        out = []
        for c, t, name in self.said:
            if c != "call": continue
            try: v = json.loads(t)
            except ValueError: continue                                # (not complete, or not JSON)
            if isinstance(v, dict) and isinstance(v.get("args"), dict): out.append((v.get("name") or name, v["args"]))
        return out

    def tool_calls(self): return [(n, dumps(a)) for n, a in self.calls()]

    def closed(self) -> List[int]:
        """the turn's ids as history: a reply that was cut gets its ends"""
        ids = self.ids[:self._head] if self._open == "head" else self.ids + [self._c.id[END]] * (self._open == "text")
        return ids + [self._c.id[STOP]]
