"""Chat messages to prompt ids and back, in Muse Glimmer's own format. Standard library only.

Prompt: what the checkpoint's chat_template.jinja writes, written out here (another template is refused; models/muse/tests/check_chat.py compares the two):
    <bos> <|start|>system<|message|> TEXT, reasoning strength, tools, recipients <|eot|>
    <|start|>user<|message|> TEXT <|eot|>
    <|start|>assistant to=self<|message|> REASONING <|eom|> <|start|>assistant to=user<|message|> ANSWER <|eot|>
    <|start|>assistant to=TOOL<|message|> CALL <|eot|> <|start|>tool TOOL<|message|> RESULT <|eot|>  ...  <|start|>assistant
Control tokens are put in as ids and never looked for in a message. The official tokenizer reads the rendered text as a whole: there a message that contains "<|eot|>" ends itself, and what
follows can pose as another role. Here the same characters are plain text.

The template keeps the reasoning of every reply, if the messages contain it (`reasoning_content`, or `reasoning` as the server calls it). Clients that do not send it back drop it.

Reply: up to <|eot|> or <|end_of_text|>. Messages to self are reasoning (channel "analysis"), to the user the answer ("final"), to anybody else tool calls.

The ids of earlier replies: the next prompt should continue the ids that are on the wafer, but the model sometimes spells a word in other pieces than the tokenizer. So Chat remembers its replies and
puts in a reply's own ids where a message has exactly its text.
"""
import datetime
import hashlib
import json
import re
import threading
from functools import lru_cache
from pathlib import Path

from framework.serve.bpe import Stream, Tokenizer

TEMPLATE = "a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99"                # sha256 of chat_template.jinja
STRENGTHS = ("low", "medium", "high", "xhigh")                                               # (the model card)
KEEP = 2_000_000                                                                             # ids of earlier replies
IMAGES = ("image", "image_url", "input_image", "video", "video_url")

CALL = '<atem:function_calls>\n<atem:invoke name="{}">\n{}</atem:invoke>\n</atem:function_calls>'
ARG = '<atem:parameter name="{}">{}</atem:parameter>\n'
TOOLS = (
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
    + CALL.format("$FUNCTION_NAME", ARG.format("$PARAMETER_NAME", "$PARAMETER_VALUE") + "...\n") + "\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. "
    "The output is not expected to be valid XML and is parsed with regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
    "// Tool metadata\n")
EXAMPLE = (
    "\n\nHere's an example of how to call a function in the tool set:\n"
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
    "to=example_tool_name.example_function_name\n\n"
    + CALL.format("example_tool_name.example_function_name", ARG.format("example_parameter_1", "value_1")
                  + ARG.format("example_parameter_2", 'This is the value for the second parameter\nthat can span\n"multiple" lines\n')))


def js(v): return json.dumps(v, ensure_ascii=False)


def value(v):
    """An argument of a call as the template writes it"""
    return v if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else "null" if v is None else js(v) if isinstance(v, (dict, list)) else str(v)


def text_of(m):
    """The content of a message as text"""
    c = m.get("content")
    if isinstance(c, list):
        for p in c:
            kind = p.get("type") if isinstance(p, dict) else p
            if kind in IMAGES: raise ValueError(f"this service runs the text model only: it cannot read a content part of type {kind!r}")
            if kind not in ("text", "input_text", "output_text") or not isinstance(p.get("text"), str): raise ValueError(f"a content part must be text, not {kind!r}")
        return "".join(p["text"] for p in c)
    if c is None and m["role"] == "assistant": return ""
    if not isinstance(c, str): raise ValueError(f"the content of a message (role {m['role']}) must be text")
    return c


def clean_tools(tools):
    """[dict(name, description, parameters)] of the API's `tools`. The template fails without a description or parameters; here they are empty then."""
    out = []
    if not isinstance(tools or [], list): raise ValueError("tools must be a list")
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) and t.get("type", "function") == "function" else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not re.fullmatch(r'[^\s"<>]+', f["name"]): raise ValueError("a tool must be {type: function, function: {name, description, parameters}}")
        q = f.get("parameters") or dict(type="object", properties={})
        if not isinstance(q, dict) or not isinstance(q.get("properties") or {}, dict): raise ValueError(f"the parameters of tool {f['name']} must be a JSON schema of an object")
        out.append(dict(name=f["name"], description=f.get("description") or "", parameters=q))
    return out


def clean(messages):
    """The API's messages as the template wants them"""
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"unknown role {m.get('role')!r}" if isinstance(m, dict) else "a message must be an object with a role and content")
        n = dict(role="system" if m["role"] == "developer" else m["role"], content=text_of(m))
        if m["role"] == "tool": n.update(name=m.get("name"), tool_call_id=m.get("tool_call_id"))
        if m["role"] == "assistant":
            think = m.get("reasoning_content") or m.get("reasoning") or ""
            if not isinstance(think, str): raise ValueError("reasoning must be text")
            calls = []
            for c in m.get("tool_calls") or []:
                a = c["function"].get("arguments") or {}
                a = json.loads(a) if isinstance(a, str) else a
                if not isinstance(a, dict) or not isinstance(c["function"]["name"], str): raise ValueError("a tool call needs a name and, as arguments, a JSON object")
                calls.append(dict(id=c.get("id"), name=c["function"]["name"], arguments=a))
            n["reasoning_content"] = think
            if calls and n["content"]:                                 # the template drops the content of a message with calls; what was said before them is a message of its own
                out.append(dict(n, end_turn=False))
                n = dict(role="assistant", content="")
            n["tool_calls"] = calls
        out.append(n)
    return out


class Chat:
    """model_dir: tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json of the checkpoint (no weights)"""

    def __init__(self, model_dir):
        d = Path(model_dir)
        if hashlib.sha256((d / "chat_template.jinja").read_bytes()).hexdigest() != TEMPLATE: raise ValueError(f"{d}/chat_template.jinja: not the template that models/muse/serve/chat.py implements")
        self.tok, conf = Tokenizer(d / "tokenizer.json"), json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.stops = tuple(json.loads((d / "generation_config.json").read_text())["eos_token_id"])
        self.max_positions = conf["model_max_length"]
        self.bos, self.start, self.message, self.eom, self.eot = (self.tok.special[t] for t in (conf["bos_token"], "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))
        calls = conf["response_template"]["fields"]["tool_calls"]                            # how the checkpoint's own files say that a call is to be read
        self.call_open, self.call_close, self.call_arg = re.compile(calls["open_pattern"]), calls["close"], re.compile(calls["content_args"]["tag_pattern"], re.DOTALL)
        ids = lambda t: tuple(self.tok.encode_text(t))
        self._long, self._short = lru_cache(64)(ids), lru_cache(8192)(ids)                   # every request brings the whole conversation again
        self._said, self._kept, self._lock = {}, 0, threading.Lock()                         # text of a reply -> its ids, the last used last

    # ---- prompt ----
    def render(self, messages, tools=None, reasoning_strength=None, current_date=None, knowledge_cutoff=None, tool_namespace_descriptions=None, response_format=None):
        """Text and control tokens (as ids) in order"""
        strength, date = reasoning_strength or "high", current_date or datetime.date.today().isoformat()            # (both as the template)
        if strength not in STRENGTHS: raise ValueError(f"reasoning effort {strength!r}: this model knows {', '.join(STRENGTHS)}")
        msgs, tools = clean(messages), clean_tools(tools)
        strength = f"\n\nReasoning strength: {strength}."
        rest = ""
        if response_format and response_format.get("type") == "json_schema":                 # (asked for, not enforced: the choice of the next token is on the wafer)
            rest += "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: " + js(response_format["json_schema"]["schema"])
        spaces = list(dict.fromkeys(t["name"].split(".")[0] for t in tools))
        if tools:
            about = tool_namespace_descriptions or {}
            rest += "\n\n" + TOOLS + "".join(f'{{"name": {js(s)}, "description": {js(about.get(s, ""))}}}\n' for s in spaces) + "// Function schemas"
            rest += "".join(f'\n{{"name": {js(t["name"])}, "description": {js(t["description"])}, "parameters": {js(t["parameters"])}}}' for t in tools) + EXAMPLE
        rest += "\n\n# Valid recipients: " + ", ".join(f'"{r}"' for r in ["self", *(s + ".*" for s in spaces), "user"]) + "."

        out = [self.bos]
        say = lambda head, body, end: out.extend((self.start, head, self.message, body, end))
        if not any(m["role"] == "system" for m in msgs):
            say("system", f"You are a helpful AI assistant.\nKnowledge cutoff: {knowledge_cutoff or '2026-01-04'}.\nCurrent date: {date}." + strength + rest, self.eot)
        names = {c["id"]: c["name"] for m in msgs for c in m.get("tool_calls", ()) if c["id"] is not None}
        for i, m in enumerate(msgs):
            role, text = m["role"], m["content"]
            last = self.eom if i + 1 < len(msgs) and msgs[i + 1]["role"] == role else self.eot
            if role == "system":
                for a, b in (("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"), ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")): text = text.replace(a, b)
                say(role, text + ("" if "reasoning strength" in text.lower() else strength) + rest, self.eot)
            elif role == "user": say(role, text, self.eot)
            elif role == "tool":
                name = m["name"] or names.get(m["tool_call_id"], m["tool_call_id"] or "")
                say(f"tool {name}", f'<tool_output name="{name}">\n{text}\n</tool_output>', self.eot)
            else:
                if i == 0 or msgs[i - 1]["role"] != role: a = len(out)
                if m.get("reasoning_content"): say("assistant to=self", m["reasoning_content"], self.eom)
                calls = m.get("tool_calls") or []
                for k, c in enumerate(calls):
                    say(f"assistant to={c['name']}", CALL.format(c["name"], "".join(ARG.format(k_, value(v)) for k_, v in c["arguments"].items())), last if k == len(calls) - 1 else self.eom)
                if not calls: say("assistant to=user", text, self.eot if m.get("end_turn", True) else self.eom)
                if i + 1 == len(msgs) or msgs[i + 1]["role"] != role: out[a:] = self._own(out[a:])
        return out + [self.start, "assistant"]

    def encode(self, parts):
        out, text = [], ""
        for p in [*parts, None]:
            if isinstance(p, str): text += p
            else:
                if text: out += (self._long if len(text) > 2000 else self._short)(text)
                text = ""
                if p is not None: out.append(p)
        return out

    def prompt(self, messages, tools=None, reasoning_effort=None, **options): return self.encode(self.render(messages, tools, reasoning_effort, **options))

    # ---- replies ----
    def reply(self, tools=None, stop=()): return Reply(self, clean_tools(tools), stop)

    @staticmethod
    def _key(parts): return tuple(p for p in parts if p != "")

    def remember(self, reply):
        """A reply is complete: its ids, should it come back in a message. The wafer has them behind "<|start|>assistant"; a reply that was cut is closed as the template does."""
        ids = [t for t in reply.ids if t not in self.stops]
        key, text = [], []
        for t in [*ids, self.eot]:
            if t in (self.start, self.message, self.eom, self.eot):
                key += [self.tok.decode(text), t]
                text = []
            else: text.append(t)
        key = self._key(key)
        with self._lock:
            self._kept += len(ids) - len(self._said.pop(key, ()))
            self._said[key] = tuple(ids)
            while self._kept > KEEP: self._kept -= len(self._said.pop(next(iter(self._said))))

    def _own(self, parts):
        """parts of an assistant's turn, from <|start|> "assistant to=.." on: the reply's own ids, if it was one"""
        key = self._key([parts[1][len("assistant"):], *parts[2:]])
        with self._lock:
            ids = self._said.pop(key, None)
            if ids is None: return parts
            self._said[key] = ids
        return [self.start, "assistant", *ids, self.eot]


def json_types(schema):
    """The JSON types that a schema allows; None: any or unknown"""
    if not isinstance(schema, dict): return None
    if "type" in schema: return {schema["type"]} if isinstance(schema["type"], str) else set(schema["type"])
    for k in ("anyOf", "oneOf"):
        if k in schema:
            kinds = [json_types(s) for s in schema[k]]
            return None if None in kinds else set().union(*kinds)
    if "enum" in schema: return {type_of(v) for v in schema["enum"]}
    return None


def type_of(v): return "boolean" if isinstance(v, bool) else {str: "string", int: "integer", float: "number", dict: "object", list: "array", type(None): "null"}[type(v)]


def no_constant(name): raise ValueError(name)                          # NaN, Infinity: not JSON


def parse_value(text, schema):
    """An argument as the model wrote it. Without a schema as the checkpoint's response_template says: JSON if it is JSON, else text. But a string parameter is never read as JSON ("2027" stays a string)."""
    kinds = json_types(schema)
    try: v = json.loads(text, parse_constant=no_constant)
    except (ValueError, RecursionError): return text
    if kinds is None: return v
    k = type_of(v)
    return v if k != "string" and (k in kinds or k == "integer" and "number" in kinds) or "string" not in kinds else text


class Reply:
    """The model's reply, id by id. push() returns the new text as [(channel, text)], text(channel) all of it so far.
    stop: strings that end the answer (not part of it); `stopped` is true then and the turn can be ended."""

    def __init__(self, chat, tools=(), stop=()):
        self.chat, self.stop, self.stopped = chat, tuple(stop), False
        self.params = {t["name"]: t["parameters"].get("properties") or {} for t in tools}
        self.ids, self.finish = [], None                               # "stop"; None: cut by a limit
        self.said = dict(analysis="", final="")
        self.calls = []                                                # (name, arguments as JSON text)
        self._head, self._to, self._body = [], None, None              # ids of the header; the recipient; text stream of the message under way (None: still in the header)
        self._held = ""                                                # tool call under way, or the end of the answer that may be the beginning of a stop string
        self._gap = dict(analysis="", final="")                        # between two messages of one channel

    def push(self, ids):
        c, out = self.chat, []
        for t in ids:
            if self.finish: break
            self.ids.append(t)
            if t in c.stops: self.finish = "stop"
            if t in c.stops or t in (c.eom, c.start):
                if self._body: out += self._text(self._body.flush()) + self._end()
                self._head, self._body = [], None
            elif self._body: out += self._text(self._body.push([t]))
            elif t == c.message:
                to = re.search(r"to=(\S+)", c.tok.decode(self._head))
                self._to, self._body, self._held = to[1] if to else "user", Stream(c.tok), ""
            else: self._head.append(t)
        return out

    def close(self):
        """The turn is over, also if it was cut: the rest of the text"""
        out = self._text(self._body.flush()) if self._body else []
        if self._body and self._to == "user": out += self._say("final", self._held)
        self._body, self._held = None, ""
        return out

    def text(self, channel): return self.said.get(channel, "")
    def tool_calls(self): return self.calls

    def _say(self, channel, text):
        if not text or self.stopped and channel == "final": return []
        text, self._gap[channel] = self._gap[channel] + text, ""
        self.said[channel] += text
        return [(channel, text)]

    def _text(self, text):
        if self._to == "self": return self._say("analysis", text)
        self._held += text
        if self._to != "user": return []
        at = min((i for i in (self._held.find(s) for s in self.stop) if i >= 0), default=-1)
        if at >= 0:
            out, self._held = self._say("final", self._held[:at]), ""
            self.stopped = True
            return out
        keep = max((n for s in self.stop for n in range(1, len(s)) if self._held.endswith(s[:n])), default=0)
        n = len(self._held) - keep
        new, self._held = self._held[:n], self._held[n:]
        return self._say("final", new)

    def _end(self):
        """A message is complete"""
        out, held = [], self._held
        self._held = ""
        if self._to == "user": out = self._say("final", held)
        elif self._to != "self":
            calls = self._calls(held)
            self.calls += calls
            if not calls: out = self._say("final", held)               # (not a call after all: nothing the model wrote is lost)
        for ch in self.said: self._gap[ch] = "\n\n" if self.said[ch] else ""
        return out

    def _calls(self, text):
        c, out, at = self.chat, [], 0
        while True:
            m = c.call_open.search(text, at)
            if not m: return out
            args, at = {}, m.end()
            while True:
                p = c.call_arg.match(text, re.compile(r"\s*").match(text, at).end())
                if not p: break
                args[p["key"]] = parse_value(p["value"], self.params.get(m["name"], {}).get(p["key"]))
                at = p.end()
            end = text.find(c.call_close, at)
            if end < 0: return out
            out.append((m["name"], js(args)))
            at = end + len(c.call_close)
