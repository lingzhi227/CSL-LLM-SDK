"""Chat messages to prompt ids and back, in the format of DeepSeek-V2-Lite-Chat. Standard library only.

Prompt: what the chat template in the checkpoint's tokenizer_config.json gives, written out here (a checkpoint with another template is refused):
    <bos> [SYSTEM\\n\\n] User: TEXT\\n\\nAssistant: TEXT<eos>User: TEXT\\n\\n ... Assistant:
The two special tokens are put in as ids and never looked for in a message: the same strings in a message are plain text.
Reply: text up to <eos>, all of it in the channel "final" (the model has no reasoning channel and no format for tools).

The space behind "Assistant:" belongs to the reply's first token, while the template writes it itself: `Reply` drops that one space, so a client that
sends the text back gets the template's prompt.

The ids of earlier replies: the next prompt has to continue exactly the ids that are on the wafer, prompt and generated. Encoding the reply's text
again can give others: the model may spell a word in other pieces than the tokenizer, may not start with a space, or was cut inside a character. So
`Chat` remembers its replies (the last KEEP) and puts in a reply's own ids where a message has exactly its text. A text it does not know, for example
of a reply that the client stopped or changed, is encoded as the template says; then framework/serve/session.py goes back to its checkpoint before the
reply and feeds only that again.
"""
import hashlib
import json
from collections import deque
from pathlib import Path
from typing import List

from framework.serve.bpe import Stream, Tokenizer
from models.deepseek_v2_lite.config import DSV2LITE as C

TEMPLATE = "8aeba567270fa9a8d5372caf4b04affea947c4421d96adc01e3ff94021b0ae8e"           # sha256 of the chat template above
KEEP = 1000                                                            # replies; a conversation that fits the context seldom has more


class Chat:
    def __init__(self, model_dir):
        d = Path(model_dir)
        self.tok = Tokenizer(d / "tokenizer.json")
        conf = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
        ids = [self.tok.special.get(conf[k]["content"]) for k in ("bos_token", "eos_token")]
        if hashlib.sha256(conf["chat_template"].encode()).hexdigest() != TEMPLATE or ids != [C.bos, C.eos[0]]:
            raise ValueError(f"{d}: not the chat template and special tokens of {C.name}")
        self.replies = deque(maxlen=KEEP)

    def prompt(self, messages, tools=None, reasoning_effort=None) -> List[int]:
        if tools or any(m.get("tool_calls") or m["role"] in ("tool", "function") for m in messages):
            raise ValueError("this model has no format for tools: send neither `tools` nor tool messages")
        own = {r.final: r.ids for r in list(self.replies) if r.ids}
        out, text = [C.bos], ""
        for m in messages:
            role, content = m["role"], m["content"]
            if not isinstance(content, str):
                raise ValueError("a message's content must be text")
            if role in ("system", "developer"):
                text += content + "\n\n"
            elif role == "user":
                text += "User: " + content + "\n\n"
            elif role == "assistant":
                ids = own.get(content)
                out += self.tok.encode_text(text + "Assistant:" + ("" if ids else " " + content)) + (ids or []) + [C.eos[0]]
                text = ""
            else:
                raise ValueError(f"unknown role {role!r}")
        return out + self.tok.encode_text(text + "Assistant:")

    def reply(self) -> "Reply":
        r = Reply(self.tok)
        self.replies.append(r)
        return r


class Reply:
    """The model's reply, id by id. push() returns the new text as [("final", text)]."""

    def __init__(self, tok):
        self.ids: List[int] = []                                       # without <eos>
        self.final, self.finish = "", None                             # "stop"; None: cut by a limit
        self._tok, self._stream, self._start = tok, Stream(tok), True

    def push(self, ids):
        new = ""
        for t in ids:
            if t in C.eos:
                self.finish = "stop"
                new += self._stream.flush()
                break
            self.ids.append(t)
            if t in self._tok.bytes and t != C.bos:                    # the head has 2,398 rows more than the vocabulary
                new += self._stream.push([t])
        if new and self._start:
            new, self._start = new[1:] if new[0] == " " else new, False
        self.final += new
        return [("final", new)] if new else []

    def text(self, channel) -> str:
        return self.final if channel == "final" else ""

    def tool_calls(self):
        return []
