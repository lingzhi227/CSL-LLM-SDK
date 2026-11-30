"""Chat template, tokenizer and incremental detokenizer: the text <-> ids edges of serving.

Rendering follows the CPU reference exactly (csl-llm-sdk's models/qwen38-singlewse/reference/full/run.py): the
checkpoint's own chat_template.jinja in an immutable sandbox with trim_blocks,
lstrip_blocks and loop controls, `raise_exception`, and a `tojson` that keeps
non-ASCII text (ensure_ascii=False), then `encode(prompt, add_special_tokens=False)`.
Any difference here changes the prompt ids and so every token after them; the
sunny_morning check in tests/test_serve.py pins it.

Dependencies: jinja2 for the template (the ALCF user nodes have it in the system Python, not in the
SDK venv: `_jinja2` then imports it from the base interpreter's site-packages) and serve/bpe.py for
the tokenizer (pure Python; identical ids to the `tokenizers` module, tests/check_tokenizer.py).

Defaults: thinking off (the website wants answers, and the wafer's tok/s budget is
for the reply) and preserve_thinking on, so an earlier assistant turn re-renders as
`<think>\\n\\n</think>\\n\\n` + content, byte-identical to what that turn's prompt
ended with. That keeps the next turn's prompt ids an extension of the resident
history, which is what lets a slot prefill only the new tokens.
"""
import json
import sys
from pathlib import Path

from serve.bpe import Tokenizer

DEFAULT_RENDER = dict(tools=None, add_generation_prompt=True, enable_thinking=False, preserve_thinking=True)


def _jinja2():
    """The jinja2 sandbox module; inside a venv without jinja2, from the base interpreter's site-packages
    (appended after the venv's own paths, so nothing the venv has is shadowed)."""
    try:
        import jinja2.sandbox
        return jinja2.sandbox
    except ImportError:
        pass
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for prefix in dict.fromkeys((sys.base_prefix, "/usr/local", "/usr")):
        dirs = [Path(prefix, lib, ver, "site-packages") for lib in ("lib", "lib64")]
        if any((d / "jinja2").is_dir() for d in dirs):  # jinja2 and markupsafe may sit in lib and lib64
            sys.path.extend(str(d) for d in dirs if d.is_dir() and str(d) not in sys.path)
            break
    import jinja2.sandbox                       # ImportError here: install jinja2 (pip install jinja2)
    return jinja2.sandbox


def _environment():
    ImmutableSandboxedEnvironment = _jinja2().ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(message):
        raise ValueError(message)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    return env


class ChatFormatter:
    """messages -> prompt text -> prompt ids, with the checkpoint's template and tokenizer."""

    def __init__(self, model_dir):
        root = Path(model_dir)
        self.template = _environment().from_string((root / "chat_template.jinja").read_text())
        self.tokenizer = Tokenizer.from_file(root / "tokenizer.json")
        gen = json.loads((root / "generation_config.json").read_text())
        eos = gen["eos_token_id"]
        self.eos_ids = tuple(eos if isinstance(eos, list) else [eos])

    def render(self, messages, **options):
        """Prompt text; `options` override DEFAULT_RENDER (e.g. enable_thinking=True)."""
        return self.template.render(messages=messages, **{**DEFAULT_RENDER, **options})

    def encode(self, text):
        return self.tokenizer.encode(text)

    def prompt_ids(self, messages, **options):
        return self.encode(self.render(messages, **options))

    def decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def detokenizer(self):
        return IncrementalDetokenizer(self.tokenizer)


class IncrementalDetokenizer:
    """Streamed text for a growing list of ids, never splitting a UTF-8 character.

    Byte-level BPE splits one character (an emoji, most CJK outside the merges)
    over several ids; decoding a partial sequence ends in U+FFFD. So each push
    decodes a short window [prefix, end) and emits only the text past the window's
    already-emitted part [prefix, read), holding everything back while the decoded
    tail ends in U+FFFD (the usual vLLM scheme). Cost per token is one small decode,
    not the whole reply."""

    def __init__(self, tokenizer, skip_special_tokens=True):
        self.tokenizer = tokenizer
        self.skip = skip_special_tokens
        self.ids = []
        self.prefix = 0              # window start (ids before it are settled)
        self.read = 0                # ids up to here have been emitted as text

    def _decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=self.skip)

    def push(self, ids):
        """Add ids; return the new text (may be '' while a character is incomplete)."""
        self.ids.extend(int(t) for t in ids)
        done = self._decode(self.ids[self.prefix:self.read])
        text = self._decode(self.ids[self.prefix:])
        if len(text) > len(done) and not text.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return text[len(done):]
        return ""

    def flush(self):
        """At the end of a stream: whatever is held back (an incomplete character
        decodes to U+FFFD, as the non-streaming decode would show it)."""
        done = self._decode(self.ids[self.prefix:self.read])
        text = self._decode(self.ids[self.prefix:])
        self.prefix = self.read = len(self.ids)
        return text[len(done):]
