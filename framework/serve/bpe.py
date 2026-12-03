"""The checkpoint's tokenizer (tokenizer.json) in plain Python: byte-level BPE, for machines without `tokenizers` and `regex`.

Covers the pipeline that current checkpoints use and refuses anything else: added tokens cut out of the raw text first (leftmost,
longest), optional NFC, one Split regex (isolated pieces), ByteLevel without prefix space, BPE merges. The regex is the file's own,
rewritten for `re`: \\p{..} classes become explicit character ranges from `unicodedata`, \\s becomes Unicode White_Space (Python's \\s
also matches U+001C..U+001F). `re` tries alternatives in order and backtracks like the engines the pattern was written for.

Checked against the `tokenizers` module in tests/check_bpe.py (on a machine that has it). The Unicode version is the interpreter's:
characters assigned later than that may be cut differently.
"""
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

WHITE_SPACE = "\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"


@lru_cache(None)
def _ranges():
    """Unicode general category -> its characters as ranges of a `re` character class."""
    runs = {}
    last, start = None, 0
    for cp in range(sys.maxunicode + 2):
        c = unicodedata.category(chr(cp)) if cp <= sys.maxunicode else None
        if c != last:
            if last is not None:
                runs.setdefault(last, []).append((start, cp - 1))
            last, start = c, cp
    esc = lambda cp: f"\\U{cp:08x}"
    return {c: "".join(esc(a) if a == b else f"{esc(a)}-{esc(b)}" for a, b in v) for c, v in runs.items()}


def to_re(pattern: str) -> str:
    """An Oniguruma pattern with \\p{..} and \\s as a `re` pattern (positive classes only)."""
    def category(m):
        return "".join(v for k, v in _ranges().items() if k.startswith(m[1]))

    out, i, inside = [], 0, False
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            m = re.compile(r"\\p\{(\w+)\}").match(pattern, i)
            if m:
                body, i = category(m), m.end()
            elif pattern[i + 1] in "sS":
                body, i = WHITE_SPACE, i + 2
                if pattern[i - 1] == "S":
                    if inside:
                        raise ValueError("\\S inside a character class")
                    out.append(f"[^{body}]")
                    continue
            else:
                out.append(pattern[i:i + 2])
                i += 2
                continue
            out.append(body if inside else f"[{body}]")
            continue
        inside = (inside or c == "[") and c != "]"
        out.append(c)
        i += 1
    return "".join(out)


def byte_alphabet():
    """GPT-2's: printable bytes map to themselves, the others to U+0100 and up, in order."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    out = {b: chr(b) for b in bs}
    for b in range(256):
        if b not in out:
            out[b] = chr(256 + len(out) - len(bs))
    return out


class Tokenizer:
    def __init__(self, file):
        t = json.loads(Path(file).read_text(encoding="utf-8"))
        pre, model, norm = t["pre_tokenizer"], t["model"], t["normalizer"]
        steps = pre["pretokenizers"] if pre["type"] == "Sequence" else [pre]
        split, level = steps
        ok = (split["type"] == "Split" and split["behavior"] == "Isolated" and not split["invert"] and level["type"] == "ByteLevel"
              and not level["add_prefix_space"] and not level.get("use_regex", True) and model["type"] == "BPE"
              and not model.get("byte_fallback") and not model.get("continuing_subword_prefix") and not model.get("end_of_word_suffix")
              and (norm is None or norm["type"] == "NFC") and not any(a[k] for a in t["added_tokens"] for k in ("single_word", "lstrip", "rstrip")))
        if not ok:
            raise ValueError(f"{file}: not the byte-level BPE pipeline this module implements")
        self.nfc = norm is not None
        self.vocab = model["vocab"]
        self.ignore_merges = bool(model.get("ignore_merges"))
        merges = [m.split(" ") if isinstance(m, str) else m for m in model["merges"]]
        self.rank = {(a, b): i for i, (a, b) in enumerate(merges)}
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.enc = byte_alphabet()
        dec = {c: b for b, c in self.enc.items()}
        self.bytes = {i: bytes(dec[c] for c in s) for s, i in self.vocab.items()}
        self.bytes.update({i: s.encode() for s, i in self.special.items()})
        self._piece = re.compile(to_re(split["pattern"]["Regex"]))
        self._cut = re.compile("(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")")
        self._bpe = lru_cache(200_000)(self._merge)

    def _merge(self, word: str):
        if self.ignore_merges and word in self.vocab:
            return (self.vocab[word],)
        parts = list(word)
        while len(parts) > 1:
            best = min(range(len(parts) - 1), key=lambda i: self.rank.get((parts[i], parts[i + 1]), 1 << 60))
            pair = (parts[best], parts[best + 1])
            if pair not in self.rank:
                break
            out, i = [], 0
            while i < len(parts):                              # all occurrences of the pair, left to right
                if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
                    out.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        return tuple(self.vocab[p] for p in parts)

    def encode_text(self, text: str):
        """Ids of text in which special tokens have no meaning (user input)."""
        if self.nfc:
            text = unicodedata.normalize("NFC", text)
        out = []
        for m in self._piece.finditer(text):
            out += self._bpe("".join(self.enc[b] for b in m[0].encode("utf-8")))
        return out

    def encode(self, text: str):
        """Ids of text in which special tokens (<|start|> ...) are themselves (a rendered chat template)."""
        out = []
        for k, part in enumerate(self._cut.split(text)):
            if k % 2:
                out.append(self.special[part])
            elif part:
                out += self.encode_text(part)
        return out

    def decode(self, ids) -> str:
        return b"".join(self.bytes[i] for i in ids).decode("utf-8", "replace")


class Stream:
    """Token ids to text as they come: a character whose bytes are not complete yet waits for the next token."""

    def __init__(self, tok: Tokenizer):
        self.tok, self.rest = tok, b""

    def push(self, ids) -> str:
        data = self.rest + b"".join(self.tok.bytes[i] for i in ids)
        cut = len(data)
        for k in range(1, min(4, len(data)) + 1):              # an unfinished UTF-8 sequence starts in the last three bytes
            b = data[-k]
            if b >= 0xC0:
                need = 2 if b < 0xE0 else 3 if b < 0xF0 else 4
                if need > k:
                    cut = len(data) - k
                break
            if b < 0x80:
                break
        self.rest = data[cut:]
        return data[:cut].decode("utf-8", "replace")

    def flush(self) -> str:
        out, self.rest = self.rest.decode("utf-8", "replace"), b""
        return out
