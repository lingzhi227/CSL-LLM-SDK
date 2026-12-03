"""The checkpoint's tokenizer (tokenizer.json) in pure Python: byte-level BPE, no `tokenizers` module.

The ALCF user nodes have neither the `tokenizers` nor the `regex` module, and no route to pypi, so the
server tokenizes with this file. It implements exactly the pipeline tokenizer.json describes for
Qwen3.8 and checks that the file asks for nothing else (`Tokenizer.from_file` raises otherwise):

  1. added tokens (<|im_start|>, <think>, ...; all `normalized: false`, no strip options) are cut out
     of the raw text first, leftmost-longest, and become their ids;
  2. the rest is NFC-normalized;
  3. pre-tokenized by the Split regex (behaviour Isolated)
         (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*
         |\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
     which `_piece_end` evaluates by hand with the backtracking semantics of Oniguruma (the engine the
     `tokenizers` wheels use): \\p{L}/\\p{M}/\\p{N} are Unicode general categories (unicodedata), \\s is
     Unicode White_Space (`WHITE_SPACE`; Python's str.isspace() differs on U+001C..U+001F);
  4. each piece's UTF-8 bytes are mapped to the GPT-2 byte alphabet (ByteLevel, no prefix space) and
     merged by the BPE merge ranks, lowest rank first.
Decoding maps tokens back through the byte alphabet (a token with a character outside it is taken as
its UTF-8 bytes) and decodes UTF-8 with replacement, like the ByteLevel decoder.

tests/check_tokenizer.py compares encode and decode with the `tokenizers` module (on a machine that has
it) over the repository's text, the workloads' prompts and random Unicode; result in
tests/result-tokenizer.json.
"""
import json
import re
import unicodedata
from pathlib import Path

# Unicode White_Space = Oniguruma's \s for UTF-8 (Zs, Zl, Zp, U+0009..U+000D, U+0085)
WHITE_SPACE = frozenset("\t\n\x0b\x0c\r \x85\xa0     　"
                        + "".join(chr(c) for c in range(0x2000, 0x200B)))
NEWLINE = frozenset("\r\n")
# (?i:'s|'t|'re|'ve|'m|'ll|'d): the letters each may be, under Unicode simple case folding
# (U+017F LATIN SMALL LETTER LONG S folds to s)
_FOLD = {"s": "sSſ", "t": "tT", "r": "rR", "e": "eE", "v": "vV", "m": "mM", "l": "lL", "d": "dD"}
CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")
EXPECTED_SPLIT = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+"
                  "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")


def bytes_to_unicode():
    """GPT-2's byte alphabet: printable bytes map to themselves, the others to U+0100.. in order."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {c: b for b, c in BYTE_ENCODER.items()}


class _Classes:
    """The regex's character classes, memoized per character (category lookups dominate the scan)."""

    def __init__(self):
        self.kind = {}

    def __call__(self, c):
        """'L', 'M', 'N' (the general category's first letter), 'W' (White_Space) or 'P' (anything else)."""
        k = self.kind.get(c)
        if k is None:
            k = "W" if c in WHITE_SPACE else unicodedata.category(c)[0]
            if k not in "LMNW":
                k = "P"
            self.kind[c] = k
        return k


def _piece_end(text, i, n, cls):
    """End of the regex match that starts at i (the alternatives tried in order, with backtracking)."""
    c0 = text[i]
    k0 = cls(c0)
    # (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c0 == "'":
        for suffix in CONTRACTIONS:
            j = i + 1 + len(suffix)
            if j <= n and all(text[i + 1 + t] in _FOLD[ch] for t, ch in enumerate(suffix)):
                return j
    # [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if c0 not in NEWLINE and k0 not in "LN" and i + 1 < n and cls(text[i + 1]) in "LM":
        j = i + 2
        while j < n and cls(text[j]) in "LM":
            j += 1
        return j
    if k0 in "LM":
        j = i + 1
        while j < n and cls(text[j]) in "LM":
            j += 1
        return j
    # \p{N}
    if k0 == "N":
        return i + 1
    # ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
    start = i + 1 if c0 == " " and i + 1 < n and cls(text[i + 1]) == "P" else i
    if cls(text[start]) == "P":
        j = start + 1
        while j < n and cls(text[j]) == "P":
            j += 1
        while j < n and text[j] in NEWLINE:
            j += 1
        return j
    # the rest start with white space (k0 == "W"): \s*[\r\n]+ | \s+(?!\S) | \s+
    j = i + 1
    while j < n and cls(text[j]) == "W":
        j += 1
    for k in range(j - 1, i - 1, -1):              # \s* backs off to the last newline of the run
        if text[k] in NEWLINE:
            return k + 1
    if j == n or j - i == 1:                       # \s+(?!\S) at the end, or \s+ of one character
        return j
    return j - 1                                   # \s+(?!\S): leave the last space to the next piece


class Tokenizer:
    """encode(text) -> ids and decode(ids) for a byte-level BPE tokenizer.json (see the module docstring)."""

    CACHE_MAX = 200_000

    def __init__(self, spec: dict):
        self._check(spec)
        model = spec["model"]
        self.vocab = dict(model["vocab"])
        merges = model["merges"]
        self.ranks = {}
        for r, m in enumerate(merges):
            a, b = m.split(" ") if isinstance(m, str) else m
            self.ranks[(a, b)] = r
        self.added = {t["content"]: int(t["id"]) for t in spec["added_tokens"]}
        self.special_ids = frozenset(int(t["id"]) for t in spec["added_tokens"] if t["special"])
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.id_to_token.update({i: t for t, i in self.added.items()})
        names = sorted(self.added, key=len, reverse=True)      # alternation order: longest first
        self._added_re = re.compile("|".join(re.escape(t) for t in names)) if names else None
        self._cls = _Classes()
        self._cache = {}

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def _check(spec):
        """Refuse a tokenizer.json that asks for steps this implementation does not have."""
        def need(cond, what):
            if not cond:
                raise ValueError(f"tokenizer.json: unsupported {what}")
        m = spec.get("model", {})
        need(m.get("type") == "BPE" and not m.get("dropout") and not m.get("byte_fallback")
             and not m.get("continuing_subword_prefix") and not m.get("end_of_word_suffix")
             and not m.get("ignore_merges"), f"model {dict((k, v) for k, v in m.items() if k not in ('vocab', 'merges'))}")
        need(spec.get("normalizer") in (None, {"type": "NFC"}), f"normalizer {spec.get('normalizer')}")
        pre = spec.get("pre_tokenizer") or {}
        steps = pre.get("pretokenizers", [])
        need(pre.get("type") == "Sequence" and len(steps) == 2, "pre_tokenizer layout")
        split, byte_level = steps
        need(split.get("type") == "Split" and split.get("pattern", {}).get("Regex") == EXPECTED_SPLIT
             and split.get("behavior") == "Isolated" and not split.get("invert"), f"split {split}")
        need(byte_level.get("type") == "ByteLevel" and not byte_level.get("add_prefix_space")
             and not byte_level.get("use_regex"), f"byte level {byte_level}")
        need((spec.get("decoder") or {}).get("type") == "ByteLevel", "decoder")
        for t in spec.get("added_tokens", []):
            need(not (t["normalized"] or t["lstrip"] or t["rstrip"] or t["single_word"]), f"added token {t}")

    # ------------------------------------------------------------------ encode
    def pre_tokenize(self, text):
        """The Split regex's pieces of normalized text."""
        out, i, n = [], 0, len(text)
        while i < n:
            j = _piece_end(text, i, n, self._cls)
            out.append(text[i:j])
            i = j
        return out

    def _bpe(self, piece):
        ids = self._cache.get(piece)
        if ids is not None:
            return ids
        symbols = [BYTE_ENCODER[b] for b in piece.encode("utf-8")]
        ranks = self.ranks
        while len(symbols) > 1:
            best, best_rank = None, None
            for k in range(len(symbols) - 1):
                r = ranks.get((symbols[k], symbols[k + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = k, r
            if best is None:
                break
            a, b = symbols[best], symbols[best + 1]
            merged, k = symbols[:best], best                 # merge every (a, b) from the left
            while k < len(symbols):
                if k + 1 < len(symbols) and symbols[k] == a and symbols[k + 1] == b:
                    merged.append(a + b)
                    k += 2
                else:
                    merged.append(symbols[k])
                    k += 1
            symbols = merged
        ids = [self.vocab[s] for s in symbols]
        if len(self._cache) >= self.CACHE_MAX:
            self._cache.clear()
        self._cache[piece] = ids
        return ids

    def _encode_plain(self, text, out):
        for piece in self.pre_tokenize(unicodedata.normalize("NFC", text)):
            out.extend(self._bpe(piece))

    def encode(self, text):
        """Token ids of `text` (added tokens recognized; nothing added around it)."""
        out, pos = [], 0
        if self._added_re is not None:
            for m in self._added_re.finditer(text):
                if m.start() > pos:
                    self._encode_plain(text[pos:m.start()], out)
                out.append(self.added[m.group()])
                pos = m.end()
        if pos < len(text):
            self._encode_plain(text[pos:], out)
        return out

    # ------------------------------------------------------------------ decode
    def token_bytes(self, token_id):
        tok = self.id_to_token[int(token_id)]
        try:
            return bytes(BYTE_DECODER[c] for c in tok)
        except KeyError:                                 # a character outside the byte alphabet
            return tok.encode("utf-8")

    def decode(self, ids, skip_special_tokens=True):
        data = b"".join(self.token_bytes(i) for i in ids
                        if not (skip_special_tokens and int(i) in self.special_ids))
        return data.decode("utf-8", errors="replace")
