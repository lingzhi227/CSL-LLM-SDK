"""A checkpoint's tokenizer (tokenizer.json) in plain Python: byte-level BPE, for machines without `tokenizers` and `regex`.

Covers the byte-level pipelines of current checkpoints and refuses anything else, with the part it does not know:
    added tokens     cut out of the raw text first (leftmost, longest)
    normalizer       none, NFC, or a sequence of them (an empty one too)
    pre_tokenizer    any number of Split (regex or string, isolated) and Digits steps, then ByteLevel without prefix space. Every step cuts every piece that the
                     steps before it left; what lies between two matches stays a piece. `$` is the end of a line or of the piece, as in Oniguruma.
    model            BPE merges, the lowest rank first, with a heap: n log n, because in some tokenizers a whole run of Chinese or a line of dashes is one piece
The regexes are the file's own, rewritten for `re`: \\p{..} classes become explicit character ranges from `unicodedata`, \\s becomes Unicode White_Space (Python's
\\s also matches U+001C..U+001F). `re` tries alternatives in order and backtracks like the engines the patterns were written for.

Letters, marks and numbers are those of Unicode 16, as in `tokenizers`, whatever the interpreter knows: the table NEW adds what came after Unicode 14, the
version of Python 3.11 in the Cerebras SDK 2.10 environment of the cluster's user node (without it some 5,000 rare characters, new scripts and the CJK extension H,
would be cut into other pieces there). Checked against the `tokenizers` module in framework/tests/check_bpe.py, also across interpreters (--write, --read):
with Python 3.11 and 3.13, GPT-OSS's, Muse's and Inkling's tokenizers give the same ids for every code point in five surroundings; DeepSeek's differs in one text
of 5,116, at digits that Unicode 17 added (U+11DE9, Tolong Siki), which `tokenizers` 0.22 knows and this table does not.
"""
import json
import re
import sys
import unicodedata
from functools import lru_cache
from heapq import heapify, heappop, heappush
from pathlib import Path

WHITE_SPACE = "\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"
NEVER = {0xC0, 0xC1, *range(0xF5, 0x100)}                      # bytes that no UTF-8 text has: a vocabulary may lack them


# letters, marks and numbers that came after Unicode 14, by category: the difference of `unicodedata` in Python 3.11 and 3.14
NEW = dict(
    Ll=(
        "1c8a a7cd a7db 10d70-10d85 1df25-1df2a "),
    Lm=(
        "10d4e 10d6f 16d40-16d42 16d6b-16d6c 1e030-1e06d 1e4eb "),
    Lo=(
        "105c0-105f3 10d4a-10d4d 10d4f 10ec2-10ec4 1123f-11240 11380-11389 1138b 1138e 11390-113b5 113b7 113d1 113d3 11bc0-11be0 11f02 11f04-11f10 11f12-11f33 "
        "1342f 13441-13446 13460-143fa 16100-1611d 16d43-16d6a 18cff 1b132 1b155 1e4d0-1e4ea 1e5d0-1e5ed 1e5f0 2b739 2ebf0-2ee5d 31350-323af "),
    Lu=(
        "1c89 a7cb-a7cc a7da a7dc 10d50-10d65 "),
    Mc=(
        "cf3 113b8-113ba 113c2 113c5 113c7-113ca 113cc-113cd 113cf 11f03 11f34-11f35 11f3e-11f3f 11f41 1612a-1612c "),
    Mn=(
        "897 ece 10d69-10d6d 10efc-10eff 11241 113bb-113c0 113ce 113d0 113d2 113e1-113e2 11f00-11f01 11f36-11f3a 11f40 11f42 11f5a 13440 13447-13455 "
        "1611e-16129 1612d-1612f 1e08f 1e4ec-1e4ef 1e5ee-1e5ef "),
    Nd=(
        "10d40-10d49 116d0-116e3 11bf0-11bf9 11f50-11f59 16130-16139 16d70-16d79 1ccf0-1ccf9 1e4f0-1e4f9 1e5f1-1e5fa "),
    No=(
        "1d2c0-1d2d3 "),
)


@lru_cache(None)
def _ranges():
    """Unicode general category -> its characters as ranges of a `re` character class: the interpreter's `unicodedata`, plus what of NEW it does not know."""
    runs = {}
    last, start = None, 0
    for cp in range(sys.maxunicode + 2):
        c = unicodedata.category(chr(cp)) if cp <= sys.maxunicode else None
        if c != last:
            if last is not None:
                runs.setdefault(last, []).append((start, cp - 1))
            last, start = c, cp
    for c, text in NEW.items():
        for run in text.split():
            a, b = (int(x, 16) for x in (run.split("-") * 2)[:2])
            if unicodedata.category(chr(a)) == "Cn":
                runs.setdefault(c, []).append((a, b))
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


def step_re(s: dict):
    """One step of the pre-tokenizer as a `re` pattern of what it isolates; None: not implemented."""
    if s["type"] == "Digits":
        return to_re(r"\p{N}" if s["individual_digits"] else r"\p{N}+")
    if s["type"] != "Split" or s["behavior"] != "Isolated" or s["invert"]:
        return None
    return re.escape(s["pattern"]["String"]) if "String" in s["pattern"] else to_re(s["pattern"]["Regex"])


def members(part, key):
    """The parts of a normalizer or pre-tokenizer: those of a Sequence, one by itself, none."""
    return [] if part is None else part[key] if part["type"] == "Sequence" else [part]


class Tokenizer:
    def __init__(self, file):
        t = json.loads(Path(file).read_text(encoding="utf-8"))
        model, norms, pre = t["model"], members(t["normalizer"], "normalizers"), members(t["pre_tokenizer"], "pretokenizers")
        steps, level = pre[:-1], pre[-1] if pre else {}
        cuts = [step_re(s) for s in steps]

        def need(ok, what):
            if not ok:
                raise ValueError(f"{file}: not a byte-level BPE pipeline this module implements ({what})")
        need(level.get("type") == "ByteLevel" and not level["add_prefix_space"] and not level.get("use_regex", True), "the last pre-tokenizer step is not a plain ByteLevel")
        need(None not in cuts, f"pre-tokenizer steps {[s['type'] for s in steps]}")
        need(all(n["type"] == "NFC" for n in norms), f"normalizers {[n['type'] for n in norms]}")
        need(model["type"] == "BPE" and not any(model.get(k) for k in ("byte_fallback", "continuing_subword_prefix", "end_of_word_suffix", "dropout")), "model options")
        need(not any(a[k] for a in t["added_tokens"] for k in ("single_word", "lstrip", "rstrip")), "options of added tokens")
        self.vocab, self.enc, self.nfc = model["vocab"], byte_alphabet(), bool(norms)
        need(all(c in self.vocab for b, c in self.enc.items() if b not in NEVER), "a vocabulary without all bytes")
        self.steps = [re.compile(f"({c})", re.MULTILINE) for c in cuts]
        need(not any(r.groups > 1 or r.fullmatch("") for r in self.steps), "a regex with groups, or one that matches nothing")
        self.ignore_merges = bool(model.get("ignore_merges"))
        self.rank = {tuple(m.split(" ") if isinstance(m, str) else m): i for i, m in enumerate(model["merges"])}
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        dec = {c: b for b, c in self.enc.items()}
        self.bytes = {i: bytes(dec[c] for c in s) for s, i in self.vocab.items() if s not in self.special}
        self.bytes.update({i: s.encode() for s, i in self.special.items()})
        self._cut = re.compile("(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")")
        self._bpe = lru_cache(100_000)(self._merge)

    def _merge(self, word: str):
        if self.ignore_merges and word in self.vocab:
            return (self.vocab[word],)
        rank, parts, n = self.rank, list(word), len(word)
        left, right = list(range(-1, n - 1)), list(range(1, n + 1))        # neighbours; a part that was merged into its left one is None
        heap = [(rank[p], i, p) for i, p in enumerate(zip(parts, parts[1:])) if p in rank]
        heapify(heap)
        while heap:                                            # the lowest rank, of these the leftmost
            _, i, (a, b) = heappop(heap)
            j = right[i]
            if j == n or parts[i] != a or parts[j] != b:       # one of the two has changed since
                continue
            parts[i], parts[j], right[i] = a + b, None, right[j]
            if right[i] < n:
                left[right[i]] = i
            for u, v in ((left[i], i), (i, right[i])):
                if u >= 0 and v < n and (parts[u], parts[v]) in rank:
                    heappush(heap, (rank[parts[u], parts[v]], u, (parts[u], parts[v])))
        return tuple(self.vocab[p] for p in parts if p is not None)

    def encode_text(self, text: str):
        """Ids of text in which special tokens have no meaning (user input)."""
        pieces = [unicodedata.normalize("NFC", text) if self.nfc else text]
        for r in self.steps:
            pieces = [p for q in pieces for p in r.split(q) if p]
        out = []
        for p in pieces:
            out += self._bpe("".join([self.enc[b] for b in p.encode("utf-8")]))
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
