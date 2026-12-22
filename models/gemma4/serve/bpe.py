"""Gemma's tokenizer (tokenizer.json) in plain Python: character BPE with byte fallback, for machines without `tokenizers`.

Covers the pipeline of this checkpoint and refuses anything else: added tokens cut out of the raw text first; every space becomes U+2581; the whole text is one piece (after that
replacement there is nothing left to split at); characters that are not in the vocabulary become bytes <0x..>; BPE merges by rank. Decoding: U+2581 is a space, runs of byte tokens are
UTF-8. Checked against the `tokenizers` module by tests/check_chat.py (on a machine that has it). framework/serve/bpe.py is the byte-level kind; `Stream` there works with both.
"""
import heapq
import json
import re
from pathlib import Path

SPACE = "▁"


class Tokenizer:
    def __init__(self, file):
        t = json.loads(Path(file).read_text(encoding="utf-8"))
        n, p, m, d = t["normalizer"], t["pre_tokenizer"], t["model"], t["decoder"]
        ok = (n == dict(type="Replace", pattern=dict(String=" "), content=SPACE) and p["type"] == "Split" and p["pattern"] == dict(String=" ") and m["type"] == "BPE" and m["byte_fallback"]
              and not m.get("continuing_subword_prefix") and not m.get("end_of_word_suffix") and not m.get("ignore_merges") and [q["type"] for q in d["decoders"]] == ["Replace", "ByteFallback", "Fuse"]
              and not any(a[k] for a in t["added_tokens"] for k in ("single_word", "lstrip", "rstrip")))
        if not ok: raise ValueError(f"{file}: not the BPE pipeline this module implements")
        self.vocab = v = m["vocab"]
        self.unk = v[m["unk_token"]]
        self.rank = {}
        for i, q in enumerate(m["merges"]):
            a, b = q.split(" ") if isinstance(q, str) else q
            self.rank[(v[a], v[b])] = (i, v[a + b])
        self.byte = [v[f"<0x{b:02X}>"] for b in range(256)]
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.bytes = {i: s.replace(SPACE, " ").encode("utf-8") for s, i in v.items()}
        self.bytes.update({i: bytes([b]) for b, i in enumerate(self.byte)})
        self.bytes.update({i: s.encode("utf-8") for s, i in self.special.items()})
        self._cut = re.compile("(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")")

    def encode_text(self, text: str):
        """Ids of text in which special tokens have no meaning (user input). The merge of lowest rank first, the leftmost of equal ones."""
        ids = []
        for c in text.replace(" ", SPACE):
            i = self.vocab.get(c)
            if i is not None: ids.append(i)
            else: ids += [self.byte[b] for b in c.encode("utf-8")]
        n = len(ids)
        nxt, prv = list(range(1, n + 1)), list(range(-1, n - 1))
        rank, heap = self.rank, []

        def look(i):
            j = nxt[i]
            if j < n:
                r = rank.get((ids[i], ids[j]))
                if r: heapq.heappush(heap, (r[0], i, ids[i], ids[j], r[1]))
        for i in range(n - 1): look(i)
        while heap:
            _, i, a, b, new = heapq.heappop(heap)
            j = nxt[i] if i < n else n
            if ids[i] != a or j >= n or ids[j] != b: continue               # (one of the two has been merged since)
            ids[i], ids[j] = new, -1
            nxt[i] = nxt[j]
            if nxt[j] < n: prv[nxt[j]] = i
            if prv[i] >= 0: look(prv[i])
            look(i)
        return [i for i in ids if i >= 0]

    def encode(self, text: str):
        """Ids of text in which special tokens (<|turn> ..) are themselves (a rendered chat template)"""
        out = []
        for k, part in enumerate(self._cut.split(text)):
            if k % 2: out.append(self.special[part])
            elif part: out += self.encode_text(part)
        return out

    def decode(self, ids) -> str: return b"".join(self.bytes[i] for i in ids).decode("utf-8", "replace")
