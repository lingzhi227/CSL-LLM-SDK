"""The decode state as data: which arrays, which positions, whose tokens, and proof that nothing changed on the way.

A State holds everything a decoder needs to continue at `position`: the state after tokens 0 .. position - 1.  The token at
`position` (normally the last token of the prompt) is fed by the receiving side, so the first generated token is made there.

Kinds (arrays are per layer, batch size 1, positions in rows):
    kv_k, kv_v    growing KV of a full-attention layer   [positions, kv heads, head dim], K after the rotary embedding
    win_k, win_v  the same for a sliding-window layer, only the last rows
    lat_n, lat_k  latent attention (MLA): normalised latent [positions, latent], rotated key [positions, rope dim]
    rnn           recurrent state after the last token     [heads, key dim, value dim]
    conv          last inputs of a causal convolution      [taps, channels], oldest first
    tokens        the token ids themselves                 [positions] u32 (one array, layer -1)
Growing kinds may start after row 0 (`first`): then the State is a delta on a base.  Window and fixed-size kinds are always whole.
"""
from __future__ import annotations

import hashlib
import json
import os
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

FORMAT = "vdd-state-1"
GROWING = {"kv_k", "kv_v", "lat_n", "lat_k", "tokens"}
WINDOW = {"win_k", "win_v"}
FIXED = {"rnn", "conv"}
KINDS = GROWING | WINDOW | FIXED
# tag -> numpy storage type.  bf16 and fp8 (E4M3) have no numpy type: they are kept as raw bits and never computed on here.
DTYPES = {"f32": np.dtype("<f4"), "f16": np.dtype("<f2"), "bf16": np.dtype("<u2"), "fp8": np.dtype("u1"), "u32": np.dtype("<u4"),
          "i8": np.dtype("i1")}
CHUNK = 4 << 20


class StateError(Exception):
    pass


@dataclass(frozen=True)
class Spec:
    """One array, known before its contents are (shapes follow from the prompt length), so a stream can announce it."""
    name: str
    kind: str
    layer: int
    dtype: str
    shape: Tuple[int, ...]
    first: int = 0                                     # position of row 0 (growing and window kinds)

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * DTYPES[self.dtype].itemsize

    def chunks(self, size: int = CHUNK) -> List[Tuple[int, int]]:
        """(offset, length) of every chunk; an empty array has none."""
        return [(a, min(size, self.nbytes - a)) for a in range(0, self.nbytes, size)]


@dataclass(frozen=True)
class Header:
    """What both sides must agree on before any array moves."""
    model: str
    revision: str                                      # checkpoint revision, not a branch name
    numerics: str                                      # arithmetic that produced the state, for example "hf-bf16"
    position: int
    tokens_sha256: str                                 # of ALL tokens 0 .. position - 1 as little-endian u32, also in a delta
    specs: Tuple[Spec, ...]
    base: Optional[Tuple[int, str]] = None             # delta only: (position, token hash) the receiver must be at
    format: str = FORMAT

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Header":
        d = dict(d)
        if d.get("format") != FORMAT:
            raise StateError(f"format {d.get('format')!r}, this code reads {FORMAT!r}")
        d["specs"] = tuple(Spec(**{**s, "shape": tuple(s["shape"])}) for s in d["specs"])
        d["base"] = tuple(d["base"]) if d.get("base") else None
        return Header(**d)

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()

    def validate(self):
        """Shapes and positions are consistent.  Says nothing about contents."""
        seen = set()
        start = self.base[0] if self.base else 0
        if self.position < 0 or not 0 <= start <= self.position:
            raise StateError(f"position {self.position}, base {start}")
        for s in self.specs:
            if s.kind not in KINDS or s.dtype not in DTYPES:
                raise StateError(f"{s.name}: kind {s.kind!r}, dtype {s.dtype!r}")
            if s.name in seen or (s.kind, s.layer) in seen:
                raise StateError(f"{s.name}: announced twice")
            seen |= {s.name, (s.kind, s.layer)}
            if any(n < 0 for n in s.shape) or not s.shape:
                raise StateError(f"{s.name}: shape {s.shape}")
            rows = s.shape[0]
            if s.kind in GROWING and (s.first, rows) != (start, self.position - start):
                raise StateError(f"{s.name}: rows {s.first} .. {s.first + rows - 1}, expected {start} .. {self.position - 1}")
            if s.kind in WINDOW and (s.first < 0 or s.first + rows != self.position):
                raise StateError(f"{s.name}: a window must end at position {self.position - 1}, has {s.first} .. {s.first + rows - 1}")
            if s.kind in FIXED and s.first != 0:
                raise StateError(f"{s.name}: fixed-size state has no first position")
        for a, b in (("kv_k", "kv_v"), ("win_k", "win_v"), ("lat_n", "lat_k")):
            la, lb = ({s.layer: s.shape[0] for s in self.specs if s.kind == k} for k in (a, b))
            if la != lb:
                raise StateError(f"{a} and {b} do not cover the same layers and positions")


def token_hash(ids: Iterable[int]) -> str:
    return hashlib.sha256(np.asarray(list(ids), "<u4").tobytes()).hexdigest()


@dataclass
class State:
    header: Header
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)

    # ---- building ----
    @staticmethod
    def build(model, revision, numerics, tokens, entries, base: Optional[Tuple[int, str]] = None) -> "State":
        """entries: (kind, layer, dtype tag, array, first position).  The token ids are added."""
        tokens = np.asarray(tokens, "<u4")
        at = base[0] if base else 0
        items = [("tokens", -1, "u32", tokens[at:], at), *entries]
        specs, arrays = [], {}
        for kind, layer, tag, a, first in items:
            a = np.ascontiguousarray(a)
            if a.dtype.newbyteorder("=") != DTYPES[tag].newbyteorder("="):
                raise StateError(f"{kind} of layer {layer}: array is {a.dtype}, tag says {tag}")
            name = kind if layer < 0 else f"{kind}.{layer}"
            specs.append(Spec(name, kind, layer, tag, tuple(a.shape), first))
            arrays[name] = a.astype(DTYPES[tag], copy=False)
        h = Header(model, revision, numerics, len(tokens), token_hash(tokens), tuple(specs), base)
        h.validate()
        return State(h, arrays)

    def __getitem__(self, name) -> np.ndarray:
        return self.arrays[name]

    def get(self, kind: str, layer: int) -> np.ndarray:
        return self.arrays[f"{kind}.{layer}"]

    @property
    def nbytes(self) -> int:
        return sum(s.nbytes for s in self.header.specs)

    # ---- checks ----
    def check(self):
        self.header.validate()
        for s in self.header.specs:
            a = self.arrays.get(s.name)
            if a is None or a.shape != s.shape or a.dtype != DTYPES[s.dtype]:
                raise StateError(f"{s.name}: {'missing' if a is None else (a.dtype, a.shape)}, announced {s.dtype} {s.shape}")
            if s.dtype in ("f16", "f32") and a.size and not np.isfinite(a).all():
                raise StateError(f"{s.name}: values that are not finite")
            if s.dtype == "bf16" and a.size and ((a & 0x7F80) == 0x7F80).any():
                raise StateError(f"{s.name}: values that are not finite")
        if not self.header.base and "tokens" in self.arrays and token_hash(self.arrays["tokens"]) != self.header.tokens_sha256:
            raise StateError("the token ids do not match their hash")

    def expect(self, model: str, revision: str, tokens=None):
        """The receiving side's question: is this the state of my model after these tokens?"""
        h = self.header
        if (h.model, h.revision) != (model, revision):
            raise StateError(f"state of {h.model}@{h.revision}, this decoder runs {model}@{revision}")
        if tokens is not None and token_hash(tokens[:h.position]) != h.tokens_sha256:
            raise StateError("state of other tokens than the request's")

    # ---- deltas: later turns send only what is new ----
    def delta(self, since: int, since_tokens: Optional[np.ndarray] = None) -> "State":
        """The part a receiver needs that already holds positions 0 .. since - 1 of the same conversation."""
        h = self.header
        if h.base or not 0 <= since <= h.position:
            raise StateError(f"no delta from position {since} of a state at {h.position}{' that is a delta itself' if h.base else ''}")
        toks = self.arrays["tokens"]
        e = [(s.kind, s.layer, s.dtype, self.arrays[s.name][since:] if s.kind in GROWING else self.arrays[s.name],
              since if s.kind in GROWING else s.first) for s in h.specs if s.kind != "tokens"]
        return State.build(h.model, h.revision, h.numerics, toks, e, base=(since, token_hash(toks[:since])))

    def extend(self, d: "State") -> "State":
        """This state with a delta applied."""
        h, b = self.header, d.header.base
        if b is None or b[0] > h.position or (h.model, h.revision) != (d.header.model, d.header.revision):
            raise StateError("not a delta on this state")
        toks = self.arrays["tokens"]
        if token_hash(toks[:b[0]]) != b[1]:
            raise StateError("the delta continues another conversation")
        out = []
        for s in d.header.specs:
            if s.kind == "tokens":
                continue
            a = d.arrays[s.name]
            out.append((s.kind, s.layer, s.dtype, np.concatenate([self.arrays[s.name][:b[0]], a]) if s.kind in GROWING else a,
                        0 if s.kind in GROWING else s.first))
        st = State.build(h.model, h.revision, d.header.numerics, np.concatenate([toks[:b[0]], d.arrays["tokens"]]), out)
        if st.header.tokens_sha256 != d.header.tokens_sha256:
            raise StateError("tokens after the delta do not match its hash")
        return st

    # ---- files: header.json, one .bin per array, manifest.json written last ----
    def save(self, path, chunk: int = CHUNK):
        self.check()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "header.json").write_text(json.dumps(self.header.to_json()))
        for i, s in enumerate(self.header.specs):
            (path / file_of(i)).write_bytes(self.arrays[s.name].tobytes())
        write_manifest(path, self.header, chunk)

    @staticmethod
    def load(path, verify: bool = True) -> "State":
        path = Path(path)
        if not (path / "manifest.json").exists():
            raise StateError(f"{path}: no manifest, the state is incomplete")
        man = json.loads((path / "manifest.json").read_text())
        h = Header.from_json(json.loads((path / "header.json").read_text()))
        if man["header"] != h.digest:
            raise StateError("manifest and header do not belong together")
        st = State(h)
        for i, s in enumerate(h.specs):
            f = path / file_of(i)
            if f.stat().st_size != s.nbytes:
                raise StateError(f"{s.name}: {f.stat().st_size} bytes on disk, {s.nbytes} announced")
            if verify and sha256_file(f) != man["sha256"][i]:
                raise StateError(f"{s.name}: contents do not match the manifest")
            st.arrays[s.name] = (np.memmap(f, DTYPES[s.dtype], "r") if s.nbytes else np.zeros(0, DTYPES[s.dtype])).reshape(s.shape)
        st.check()
        return st


def file_of(i: int) -> str:
    return f"{i:04d}.bin"


def sha256_file(f) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while True:
            b = fh.read(8 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def crc(b) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


def write_manifest(path: Path, header: Header, chunk: int = CHUNK) -> dict:
    man = dict(header=header.digest, chunk=chunk, sha256=[sha256_file(path / file_of(i)) for i in range(len(header.specs))])
    man["digest"] = state_digest(header, man["sha256"])
    tmp = path / "manifest.json.tmp"
    tmp.write_text(json.dumps(man))
    os.replace(tmp, path / "manifest.json")            # its existence means: complete
    return man


def state_digest(header: Header, hashes: List[str]) -> str:
    return hashlib.sha256((header.digest + "".join(hashes)).encode()).hexdigest()


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a).astype("<u4") << 16).view("<f4")


def to_f16(a: np.ndarray, tag: str) -> Tuple[np.ndarray, dict]:
    """Values for a decoder that stores f16 (GPT-OSS on the wafer), and how exact that was."""
    x = bf16_to_f32(a) if tag == "bf16" else np.asarray(a)
    if tag == "f16":
        return x, dict(inexact=0, overflow=0, largest=float(np.abs(x).max()) if x.size else 0.0)
    with np.errstate(over="ignore"):
        y = x.astype("<f2")
    over = int(np.isinf(y).sum())
    if over:
        raise StateError(f"{over} values do not fit f16")
    return y, dict(inexact=int((y.astype("<f4") != x).sum()), overflow=over, largest=float(np.abs(x).max()) if x.size else 0.0)
