"""Golden on a GPU for long texts: the same GGUF weights and f32 formulas as ref/model.py, layer by layer over the whole text. torch (mps or cuda) and numpy.

    python models/muse/ref/gpu.py run GGUF JOBS.json OUT --only long8k,long32k [--dev mps] [--state DIR]       # JOBS.json: list of dict(name, ids, keep, tails): keep = how many last positions
                                                                                                               # are wanted (0: all); tails [dict(name, ids)]: other continuations behind the same ids
    python models/muse/ref/gpu.py check OUT GOLDEN_DIR --only chat                                             # against hidden states of the CPU reference (experiments/E1-numerics/emulate.py golden)

All positions go through layer 0, then through layer 1, ...: the attention weights of a layer (0.3 GB) for all texts, then its MLP's (1.6 GB); h [positions, 6656] stays in main memory (27 KB per position; 3.5 GB for
131,072), K and V of the layer at work on the GPU. Apple's library compiles a program for every matrix size it meets and keeps it with its memory, and a GPU works behind the program: so every matrix has one of a few
fixed sizes (texts are filled up, what is filled in is behind everything that counts), the large buffers are made once, and the program waits after every block. The first version did neither and took 20 GB.
Guard: the job ends itself when its footprint (memory of the GPU included) passes --limit GB or the machine's swap has grown by more than 1 GB since the start. --state: h is written every ten layers, so that an interrupted run goes on.
OUT/<name>.npz: ids (all), first (position of the first kept one), h [keep, 6656] after the last layer,
before the output norm. A tail's file holds ids + the tail's ids, and the kept positions of both. tests/gate.py --hidden OUT judges with them.
The weights are ggml's bit for bit: (d ls) code is exact in f32 and the subtraction of the min rounds once. Sums, exp and the order of additions are the GPU's, so h differs from the CPU reference by f32 rounding.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try: import torch
except ImportError: torch = None                                                # `check` runs where there is none

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.ref.gguf import BYTES, GGUF, rope_pairs                                # noqa: E402
from models.muse.ref.model import config, inv_freq                               # noqa: E402

F32 = torch.float32 if torch else None
CHUNK, QUERIES, HEADS, KEYS = 1024, 128, 4, 4096                     # positions per block; queries and heads per score matrix; the keys of a global layer come in steps of so many
WIDE = 2048 + 2 * QUERIES                                            # keys of a window layer's queries


class Guard:
    def __init__(self, dev, limit):
        self.mps, self.limit, self.last, self.top = dev.type == "mps", limit, 0.0, 0.0
        if self.mps:
            torch.mps.set_per_process_memory_fraction(min(1.0, limit * 2 ** 30 / torch.mps.recommended_max_memory()))
            self.swap0 = self.swap()

    @staticmethod
    def swap():
        """used swap in GB"""
        t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
        return float(t.split("used = ")[1].split("M")[0]) / 1024

    @staticmethod
    def footprint():
        """this process's footprint in GB, as the tool `footprint` shows it (the GPU's buffers included): ri_phys_footprint"""
        b = (ctypes.c_uint8 * 512)()
        assert ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(b)) == 0
        return int.from_bytes(bytes(b[72:80]), "little") / 2 ** 30

    def settle(self, free=False):
        """wait for the GPU; every few seconds look at the memory"""
        if not self.mps: return
        torch.mps.synchronize()
        if free: torch.mps.empty_cache()
        if time.time() - self.last > 3 or free:
            self.last, f, grown = time.time(), self.footprint(), self.swap() - self.swap0
            self.top = max(self.top, f)
            if f > self.limit or grown > 1.0: raise SystemExit(f"STOPPED by the guard: footprint {f:.1f} GB (limit {self.limit}), swap grown by {grown:.1f} GB")


class Unpack:
    """tensors of the GGUF as f32 on the GPU, in the official order of rows. The CPU only reads the file, in whole blocks (it lies on a network share)"""

    def __init__(self, path, dev, guard):
        self.g, self.dev, self.file, self.guard = GGUF(path), dev, open(path, "rb", buffering=0), guard
        self.heads = {"attn_q": config().num_attention_heads, "attn_k": config().num_key_value_heads}

    def read(self, at, n):
        b = bytearray(n)
        v, k = memoryview(b), 0
        self.file.seek(at)
        while k < n:
            r = self.file.readinto(v[k:k + 2 ** 25])
            assert r, "the file ended early"
            k += r
        return torch.frombuffer(b, dtype=torch.uint8)

    def half(self, b):
        """f16 in two bytes [.., 2] (u8) -> exact f32, from the bits (no subnormal results in f32)"""
        v = b[..., 0].to(torch.int32) + 256 * b[..., 1].to(torch.int32)
        e, m = (v >> 10) & 31, v & 1023
        x = torch.where(e > 0, (((e + 112) << 23) | (m << 13)).view(F32), m.to(F32) * 2.0 ** -24)
        return torch.where(v >= 32768, -x, x)

    def tensor(self, name, rows=None, block=1024, out=None):
        """all rows (into `out` if given; a block at a time: what the unpacking needs besides the result stays small), or those of a list"""
        (R, cols), t, o = self.g.tensors[name]
        n, at = cols // 256 * BYTES[t], self.g.base + o
        if rows is not None: return self.decode(torch.cat([self.read(at + int(r) * n, n) for r in rows]), t, cols)
        w = torch.empty((R, cols), device=self.dev) if out is None else out
        assert w.shape == (R, cols)
        kind = name.split(".")[-2]
        row = torch.from_numpy(rope_pairs(R, self.heads[kind])).to(self.dev) if kind in self.heads else None              # official row of every row of the file
        for r in range(0, R, block):
            x = self.decode(self.read(at + r * n, min(block, R - r) * n), t, cols)
            if row is None: w[r:r + block] = x
            else: w[row[r:r + block]] = x
            self.guard.settle()
        return w

    def decode(self, raw, t, cols):
        raw = raw.to(self.dev).reshape(-1, BYTES[t])
        ints = lambda a, b: raw[:, a:b].to(torch.int32)
        if t == 14:
            ls = ints(192, 208)
            s = self.half(raw[:, 208:210])[:, None] * (ls - 256 * (ls >> 7)).to(F32)
            ql, qh = ints(0, 128).reshape(-1, 2, 2, 32), ints(128, 192).reshape(-1, 2, 32)
            k = torch.stack([(ql[:, :, 0] & 15) | ((qh & 3) << 4), (ql[:, :, 1] & 15) | (((qh >> 2) & 3) << 4), (ql[:, :, 0] >> 4) | (((qh >> 4) & 3) << 4), (ql[:, :, 1] >> 4) | (((qh >> 6) & 3) << 4)], 2)
            w = (k.reshape(-1, 16, 16) - 32).to(F32) * s[..., None]
        else:
            q = ints(4, 16)
            ls, lm = torch.cat((q[:, 0:4] & 63, (q[:, 8:12] & 15) | ((q[:, 0:4] >> 6) << 4)), 1), torch.cat((q[:, 4:8] & 63, (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)), 1)
            s, m = self.half(raw[:, 0:2])[:, None] * ls.to(F32), self.half(raw[:, 2:4])[:, None] * lm.to(F32)
            q = ints(BYTES[t] - 128, BYTES[t]).reshape(-1, 4, 32)
            k = torch.stack((q & 15, q >> 4), 2).reshape(-1, 8, 32)
            if t == 13: k = k + ((ints(16, 48)[:, None] >> torch.arange(8, device=self.dev, dtype=torch.int32)[None, :, None]) & 1) * 16
            w = k.to(F32) * s[..., None] - m[..., None]
        return w.reshape(-1, cols)

    def vector(self, name):
        (n,), t, o = self.g.tensors[name]
        assert t == 0
        return self.read(self.g.base + o, 4 * n).view(F32).clone().to(self.dev)


def rms(x, eps): return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def filled(n, step): return -(-n // step) * step


class Layers:
    def __init__(self, path, dev, limit=6.0):
        self.c, self.dev, self.guard = config(), dev, Guard(dev, limit)
        self.u = Unpack(path, dev, self.guard)
        self.inv = torch.from_numpy(inv_freq(self.c.rope_parameters["rope_theta"], self.c.head_dim))
        self.buf = {}

    def buffer(self, name, *shape):
        """one piece of memory per name, kept for the next use, seen in the shape wanted. Zeros at first: a masked key has weight 0, but 0 times what lies in fresh memory may be NaN"""
        n = int(np.prod(shape))
        if name not in self.buf or self.buf[name].numel() < n: self.buf.pop(name, None); self.buf[name] = torch.zeros(n, device=self.dev)
        return self.buf[name][:n].view(shape)

    def weights(self, l, which):
        """these matrices of a layer, side by side in one buffer that the attention's and the MLP's share"""
        names = [f"blk.{l}.{k}.weight" for k in which]
        size = [int(np.prod(self.u.g.shape(n))) for n in names]
        room, at, W = self.buffer("weights", max(sum(size), 3 * self.c.intermediate_size * self.c.hidden_size)), 0, {}
        for k, n, m in zip(which, names, size):
            W[k] = self.u.tensor(n, out=room[at:at + m].view(self.u.g.shape(n)))
            at += m
        return W

    def embed(self, ids):
        uniq, back = np.unique(np.asarray(ids), return_inverse=True)
        table = np.empty((len(uniq), self.c.hidden_size), np.float32)
        for a in range(0, len(uniq), 64):                                            # always 64 tokens: the last ones repeated
            u = uniq[a:a + 64]
            table[a:a + 64] = rms(self.u.tensor("token_embd.weight", np.concatenate((u, np.repeat(u[-1:], 64 - len(u))))), self.c.rms_norm_eps).cpu().numpy()[:len(u)]
            self.guard.settle()
        return table[back.reshape(-1)]

    def rotate(self, x, pos):
        """x [T, heads, d]"""
        a = (pos.to(F32)[:, None] * self.inv[None]).to(self.dev)                 # (the product in f32 on the CPU, as the official code)
        c, s, h = a.cos()[:, None], a.sin()[:, None], x.shape[-1] // 2
        return torch.cat((x[..., :h] * c - x[..., h:] * s, x[..., h:] * c + x[..., :h] * s), -1)

    def attend(self, local, q, K, V, n):
        """q [CHUNK, 32, 128] of positions n .. ; K, V [2, positions, 128] (a multiple of KEYS, or WIDE for a window layer's last keys). Every score matrix is [HEADS, QUERIES, keys] with one of a few numbers of keys"""
        c, dev = self.c, self.dev
        per = c.num_attention_heads // c.num_key_value_heads
        out = self.buffer("o", *q.shape)
        for t in range(0, CHUNK, QUERIES):
            hi = n + t + QUERIES
            e = filled(hi, KEYS)
            lo = min(max(0, hi - WIDE), e - WIDE) if local else 0                      # a window layer sees WIDE keys that contain everything visible
            if local: e = lo + WIDE
            pos, col = torch.arange(n + t, hi, device=dev)[:, None], torch.arange(lo, e, device=dev)[None]
            ban = (col > pos) | (col <= pos - c.sliding_window) if local else col > pos
            for g in range(c.num_key_value_heads):
                k, v = K[g, lo:e], V[g, lo:e]
                for h in range(per * g, per * (g + 1), HEADS):
                    z = torch.matmul(q[t:t + QUERIES, h:h + HEADS].transpose(0, 1) * c.head_dim ** -0.5, k.T, out=self.buffer("scores", HEADS, QUERIES, e - lo))
                    z.masked_fill_(ban[None], -float("inf"))
                    w = torch.softmax(z, -1, out=self.buffer("shares", HEADS, QUERIES, e - lo))
                    out[t:t + QUERIES, h:h + HEADS] = torch.matmul(w, v).transpose(0, 1)
            self.guard.settle()
        return out

    def run(self, l, texts):
        """layer l over every text: [h of the trunk, h of its tails ..] (numpy [positions, hidden], in place). A tail goes behind the trunk's K and V, each tail over the one before"""
        c, p, dev, d = self.c, f"blk.{l}.", self.dev, self.c.head_dim
        N = {k: self.u.vector(p + k + ".weight") for k in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "attn_q_norm")}
        local = c.layer_types[l] == "sliding_attention"
        most = max(filled(len(t[0]) + max([len(h) for h in t[1:]], default=0) + CHUNK, KEYS) for t in texts)

        def blocks(parts):
            """(h of a part, its first position in the text, block start, block end) and the block on the GPU, filled up to CHUNK"""
            for H, base in [(parts[0], 0)] + [(h, len(parts[0])) for h in parts[1:]]:
                for a in range(0, len(H), CHUNK):
                    b = min(len(H), a + CHUNK)
                    x = np.zeros((CHUNK, H.shape[1]), np.float32)
                    x[:b - a] = H[a:b]
                    yield H, base + a, a, b, torch.from_numpy(x).to(dev)
        W = self.weights(l, ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output"))
        for parts in texts:
            K, V = (self.buffer(s, c.num_key_value_heads, most, d) for s in "KV")
            for H, n, a, b, h in blocks(parts):
                x = rms(h, c.rms_norm_eps) * N["attn_norm"]
                q = rms((x @ W["attn_q"].T).reshape(CHUNK, -1, d), c.rms_norm_eps) * N["attn_q_norm"][0]
                k = rms((x @ W["attn_k"].T).reshape(CHUNK, -1, d), c.rms_norm_eps)
                if c.layer_rope_theta[l]:
                    pos = torch.arange(n, n + CHUNK)
                    q, k = self.rotate(q, pos), self.rotate(k, pos)
                K[:, n:n + CHUNK], V[:, n:n + CHUNK] = k.transpose(0, 1), (x @ W["attn_v"].T).reshape(CHUNK, -1, d).transpose(0, 1)
                o = self.attend(local, q, K, V, n).reshape(CHUNK, -1) * torch.sigmoid(x @ W["attn_gate"].T)
                H[a:b] = (h + rms(o @ W["attn_output"].T, c.post_norm_eps) * N["post_attention_norm"])[:b - a].cpu().numpy()
                self.guard.settle()
        W = self.weights(l, ("ffn_gate", "ffn_up", "ffn_down"))
        for parts in texts:
            for H, n, a, b, h in blocks(parts):
                x = rms(h, c.rms_norm_eps) * N["ffn_norm"]
                y = (torch.nn.functional.silu(x @ W["ffn_gate"].T) * (x @ W["ffn_up"].T)) @ W["ffn_down"].T
                H[a:b] = (h + rms(y, c.post_norm_eps) * N["post_ffw_norm"])[:b - a].cpu().numpy()
                self.guard.settle()


def names(j): return [j["name"]] + [t["name"] for t in j.get("tails", ())]


def run(a):
    dev = torch.device(a.dev)
    jobs = [j for j in json.loads(Path(a.jobs).read_text()) if not a.only or j["name"] in a.only.split(",")]
    out, m, t0 = Path(a.out), Layers(a.gguf, dev, a.limit), time.time()
    out.mkdir(parents=True, exist_ok=True)
    state, first = Path(a.state) if a.state else None, 0
    tag = [[names(j), len(j["ids"])] for j in jobs]
    if state and (state / "state.json").exists() and json.loads((state / "state.json").read_text())["jobs"] == tag:
        first = json.loads((state / "state.json").read_text())["layer"]
        H = [[np.load(state / f"{n}.{first}.npy") for n in names(j)] for j in jobs]
        print(f"going on at layer {first}", flush=True)
    else: H = [[m.embed(j["ids"])] + [m.embed(t["ids"]) for t in j.get("tails", ())] for j in jobs]
    count = sum(len(h) for parts in H for h in parts)
    for l in range(first, a.layers or m.c.num_hidden_layers):
        t = time.time()
        with torch.inference_mode(): m.run(l, H)
        m.guard.settle(free=True)
        assert all(np.isfinite(h[-1]).all() for parts in H for h in parts), f"layer {l}: not finite"
        if a.early and l == 1:
            name, file = a.early.split(":")
            g, h = np.load(file), H[[j["name"] for j in jobs].index(name)][0]
            e = np.linalg.norm(h - g, axis=1) / np.linalg.norm(g, axis=1)
            print(f"after layer 1, {name} against the CPU reference: median {np.median(e):.1e}, largest {e.max():.1e}", flush=True)
            assert e.max() < 1e-3, "the GPU does not compute what the CPU reference does"
        print(f"layer {l}: {time.time() - t:.1f} s, {count / (time.time() - t):.0f} positions/s; {time.time() - t0:.0f} s in all" + (f"; footprint now {m.guard.footprint():.1f} GB, most {m.guard.top:.1f} GB" if m.guard.mps else ""), flush=True)
        if state and l % 10 == 9 and l + 1 < m.c.num_hidden_layers:
            state.mkdir(parents=True, exist_ok=True)
            for j, parts in zip(jobs, H):
                for n, h in zip(names(j), parts): np.save(state / f"{n}.{l + 1}.npy", h)
            (state / "state.json").write_text(json.dumps(dict(jobs=tag, layer=l + 1)))
            for n in (n for j in jobs for n in names(j)):
                for f in state.glob(f"{n}.*.npy"):
                    if f.name != f"{n}.{l + 1}.npy": f.unlink()
    if a.layers: print(f"stopped after {a.layers} layers: a test, nothing is written"); return
    for j, parts in zip(jobs, H):
        trunk, k = parts[0], j.get("keep") or len(parts[0])                                            # 0: all
        np.savez(out / f"{j['name']}.npz", ids=np.array(j["ids"], np.int32), first=len(trunk) - k, h=trunk[-k:])
        for t, h in zip(j.get("tails", ()), parts[1:]):
            np.savez(out / f"{t['name']}.npz", ids=np.array(j["ids"] + t["ids"], np.int32), first=len(trunk) - k, h=np.concatenate((trunk[-k:], h)))
        print(f"{names(j)}: {[len(h) for h in parts]} positions, the last {k} of the first kept", flush=True)


def check(a):
    for n in a.only.split(","):
        z, g = np.load(Path(a.out) / f"{n}.npz"), np.load(Path(a.golden) / f"{n}.npy", mmap_mode="r")
        g, h = np.asarray(g[int(z["first"]):int(z["first"]) + len(z["h"])]), z["h"]
        e = np.sqrt(((h - g) ** 2).sum(-1) / (g ** 2).sum(-1))
        print(f"{n}: {len(h)} positions; relative error of the last hidden vector: median {np.median(e):.1e}, 99 % {np.quantile(e, .99):.1e}, largest {e.max():.1e} at position {int(z['first']) + int(e.argmax())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what")
    s = sub.add_parser("run")
    for n in ("gguf", "jobs", "out"): s.add_argument(n)
    s.add_argument("--only"); s.add_argument("--early", help="name:file.npy, golden h of a text after layer 1: stop if it differs"); s.add_argument("--dev", default="mps"); s.add_argument("--state"); s.add_argument("--limit", type=float, default=6.0, help="GB, footprint at which the job ends itself"); s.add_argument("--layers", type=int, help="stop after so many (a test of the memory)")
    s = sub.add_parser("check")
    for n in ("out", "golden"): s.add_argument(n)
    s.add_argument("--only", required=True)
    a = ap.parse_args()
    globals()[a.what](a)
