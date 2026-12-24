"""The golden reference for long texts, on a GPU (torch: mps, cuda) or any machine that cannot hold the model: the formulas of ref/model.py, but every layer application goes over the whole text before the next one starts.

    w = FarWeights(FarFile("host:dir/model.safetensors"), "mps")          # or a local path;  the weights are read layer by layer, a loop's layers once per pass, and nothing is written to disk
    x = run(w, {name: ids}, {name: first position wanted})                # -> {name: final hidden vectors from there on}, for logits()

A text costs about 65 KB of memory per position (7 vectors: the states, the block at work, the messages of the pass before) and 8 KB for the keys and values of the application at work;
half: the finished states, which are normalised, are kept in f16 (41 KB; for the longest texts).
Sums are made by the GPU in its own order: results differ from the CPU's by f32 rounding. tests/gate.py --dev uses this and has to give the verdict of the CPU on short texts.
Texts are filled up to a multiple of STEP positions; the experts work on all texts together, so many short texts cost little more than one long one.
Everything comes in few sizes, filled up with positions behind the end: Apple's library compiles a program for every size it meets and keeps it. The GPU works behind the program, so there are waits: else a layer's
temporaries would all exist at once.
"""
import json
import math
import shlex
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .checkpoint import E2M1, E4M3, P, Checkpoint
from .model import FIRST, Model, Weights, clip, rms

CHUNK, STEP, GROUP, KEYS, JOINT = 4096, 256, 1024, 1024, 131072         # positions per call of a layer, a text's length;  an expert's inputs and the keys come in multiples of GROUP, KEYS;  positions that the experts take together
OLD8 = False                                                             # full layers: keys and values at distance >= EXT as the old pool holds them, 8-bit codes (tests/gate.py --old8)


def codes8(x):
    """x [.., 16 n] -> what the old pool's 8-bit codes give back (csl/oscan.csl): per 16 numbers s = f16(largest |x| 16 / 127), code = x 16 / s rounded, x = code s / 16"""
    y = x.half().float().view(*x.shape[:-1], -1, 16)
    s = (y.abs().amax(-1, keepdim=True) * (16 / 127)).half().float().clamp(min=2 ** -14)
    return (torch.round(y * (16 / s)) * s / 16).view_as(x)


class Ranges:
    """bytes of a file: x[a:b]. where: a path, or machine:path, read through one ssh process"""
    SERVE = "import os,sys\nf=os.open(sys.argv[1],0)\nfor l in sys.stdin:\n a,n=map(int,l.split())\n while n:\n  b=os.pread(f,min(n,1<<22),a);sys.stdout.buffer.write(b);a+=len(b);n-=len(b)\n sys.stdout.buffer.flush()"

    def __init__(self, where):
        host, _, path = where.rpartition(":")
        cmd = ["ssh", host, "python3 -u -c " + shlex.quote(self.SERVE) + " " + path] if host else ["python3", "-u", "-c", self.SERVE, path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __getitem__(self, s):
        self.p.stdin.write(f"{s.start} {s.stop - s.start}\n".encode()); self.p.stdin.flush()
        b = np.empty(s.stop - s.start, np.uint8)
        v, k = memoryview(b), 0
        while k < len(b):
            r = self.p.stdout.readinto(v[k:])
            assert r, "the file's bytes ended early"
            k += r
        return b


class FarFile(Checkpoint):
    def __init__(self, where, prefix=P):
        self.mm, self.p = Ranges(where), prefix
        n = struct.unpack("<Q", self.mm[0:8].tobytes())[0]
        self.hdr = json.loads(self.mm[8:8 + n].tobytes())
        self.hdr.pop("__metadata__", None)
        self.base = 8 + n

    def some(self, name, a, b):                                          # rows a .. b - 1 of a BF16 table
        o, w = self.hdr[self.p + name]["data_offsets"][0], 2 * self.hdr[self.p + name]["shape"][1]
        return self.mm[self.base + o + a * w:self.base + o + b * w].view(np.uint16).reshape(b - a, -1)


def bf16(x): return torch.from_numpy((x.astype(np.uint32) << 16).view(np.float32))


class FarWeights(Weights):
    """one layer at a time: enter(l) reads its tensors, the experts' codes stay codes"""

    def __init__(self, ck, dev, ahead=True):
        super().__init__(ck)
        self.table, self.head = {}, []                                  # name -> (ids, their rows);  the output table, for logits()
        self.dev, self.reader, self.next, self.ahead = torch.device(dev), ThreadPoolExecutor(1), {}, ahead          # (one reader: the file has one line)
        self.e2, self.e4, self.two = (torch.from_numpy(np.array(t, np.float32)).to(self.dev) for t in (E2M1, E4M3, np.exp2(np.arange(256) - 127.)))

    def __call__(self, name):
        if name not in self._t: self._t[name] = torch.from_numpy(np.ascontiguousarray(self.reader.submit(self.ck.f32, name).result())).to(self.dev)
        return self._t[name]

    def fetch(self, l): return {n[len(self.ck.p):]: self.ck.raw(n[len(self.ck.p):]) for n in self.ck.hdr if n.startswith(f"{self.ck.p}layers.{l}.")}

    def enter(self, l, then=None):
        """layer l's tensors, instead of the last layer's; then: the layer after it, read meanwhile"""
        self._t = {n: t for n, t in self._t.items() if not n.startswith("layers.")}; self.codes = {}
        raw = self.next.pop(l, None) or self.reader.submit(self.fetch, l)
        raw = raw.result()
        if self.ahead and then is not None and then != l: self.next = {then: self.reader.submit(self.fetch, then)}
        n = f"layers.{l}.mlp.experts."
        for name in list(raw):
            x = raw.pop(name)
            if name.startswith(n): self.codes[name[len(n):]] = torch.from_numpy(x).to(self.dev)
            else: self._t[name] = bf16(x).to(self.dev) if x.dtype == np.uint16 else torch.from_numpy(x).to(self.dev)
        self.nvfp4 = "w2_weight_amax" in self.codes

    def rows(self, name, ids):
        ids = np.asarray(ids)
        if name not in self.table or not np.isin(ids, self.table[name][0]).all(): self.collect(name, ids)
        have, x = self.table[name]
        return x[torch.from_numpy(np.searchsorted(have, ids))].to(self.dev)

    def collect(self, name, ids, block=8192):
        """reads the rows of a large table that many texts need, in one go over the file"""
        ids = np.unique(ids); out = torch.empty(len(ids), self.cfg.D)
        for a in range(0, self.cfg.VOCAB, block):
            at = np.nonzero((ids >= a) & (ids < a + block))[0]
            if len(at): out[torch.from_numpy(at)] = bf16(self.ck.some(name, a, min(a + block, self.cfg.VOCAB))[ids[at] - a])
        self.table[name] = (ids, out)

    def expert(self, l, e, which):
        """as in ref/checkpoint.py: exact values, one rounding of the product with the expert's factor"""
        w, s = self.codes[which + "_weight"][e], self.codes[which + "_weight_scale"][e]
        if not self.nvfp4: return (self.e4[w.int()].view(*s.shape, 32) * self.two[s.int()][..., None]).view(w.shape)
        v = torch.stack((self.e2[(w & 15).int()], self.e2[(w >> 4).int()]), -1).view(*s.shape, 16) * self.e4[s.int()][..., None]
        return (v * (self.codes[which + "_weight_amax"][e] / self.codes[which + "_weight_outer_scale_denominator"][0])).view(w.shape[0], -1)

    def memory(self):
        if self.dev.type != "mps": return ""
        live, all_ = torch.mps.current_allocated_memory() / 2 ** 30, torch.mps.driver_allocated_memory() / 2 ** 30
        return f", GPU {all_:.1f} GB, {live:.1f} of them tensors"

    def wait(self, free=False):
        if self.dev.type == "mps":
            torch.mps.synchronize()
            if free: torch.mps.empty_cache()


class Text(Model):
    """one text on its way through the applications. kv: keys and values of the application at work, [KVH, EXT - 1 + positions, HD] each, one pair for all texts: position u lies at EXT - 1 + u"""

    def __new__(cls, *a, **k): return object.__new__(cls)

    def __init__(self, w, ids, kv, half=False):
        super().__init__(w, "golden")
        n = -(-len(ids) // STEP) * STEP
        self.kv, self.margin, self.kind = kv, 0, torch.float16 if half else torch.float32
        self.h, self.states, self.blocks, self.start = self.embed(list(ids) + [0] * (n - len(ids))), [], None, None

    def up_to_experts(self, a, l, p):
        """an application up to its experts -> their inputs"""
        c = self.cfg
        if l == c.LOOP0:
            if p == 0: self.start = (self.h.clone(), list(self.states))
            else:
                self.blocks = [*self.states[len(self.start[1]) + 1:], rms(self.h, 1e-6).to(self.kind)]
                self.h, self.states = self.start[0].clone() if p < c.PASSES - 1 else self.start[0], list(self.start[1])
        if l == c.LOOP1: self.blocks = None
        n, new, xs = len(self.states), None, []
        for i in range(0, len(self.h), CHUNK):
            part, self.t = slice(i, i + CHUNK), i
            st = [s[part].float() for s in self.states]
            h, x = self.before(a, l, self.h[part], st, self.message_source([b[part].float() for b in self.blocks]) if self.blocks else None)
            xs.append(x)
            if len(st) > n:
                if new is None: new = torch.empty(self.h.shape, dtype=self.kind, device=self.h.device)
                new[part] = st[-1].to(self.kind)
            self.h[part] = h
            self.w.wait()
        if new is not None: self.states.append(new)
        return torch.cat(xs)

    def from_experts(self, a, l, y):
        """y: what the experts made of them"""
        for i in range(0, len(self.h), CHUNK):
            part, self.t = slice(i, i + CHUNK), i
            self.h[part] = self.behind(a, l, self.h[part], y[part])
        self.conv[a] = {}

    def end(self, first, last):
        """final hidden vectors of positions first .. last - 1"""
        u, _ = self.mix([s[first:last].float() for s in self.states], self.h[first:last], self.w("attn_res.output_query"))
        return self.norm(u[:, 0], "norm.weight")

    def attention(self, xq, xk, xv, a, l):
        c, n, T, t, dev = self.cfg, f"layers.{l}.attn.", xq.shape[0], self.t, xq.device
        full, g, E = l in c.GLOBAL, c.QH // c.KVH, c.EXT - 1
        tau = 1 + c.LOG_ALPHA * torch.log(((torch.arange(t, t + T, device=dev) + 1).float() / c.LOG_FLOOR).clamp(min=1))[:, None, None] if full else 1.
        q = clip(self.lin(xq, n + "wq_du.weight").view(T, c.QH, c.HD) * self.w(n + "q_l2_clip.scale"), c.CLIP) * tau
        rel = clip(self.lin(xq, n + "wr_du.weight").view(T, c.QH, c.DR) * self.w(n + "rel_l2_clip.scale"), c.RCLIP) * tau
        sink, gate = self.lin(xq, n + "attn_sink_proj.weight"), torch.sigmoid(self.lin(xq, n + "gate_attn.weight"))
        K, V = self.kv[:2]
        K[:, E + t:E + t + T], V[:, E + t:E + t + T] = self.keys(xk, a, l, "k", full), self.keys(xv, a, l, "v", full)
        Ks, Vs = self.kv[2:] if full and OLD8 else (K, V)                             # the keys and values that the scores of far positions see
        if full and OLD8: Ks[:, E + t:E + t + T], Vs[:, E + t:E + t + T] = codes8(K[:, E + t:E + t + T]), codes8(V[:, E + t:E + t + T])
        proj, o = self.w(n + "rel_logits_proj.proj"), torch.empty(T, c.QH * c.HD, device=dev)
        U = -(-(t + T) // KEYS) * KEYS if full else 0
        B = max(16, min(128, 1 << ((2 ** 21 // U).bit_length() - 1))) if full else 128          # positions per matrix of scores: a power of two, so that it divides CHUNK
        W = E + B                                                                      # the keys whose distance to one of them may be below EXT, from u = p0 - E on
        i, j = torch.arange(B, device=dev)[:, None], torch.arange(W, device=dev)[None]
        d = i + E - j
        near, at = (d >= 0) & (d < c.EXT), d.clamp(0, E)[:, None].expand(B, c.QH, W)
        heads = lambda y: y.view(B, c.KVH, g, -1).transpose(0, 1).reshape(c.KVH, B * g, -1)          # [position, query head, ..] -> [KV head, its queries, ..]
        for b in range(0, T, B):
            p0 = t + b
            bias = heads(torch.where(near[:, None], (rel[b:b + B] @ proj).gather(2, at), 0.))
            lo, n_keys = (E, U) if full else (p0, W)                                   # the keys' place in the buffer
            s = torch.bmm(heads(q[b:b + B]), Ks[:, lo:lo + n_keys].transpose(1, 2)) / math.sqrt(c.HD)
            if full:
                skip = max(0, E - p0)                                                  # there is no position before 0
                win = slice(p0 - E + skip, p0 + B)
                if OLD8:                                                               # the ring (distance < EXT) holds the keys themselves
                    ring = heads(near[:, None].expand(B, c.QH, W))[:, :, skip:]
                    s[:, :, win] = torch.where(ring, torch.bmm(heads(q[b:b + B]), K[:, E + win.start:E + win.stop].transpose(1, 2)) / math.sqrt(c.HD), s[:, :, win])
                s[:, :, win] += bias[:, :, skip:]
                seen = torch.arange(U, device=dev)[None] <= p0 + i
            else: s += bias; seen = near & (p0 - E + j >= 0)
            s.masked_fill_(~heads(seen[:, None].expand(B, c.QH, n_keys)), -torch.inf)
            w = torch.softmax(torch.cat([s, heads(sink[b:b + B])], -1), -1)[..., :-1]
            ob = torch.bmm(w, Vs[:, lo:lo + n_keys])
            if full and OLD8: ob += torch.bmm(w[:, :, win] * ring, V[:, E + win.start:E + win.stop] - Vs[:, E + win.start:E + win.stop])
            o[b:b + B] = ob.view(c.KVH, B, g, c.HD).transpose(0, 1).reshape(B, -1)
            if full and U > 16384: self.w.wait()
        return self.lin(o * gate, n + "wo_ud.weight")

    def experts(self, x, l, a):
        c, n = self.cfg, f"layers.{l}.mlp."
        s = torch.sigmoid(x @ self.w(n + "gate.weight").T)
        ids = torch.topk(s + self.w(n + "gate.bias"), c.TOPK, -1).indices
        p = s.gather(1, ids); p = p / (p.sum(-1, keepdim=True) + 1e-20) * c.ROUTE
        flat = ids.cpu().numpy().reshape(-1)
        order, count = np.argsort(flat, kind="stable"), np.bincount(flat, minlength=c.EXPERTS)
        begin, p, out = np.concatenate([[0], np.cumsum(count)]), p.reshape(-1), torch.zeros_like(x)
        for k, e in enumerate(np.nonzero(count)[0]):
            up, down = self.w.expert(l, e, "w13").T, self.w.expert(l, e, "w2").T
            for a in range(begin[e], begin[e + 1], GROUP):                             # its places (position, rank), GROUP at a time, filled up with place 0 and factor 0.  Always the same size, and a
                n = min(GROUP, begin[e + 1] - a)                                       # tensor of its own: Apple's library keeps a program and its memory for every size and offset, gigabytes in the end
                idx = np.zeros(GROUP, np.int64); idx[:n] = order[a:a + n]
                idx = torch.from_numpy(idx).to(x.device)
                at, f = idx // c.TOPK, p[idx] * (torch.arange(GROUP, device=x.device) < int(n))
                gu = x[at] @ up
                g, u = gu[:, 0::2], gu[:, 1::2]
                act = torch.tanh(g / c.GCAP) * c.GCAP * torch.sigmoid(g) * torch.tanh(u / c.UCAP) * c.UCAP
                out.index_add_(0, at, (act @ down) * f[:, None])
            if k % 8 == 7: self.w.wait()
        return out


@torch.inference_mode()
def run(w, texts, first, half=False, log=print):
    c, t0 = w.cfg, time.time()
    n = max(-(-len(v) // KEYS) * KEYS for v in texts.values())
    kv = [torch.zeros(c.KVH, c.EXT - 1 + n, c.HD, device=w.dev) for _ in range(4 if OLD8 else 2)]          # K, V (and with OLD8 their codes)
    w.collect("embed.weight", np.array([0] + [i for ids in texts.values() for i in ids if i < FIRST]))
    parts = {name: Text(w, ids, kv, half) for name, ids in texts.items()}
    w.table = {}
    for a, (l, p) in enumerate(c.APPS):
        w.enter(l, c.APPS[a + 1][0] if a + 1 < len(c.APPS) else None)
        x = torch.cat([t.up_to_experts(a, l, p) for t in parts.values()])
        w.wait(True)
        for i in range(0, len(x), JOINT):
            x[i:i + JOINT] = next(iter(parts.values())).experts(x[i:i + JOINT], l, a)
            w.wait()
        for t, y in zip(parts.values(), x.split([len(t.h) for t in parts.values()])): t.from_experts(a, l, y)
        del x, y
        w.wait(True)
        log(f"application {a}: layer {l}, pass {p}, {time.time() - t0:.0f} s{w.memory()}", flush=True)
    w.codes = {}
    return {name: t.end(first[name], len(texts[name])).cpu() for name, t in parts.items()}


@torch.inference_mode()
def logits(w, x, block=16384):
    """soft-capped logits of hidden vectors (on the CPU)"""
    if not w.head: w.head = [bf16(w.ck.some("unembed.weight", a, min(a + block, w.cfg.TOKENS))).to(w.dev) for a in range(0, w.cfg.TOKENS, block)]          # (kept for the next text)
    x = x.to(w.dev)
    return torch.tanh(torch.cat([(x @ h.T).cpu() for h in w.head], 1) / w.cfg.LCAP) * w.cfg.LCAP
