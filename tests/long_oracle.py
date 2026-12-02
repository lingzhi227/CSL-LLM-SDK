#!/usr/bin/env python3
"""Teacher-forced CPU-reference gate of a closed-loop run (needs torch and the pinned CPU reference).

The run's own sequence (its prompt, then the wafer's token of every pass) goes through the reference in
chunks (host/ref_device.ReferenceDevice.forward_chunk, the KV cache through the device's codec with
--kv fp8). At every generated position the host head gives the oracle's record (ties, top-2, the
wafer token's logit), and both gates of host/loop.py are applied to the wafer's tokens, all of them
(--ignore-eos runs included), each position on its own (teacher forcing).

    python3 tests/long_oracle.py --model M --reference R --tensors T --kv fp8 \\
        --run tests/result-wafer4l-long.json --out tests/result-oracle-long.json
    # the release gate's setting is the default: --chunk 256 --threads 14 (a 14-core i9-10940X: ~80-95 s per
    # 512 positions against ~125-147 s at 512 / 20; chunk and threads both change the reference's rounding, so a
    # gate is reproducible only at the same pair, and its logits differ slightly from rc1's 512 / 24 gate)
    # --positions N: only the first N passes; --check-sequential K: also the first K positions one at a
    # time, to measure how far the chunked rounding moves h (max |dh| per position);
    # --seq-window A:B: also positions A .. B one at a time (forward()) on a fork of the chunked prefix's
    # cache, then the chunked run goes on from A on the original (its blocks split at A); --save-h F.npz:
    # every generated position's h (and the window's); --save-h-all F.npz: every computed position's h (the MTP draft
    # check, tools/mtp_draft_check.py). --run may also be a session conversation
    # (tests/session_hw.py: inputs per position, the judged [position, token] of every generated token)

Prefix cache (--prefix-cache DIR): the reference's cache (FP8 KV, GDN conv / recurrent states) after the prompt's
whole chunks, positions 0 .. P-1 with P the last chunk start at or before the first judged position, is saved
and reused, so the gate after a run only processes the chunks with generated positions. The chunks are the
ones the full run takes (P is one of its chunk starts and the prefix ends on a chunk boundary), and the saved
tensors come back bit for bit, so every h, logit and verdict is the full run's. The file is keyed by the
prefix's ids and chunk starts, --kv, --threads and the model / reference / tensors paths: another run of the
same prompt reuses it; anything else misses and computes. The prompt alone is enough to build it, so it can
run while the hardware job compiles, queues or loads:

    python3 tests/long_oracle.py --model M --reference R --tensors T --kv fp8 \
        --prompt WORKLOAD.json --prefix-cache ~/oracle-prefix           # prompt only: build the prefix, exit
    python3 tests/long_oracle.py ... --run RESULT.json --prefix-cache ~/oracle-prefix --out ORACLE.json
    # --prefix-check: also recompute the prefix and assert the loaded cache equals it bit for bit
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host.checkpoint import Checkpoint  # noqa: E402
from host.config import ModelConfig  # noqa: E402
from host.loop import GATE_DELTA, gate_divergence, tie_aware_divergence  # noqa: E402
from host.vocab import Embedding, Head  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--tensors", type=Path, required=True)
    p.add_argument("--kv", default="fp8")
    p.add_argument("--threads", type=int, default=14, help="torch threads (the release gate: 14, the physical cores)")
    p.add_argument("--run", type=Path, help="a closed-loop result (host.generate --device wafer)")
    p.add_argument("--prompt", type=Path, help="prompt only (a workload or a result with prompt_ids): build the "
                   "--prefix-cache entry of its whole chunks and exit")
    p.add_argument("--prefix-cache", type=Path, help="directory of saved prompt prefixes (the cache after the "
                   "prompt's whole chunks): reuse a matching one, else compute and save it")
    p.add_argument("--prefix-check", action="store_true", help="also recompute the prefix: the loaded cache must "
                   "equal it bit for bit")
    p.add_argument("--chunk", type=int, default=256, help="positions per reference call (the release gate: 256)")
    p.add_argument("--positions", type=int, help="only the first N passes")
    p.add_argument("--check-sequential", type=int, default=0, help="also the first K positions one at a time")
    p.add_argument("--seq-window", help="A:B, positions also run one at a time from the chunked prefix")
    p.add_argument("--save-h", type=Path, help="npz of the generated positions' h (bf16 bits)")
    p.add_argument("--save-h-all", type=Path, help="npz of every computed position's h, the prompt's too (bf16 bits; "
                   "tools/mtp_draft_check.py: the MTP's g; with --prefix-cache the loaded prefix has none)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    assert (a.run is None) != (a.prompt is None), "--run (the gate) or --prompt (build a prefix only)"
    assert a.prompt is None or a.prefix_cache, "--prompt builds a --prefix-cache entry"
    assert a.run is None or a.out, "--out"

    from host.ref_device import ReferenceDevice
    if a.prompt is not None:                   # the prompt's positions; the first judged is its last
        work = json.loads(a.prompt.read_text())
        inputs = [int(t) for t in (work["prompt_ids"] if isinstance(work, dict) else work)]
        judged, n_prompt = {}, len(inputs)
        first_judged = n_prompt - 1
    else:
        run = json.loads(a.run.read_text())
        inputs, judged, n_prompt = run_positions(run, a.positions)
        first_judged = min(judged)
    N = len(inputs)
    cfg, ckpt = ModelConfig.load(a.model), Checkpoint(a.model)
    emb = Embedding(ckpt)
    t0 = time.monotonic()
    head = Head(ckpt, cfg, resident=True, order="host")
    dev = ReferenceDevice(a.model, a.reference, a.tensors, threads=a.threads, kv=a.kv)
    log(f"reference (KV {a.kv}) and head loaded in {time.monotonic() - t0:.0f} s; {N} passes, prompt {n_prompt}")

    seq_dh = []
    if a.check_sequential:                     # chunked against one position at a time, on a fresh cache
        K = a.check_sequential
        dev.reset()
        ys = [dev.forward(emb.row(t), q) for q, t in enumerate(inputs[:K])]
        dev.reset()
        yc = dev.forward_chunk(np.stack([emb.row(t) for t in inputs[:K]]), 0)
        f = lambda b: (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)   # noqa: E731
        seq_dh = [float(np.max(np.abs(f(ys[q]) - f(yc[q])))) for q in range(K)]
        log(f"chunked vs sequential, first {K} positions: max |dh| {max(seq_dh):.4g}")

    def record(q, h):                          # a generated position: the wafer's token against the oracle's
        choice, rec = head.step(h, judged[q])
        return dict(position=q, output=judged[q], choice=int(choice), **rec, **top3(head.logits(h)))

    window = tuple(int(v) for v in a.seq_window.split(":")) if a.seq_window else None
    starts = sorted(set(range(0, N, a.chunk)) | ({window[0]} if window else set()))
    dev.reset()
    steps, seq_steps, hs, hs_all, t1 = [], [], {}, {}, time.monotonic()
    P, pre = 0, None
    if a.prefix_cache:                         # the prompt's whole chunks: the last chunk start <= the first judged
        limit = min(first_judged, window[0]) if window else first_judged   # the window runs from the chunked prefix
        P = max(s for s in starts if s <= limit)
        pre = PrefixCache(a.prefix_cache, prefix_key(a, inputs[:P], [s for s in starts if s < P]), P)
        if P and pre.load(dev):
            log(f"prefix 0 .. {P - 1} loaded ({pre.path.name}, {time.monotonic() - t1:.0f} s)")
            if a.prefix_check:
                loaded = PrefixCache.state(dev)
                dev.reset()
                for p0, p1 in zip(starts, starts[1:] + [N]):
                    if p0 >= P:
                        break
                    dev.forward_chunk(np.stack([emb.row(t) for t in inputs[p0:p1]]), p0)
                PrefixCache.assert_equal(loaded, PrefixCache.state(dev))
                log(f"prefix check: recomputed 0 .. {P - 1}, equal to the loaded cache bit for bit")
    for p0, p1 in zip(starts, starts[1:] + [N]):
        if a.prompt is not None and p0 >= P:   # prompt only: the prefix is all it builds
            break
        if pre is not None and pre.loaded and p0 < P:
            continue
        if window and p0 == window[0]:
            seq_steps = sequential_window(dev, emb, inputs, window, record, hs)
        y = dev.forward_chunk(np.stack([emb.row(t) for t in inputs[p0:p1]]), p0)
        for i in range(p1 - p0):
            if p0 + i in judged:
                steps.append(record(p0 + i, y[i]))
                hs[f"h{p0 + i}"] = y[i]
            if a.save_h_all:
                hs_all[f"h{p0 + i}"] = y[i]
        log(f"positions {p0} .. {p1 - 1} done ({time.monotonic() - t1:.0f} s)")
        if pre is not None and not pre.loaded and p1 == P:
            pre.save(dev, meta=dict(prompt=str(a.prompt or a.run), positions=P, kv=a.kv, threads=a.threads, chunk=a.chunk))
            log(f"prefix 0 .. {P - 1} saved ({pre.path})")
    if a.prompt is not None:
        log(f"prompt only: prefix of {P} positions {'reused' if pre.loaded else 'built'} "
            f"({n_prompt} prompt tokens, chunk {a.chunk})")
        return
    if a.save_h:
        np.savez_compressed(a.save_h, **hs)
    if a.save_h_all:
        np.savez_compressed(a.save_h_all, **hs_all)
    ids = [judged[q] for q in sorted(judged)]
    oracle = dict(generated_ids=ids, steps=steps)
    first = tie_aware_divergence(ids, oracle)
    gfirst, near = gate_divergence(ids, oracle)
    # teacher forcing judges each position on its own: every failing position, not just the first
    strict_fail = [s["position"] for s in steps if s["output"] not in s["ties"]]
    gate_fail = [s["position"] for s in steps if s["output"] not in s["ties"] and not (
        s["forced_logit"] >= s["top2_logits"][1] and s["top2_logits"][0] - s["forced_logit"] <= GATE_DELTA)]
    out = dict(run=str(a.run), kv=a.kv, chunk=a.chunk, threads=a.threads, chunk_starts=starts, seq_window=window, seq_steps=seq_steps,
               passes=N, prompt=n_prompt, generated=len(ids),
               tie_aware_pass=first is None, first_divergence=first, gate_pass=gfirst is None,
               gate_first_divergence=gfirst, gate_near_ties=near, gate_delta=GATE_DELTA,
               strict_failures=strict_fail, gate_failures=gate_fail,
               agree=sum(s["output"] == s["choice"] for s in steps), seq_check_max_dh=seq_dh,
               prefix=None if pre is None else dict(positions=P, loaded=pre.loaded, file=str(pre.path)),
               seconds=time.monotonic() - t1, steps=steps)
    a.out.write_text(json.dumps(out) + "\n")
    log(f"strict {'pass' if first is None else f'FAIL at {first}'} ({len(strict_fail)} positions off the ties); "
        f"gate {'pass' if gfirst is None else f'FAIL at {gfirst}'} ({len(gate_fail)} failing, {len(near)} near-ties); "
        f"agree {out['agree']} / {len(ids)}")


def prefix_key(a, ids, starts):
    """What the saved prefix depends on: its ids and chunk starts, the KV format, the threads and the files."""
    spec = dict(version=1, ids=[int(t) for t in ids], starts=[int(s) for s in starts], kv=a.kv, threads=a.threads,
                model=str(a.model.resolve()), reference=str(a.reference.resolve()), tensors=str(a.tensors.resolve()))
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


class PrefixCache:
    """The reference's cache after a prompt prefix, saved as its layers' tensors and flags (torch.save; the
    loaded tensors are the saved ones bit for bit). Loading fills a fresh cache's layers (dev.reset(): the FP8
    write hooks of the full-attention layers stay the fresh cache's own)."""

    def __init__(self, root: Path, key: str, positions: int):
        self.path = Path(root).expanduser() / f"prefix-{key[:24]}-p{positions}.pt"
        self.key, self.positions, self.loaded = key, positions, False

    @staticmethod
    def state(dev):
        """Every layer's attributes but its methods (KV tensors; GDN conv / recurrent states, flags, sizes)."""
        return [{k: v for k, v in vars(layer).items() if not callable(v)} for layer in dev.cache.layers]

    def save(self, dev, meta):
        torch = dev.torch
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with torch.inference_mode():
            torch.save(dict(key=self.key, positions=self.positions, meta=meta, kv_writes=dev.kv_writes,
                            layers=PrefixCache.state(dev)), tmp)
        tmp.rename(self.path)                  # complete files only: a crash leaves no half prefix

    def load(self, dev) -> bool:
        if not self.path.exists():
            return False
        torch = dev.torch
        blob = torch.load(self.path, weights_only=False)
        assert blob["key"] == self.key and blob["positions"] == self.positions, self.path
        dev.reset()
        assert len(blob["layers"]) == len(dev.cache.layers)
        for layer, saved in zip(dev.cache.layers, blob["layers"]):
            layer.__dict__.update(saved)
        dev.kv_writes += blob["kv_writes"]
        assert dev.cache.get_seq_length() == self.positions, (dev.cache.get_seq_length(), self.positions)
        self.loaded = True
        return True

    @staticmethod
    def assert_equal(x, y, where="cache"):
        import torch
        if isinstance(x, torch.Tensor):
            assert isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape, where
            bits = lambda t: t.detach().reshape(-1).contiguous().view(torch.uint8)   # noqa: E731  bit for bit
            assert torch.equal(bits(x), bits(y)), where
        elif isinstance(x, dict):
            assert isinstance(y, dict) and x.keys() == y.keys(), where
            for k in x:
                PrefixCache.assert_equal(x[k], y[k], f"{where}.{k}")
        elif isinstance(x, (list, tuple)):
            assert type(x) is type(y) and len(x) == len(y), where
            for i, (u, v) in enumerate(zip(x, y)):
                PrefixCache.assert_equal(u, v, f"{where}[{i}]")
        else:
            assert x == y, (where, x, y)


def run_positions(run, limit=None):
    """(inputs per position, {position: the wafer's token} of the judged positions, prompt length).
    A closed-loop result (host.generate): prompt_ids and tokens_all, judged from the last prompt position on.
    A session conversation (tests/session_hw.py): conversation = dict(inputs, judged [[position, token]])."""
    if "conversation" in run:
        conv = run["conversation"]
        inputs = [int(t) for t in conv["inputs"]]
        judged = {int(q): int(t) for q, t in conv["judged"]}
        n_prompt = min(judged) + 1
    else:
        prompt, toks = run["prompt_ids"], run["tokens_all"]
        n_prompt = len(prompt)
        n = len(toks)
        inputs = list(prompt) + [int(t) for t in toks[n_prompt - 1:n - 1]]      # pass p's input
        judged = {q: int(toks[q]) for q in range(n_prompt - 1, n)}
    if limit is not None:
        inputs = inputs[:limit]
        judged = {q: t for q, t in judged.items() if q < limit}
    assert all(q < len(inputs) for q in judged), "a judged position past the inputs"
    return inputs, judged, n_prompt


def top3(logits):
    """The three largest logits (ties by the lower id), for the record next to top2."""
    top = sorted(np.argpartition(logits, -3)[-3:], key=lambda i: (-logits[i], i))
    return dict(top3_ids=[int(i) for i in top], top3_logits=[float(logits[i]) for i in top])


def cache_digest(cache, torch):
    """Sum and size of every tensor the cache holds (KV and GDN states): equal before and after a fork."""
    total, n = 0.0, 0
    with torch.inference_mode():
        for layer in cache.layers:
            for v in vars(layer).values():       # KV tensors; the GDN layers keep conv / recurrent states per index
                for t in (v.values() if isinstance(v, dict) else v if isinstance(v, (list, tuple)) else [v]):
                    if isinstance(t, torch.Tensor):
                        total += float(t.double().sum())
                        n += t.numel()
    return total, n


def sequential_window(dev, emb, inputs, window, record, hs):
    """Positions A .. B one at a time on a fork of the cache; the original cache is checked unchanged."""
    a0, b0 = window
    d0, w0 = cache_digest(dev.cache, dev.torch), dev.kv_writes
    saved = dev.fork()
    t = time.monotonic()
    out = []
    for q in range(a0, b0 + 1):
        y = dev.forward(emb.row(inputs[q]), q)
        out.append(record(q, y))
        hs[f"seq{q}"] = y
    dev.restore(saved)
    d1 = cache_digest(dev.cache, dev.torch)
    assert d1 == d0, ("the fork wrote into the original cache", d0, d1)
    log(f"sequential {a0} .. {b0} on a fork ({time.monotonic() - t:.0f} s, {dev.kv_writes - w0} fp8 cache writes); "
        f"original cache unchanged ({d0[1]} values)")
    return out


if __name__ == "__main__":
    main()
