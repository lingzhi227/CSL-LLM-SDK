#!/usr/bin/env python3
"""Four ways to use wafers and GPUs for writing tokens, side by side: how fast is each user, how many wafers and cards does it take, how many users and how much context fit?

  GPU    no wafer: vLLM on GPUs                                                                                    [measured]
  PD     prefill-decode: GPUs read, wafers write; the whole KV cache lies on wafers.  `copies`: every wafer runs today's program for the users that fit [time measured, number counted];
         `layers divided`: the layers are spread over m wafers, so every layer has more room for KV, m crossings per token [modelled; Cerebras' own service lists Qwen3.8 27B with 64K and 128K, how many wafers is not public]
  KV     our placement: wafers keep all weights and as much KV as fits, GPUs scan the rest, 16 or 12 crossings     [composed from measured parts, formula checked against coupled runs for one user]
  AFD    attention-FFN: GPUs do every attention layer with its weights and hold all KV, wafers do the FFN layers, one crossing per layer    [composed from measured parts, NOT checked by a coupled run yet]
  AFDL   the same for the layers with a growing cache only; window and recurrent layers stay on the wafer (what NVIDIA describes for LPX and analysts for Amazon's Trainium3SR) [composed, not checked]

Users write at the same time.  On a GPU the users of one layer are one batch; on the wafer they follow each other through four regions.  `several users on one wafer` is not built for any engine; the time is
the sum of both sides, as if nobody overlapped (slow side), the best case is the larger of the two.  Link: R = 10 us (two Perlmutter nodes: 11 us, measured), 30 and 100 us (what serving systems report per crossing: 30 to 190 us, library/).  Run from analysis/.  Writes data/derived/strategies.csv"""
import csv
import json
import math

import placement as p
from breakeven import US, W

ROOT = p.ROOT
BW = 1107e9                                                                  # bytes/s of our scan for several conversations on an A100 40 GB [measured, G2]
CARD = 35e9                                                                  # usable memory of one
MIX = {}
for r in json.load(open(ROOT / "data/gpu/g2-mixer-40-001.json"))["rows"]:
    MIX.setdefault(r["kind"], {})[r["users"]] = r["handshake_us"]
NV = [{r["positions"]: r["alone_us"] for r in json.load(open(ROOT / "data/gpu/x1-dev-004_sweep.json"))["rows"] if r["part"] == "request" and r["model"] == m and r["heads_over"] == 4} for m in (0, 1)]      # four cards, heads divided, no exchange
OSS = {}
for f in ("g2-cuda-40-002", "g2-cuda-40-003"):
    for r in json.load(open(ROOT / f"data/gpu/{f}.json"))["rows"]:
        if r["model"] == "gptoss20b" and r["batch"] == 1:
            OSS[r["context"]] = min(OSS.get(r["context"], 1e9), r["handshake_us"])


def line(d, x):
    k = sorted(d)
    if x <= k[0]:
        return d[k[0]]
    if x >= k[-1]:
        return d[k[-1]] * x / k[-1]
    return next(d[a] + (d[b] - d[a]) * (x - a) / (b - a) for a, b in zip(k, k[1:]) if a <= x <= b)


class Qwen:
    name, N, kv_gpu, kv_wafer, room = "Qwen3.8-27B", 16, 65_536, 33_792, p.C
    fixed = 0.945                                                             # share of a wafer that weights, compute and buffers take today [from the placement]
    attn_rest = W["qwen38_27b"]["attention_block_without_kv_scan"] * US      # of one full-attention layer on the wafer, without the scan
    long_mixer = staticmethod(lambda u: line(MIX["qwen38_27b full attention"], u))
    long_weights = 16 * 104.9e6 * 2
    best_w = staticmethod(lambda n, fmax: min(p.w(n / f) + p.SUBPOOL_US * math.ceil(max(0, f - 1) * p.PAGES / p.FAR_PAGES) for f in [x / 10 for x in range(10, 101)] if f <= fmax and n / f <= p.C))
    state, layers = 159e6, 64
    rest = p.B                                                               # us of a token without the KV scans [measured]
    ffn = [W["qwen38_27b"]["mlp_block"] * US] * 64
    other = W["qwen38_27b"]["token_cycles_short"] * US - 16 * W["qwen38_27b"]["attention_block_short"] * US - 48 * W["qwen38_27b"]["gdn_block"] * US - sum(ffn)
    attn_weights = (16 * 104.9e6 + 48 * 115.8e6) * 2                          # bytes, 16 bit
    states_on_wafer = 6                                                       # conversations whose recurrent state fits beside the weights today [from the link report]
    w = staticmethod(lambda c: p.w(c))
    scan1 = staticmethod(lambda n: p.g(n, "1x40"))

    @staticmethod
    def attention(u):                                                        # us of all attention layers of a token without the scans, u users on a card
        return 16 * line(MIX["qwen38_27b full attention"], u) + 48 * line(MIX["qwen38_27b gated delta net"], u)
    # vLLM, ms per token of each user: (cards, {context: {users: ms}})
    gpu = json.load(open(ROOT / "data/gpu/s1-qwen-4x40-002.json"))["write"] + json.load(open(ROOT / "data/gpu/s1-qwen-4x40-001.json"))["write"]
    gpu_cards = 4


class Oss:
    name, N, kv_gpu, kv_wafer, room = "GPT-OSS-20B", 12, 24_576, 24_576, 131_072
    fixed = 0.64
    attn_rest = (W["gptoss20b"]["blocks"][0]["full_attention_block"] - W["gptoss20b"]["blocks"][0]["kv_pool_round_trip"]) * US
    long_mixer = staticmethod(lambda u: line(MIX["gptoss20b attention"], u))
    long_weights = 12 * 26.5e6 * 2
    best_w = staticmethod(lambda n, fmax: line({c: s for c, _, _, s in p.wafer_points("gptoss20b")}, n))      # the pool is not changed [cautious]
    state, layers = 3.3e6, 24
    ffn = [W["gptoss20b"]["blocks"][0]["moe_block"] * US] * 24
    _pts = p.wafer_points("gptoss20b")
    rest = _pts[0][1] - 12 * _pts[0][3]
    other = _pts[0][1] - 12 * _pts[0][2] - 12 * W["gptoss20b"]["blocks"][0]["window_attention_block"] * US - sum(ffn)
    attn_weights = 24 * 26.5e6 * 2
    states_on_wafer = 10 ** 6
    _scan = {c: s for c, _, _, s in _pts}
    w = staticmethod(lambda c, _s=_scan: 0.0 if c <= 0 else line(_s, c))
    scan1 = staticmethod(lambda n: line(OSS, n))

    @staticmethod
    def attention(u):
        return 24 * line(MIX["gptoss20b attention"], u) + 12 * line(OSS, 128) * 0.5      # window layers: a scan of 128 positions, about half of the smallest measured one [ASSUMED]
    gpu = json.load(open(ROOT / "data/gpu/s1-oss-40-003.json"))["write"] + json.load(open(ROOT / "data/gpu/s1-oss-40-002.json"))["write"]
    gpu_cards = 1


def scan(M, U, n, cards):
    """one layer's scan for U users of n positions on `cards` A100, query in host memory to answer in host memory"""
    if n <= 0:
        return 0.0
    more = M.kv_gpu / M.N / BW * 1e6                                          # us per position of one more user
    if cards == 1:
        return M.scan1(n) + (U - 1) * n * more
    if U >= cards:                                                            # every card takes its users
        u = math.ceil(U / cards)
        return M.scan1(n) + (u - 1) * n * more
    return line(NV[M is Oss], n) + (U - 1) * n * more / cards                 # fewer users than cards: the heads are divided over the cards [measured for one user]


def kv_share(M, U, n, cards, R):
    c = min(n, M.room / U)
    s = scan(M, U, n - c, cards)
    per = max(M.w(c) if c else 0.0, s + R) if n > c else M.w(c)
    wafer = M.rest * (1 + (U - 1) / 4)
    return wafer + M.N * per, max(M.N * per, U * M.rest / 4)


def afd(M, U, n, cards, R):
    u = math.ceil(U / cards)
    gpu = M.attention(u) + M.N * scan(M, U, n, cards)
    wafer = U * sum(M.ffn) + M.other
    return gpu + wafer + M.layers * R, max(gpu, U * sum(M.ffn) / 4)


def afd_long(M, U, n, cards, R):
    u = math.ceil(U / cards)
    gpu = M.N * (M.long_mixer(u) + scan(M, U, n, cards))
    wafer = M.rest - M.N * M.attn_rest
    return gpu + wafer * (1 + (U - 1) / 4) + M.N * R, max(gpu + M.N * R, U * wafer / 4)


def divided(M, U, n, R):
    """layers spread over m wafers: (m, us per token, best case)"""
    per = M.room / (1 - M.fixed)                                              # positions per whole wafer of KV
    m = next(m for m in range(1, 100) if (m - M.fixed) * per >= U * n)
    w = M.best_w(n, max(1.0, (m - M.fixed) / (1 - M.fixed) / U))
    one = M.rest + M.N * w + (m * R if m > 1 else 0)
    return m, one + (U - 1) * one / (4 * m), max(one, U * one / (4 * m))


def cards_for(M, U, n, per_card_weights=0.0, keep=0):
    need = U * max(0, n - keep / U) * M.kv_gpu + (U * M.state if per_card_weights else 0)
    return max(1, math.ceil(need / (CARD - per_card_weights))) if need > 0 else 0


def main():
    rows = []
    for M, R in ((M, R) for M in (Qwen, Oss) for R in (10, 30, 100)):
        print(f"\n{M.name}, round trip {R} us: wafer alone keeps {M.room / 1e3:.0f}K positions in all; a token costs the wafer {M.rest / 1e3:.2f} ms without scans, its FFN layers {sum(M.ffn) / 1e3:.2f} ms")
        for n in (32768, 65536, 130000):
            for U in (1, 4, 16, 64):
                g = {r["conversations"]: r["ms_per_step"] for r in M.gpu if r["context"] in ((n, 131072, 120000) if n == 130000 else (n,)) and "ms_per_step" in r}
                out = {}
                if U in g or (min(g, default=99) <= U <= max(g, default=0)):
                    out["GPU"] = (0, M.gpu_cards, line(g, U) * 1e3, None)
                total = U * n
                if n <= M.room:                                              # every wafer is a whole copy of today's program [time measured for one user per wafer]
                    out["PD, copies"] = (math.ceil(U / (M.room // n)), 0, M.rest + M.N * M.w(n), None)
                nw = math.ceil(U / M.states_on_wafer)                         # wafers with the weights: the fixed-size states of their users must fit
                u = math.ceil(U / nw)
                m, one, best = divided(M, U, n, R)
                if m > 1:
                    out["PD, layers divided"] = (m, 0, one, best)
                for cards in (1, 4):                                         # per wafer with weights
                    s = f"{cards} card{'s' * (cards > 1)} per wafer"
                    if cards >= cards_for(M, u, n, keep=M.room) and n * u > M.room:
                        out["KV, " + s] = (nw, nw * cards, *kv_share(M, u, n, cards, R))
                    if cards >= cards_for(M, u, n, M.long_weights) and n * u > M.room:
                        out["AFDL, " + s] = (nw, nw * cards, *afd_long(M, u, n, cards, R))
                    if cards >= cards_for(M, U, n, M.attn_weights):
                        out["AFD, " + s] = (1, cards, *afd(M, U, n, cards, R))
                for k, (nw, ng, t, best) in out.items():
                    rows.append(dict(model=M.name, link_us=R, context=n, users=U, way=k, wafers=nw, a100_40=ng, ms_per_token=round(t / 1e3, 2), ms_per_token_best_case=round(best / 1e3, 2) if best else "", tokens_per_s_each=round(1e6 / t), tokens_per_s_all=round(U * 1e6 / t)))
                print(f"  {n // 1000:4d}K x {U:2d} users: " + " | ".join(f"{k}: {v[0]}w+{v[1]}g {v[2] / 1e3:.1f} ms" + (f" (best {v[3] / 1e3:.1f})" if v[3] and U > 1 else "") for k, v in out.items()))
    with open(ROOT / "data/derived/strategies.csv", "w", newline="") as f:
        o = csv.DictWriter(f, list(rows[0])); o.writeheader(); o.writerows(rows)
    R = 10
    print("\nOne user, 64K tokens, where an attention-FFN token goes:")
    for M in (Qwen, Oss):
        print(f"  {M.name}: GPU reads projection weights and states {M.attention(1) / 1e3:.1f} ms, scans KV {M.N * scan(M, 1, 65536, 1) / 1e3:.1f} ms, wafer FFN {sum(M.ffn) / 1e3:.2f} ms, crossings {M.layers * R / 1e3:.2f} ms")


if __name__ == "__main__":
    main()
