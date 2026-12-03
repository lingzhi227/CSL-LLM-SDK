# GDN state block: the gated delta rule of one value head over P PEs

A state block holds the recurrent state S (128 × 128, f32) of one Gated DeltaNet value head, spread over P PEs,
and computes one token step: the gated delta rule, the gated RMSNorm, and the FP8 quantization of the
out-projection input. The band around three blocks is in [gdn-band.md](gdn-band.md).

**How it was verified.** The first version ran bit-exact on the CS-3 as a standalone block (run
`gdn-state-hw-001`). The version described here (version 2) adds the folded q/k norm scales, the two-pass norm
reduction with the exact FP8 scale, the o_n gather and the quantization at the row's feeder. It was checked in
the SDK simulator (SDK 2.10.1, `--arch=wse3`): for P = 128 and P = 64 (centre root) every step's o, o_n, r, FP8
scale, quantized out-projection operands and the final state match `ref.gdn.engine_order` bit for bit. Version 2
did not run on the CS-3 as a standalone block. The release runs it inside every region as
`csl/gdn/region_state_ver.csl` (the same program with region run control and the state of every GDN layer of the
region), and the full-size region checks on the CS-3
([architecture §10](architecture.md#10-how-the-pieces-were-verified)) include it.

| File | Contents |
|---|---|
| `gen/gdn.py` | `StateBlock` (geometry, packet layout, colors, per-PE resources, routes; reused by `gen/gdn_band.py` and `gen/region_band.py`), the comb broadcast and its checker, the standalone test layout |
| `csl/gdn/region_state_ver.csl` | the state PE: S[0:128, own columns], recurrence, two-pass norm, o_n, gather, state update |
| `csl/gdn/reduce2.csl` | chain / two-arm line reduce with a per-pass sum or max (same routes, cfg and res as the collectives reduce) |
| `csl/gdn/scalar.csl` | scalar bf16 rounding, \|x\|, Newton rsqrt |
| `ref/gdn.py` | `engine_order` (bit-exact kernel + quantization emulation), `transformers_f64`, `transformers_f32`, `make_inputs` |

The standalone test (the state program `state.csl` with test run control, a test feeder that sends the packets,
gathers o_n and quantizes, and its test script) is a component test of the development tree (not in this
release), so the standalone layout that `python3 gen/gdn.py` writes does not compile from this repository. In the
release the feeder is the band's v/z PE (`csl/gdn/region_vz_ver.csl`).

## 1. Semantics (Transformers decode path, `modeling_qwen3_5.py`)

Per token and value head (k_dim = v_dim = 128, S is 128 × 128 f32 and persists):

```
S *= exp(g);  pred = S^T k;  delta = (v - pred)·beta;  S += k ⊗ delta;  o = S^T q
```

* q and k are L2-normalized in f32 (`use_qk_l2norm_in_kernel=True`) and q is divided by √128. beta = sigmoid(b)
  is bf16 (b is a bf16 projection). g = −exp(A_log)·softplus(a + dt_bias) and exp(g) are f32. The recurrent
  state stays f32 across tokens (the cache stores it as f32).
* `core_attn_out` is cast to bf16 before the norm (`.to(initial_dtype)`).
* `Qwen3_5RMSNormGated`: x = f32(bf16 o); var = mean(x²) in f32; n = bf16(x·rsqrt(var + 1e-6)); w·n with the
  bf16 weight → bf16 (exact product, one rounding); times silu(z) with z cast to f32 → f32 product → bf16. The
  norm rounds to bf16 three times. The weight is one 128-vector shared by all heads (`norm.weight` [128]).
* The out-projection input is quantized per 128-group (= one head) with vLLM's dynamic W8A8 rule:
  scale = max(max|o_n|, 1e-10)·f32(1/448), code = E4M3FN(f32(o_n / scale)) (`ref/fp8.py`).

## 2. What the kernel computes, and the changes of formulation

```
Sk = r_k (S^T k),  Sq = s_q (S^T q)            (old S; k, q may be un-normalized, see below)
delta = (v − decay·Sk)·beta
o     = decay·Sq + kq·delta                    (= ((decay S + k delta^T)^T q) in exact arithmetic)
S     = decay·S;  S += k·(r_k delta)           (after this PE's norm pass 2: off the critical path)
```

* **o from the old state.** The Transformers order needs two passes over S (decay, rank-1 update) between
  reading k and reading q. Here both dot products read the same old S, and the update (381 cycles at P = 128,
  721 at P = 64) runs off the critical path. The cost is the scalar kq = k·q. The band's row ends produce it in
  the q/k L2-norm reduction ([gdn-band.md](gdn-band.md)).
* **Norm scales folded into scalars.** The row ends send the SiLU values of k and q unscaled, plus
  r_k = rsqrt(Σk² + eps) and s_q = rsqrt(Σq² + eps)/√128. The PE scales its two dot products and the update
  coefficient instead of 256 vector elements. The k/q stream can then leave the row ends before their norm
  reduction is done. A feeder with normalized vectors sends r_k = s_q = 1, which is exact (no change).
* The update keeps torch's two roundings (`fmuls` by decay, then `fmuls` k·(r_k delta) and `fadds`). `@fmacs` is
  fused (§6), so it would not match.

## 3. Placement and dataflow

```
 x = 0      x = 1 ............................ x = C          (C × R state PEs, VB columns each)
 feeder r ─► S[:, v]  S[:, v+VB] ... S[:, v+(C-1)VB]          v = (r·C + c)·VB + j
   ▲  ▲      gdn.in: [k | q | decay beta kq r_k s_q | v_row | gate_row] east along row r
   │  │      gdn.norm_row / gdn.norm_col: pass 1 Σ bf16(o)², pass 2 max |o_n| (reduce2.csl)
   │  └───── gdn.norm_bcast: r, then the FP8 scale: root ─ column ─ rows ─ feeders
   └──────── gdn.gather: one-hot sum chain of the row's 16 o_n values west to the feeder
```

| P | C × R | VB | packet words | state / PE / layer | fabric (with feeders) |
|---|---|---|---|---|---|
| 128 | 16 × 8 | 1 | 293 | 512 B | 17 × 8 |
| 64 | 8 × 8 | 2 | 293 | 1 KB | 9 × 8 |

Per token step at a state PE (`csl/gdn/region_state_ver.csl`):

1. **k** (128 words, own async receive) → arm q, `prod_k = S_j ⊙ k` while q streams in.
2. **q** → arm the tail, `prod_q`, accumulate all products into 8 interleaved accumulators (consecutive writes
   8 apart), combine (writes 2·VB apart) → S·k, S·q.
3. **tail** (scalars, v, gate) → Sk, Sq, delta, o, bf16(o), Σ bf16(o)² → **pass 1** of `reduce2` along the row,
   then the root column. The norm root computes r = rsqrt(Σ/128 + 1e-6) (bit-trick start + 3 Newton steps) and
   broadcasts it.
4. **r** → o_n = bf16(bf16(w·bf16(bf16(o)·r))·silu(z)). Then **pass 2** (max |o_n|, same lines, colors,
   queues). The root broadcasts the scale `fp8.scale_of(max)`. At the same time the **gather** starts: a sum
   chain (collectives reduce, n = 16) over a vector that is −0.0 everywhere except at this PE's slot. −0.0 is the
   additive identity of IEEE addition, so every value arrives unchanged, signed zeros included.
5. **state update** once this PE's pass-2 stages are forwarded. The following token step is armed when the update, the
   gather stage and the scale word are done. `f_init` (launched on every PE before a host barrier, as in the band
   and the region) or `f_run` (the standalone test) arms the first step.

The feeder (the band's v/z row end, `csl/gdn/region_vz_ver.csl`) quantizes its 16 values with `fp8.quantize_f16` once
both the gather and the scale are in. The result is the out-projection kernel's f16 operands. The scale is exact
vLLM semantics, so nothing is approximated. A fused one-pass variant (scale from the max of the pre-r product)
would save only ~70 cycles, because the quantize (477) dominates the tail and pass 2 overlaps the gather. The
proxy max differs from max |o_n| by up to three bf16 roundings, which would move an estimated few % of the codes.
So it was not built.

**Colors** (allocated by `ColorRegistry` in `gen/collectives.py`; non-switchable colors first; the band reuses
the same five names in each block; the numbers are the standalone block's):

| name | colors | pattern | from |
|---|---|---|---|
| gdn.in | 10 | row multicast, feeder → state row (293 words) | `row_multicast(root=0)` |
| gdn.norm_row.seg | 11, 14 | row chain, n = 1, two passes | `row_reduce(root=rc)` (two arms) |
| gdn.norm_col.seg | 15, 18 | column chain on the root column, two passes | `column_reduce(root=rr)` |
| gdn.norm_bcast | 19 | comb: root → root column → rows → feeders | `gen/gdn.py` `comb_bcast` (+ `verify_comb`) |
| gdn.gather.seg | 0, 1 | row chain to the feeder, n = 16 | `row_reduce(root=0)` over feeder + row |

**Resources per PE role** (`gen/gdn.py` `state_pe`, one `PEResources` per PE: only the queues a role uses are
allocated, so the busiest state PE fits the six user input queues; the busiest PE of each role is shown):

| role | input queues | output queues | microthreads | local tasks |
|---|---|---|---|---|
| state PE | in, norm_row.fwd, norm_bcast.in, gather.fwd (4) | norm_row.out, gather.out (2) | in, norm_row, norm_col, norm_bcast, gather (5) | 10 (8–17) |
| root-column state PE | in, norm_row.acc+fwd, norm_col.fwd, norm_bcast.in, gather.fwd (**6**) | norm_col.out, gather.out (2) | 5 | 10 |
| norm root | in, norm_row.acc+fwd, norm_col.acc+fwd, gather.fwd (**6**) | norm_bcast.out, gather.out (2) | 5 | 10 |
| standalone test feeder | norm_bcast.in, gather.fwd (2) | in.out (1) | 3 | 4 |
| band v/z row end | go, kq, scal, norm_bcast, gather.fwd (5) | east (1) | 5 | 7 |

The root column is the tight spot (6 of 6 input queues). Anything more on those PEs needs a corner root (fewer
arms) or queue sharing by runtime rebinding.

## 4. Measured cycles (simulator, 8 steps, medians of steps 1–7, slowest PE)

All times count from the moment the row's feeder starts sending the packet. Every PE stamps its own TSC. The norm
broadcast's first word reaches a feeder and its state row through the same receive path, and the test uses it to
put each state PE's stamps into its feeder's clock (offset = B_pe − B_feeder − hop difference × 2; the offsets
come out identical in every step).

| version 2, centre root | P = 128 | P = 64 |
|---|---:|---:|
| k delivered (128 words) | 205 | 187 |
| q delivered | 543 | 781 |
| tail delivered | 1,040 | 1,688 |
| **recurrence: o ready** | **1,103** | **1,790** |
| r at the state PEs | 1,446 | 2,112 |
| **o_n ready** | **1,550** | **2,256** |
| o_n gathered at the feeder | 1,755 | 2,366 |
| FP8 scale at the feeder | 1,828 | 2,491 |
| **quantized o_n at the out-proj row end** | **2,305** | **2,968** |
| state update done (off path) | 2,096 | 3,108 |
| *PE-local stages* | | |
| prod_k (while q streams in) | 318 | 574 |
| prod_q + accumulate + combine | 476 | 886 |
| Sk, Sq, delta, o, bf16, Σ ob² | 63 | 102 |
| pass 1 + r broadcast (wait at a PE) | 340 | 302 |
| root: pass-1 start → total / total → r sent | 194 / 78 | 166 / 82 |
| gate, pass-2 and gather start | 111 | 152 |
| feeder quantize (16 values, `csl/lib/fp8.csl`) | 477 | 477 |
| state update | 381 | 721 |

Version 1 (o from a single packet receive, norm with one pass, no gather or quantize): P = 128 o 1,067 / o_n
1,440; P = 64 o 1,744 / o_n 2,125 (corner root: o_n 1,530 / 2,155). The centre root saves 90 cycles at P = 128.
Version 2's o is ~35 cycles later because of the 3-part receive and the two extra scalars. o_n is ~110 later
because pass 2 and the gather start in the same task.

Three quarters of the recurrence is the PE's own multiply/accumulate work. Vector × vector f32 multiply streams 2
cycles/element (§6). P = 64 doubles it, so P = 128 stays the choice.

## 5. Accuracy (seed 1, 8 steps after a 32-token warm-up state)

| | P = 128 | P = 64 | Transformers f32 order |
|---|---:|---:|---:|
| o: max_t max\|o − o64\| / max\|o64\| | 1.84e-07 | 3.03e-07 | 5.21e-07 |
| o: max elementwise rel. error (\|o64\| ≥ 1e-3 max) | 2.80e-05 | 4.62e-05 | 3.78e-05 |
| o_n (bf16) vs float64 norm: max abs / max | 3.79e-03 | 3.79e-03 | 3.79e-03 |
| o_n bf16 values ≠ Transformers f32 order | 0 / 1024 | 0 / 1024 | — |
| FP8 codes ≠ vLLM quantization of the Transformers o_n | 0 / 1024 | 0 / 1024 | — |
| final S: max abs / max | 1.70e-07 | 1.70e-07 | 1.70e-07 |

The float64 reference runs `torch_recurrent_gated_delta_rule` + the norm on the same f32 inputs without any
rounding. The o_n error is the three bf16 roundings of the norm. No compiler contraction of scalar f32 ops showed
up (scalar `a*b + c` stays two roundings).

## 6. Op costs behind the choices (one-PE op-cost probes)

* f32 **vector × vector** `fmuls` streams 2 cycles/element whatever the memory placement (128 elements: 272
  cycles); scalar × vector 1 cycle/element; `fmacs` 2 cycles/element, fused.
* Zero-stride accumulation: one chain per accumulator costs ~3 cycles per add (RAW latency); 8 interleaved
  accumulators reach the add rate. **On CS-3 a distance-1 zero-stride accumulation does not accumulate at all**
  (observed on the hardware). Every accumulation here writes the same address at most every 2nd element (combine:
  2, conv: 16/32, q/k partials: 3, products: 8). Distance 2 and 8 ran bit-exact on CS-3 (version 1).
* Each mem4d DSD takes one of 12 XDSRs per program; the state PE uses 7.
* Relative `@import_module` paths inside an imported module resolve from the directory of the PE program that
  imports it, not from the module's own directory.

## 7. Open points

1. **k-split, P = 256 (not built; P = 128 was chosen).** Estimated o ≈ 700, o_n ≈ 1,130 at twice the state PEs.
2. **MTP verify**: several positions per pass serialize on the state update.
3. **Collectives.** `comb_bcast` / `verify_comb` and `reduce2.csl` (sum/max passes) would belong in the
   collectives library ([collectives.md](collectives.md)). They live in `gen/gdn.py` and `csl/gdn/` so that the
   library files stay untouched.
