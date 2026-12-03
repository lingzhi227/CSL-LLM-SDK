# GDN key-head band: row ends of one key head and three state blocks

A Gated DeltaNet (GDN) layer has 16 key heads, each with 3 value heads. A band is the row ends of one key head g
and its 3 value heads, feeding three state blocks of P = 128 PEs ([gdn-state.md](gdn-state.md)). This note
describes the band as it was developed and measured: a component test in the SDK simulator (SDK 2.10.1,
`--arch=wse3`), scaled to one band. Every intermediate value (q/k/v SiLU, the q/k partial sums, r_k, s_q, kq,
beta, decay, the gates), every head's o, o_n and final state, and the quantized out-projection operands and
scales match `ref.gdn.band_engine` bit for bit.

**In the release.** The same roles, programs and band colors run inside every region, on the band column east of
the region's row ends (`gen/region_band.py`, [architecture §2](architecture.md#2-a-region-16-layers)); the 16
bands of a layer stack along that column, 34 rows each. The region versions differ from the band test in these
ways: the step's in-projection sums arrive from the region row end one hop west (there is no go word); the v/z
PEs send [scale, 8 packed words] back west for the region row end's B packet; the band's color registry starts
with the region's link colors reserved; and every band PE holds the per-layer data of all the region's GDN
layers (conv weights and history on the q/k and v/z PEs, `A_log` and `dt_bias` on the b/a PE), swapped in per
layer. `tests/test_region_gdn.py` checks a reduced region with one or four bands bit for bit against
`ref/region_gdn.region_order`, including the band's quantized out-projection operands and scales
([developer guide §7](developer-guide.md#7-tests-without-hardware)).

| File | Contents |
|---|---|
| `gen/gdn_band.py` | band geometry, row assignment, band colors, per-PE resources; the standalone test layout (`layout.csl` + `spec.json`) |
| `gen/region_band.py` | the band inside the region (`gen/mlp.py --gdn`): the same roles and colors, placed on the band column and linked to the region row ends |
| `csl/gdn/region_qk_ver.csl` | q/k role: conv + SiLU of 16 k + 16 q channels, k/q gather chain, 3-field partials |
| `csl/gdn/region_vz_ver.csl` | v/z role = feeder of one state row + out-projection row end of the same 16 values |
| `csl/gdn/region_ba.csl`, `csl/gdn/gates.csl` | b/a role: beta, decay of the 3 heads (division-free scalar functions); root of the q/k reduce; band scalars |
| `csl/gdn/conv.csl`, `csl/lib/lut.csl` | causal conv1d (kernel 4) + bf16 SiLU; vectorized table lookups (bf16 SiLU, f32 gate) |
| `csl/gdn/region_state_ver.csl` (+ `reduce2.csl`, `scalar.csl`) | the state blocks ([gdn-state.md](gdn-state.md)) |
| `ref/gdn.py` | `make_band_inputs`, `band_engine` (bit-exact), `band_transformers` (Transformers f32/bf16 chain + vLLM FP8) |

The band test's own programs (the row-end programs `rowend_qk.csl`, `rowend_vz.csl` and `rowend_ba.csl`, of which
the `region_*.csl` programs are versions, a step ticker and filler PEs, the standalone state program) and its
test scripts are a component test of the development tree (not in this release), so the standalone layout that
`python3 gen/gdn_band.py` writes does not compile from this repository. `lut.csl` was validated bit-exact inside the
band test (a one-PE check of it did not finish in 25 minutes of simulation); its timings come from a probe.

## 1. Row assignment (changed from the layer plan)

The layer plan ([layer-plan.md](layer-plan.md)) put q, k, v, z of a band into separate row groups (q 0–3, k 4–7,
v 8–19, z 20–31, b/a 32) and gave the out-projection 12 inputs per row end. Here the in-projection rows of the
band are permuted (any permutation is free: it is just which outputs each row end's GEMV tile holds) so that
every downstream step stays local:

| band row y | holds (32 in-projection outputs, f32 sums) | role |
|---|---|---|
| 8h + r (h < 3, r < 8) | v[h][16r .. 16r+16), z[h][16r .. 16r+16) | **feeder of state row (h, r)** and **out-projection row end of the same 16 values** |
| 24 + i (i < 8) | k[16i .. 16i+16), q[16i .. 16i+16) | q/k row end: conv/SiLU, gather chain, partial Σk², Σq², Σkq |
| 32 | b[0:3], a[0:3] | beta, decay; root of the q/k reduce; band scalars |
| 33 | — | spare (in the band test: the test's go ticker) |

* A state row's tail (v_row, gate_row) is produced by its own feeder.
* The FP8 128-group of a head is exactly its 8 v/z row ends. o_n of a state row goes 16 hops west to the row
  end that already holds z for the same 16 values. **Out-projection consequence:** the B phase takes 16 inputs
  per row end on 24 of the band's 34 rows, which is 16 × 24 × 16 bands = 6,144, instead of 12 on 32 rows. Cells
  of the other 10 rows idle in that phase. Each out-projection tile is then 16 inputs × 16 outputs. The region
  uses this mapping (`gen/weights.py`: the GDN out-projection operands come from the v/z rows only).
* q and k of the same 16 channels share a row end, so Σk², Σq² **and Σkq** are one 3-field partial per row end,
  and one chain reduce over 8 row ends gives r_k, s_q and kq.

The weight mapping of every band row, including the BF16 b/a projections in the cells of band row 32, is in
the header of `gen/weights.py`.

## 2. Dataflow per token step (`gen/gdn_band.py`, `csl/gdn/region_*.csl`)

1. **q/k row ends**: bf16(sums), conv1d (kernel 4) of 32 channels, bf16 SiLU of k (16). Own k goes on the gather
   chain, then the k segments of the row ends to the south are forwarded (CE `mov32` fabin → fabout). The stream
   that leaves q/k 0 is k[0:128], then q[0:128] on `band.kq`, a column multicast to all 24 v/z row ends. Then
   the SiLU of q: own q and the southern q segments follow once the k forward is done. Then the 3-field partials
   go into a chain reduce (`band.qk_red`, collectives reduce, n = 3) south to the b/a row end. **k and q are sent
   un-normalized**, so the stream does not wait for the norm reduction.
2. **v/z row ends** (each one a feeder): at the step start they arm a 256-word CE forward `band.kq` → `gdn.in`
   east into their state row. Meanwhile: conv + SiLU of v (16), gate = silu(z) in f32 (16). When the forward,
   the band scalars (`band.scal`) and v/gate are done, they send the tail [decay_h, beta_h, kq, r_k, s_q, v_row,
   gate_row] into the same stream.
3. **b/a row end**: beta, decay of the 3 heads (`csl/gdn/gates.csl`, division-free). Root of the q/k reduce:
   r_k = rsqrt(Σk² + eps), r_q = rsqrt(Σq² + eps), s_q = r_q/√128, kq = (Σkq·s_q)·r_k. Then it multicasts
   [r_k, s_q, kq, beta[3], decay[3]] north. The q/k row ends pass it through.
4. **state blocks** ([gdn-state.md](gdn-state.md)): recurrence with the folded scales, two-pass norm, o_n
   gathered west to the feeder, FP8 scale broadcast to the feeders.
5. **v/z row ends** quantize their 16 o_n with the head's scale (`csl/lib/fp8.csl` `quantize_f16`, vLLM
   semantics). The result, the out-projection kernel's f16 operands plus the scale, is in place for the
   out-projection B phase (in the region: sent back west to the region row end).

**Colors** (one registry; the three blocks reuse the five `gdn.*` names, 15 colors in all; the numbers are the
standalone band's):

| name | colors | pattern |
|---|---|---|
| band.go | 10 | ticker → all row ends (test only) |
| band.kq | 11 | q/k 0 → v/z row ends, column multicast of 256 words |
| band.kq_chain.seg | 14, 15 | q/k i → i−1, CE gather chain (column_reduce routes) |
| band.qk_red.seg | 18, 19 | 3-field chain reduce to the b/a row end |
| band.scal | 0 | b/a → v/z row ends (q/k row ends pass through) |
| gdn.in, gdn.norm_row, gdn.norm_col, gdn.norm_bcast, gdn.gather | 1; 2,3; 4,5; 6; 7,8 | per block, as in [gdn-state.md](gdn-state.md) |

**Resources per PE role** (per-PE allocation; the busiest PE of each role):

| role | input queues | output queues | microthreads | local tasks | memory (main buffers) |
|---|---|---|---|---|---|
| v/z row end | go, kq, scal, norm_bcast, gather.fwd (5) | east (1) | go, east, scal, norm_bcast, gather (5) | 7 | SiLU table 7.75 KB, gate table 15.5 KB, conv 0.5 KB |
| q/k row end | go, fin, qk_red.fwd (3) | out, qk_red.out (2) | go, out, qk_red (3) | 5 | SiLU table 7.75 KB, conv 1 KB |
| b/a row end | go, qk_red.fwd (2) | scal.out (1) | go, qk_red, scal (3) | 4 | < 1 KB |
| state PE / root column / norm root | 4 / 6 / 6 | 2 | 5 | 10 | S 512 B, packet 1.2 KB |

PEs per band: 34 row ends + 3 × 128 state PEs. In the region each state PE and band PE serves all 12 GDN layers
of its region: per layer a band PE needs its conv weights and history, 0.9 KB as f32 or 0.45 KB as bf16.

## 3. Rounding points and the reference order

| stage | engine (`ref.gdn.band_engine`, bit-exact) | Transformers chain (`band_transformers`) |
|---|---|---|
| in-projection output | bf16(f32 sum) | the same |
| conv1d | f32 products of bf16 values (exact), summed oldest tap first from 0, → bf16 | float64 sum → bf16 |
| SiLU (q, k, v) | bf16 table of the original scalar semantics (`ref/silu_table.py`) | bf16(f32 silu) |
| q, k L2 norm | r = rsqrt(Σx² + 1e-6) (Newton, f32) applied as scalars at the state PEs; s_q = r_q·f32(1/√128) | x·rsqrt(Σx² + eps), then /√128, per element |
| kq | (Σ k·q over the un-normalized SiLU values)·s_q·r_k | — (the recurrence uses q·S directly) |
| beta | bf16(sigmoid) via exp_neg + Newton reciprocal | bf16(sigmoid) |
| decay | exp_neg(−exp(A_log)·softplus(a + dt_bias)), atanh series log1p, Cody–Waite exp | f32 exp, softplus |
| gate silu(z) | correctly rounded f32 table for \|z\| in [2^-9, 96), z(½ + z/4) below | f32 silu |
| state, norm, FP8 | `engine_order` ([gdn-state.md](gdn-state.md)), vLLM quantization | f32 torch order, vLLM quantization |

## 4. Measured critical path (simulator, P = 128 blocks, 4 steps after an 8-token warm-up)

The host launches `f_init` on every PE, reads one word from every PE as a barrier, then launches `f_run`. The
test's ticker then sends one go word per step, 9,000 cycles apart. Every row end waits 2·y cycles after its go,
so all of them start at the same moment, the moment the in-projection sums are at the row ends (t = 0). Row-end
times are on their own TSC. State-PE times are mapped to their feeder's clock with the norm broadcast (offset
spread 0 over steps).

Typical step (no SiLU slow path, step 2; slowest PE of each kind):

| event | cycles | |
|---|---:|---|
| q/k: bf16, conv of 32 channels, SiLU of k; k leaves | 1,038 | |
| b/a: beta, decay of 3 heads done | 1,247 | (off the path) |
| v/z: v SiLU and gate ready | ~1,240 | (one row end hit the slow path: 1,984; off the path) |
| k complete at the state PEs | 1,303 | gather chain + column multicast + feeder forward + row |
| q leaves q/k 0 (SiLU of q, then the k segments must have passed) | 1,548 | |
| q/k partials → b/a total | 1,774 → 1,896 | |
| band scalars sent / at the v/z row ends | 2,020 / 2,109 | |
| q complete at the state PEs | 1,835 | |
| state: prod_q + accumulate + combine done | 2,318 | |
| tail at the state PEs (v/z sent it at 2,202) | 2,339 | the q path and the scalar path meet here |
| **o ready** | **2,402** | |
| r at the state PEs (norm pass 1 + broadcast) | 2,745 | |
| **o_n ready** | **2,849** | |
| o_n gathered at the v/z row ends / FP8 scale there | 3,054 / 3,127 | |
| **quantized o_n at the out-projection row ends** | **3,639** | quantize 512 |
| state update done (off the path) | 3,386 | |

Per step: 3,640 / 4,038 / 3,639 / 4,669 cycles. Steps 1 and 3 are slower because one of the 16 q/k SiLU
segments of the step contained a conv output with |x| < 2^-9. `lut.csl` then redid that segment with the exact
scalar loop (+400 to 1,000 cycles on the path). At unit-scale conv outputs a segment of 16 values hits it with
~3.5 % probability, so one of the 16 segments of a step does so in roughly 40 % of the steps (§7, point 1).

PE-local stages: state prod_k 287, prod_q + accumulate + combine 483, delta/o 63, pass 1 + r 353, gate 111,
update 381; v/z quantize 512; `lut.silu16` of 16 values 366 (102 index + ~150 gather + ~170 gather + 91 range
check), `lut.gate32` 332 (scalar loop before: 1,024 / 833).

## 5. Exactness and accuracy (seed 3, 4 steps)

* **Bit-exact** vs `ref.gdn.band_engine`: k/q SiLU (512 + 512 values), q/k partials, the band scalars (r_k, s_q,
  kq, beta, decay), v SiLU and gates (1,536 each), o, o_n and final S of all three heads, the FP8 scales and all
  1,536 quantized operands. The standalone state blocks (P = 128, 64) are bit-exact too.
* Versus the Transformers f32/bf16 chain: **0** bf16 mismatches in the k, q, v SiLU values, **0** gate
  mismatches (f32), **0** beta mismatches, decay max relative difference 1.6e-7, o max |Δ| / max |o| 4.2e-7 (vs
  float64: engine 3.4e-7, Transformers f32 order 4.7e-7), **0** o_n bf16 mismatches, **0** FP8 code and scale
  mismatches (1,536 values).
* Inputs (`make_band_inputs`): in-projection sums N(0, 1) (a: N(0, 0.5)), bf16 conv weights N(0, 0.35),
  A ∈ [1, 8], dt ∈ [0.02, 0.1], bf16 norm weight N(1, 0.2); state and conv history from 8 warm-up steps of the
  engine order.

## 6. Things learned on the way

* `tsc` counts from each PE's launch. With 8k-word table loads before the launch, the v/z row ends started ~47k
  cycles after the q/k row ends and the test's go words piled up. Hence `f_init` + barrier + `f_run`.
* A loop whose body contains a call site costs ~45 cycles per iteration even when the call is not taken. A bare
  table gather costs ~9 (a one-PE op-cost experiment). `lut.csl` therefore gathers branch-free and falls back to
  the exact loop only when a vector range check fails (§7, point 1).
* `qwen_math.csl`'s scalar sigmoid/softplus/exp (loop range reduction, seven divisions per softplus) took 4.1k
  cycles for 3 heads. `gates.csl` takes 1.25k, which takes it off the path.
* `timeout` does not stop the simulator's container python (use `-s KILL`).

## 7. Open points and proposals

1. **SiLU slow-path spikes.** Handle |x| < 2^-9 branch-free too: SiLU = bits − 0x80, gate = x(½ + x/4), merged
   with masks. That costs ~7–9 vector ops (~150 cycles) per call, every time, and removes the 400–1,000 cycle
   spikes. Only |x| ≥ 96 would keep the scalar fallback. The release's `csl/lib/lut.csl` fixes values below
   2^-9 with vector ops through a mask of their class and keeps the exact scalar loop only below 2^-125 (see its
   header); the cycles of §4 were measured with the earlier scalar fallback.
2. **Quantize at the end (512).** It is `csl/lib/fp8.csl`'s op count for 16 values. A cheaper variant would be
   exact only if built on the same residual test. This is the largest single remaining stage after the state
   compute.
3. **q path.** q leaves 510 cycles after k: SiLU of q (370) plus waiting for the k segments. The q/k row ends
   could get help from the spare row end (33), or the SiLU of k and q could be interleaved so that the first q
   segments are ready when the k stream has passed.
4. **Memory for 12 layers.** v/z row ends hold 23 KB of tables plus 12 × 0.45 KB of conv state (if stored as
   bf16), next to the A-phase buffers. In the region the v/z PE is the tightest role in SRAM
   (`csl/gdn/region_vz_ver.csl`); see [memory-budget.md](memory-budget.md).
