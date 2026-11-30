# FP8 activation quantizer (`csl/lib/fp8.csl`)

Vectorized, bit-exact E4M3FN activation quantization for the W8A8 matrix-vector
products, plus the repacked-weight decoder `unpack6`, which comes from an early
kernel experiment.

The module is part of every region program that quantizes activations or derives
their group scales: the heads and row ends (`csl/mlp/`), the GDN band and state PEs
(`csl/gdn/`) and the attention band (`csl/attn/region_band.csl`). It has therefore run
in every region program on the CS-3, where the full-size region was bit-exact against
the engine emulator ([results, section 5](results.md#5-bit-exactness-of-the-parts)).
The measurements below are from the SDK 2.10.1 simulator (WSE-3) unless they say
otherwise.

## API

```
const fp8 = @import_module("<path>/csl/lib/fp8.csl", .{ .max_n = 128 });

fp8.absmax(x: [*]f32, n: u16) f32                                  // max |x[i]|
fp8.scale_of(m: f32) f32                                           // f32(max(m, 1e-10)) * f32(1/448)
fp8.quantize_f16(x: [*]f32, n: u16, scale: f32, out_f16: [*]f16) void
fp8.quantize_group_f16(x: [*]f32, n: u16, out_f16: [*]f16) f32    // absmax + scale + quantize; returns scale
fp8.codes_from_f16(h: [*]f16, n: u16, codes: [*]u16) void          // E4M3 codes, one per u16 word
fp8.unpack6(even, odd, words, tmp) void                            // u16 DSDs (mem1d or mem4d)
```

* `out_f16[i]` is the matrix kernel's operand: the f16 `(E4M3 value) * 2^-8`, bits
  `((c & 0x7F) << 7) | ((c & 0x80) << 8)`.
* `max_n` (module parameter) bounds `n` for `absmax` / `quantize_*` (asserted in
  simulation); scratch is about `12 * max_n` bytes. `codes_from_f16` takes any `n`.
* Synchronous, no colors / queues / tasks. `out_f16` must not overlap `x`.
* `quantize_f16` accepts any positive normal scale and saturates every `|q| >= 448`
  (up to `|x / scale| < 2^100`). `quantize_group_f16` derives the scale itself and
  skips the saturation clamp, which is then provably unnecessary.

## Semantics (the gate is `ref/fp8.py`)

For a 128-group with absmax `m`:

* `s = f32(max(m, 1e-10)) * f32(0.002232142857142857)` (f32 multiply by the
  constant 1/448, as in the single-WSE engine's scalar quantizer,
  [`models/qwen38-singlewse/csl/fp8_activation.csl`](https://github.com/lingzhi227/csl-llm-sdk/blob/main/models/qwen38-singlewse/csl/fp8_activation.csl) in csl-llm-sdk);
* `q = f32(x / s)`, the correctly rounded IEEE f32 quotient;
* `code = E4M3FN(q)`: round to nearest, ties to even; subnormals on the 2^-9 grid
  below 2^-6; signed zero (`x = -0` or a tiny negative `x` gives 0x80); `|q| >= 448`
  saturates to 0x7E / 0xFE.

`ref/fp8.py` implements this with float64 midpoint comparisons (exact: every E4M3
value and midpoint has at most 5 significant bits) and numpy's correctly rounded
f32 division. Its self-check also runs a vectorized transcription of that engine's
scalar `encode()` (`fp8_codec.csl`: binary search, f32 distances) on 3M values:
identical codes. It also holds `quantize_f16_model()`, a bit-exact model of the
device algorithm.

## Why not just divide

DSD ops have no division, `@fmuls` costs 1.0 cycles/element (scalar operand) or
2.0 (vector) and `@fmacs` 2.0, while 16-bit integer / f16 ops with a scalar operand
cost 0.15 and `@fmachs` (f16 x f16 + f32) 0.54. And `x * (1/s)` is not `x / s`:
with bf16 activations, quotients on or within one f32 ulp of an E4M3 midpoint are
common (measured on Gaussian bf16 groups: 0.5% of elements and 25% of groups; 6%
of elements when the absmax significand is 1.75), so any "multiply, then fix the
rare bad cases" scheme would take its slow path in many groups. The quantizer therefore never forms
the quotient. It guesses the answer to within one E4M3 step with cheap f16 math,
then makes the last binary choice with an exact residual.

## Method

**Grid.** On the f16 bit pattern of `q * 2^-8` the E4M3 grid is exactly the
multiples of 0x80, for normal and subnormal codes alike (f16 bias 15 = E4M3 bias
7 + 8; the f16 subnormal grid 2^-24 is finer than E4M3's 2^-17 there). Truncating
the pattern of an estimate to a multiple of 0x80 gives the E4M3 value `T` at or
below it, the midpoint `M = T + 0x40` and the upper neighbour `U = T + 0x80`.

**Scaling.** With `s = 2^k * s~` (`s~` in [1, 2)), `xs = -|x| * 2^J`, `J = 4 - k`, is
one 16-bit add on the f32 high halves (exponent += J, sign bit set): exact, and
zero / f32-subnormal inputs become tiny values that still quantize to 0.
`J < 0` (scale >= 32, absmax >= 14336) uses an exact `@fmuls` instead.
Then `|xs| = |q| * S` with `S = 16 * s~`.

**Step 1, estimate.** `q8 = f16(xs) * rq`, `rq = 2^-12 / s~` from a 64-entry f16
table on the top 6 fraction bits of `s` (`@fs2h`, `@fmulh`). The estimate is within
1% (`2^-7` table + three f16 roundings); selecting the right `{T, U}` pair only
needs 1/32. `quantize_f16` clamps `q8` with `@fmaxh` to `|q8| <= 0x3EFF` so that
`T <= 125`, which is the saturation (then `M <= 432` and anything above rounds to
448). `T` and `M` follow by `@and16` / `@or16`; `@fmulh` by -256 moves `M` to the q
domain as a normal f16.

**Step 2, exact residual.** `r = M * S - |q| * S` with `S` split into three f16
pieces `c1 + c2 + c3` (top 11 bits; next 11 bits rounded; remainder in
{-2, -1, 0, 1} * 2^-19). `M` has at most 5 significant bits, so each `@fmachs`
product is exact, and near `M` (relative distance < 2^-10) every partial sum is
exact too (small numbers on a fine grid). Far from `M` they round, but the sign of
`r` is then certainly right.

With `h` half an f32 ulp of `M`: `fl(|q|) > M` iff `|q| > M + h`, and `fl(|q|) == M`
(a tie) iff `||q| - M| <= h` (`|q| = M +- h` exactly is impossible: it would need a
25-bit odd significand as a quotient of two 24-bit ones). Ties go to the even
code, so: round up iff `-r > +h S` when `T` is even, `-r > -h S` when `T` is odd.
Near `M`, `-r` is a multiple of `g = 2^(e_M - 23)` and `h S = 8 s~ * g` lies in
`[K, K+1) g` with `K = floor(8 s~)`, so the threshold can move to `(K + 1/2) g =
(2K+1) * 2^(e_M - 24)` without changing any decision. That is one more exact
product `P * thr` with the vector `P = +-2^e_M` (exponent bits of `M`; sign from
bit 7 of `T`'s pattern, i.e. the code parity) and the f16 constant `thr = (2K+1) * 2^-24`.
(For subnormal codes `-r` lives on a finer absolute grid, but the windows nest, so
the same threshold works; the host model checks this exhaustively per scale.)
The `c3` product and the threshold share one `@fmachs`: `V = M + P * thr / c3`
(one `@fmach`) has at most 8 significant bits, so `V * c3` is exact. When `c3 == 0`
(a quarter of the scales) the `@fmach` is skipped.

**Step 3.** `up` = sign bit of the final residual; `out = T + 0x80 * up`, and the
sign of `x` is applied with one AND.

| op (n = 128) | count | cycles/element each (sim, n = 512) |
|---|---|---|
| `@fabss`, `@fs2h`, stride-2 `@add16` / `@or16` / `@slr16` | 5 | 0.28 |
| `@fmulh`, `@fmaxh`, `@and16` / `@or16` (scalar) | 7 | 0.15 |
| `@sll16` | 1 | 0.28 |
| `@xor16`, `@add16`, `@and16` (two vectors), `@fmach` | 4 | 0.29 |
| `@fmachs` | 3 | 0.54 |

## Exactness evidence

**Simulator** (a component test of the development tree, not in this release: one
PE, blocks of 2048; every element's f16 operand and u8 code compared bit for bit
with `ref/fp8.py`, and every device-computed scale compared bit for bit).

A quick run (all sets, scaled down), SDK 2.10.1 simulator, 0 mismatches in every set:

| set | elements | mismatches |
|---|---|---|
| a: f16 grid x {1, 2^-30, 2^40, 1/pi}, dynamic groups (512 scales) | 65,536 | 0 |
| a: f16 grid, fixed scales 2^-8, 1/448, 0.0137, 3.7e-5, 37 (J < 0) | 81,920 | 0 |
| b: random bit patterns / +-3 ulps of boundaries / exact ties / dynamic groups | 16,384 | 0 |
| c: hidden states with outliers, SiLU*u, RMSNorm rows, sparse + all-zero, 1e-9 | 20,480 | 0 |
| d: unpack6, all 65,536 words | 65,536 | 0 |

Total 184,320 quantized elements and 704 device scales, all bit-identical. Of the
full set (all 65,536 f16 patterns x 9 scale settings, 99,840 random values,
81,920 activation values: 771k elements), the first 131,072 elements (two full
65,536-pattern dynamic sets) were also checked: 0 mismatches.

The same run also checks that `ref.fp8.quantize_f16_model()` reproduces every
device output (0 differences), which is what lets the much
larger host-only runs below stand in for the simulator.

**Host model** (`ref.fp8.quantize_f16_model` vs `ref.fp8.quantize`, 0 mismatches):

| set | elements |
|---|---|
| every f32 with `|x/s|` in [2^-12, 2^10) for 24 scales (positive for 8, alternating-sign 2^22 chunks for 16; all four `c3` cases; `J < 0` scales 37, 100, 233, 13778) | 4,429,185,024 |
| +-3 ulps of every E4M3 value and midpoint, scales 1e-12 .. 1e37 (880,285 exact ties) | 12,288,000 |
| exact ties `fl(x/s) == midpoint` | 4,096,000 |
| all 65,536 f16 patterns x 200 random scales | 13,107,200 |
| dynamic 128-groups without the clamp (`quantize_group_f16`; 627,840 exact ties) | 5,120,000 |

Below 2^-12 the code is always 0 and above 2^10 it always saturates, so the
first row is exhaustive for those scales. A mutated model (threshold `K` off by
one, or the parity sign dropped) fails 11,709 / 145,840 of 6.1M near-tie values,
so the checks do see the tie logic.

**Op numerics** (simulator probe, 6,144 crafted values each: ties, subnormals,
overflow, signed zeros): `@fs2h`, `@fh2s`, `@fmulh`, `@fmuls`, `@fsubs` are IEEE
round-to-nearest-even with subnormals, and `@fmachs` adds the exact f16 x f16
product with a single rounding: 0 mismatches. The scalar-destination form
`@fmaxs(&m, m, dsd)` does not accumulate (it is element-wise), so `absmax` uses a
vector tree.

**The single-WSE engine's scalar quantizer.** CSL's scalar f32 `/` is a software
routine. In the quantizer's domain it matched numpy on 20,480 random / near-midpoint
quotients and 10,240 exact ties (0 mismatches); it is off by 1 ulp in 191 of
20,480 cases whose quotient is an f32 subnormal (subnormal numerators), but all of
those quantize to +-0 with the right sign. So that engine's `fp8_activation.csl`
and `ref/fp8.py` give the same codes, and this module matches both.

## Cycles

TSC cycles in the simulator (one call per n; marginal cost from n = 256 -> 512):

| n | quantize_f16 | quantize_group_f16 | absmax | codes_from_f16 |
|---|---|---|---|---|
| 16 | 499 (31.2/el) | 612 | 172 | 117 |
| 64 | 733 (11.5/el) | 959 | 260 | 159 |
| 128 | 1036 (8.1/el) | 1236 (9.7/el) | 335 | 216 |
| 256 | 1660 (6.5/el) | 1946 | 456 | 327 |
| 512 | 2917 (5.7/el) | 3445 | 674 | 551 |

* Marginal cost **4.9 cycles/element**; fixed cost about 420 cycles per call
  (~20 DSD ops at ~14 cycles of issue/drain each, plus ~40 cycles of scalar setup).
* In 128-groups of real data (test blocks): quantize_f16 median 1038 cycles
  (973 when `c3 == 0`, 1140 on the `@fmuls` path for scales >= 32);
  quantize_group_f16 median 1342.
* For comparison, the scalar codec that the head program used before this module
  spent 5,865 cycles on 16 values; `quantize_f16` takes 499 for 16 and 1036 for 128.

## Caveats

* **The 5 cycles/element target is met only for large n.** The per-element cost
  is 4.9, but the ~420-cycle fixed cost per call makes n = 128 cost 8.1
  cycles/element (9.7 including absmax). Fewer, larger calls (or a batched
  multi-group entry point that runs the 14 scale-independent ops once over all
  groups) would amortize it; that is not built.
* **Op semantics.** The method relies on round-to-nearest-even and subnormals in
  `@fs2h` / `@fmulh` / `@fmach` and on the single rounding in `@fmachs`. These were
  verified in the SDK 2.10.1 simulator (op numerics above); on hardware the
  quantizer runs inside the region programs, whose CS-3 runs were bit-exact (see
  the top of this note).
* Preconditions: `scale` positive and normal; `|x / scale| < 2^100` (else the
  exponent add can overflow; always true for absmax-derived scales); no NaN / inf;
  `n <= max_n`; `out_f16` must not overlap `x`.
* `quantize_group_f16` omits the saturation clamp (proved unnecessary when the
  scale is the group's own); use `quantize_f16` for any other scale.
* Scales >= 32 (absmax >= 14,336) take the exact `@fmuls` scaling path, ~0.8
  cycles/element slower.
* Run the simulator with one thread: with the default 16 threads the test ran
  ~50x slower on a loaded machine.

## Repacked weight word (unpack6)

Two E4M3 codes `a` (even row) and `b` (odd row) per u16 word, made on the host:

```
bit 15 sign(a) | bit 14 sign(b) | bits 13..7 |a| | bits 6..0 |b|
word = ((a & 0x80) << 8) | ((b & 0x80) << 7) | ((a & 0x7F) << 7) | (b & 0x7F)
even = w & 0xBF80                                  (f16 operand of a)
odd  = ((w << 7) & 0x3F80) | ((w << 1) & 0x8000)   (f16 operand of b)
```

6 DSD ops per two weights (in the early kernel experiment: 2.07 cycles/word in the
simulator; 1.61 cycles/weight including the `@fmachs` on CS-3). `even` / `odd` /
`words` / `tmp` are u16 DSDs of equal length, e.g. strided views into an
interleaved column.
