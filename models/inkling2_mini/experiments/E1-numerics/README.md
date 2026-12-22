# E1: numerics. How far is the wafer's arithmetic from the exact model, and what goes through 16 bits?

Real weights, real text, on the CPU. **Golden** (`ref/model.py`, f32 everywhere) is the yardstick; every other chain sees the same tokens (teacher forcing).

The study also looks ahead: the rows on the *old pool* (8-bit keys and values for positions beyond 1,024) are for longer contexts, which are not in this release, and the
long texts go beyond its 1,024 positions. "The wafer" in the section on far positions is the first run of the whole model's layers on the CS-3 (`wafer-hw-001`, the host gave
the embeddings), a program before the one of this release.

| file | |
|---|---|
| `make_transcripts.py`, `make_long.py` | the texts: five chat prompts with golden's own greedy answers (2,458 tokens, 2,225 of them judged); source files and documents of this project as one user message, 8,192 and 32,768 tokens |
| `compare.py` | runs the chains (`run`) and compares them (`report`) -> `compare_transcripts.json`, `compare_long.json` |
| `ranges.py`, `summary.py` | ranges of every value along the golden chain -> `ranges.json` |
| `scales.py` | what the weights themselves allow -> `scales.json` |
| `ref/engine.py`, `ref/enginekern.c` | the wafer's rounding points as a chain, `Model(w, "engine", **options)`; `tests/check_engine.py`: without its roundings it is golden, its activation, choice and tanh are the device's bit for bit |

## Results

1. The wafer's arithmetic is closer to golden than the official BF16 chain is, on both kinds of text. The GPU servers' quantised activations are 10 times further away than it (KL).
2. Sums in f16 inside a cache PE (scores over 16 dims, values over the slots of a page), f16 histories, gate and up products added up in pairs or fours, and the gates' tanh in f16: none of them can be told from the base with this much text.
3. The old pool in **int8 with one scale per position, head and 16 dims** cannot be told from f16 either. **E4M3** with a power of two per 16 dims can: it lies between the f16 pool and the BF16 chain.
4. The loop amplifies every small difference, about 4 to 5 times per pass. That is the model: the BF16 chain does the same, and no single rounding point of ours stands out.
5. Nothing comes near the end of f16 (largest value of all: 442) with one set of scales for all layers; only `exp_act` depends on the experts' format. The one number that needs care is 1 / rms(v) of layer 23, 279. (Positions up to 8,192.)

## Distance from golden

"Differs": another first choice. "Far": golden puts the chain's choice more than 0.5 below its own (logits after the soft cap). KL(golden, chain) per position. "Sets": share of the 48 routings of a position with another set of 8 experts.

Transcripts, 2,225 positions (golden reproduces its own transcripts, 100 %):

| chain | differs | far | KL mean | KL largest | sets |
|---|---:|---:|---:|---:|---:|
| official BF16 | 1.39 % (31) | 1 | 2.5e-3 | 0.66 | 17.2 % |
| the same, exact expert codes, activations quantised as the GPU servers do (NVFP4 / MXFP8 per position) | 3.19 % (71) | 6 | 9.8e-3 | 0.70 | 34.2 % |
| **engine** | **0.72 % (16)** | **0** | **1.0e-3** | 0.06 | 10.9 % |
| engine, the gates' tanh from a table (as it was first) | 0.99 % (22) | 1 | 1.3e-3 | 0.12 | 10.9 % |
| engine, scores and values summed in f16 (v1 + v2) | 1.21 % (27) | 1 | 1.5e-3 | 0.38 | 10.6 % |
| the same two with the table | 0.81 % (18) | 1 | 1.2e-3 | 0.11 | 10.5 % |
| engine, exact 2^x everywhere | 0.63 % (14) | 1 | 1.2e-3 | 0.16 | 10.5 % |

The engine rows show the noise of the measurement too: the two runs with f32 sums have 38 differing positions of 4,450, the two with f16 sums 45, and a single position (0.38) makes 12 % of the KL in the v1 + v2 row.

The servers' row: NVFP4 inputs as vLLM's kernel makes them; for the MXFP8 layers (20 - 23) no description was at hand, the rule here is E4M3 with a power of two per 32 values that puts the largest into the top binade.

Single variants on two of the texts (985 positions; the engine itself there 10 positions, KL 1.2e-3):

| variant | differs | KL | sets |
|---|---:|---:|---:|
| v1, scores in f16 inside a slice | 6 | 1.3e-3 | 10.0 % |
| v2, values in f16 over a page's slots | 8 | 1.0e-3 | 8.8 % |
| raw k and v in the convolutions' histories in f16 | 7 | 1.4e-3 | 9.2 % |

v4, gate and up products of neighbouring inputs added up in f16 before they join the f32 sum, x carrying 2^6 so that the products are not subnormal (first text only, 384 positions; engine 7, KL 1.9e-3): pairs 5, 1.5e-3; fours 5, 2.0e-3.

Long text (repository documents in a user message), the first 5,120 tokens, 5,056 judged. A model trained on chats is unsure there (golden's first choice is the next token in 29 % of the positions), and every chain is far from golden more often:

| chain | differs | far | KL mean | KL largest | sets |
|---|---:|---:|---:|---:|---:|
| official BF16 | 10.6 % (536) | 155 | 5.9e-2 | 10.3 | 25.9 % |
| **engine** | **7.0 % (356)** | **74** | **3.5e-2** | 8.4 | 16.9 % |
| engine, old pool int8 | 7.1 % (358) | 64 | 3.2e-2 | 6.7 | 17.6 % |
| engine, old pool E4M3 | 8.2 % (413) | 90 | 4.4e-2 | 8.6 | 22.2 % |
| engine, v1 + v2 + old pool int8 | 7.1 % (360) | 73 | 3.7e-2 | 10.6 | 17.7 % |

KL by context (the old pool holds distances of 1,024 and more, so the first stretch is the same for the chains that differ only in its format):

| | 64 - 1,024 | - 2,048 | - 4,096 | - 5,120 |
|---|---:|---:|---:|---:|
| official | 3.9e-2 | 3.4e-2 | 7.0e-2 | 7.8e-2 |
| engine | 2.4e-2 | 2.7e-2 | 3.8e-2 | 5.0e-2 |
| int8 | 2.4e-2 | 2.5e-2 | 2.8e-2 | 5.5e-2 |
| E4M3 | 2.4e-2 | 3.1e-2 | 5.3e-2 | 5.8e-2 |
| v1 + v2 + int8 | 2.0e-2 | 2.3e-2 | 3.8e-2 | 6.6e-2 |

Single positions change completely (KL 8 where golden gives a token probability 1.0), in the BF16 chain as well, and not always the same ones in two runs with errors of the same size: of the engine's 14 worst positions 6 are fine or nearly
so with int8. The other expert sets there begin in applications 10 to 24, at the end of the loop's first pass or in the second. A token gate on long documents has to allow for that; the BF16 chain would need the allowance twice as often.

**Where the distance comes from.** Median distance of the sum h from golden (first 64 tokens of one text): 3e-4 before the loop, 6e-4 at the end of its first pass, 2.5e-3 at the end of the second, 1.2e-2 of the third, 1.4e-2 at the
end. BF16 starts with 4.5e-3, 10 times more, and ends with 3e-2 to 5e-2, only 1.3 to 1.7 times more. Leaving one group of rounding points exact, on the first text (384 positions; base: the engine with the table, 8 positions, KL 2.3e-3, last h 2.1e-2):

| exact | differs | KL | last h |
|---|---:|---:|---:|
| matrix inputs, embedding, states on the rows | 9 | 2.4e-3 | 2.2e-2 |
| everything of attention (q, k, v, weights, o, sigmoid) | 2 | 1.7e-3 | 1.7e-2 |
| the whole activation | 3 | 1.4e-3 | 1.9e-2 |
| only its tables | 10 | 2.1e-3 | 2.6e-2 |
| the gates' z and tanh | 8 | 2.4e-3 | 2.0e-2 |

None is worth an effort: the differences are as large as those between runs. The polynomial for 2^x looked like the largest source on this one text; on all five it is not (first table).

**The wafer's two far positions** (first run of the whole model on the CS-3: 2,202 of 2,220 tokens equal, 2 further than 0.5 in the wafer's own logits). Margins: text token minus the other one, in the chain's own capped logits.

| | golden | official | servers | engine | other engine chains | wafer |
|---|---:|---:|---:|---:|---|---:|
| math_trains, position 281, ' total' / ' starts' | +0.65 | -2.40 | -2.56 | +0.93 | 6 of 7 choose ' starts', -0.10 .. -1.99 | -2.54 |
| code_lru, position 107, ' thread' / ' capacity' | +0.09 | +0.05 | -0.05 | -0.54 | 7 of 7 choose ' capacity', -0.52 .. -0.82 | -0.56 |

The first is a position that tips over with any small error. The second is the same way in every engine chain: an effect of the planned arithmetic (which rounding: not traced) at a position that golden decides by 0.09.
Positions with another first choice than golden, all / further than 0.5 by golden's logits / by the chain's own: official 31 / 1 / 1, engine 16 / 0 / 1, servers 71 / 6 / 8. A tipped position looks much further off in its own logits than in golden's.

Not in the engine chain: the order of the additions, and that the band rounds o to f16 once, after the gate (here twice: o, then o times an f16 sigmoid).

## Ranges

Golden chain over the five transcripts, the 8,192-token text and the first 8,192 positions of the 32,768-token text: nothing here says anything about positions beyond 8,192, where tau leaves 1
(this release holds 1,024). `summary.py --out ranges.json RANGES_*.json` prints these tables from the files `ranges.py` writes.

| value | range | in application | |
|---|---:|---:|---|
| h, raw sum (goes along the rows as f16) | -375 .. 442 | 6 | largest at the end of block 0, which every pass starts from |
| states, normalised | -33 .. 40 | 19 | |
| w times the raw sum (the router's packet) | -89 .. 65 | 5 | |
| x = w u of attention / experts / head, before the norm factor | 76 / 31 / 199 | 47 / 41 / - | 0.1 % of the values below 2^-12, 2^-13, 2^-9 |
| q / k / v before clip and norm (k, v after the convolution) | 83 / 68 / 91 | 10 / 5 / 47 | a head's q is up to 86 long, its k 122; the clip is at 22.6 |
| sum of a score inside a slice of 16 dims, before any factor | 763 | | finished sums of the engine chain, not the partial ones; f16 ends 85 times higher |
| 1 / rms(v) | 0.018 .. 279 | 47 | in other layers at most 16 |
| score + bias, largest of a query | -6.6 .. 39.0 | 5 | bound: (45.3 + 16.0) tau |
| relative-position bias | -15.0 .. 15.1 | 8 | bound from the weights: 16.03 tau |
| sink | -15.5 .. 18.5 | 3 | |
| l = sum of exp over the positions | 2^-9.6 .. 2^59.1 | 5 | below 1 only at the first positions |
| z / F z, G z of the gates | 12 / 20 | 30 / 36 | |
| router logits | -12.7 .. 9.7 | 42 | the largest sigmoid is 0.9999: none saturates |
| p of an expert | 0.0004 .. 7.9 | 40 | |
| gate and up sums (with the norm factor) | -14 .. 18, +-20 | 41, 41 | gates are cut at 16 (4 tanh(g / 4) is constant there), ups at 128 |
| activation / times p | 67 / 396 | 41 / 16 | 1 % below 2^-15, 0.1 % below 2^-18 in the worst layer |
| totals before the convolution, attention / experts | 4.9 / 134 | 4 / 17 | f32 |
| after it | 142 / 510 | 4 / 17 | f32 |
| logits before the soft cap | -67 .. 96 | | |

`ranges.json` has them per application, and the exponents below which 0.1 %, 1 % and half of the values lie.

With the context (8,192-token text / the 32,768-token text so far; over all applications):

| | 0 - 1K | 1K - 2K | 2K - 4K | 4K - 8K |
|---|---:|---:|---:|---:|
| largest score | 36.1 / 38.0 | 36.1 / 37.8 | 38.4 / 38.4 | 38.5 / 39.0 |
| bias | 15.0 / 15.0 | 15.0 / 15.0 | 14.9 / 15.1 | 15.0 / 15.0 |
| log2 l | 52.3 / 55.1 | 53.6 / 56.3 | 57.3 / 58.0 | 56.8 / 59.1 |
| 1 / rms(v) | 186 / 106 | 158 / 127 | 279 / 234 | 248 / 140 |

The scores hardly grow. tau was 1 in all of this (it leaves 1 at position 8,192; 1.14 at 32,768, 1.29 at 144,000).

**Exponent window.** |y| = |score + bias| log2 e <= 88.4 tau. `docs/pool.md` says |B| is a few units and |y| <= 100; the weights allow |B| = 16 tau, and then 100 is passed in theory from position 30,400 on (114 at 144,000, with 1,024
slots l <= 2^124, just inside f32 but beyond the 2^120 of `fmath.inverse`). Seen: 56.3. A cut of y at +100 would make it safe for all inputs.

**Weights of a page.** w = e fv 2^(PS - k) <= 2 fv 2^PS, fv <= 1,000 (the eps of the norm): PS = 5 is safe for every input, Gemma's 10 overflowed at fv = 62 in this chain's first version.

## The choice of the 8 experts

904,416 choices (golden's router logits). The 8th and the 9th of s + bias are closer than 2^-10 in 8.9 % of them, than 2^-16 in 0.17 %, than 2^-20 in 0.01 %.

| | other sets |
|---|---:|
| f32 sigmoid, f32 comparison | 0 |
| the key without the low 7 bits (`csl/lib/top8.csl`) | 43 |
| the polynomial's sigmoid | 350 (0.039 %) |
| both, as on the wafer | 354 |
| the key made from 1 - s - bias instead | 188, with the polynomial 433 |

Both together are 300 times rarer than the other sets that all roundings before the router cause (10.9 %). The key can stay as it is.

## Scales (`gen/pack.py` Scales, `gen/real.py` scales(l))

Every sum of the cells is f32, so `att`, `o`, `down`, `router`, `fg` are limited by the matrices alone; only `exp_act` scales a value that goes through f16.

| | all layers | largest weight | |
|---|---:|---:|---|
| att | up to 2^15 | 1.36 | q and the relative state with the clip's scale in them (those products have 16 bits and are rounded to 11: part of the engine chain); the rest is exact |
| o | up to 2^16 | 0.77 | |
| down | up to 2^17 | 0.34 | |
| router | up to 2^16 | 0.57 | |
| fg | 2^6 | 2.13 | the totals go through f16 (tanh16): largest 20 x 64 = 1,280 |
| exp_act, NVFP4 (layers 0 - 19) | **2^8** | | largest activation 7,010 with the largest factor of the layer (a factor 9 to the end of f16); in theory 16,600 |
| exp_act, MXFP8 (layers 20 - 23) | **2^12** | | B_EXP is -7 there, so the activations carry 2^5: largest 4,920 (a factor 13); in theory 25,600 |

One set fits all layers but for `exp_act`. At the largest scales 39 of the 476 M attention weights are subnormal, at 2^14 / 2^14 / 2^15 / 2^14 that limit lies a factor 2 to 4 higher, still at 2^-28 of a weight: there is nothing to gain between them. Every f16 value that has no scale of its own is
below 65,504 by a factor of 148 (h) or more. 2^12 for MXFP8 is for the small values: with 2^8 (which does not overflow either) an activation is subnormal below 2^-15, with 2^12 below 2^-19.
