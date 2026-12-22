# E1: how much do rounded weights change the model?

Teacher forcing, 1,641 counted positions in six texts of about 330 tokens (four replies of another model in Qwen4's exact chat format, English technical documentation, Chinese planning text). Yardstick: the exact model
(`ref/model.py`, f32 arithmetic, the checkpoint's BF16 weights). "Other first choice": share of positions where the most likely token differs. All arithmetic is f32; only the named weights are rounded.

| Chain | other first choice | mean KL | 99 % | run |
|---|---:|---:|---:|---|
| official FP8 release (experts E4M3 per 128 x 128, n-gram table E4M3 with one scale) | 6.03 % | 0.031 | 0.85 | batch2f |
| official FP8, n-gram table only | 4.88 % | 0.019 | 0.44 | batch2f |
| all matrices but experts and table in 8 bits | 5.06 % | 0.022 | 0.36 | batch3 |
| experts 6 bits, plain, one scale per 16 x 4 tile | 5.85 % | 0.027 | 0.67 | batch3 |
| experts 5 bits | 6.83 % | 0.040 | 0.75 | batch3 |
| experts 4 bits | 8.90 % | 0.074 | 1.35 | batch3 |
| table 3 bits, a scale per row | 7.56 % | 0.060 | 1.90 | batch3 |
| table 2 bits (4 values in 8 bits, codebook of 256, a gain per row) | 7.74 % | 0.078 | 2.78 | batch3 |

Table alone, second batch (batch4): `x=prompt` = exact rows for the prompt's tokens, `x=seen` = also for n-grams that occurred at least 8 positions earlier in the text.

| Table | other first choice | mean KL |
|---|---:|---:|
| 2 bits, one gain for the whole table | 8.41 % | 0.088 |
| the same, exact for the prompt | 8.65 % | 0.078 |
| the same, exact for the prompt and for n-grams seen before | 8.10 % | 0.070 |
| 4 bits, a scale per row | 5.91 % | 0.035 |
| 4 bits, exact for the prompt and seen n-grams | 5.18 % | 0.028 |

Only 10 to 48 % of a reply's bigrams and 3 to 38 % of its trigrams had occurred before in these short texts. The loss is in the new ones.

Embedding and vocabulary head (batch5; one scale per token and piece of 64 values):

| Chain | other first choice | mean KL |
|---|---:|---:|
| head 8 bits | 0.30 % | 0.00004 |
| head 6 bits | 1.71 % | 0.0008 |
| head 4 bits | 6.09 % | 0.011 |
| embedding 4 bits | 6.03 % | 0.026 |
| embedding 3 bits | 6.64 % | 0.038 |
| embedding 4 bits and head 8 bits | 6.09 % | 0.026 |

Decided: embedding 4 bits, head 8 bits. (An error in the embedding goes through the whole model, where every small change costs about 0.02; an error in the head does not.)

Error-compensated rounding of the experts (trial-gptq.txt; output error of 31 experts on held-out text, relative): layer 3 plain 4 bits 0.125, compensated 0.090, plain 5 bits 0.062; layer 12: 0.137, 0.132, 0.069. So it helps in early
layers and hardly in the middle; the fourfold gain on synthetic, strongly correlated inputs (tests/check_quant.py) does not carry over. With 4 bits for gate and up and 5 for down: 0.069 and 0.101.

Reading it:
* The exact model is healthy on these texts (0.1 to 2.4 nats per token) and gives the same likelihoods on both machines.
* Even small changes cost about 0.02 (the last-but-one group of small errors all end there), so differences below that mean little. Every foreign text has many positions where the model is undecided; a model's own replies will show fewer changes.
* The table's loss sits in the text the model knows by heart: KL of the 2-bit table 0.249 on the Python documentation, but 0.076 chat, 0.051 and 0.028 Chinese, 0.013 code, 0.002 JSON. Without any table the model is lost.

## All formats together (12 December 2026; 1,641 positions of six texts)

`python compare.py --model MODEL --texts texts.json --out final.json --threads 12 "e=dir:Q4,s=dir:Q4,t=dir:TABLE,k=e4m3,b=sym4,h=sym8" "e=dir:Q4" "s=dir:Q4" "t=dir:TABLE" "k=e4m3"`
(Q4: `tools/quantize.py`, TABLE: `tools/table.py`; the vocabulary's chains with `b=dir:VOCAB:embed16,h=dir:VOCAB:head`). The codes the wafer holds: experts and shared experts from `tools/quantize.py` (error-compensated, data/q4), the 2-bit table (data/table), K, V and index keys E4M3, embedding and head the tables of `tools/pack_vocab.py` (data/vocab).

| Chain | other first choice | mean KL |
|---|---:|---:|
| **all of them, shared expert 4 bits (as built)** | 11.64 % | **0.135** |
| all of them, shared expert 8 bits | 10.60 % | 0.126 |
| experts 4 bits alone (compensated rounding) | 8.65 % | 0.075 (plain rounding: 0.074) |
| shared expert 4 bits alone | 6.64 % | 0.038 |
| shared expert 8 bits alone | 4.45 % | 0.013 |
| 2-bit table alone | 8.29 % | 0.083 |
| K, V, index keys E4M3 alone | 4.69 % | 0.019 |
| embedding 4 bits, a scale per 16 values (embed16, loaded) / per 64 | 5.24 % / 6.28 % | 0.023 / 0.027 |
| head 8 bits | 0.37 % | 0.00004 |
| official FP8 release, for comparison | 6.0 % | 0.031 |

The losses do not add up (0.24 alone, 0.135 together). Error-compensated rounding of the experts gives no gain over plain rounding on this text, unlike the single layers of the trial. The shared expert costs a third of the experts'
loss by itself although it is one of 257 slices; in 8 bits it would save 0.009 together with the rest (a change of the cells' tiles; not built).

## Not valid: batch 1 (3 December)

Its texts had a blank line after `</think>`. The exact model itself was derailed by it (3.4 nats per token on an ordinary chat reply), and every chain, the official FP8 release included, was compared with chaos (KL 0.16, 9.9 % other
first choices for FP8). Do not use those numbers. The same reply without the blank line costs 1.3 nats. Qwen's own encoder has the comment "There is deliberately no padding newline".
