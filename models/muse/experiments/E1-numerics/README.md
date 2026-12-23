# E1: the wafer's numerics on real text

`ranges.py`: ranges of every value that is sent or stored, from the golden model. `emulate.py` + `wafer.c`: the rounding points of the wafer switched on in the golden model, first choices and KL against it: part C. Part B: single positions at which the device's logits are off by several percent.

## A. Ranges

Three whole texts, teacher-forced, position 0 included (2,071 positions); per layer in `ranges.md`. The two documents (2,986 and up to 8,424 positions), and with them the scores at longer context, are not in this table. Values are in true units; "x" is h (1 + w_pre) before the norm factor.

Texts: code (640 positions), json (816 positions), chinese (615 positions)

| value | largest | layer | position | 99.99 % (worst layer) | median (lowest layer) | 1 % (lowest layer) |
| --- | --- | --- | --- | --- | --- | --- |
| x attention | 3.24e+03 | 50 | 0 | 464 | 0.453 | 0.00342 |
| q | 92.3 | 4 | 318 | 42 | 0.328 | 0.00562 |
| k | 27.3 | 20 | 394 | 18 | 0.438 | 0.00378 |
| v | 17.9 | 20 | 590 | 10 | 0.281 | 0.00464 |
| o before gate | 15.3 | 12 | 582 | 9.5 | 0.0664 | 0.000946 |
| gate input attention | 15.5 | 46 | 117 | 10 | 0.969 | 0.0205 |
| o after gate | 13.3 | 12 | 578 | 7.25 | 0.00244 | 2.1e-05 |
| x mlp | 1.23e+03 | 51 | 0 | 248 | 0.453 | 0.00659 |
| gate input mlp | 13.6 | 39 | 206 | 6.25 | 0.266 | 0.00488 |
| u | 18.1 | 0 | 0 | 6.75 | 0.18 | 0.00317 |
| activation | 114 | 0 | 670 | 10 | 0.0186 | 0.000122 |
| h after layer | 1.65e+03 | 43 | 0 | 248 | 0.375 | 0.00586 |

| one value per position (and head) | smallest | layer | position | largest | layer | position |
| --- | --- | --- | --- | --- | --- | --- |
| rms h attention | 0.396 | 1 | 116 | 20.8 | 45 | 0 |
| rms q per head | 0.128 | 35 | 0 | 9.7 | 4 | 318 |
| rms k per head | 0.447 | 31 | 592 | 7.8 | 4 | 330 |
| score, all visible slots (log2) | -28.7 | 38 | 463 | 60 | 4 | 318 |
| largest score of a query (log2) | -8.09 | 0 | 1 | 60 | 4 | 318 |
| rms output attention | 0.00481 | 31 | 425 | 0.45 | 0 | 263 |
| rms h mlp | 0.346 | 1 | 208 | 20.8 | 44 | 0 |
| rms output mlp | 0.00538 | 44 | 0 | 3.14 | 2 | 660 |

### Gates beyond the table (|g| > 16), share of the values

* gate input mlp: 0 of 2150393856 values, worst layer 0 with 0.00e+00
* gate input attention: 0 of 441106432 values, worst layer 0 with 0.00e+00


Share of values that are subnormal in f16 (below 2^-14), with all scales at 0:

| value | mean over layers | worst layer | their share of the energy, worst layer |
|---|---|---|---|
| x attention | 0.01% | 0.34% (layer 0) | 1.3e-13 |
| x mlp | 0.00% | 0.02% (layer 1) | 1.1e-13 |
| q | 0.01% | 0.01% (layer 25) | 1.6e-13 |
| k | 0.01% | 0.02% (layer 33) | 1.1e-13 |
| v | 0.01% | 0.01% (layer 34) | 5.2e-13 |
| o before gate | 0.02% | 0.06% (layer 43) | 8.2e-12 |
| o after gate | 0.49% | 2.89% (layer 41) | 2.4e-08 |
| activation | 0.35% | 0.56% (layer 27) | 2.5e-09 |

What follows from it:

* **XS = 0 fits.** The largest x is 3,240 (layer 50, position 0: the begin-of-text token), a factor of 20 below the end of f16 and 9 below 30,000; the median is 0.45 or more in every layer.
* **Largest values at position 0**: the overall maxima of x and h are all at the begin-of-text token (h up to 1,650 in layer 43, RMS up to 20.8), so a test that starts behind position 0 does not see them. The smallest RMS of h is 0.35.
* **f16 partial sums of the scores** use the raw q and, in the newest slot, the raw k: with the largest RMS per head (9.7 and 7.8) a partial sum is at most 128 x 9.7 x 1 = 1,240 and 128 x 9.7 x 7.8 = 9,700. (A bound from the table, not measured.)
* **Gates** never left the table: the largest |g| is 13.6 (MLP) and 15.5 (attention), 0 of 2.6 billion values beyond 16. The attention gate comes close, so the saturated ends have to be right, but they are hardly used.
* **Scores**: between -28.7 and 60.0 (log2) against the bound of 63.2; the largest score of a query goes down to -8.
* **CA and CV**: with 0 only 0.35 % of the MLP activations and 0.5 % of the gated attention outputs are subnormal, and they carry nothing. There is room upwards (largest activation 114, gated output 13.3), so CA = 4 and CV = 4 would be safe
  (factors of 36 and 300 to the end of f16) if the device should avoid subnormals.
* **eps**: the RMS of a sub-block's output before its post norm goes down to 0.0048, where 1e-8 changes the factor by 2e-4: less than half a unit in the last place of f16, but far above f32, so it has to be there for a comparison with golden.
  The same for 1e-5 at q (smallest RMS per head 0.13: 3e-4).

## B. Isolated errors at single positions (first full runs on the CS-3)

`tests/gate.py` on wafer-hw-002 (six texts, 256 tokens each, guesses 0 and 24): 1,534 of 1,536 tokens equal golden's first choice, 2 near ties (Chinese, gaps 0.012 and 0.008), no failure. The wafer's largest logit differs from
golden's by 0.024 in the mean, but at a few single positions by several percent. `tests/probe_hidden.py` read h behind every region there (probe-hw-001), `hidden_regions.py` compares. Relative error of h against golden:

| text, token | source | after layer 10 | after layer 21 | after layer 32 | after layer 43 | after layer 51 |
|---|---|---|---|---|---|---|
| math 96 | wafer | 0.09% | 0.10% | 0.11% | 0.11% | 0.15% |
| | emulation | 0.10% | 0.10% | 0.11% | 0.11% | 0.16% |
| **math 97** | wafer | 0.11% | 0.79% | 12.46% | 36.41% | 28.07% |
| | emulation | 0.13% | 0.58% | 13.57% | 39.84% | 30.04% |
| math 98 | wafer | 0.09% | 0.10% | 0.29% | 1.32% | 1.24% |
| | emulation | 0.09% | 0.11% | 0.31% | 1.46% | 1.36% |
| json 46 | wafer | 0.11% | 0.16% | 0.19% | 0.28% | 0.19% |
| | emulation | 0.11% | 0.10% | 0.14% | 0.19% | 0.17% |
| **json 47** | wafer | 0.13% | 1.32% | 9.36% | 17.73% | 15.27% |
| | emulation | 0.15% | 0.18% | 1.80% | 1.81% | 1.44% |
| json 48 | wafer | 0.11% | 0.17% | 0.28% | 0.27% | 0.29% |
| | emulation | 0.10% | 0.10% | 0.15% | 0.15% | 0.19% |
| json 125 | wafer | 0.12% | 0.09% | 0.13% | 0.12% | 0.13% |
| | emulation | 0.11% | 0.10% | 0.11% | 0.11% | 0.11% |
| **json 126** | wafer | 0.12% | 0.56% | 9.30% | 20.42% | 13.04% |
| | emulation | 0.12% | 0.22% | 1.32% | 1.94% | 1.21% |
| json 127 | wafer | 0.11% | 0.12% | 0.29% | 0.38% | 0.35% |
| | emulation | 0.16% | 0.13% | 0.18% | 0.14% | 0.16% |

These positions start with the ordinary error of their neighbours (0.1 %) and amplify it from layer 11 on, in the emulation as on the device: at math 97 the two make nearly the same error, so it is the planned f16 roundings.
The raw logits of three runs that differ only in rounding (wafer-hw-002, wafer-hw-003 with another computation of r_pre, and 003 with another fill order of the pools, which changes the order of sums) move by 7 to 10 % at
json 47 and lie on both sides of golden, which is sensitivity of the model and not a fault of the device:

| | golden | 002 | 003 | 003, other fill order |
|---|---|---|---|---|
| json 47 | 248,182 | 263,422 (+6.1%) | 237,983 (-4.1%) | 245,730 (-1.0%) |
| json 126 | 230,013 | 251,150 (+9.2%) | 239,824 (+4.3%) | 246,121 (+7.0%) |
| math 97 | 490,488 | 540,292 (+10.2%) | 537,268 (+9.5%) | 537,268 (+9.5%) |

json 126 and math 97 move less and stay above golden in all three runs, so there part of the error is the same in every run (for math 97 the emulation shows the same one). In none of these places is a token in danger: golden's
second choice is 18 to 22 logits behind. Golden itself with 0.11 % of random noise added once after layer 10 (`sensitivity.py`, 24 draws) amplifies it 10 to 100 times more at the three positions than at their neighbours, but
only up to 0.3 % (json 47), 3.8 % (json 126) and 3.0 % (math 97), so this mild test alone would not have settled the question.

Run 003 with the normal fill order equals golden in all 256 tokens of all six texts. With the other fill order `tool` leaves golden at token 250, where golden's two best are 0.011 apart. In the four texts with
short prompts the logits of the two orders are bit-identical up to the one made by position 234; the first that differs is made by position 235, the first that the two rings of the window layers put on different page rows.

## C. The wafer's arithmetic, against BF16 and against the 4-bit weights

Teacher-forced on the six short texts, every position (KL in nats, mean over the positions; "other": positions with another first choice). `emulate.py run --config all` for the wafer; `official_bf16.py` runs the official checkpoint
once with every intermediate in f32 and once in the BF16 arithmetic of the official code.

| text | positions | wafer's arithmetic against f32 (same 4-bit weights) | BF16 arithmetic against f32 (same official weights) | 4-bit weights against the official ones (both f32) |
|---|---:|---:|---:|---:|
| code | 640 | 9.0e-6, 0 other | 1.2e-3, 8 other | 1.3e-2, 20 other |
| json | 816 | 7.1e-6, 0 | 4.2e-4, 7 | 6.4e-3, 21 |
| Chinese | 615 | 1.2e-5, 0 | 1.3e-3, 10 | 1.7e-2, 37 |
| chat | 623 | 1.4e-5, 1 | 1.3e-3, 14 | 2.3e-2, 35 |
| math | 647 | 1.1e-5, 3 | 9.7e-4, 6 | 1.1e-2, 18 |
| tool | 1,255 | 7.1e-5, 0 | 1.5e-2, 15 | 3.6e-2, 50 |

So the wafer's roundings change 60 to 200 times less than the arithmetic in which the official code runs, and that in turn less than the 4-bit weights do.
