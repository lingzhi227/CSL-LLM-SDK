# A1: how many DFlash drafts the golden model accepts

State: six of eight texts, blocks of 16, 8, 6 and 4. Running or queued: the two documents, block of 12, f16, late features on the remaining texts; the tables below show what exists, with the number of texts.

Set-up: target = GGUF weights in f32 (`ref/model.py`), drafter = `dflash-Q4_K_M.gguf` in f32 (`ref/dflash.py`), greedy, 512 generated tokens per text (none had ended by then). For every generated token as the anchor
the drafter makes a block on the true context; a draft counts as accepted if it and all before it equal the transcript. "Rounds following each other": accept the matching prefix of at most K drafts, the next anchor
is the target's own token. Only anchors with 15 known tokens behind them count. Tokens per round = accepted drafts + 1.

*echo*: the model opens its reasoning by repeating the request word for word; tokens in a run of 8 or more that also stands in the prompt. The drafter copies them almost without a miss, so a text's first tokens say
nothing about the rest. *reasoning*: the remaining message to itself, *answer*: everything else. A round belongs to the part of the token after its anchor.
"all" is pooled over rounds, so texts with short rounds weigh more.

### Are the drafter's inputs read correctly?

No reference output with the real drafter weights exists here, only the equality with the official code on random weights. So `conventions.py` varies one convention at a time and counts matching drafts in a row at
80 anchors per text, spread over the part after the echo. The official reading wins everywhere; the closest are features from the neighbouring layers, which differ little from the right ones.

| conventions | chat | code | all | first draft right |
|---|---|---|---|---|
| official | 1.62 | 5.34 | 3.48 | 0.73 |
| mask and anchor embeddings with the target's norm | 0.69 | 1.64 | 1.16 | 0.57 |
| features one layer earlier | 1.59 | 4.69 | 3.14 | 0.72 |
| features one layer later | 1.60 | 4.90 | 3.25 | 0.71 |
| block positions one lower | 1.41 | 3.66 | 2.54 | 0.72 |
| block positions one higher | 1.00 | 2.02 | 1.51 | 0.47 |
| token read one place earlier (next-token convention) | 0.19 | 0.25 | 0.22 | 0.22 |
| target's final norm before the head as well | 0.00 | 0.00 | 0.00 | 0.00 |

(Also: q and k of the drafter's GGUF taken as interleaved like the target's: 0.1 to 0.4 on the first 50 tokens of three texts, where the official order gives 12.5 to 15.)

### The texts

| text | prompt | generated | anchors counted | echo | reasoning | answer |
| --- | --- | --- | --- | --- | --- | --- |
| chat | 112 | 512 | 497 | 64 | 102 | 331 |
| code | 129 | 512 | 497 | 22 | 91 | 384 |
| json | 305 | 512 | 497 | 155 | 225 | 117 |
| math | 136 | 512 | 497 | 80 | 416 | 1 |
| tool | 744 | 512 | 497 | 82 | 383 | 32 |
| chinese | 104 | 512 | 497 | 48 | 75 | 374 |

### Accepted drafts per round, block of 16, first K drafts used, rounds following each other (tokens per round = this + 1)

| K | chat | code | json | math | tool | chinese | **all** | **without echo** | **echo** | **reasoning** | **answer** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.71 | 0.84 | 0.96 | 0.83 | 0.88 | 0.60 | **0.80** | **0.77** | **0.98** | **0.83** | **0.71** |
| 2 | 1.18 | 1.61 | 1.88 | 1.54 | 1.53 | 0.86 | **1.39** | **1.31** | **1.97** | **1.48** | **1.16** |
| 3 | 1.42 | 2.00 | 2.68 | 2.04 | 2.12 | 0.94 | **1.75** | **1.61** | **2.91** | **1.92** | **1.36** |
| 4 | 1.60 | 2.43 | 3.51 | 2.43 | 2.60 | 1.03 | **2.06** | **1.88** | **3.78** | **2.33** | **1.53** |
| 5 | 1.67 | 2.71 | 4.20 | 2.71 | 2.98 | 1.06 | **2.26** | **2.04** | **4.68** | **2.56** | **1.65** |
| 6 | 1.75 | 2.85 | 5.04 | 2.95 | 3.23 | 1.08 | **2.41** | **2.18** | **5.47** | **2.79** | **1.73** |
| 7 | 1.76 | 3.04 | 5.54 | 3.22 | 3.35 | 1.10 | **2.52** | **2.23** | **6.26** | **2.88** | **1.76** |
| 8 | 1.76 | 3.25 | 5.92 | 3.22 | 3.54 | 1.11 | **2.59** | **2.32** | **6.96** | **2.98** | **1.84** |
| 9 | 1.79 | 3.28 | 6.59 | 3.29 | 3.82 | 1.12 | **2.68** | **2.37** | **7.55** | **3.08** | **1.86** |
| 10 | 1.79 | 3.44 | 6.64 | 3.44 | 3.87 | 1.12 | **2.72** | **2.40** | **8.34** | **3.09** | **1.90** |
| 11 | 1.81 | 3.48 | 7.71 | 3.48 | 3.88 | 1.13 | **2.78** | **2.42** | **9.34** | **3.13** | **1.93** |
| 12 | 1.81 | 3.56 | 7.69 | 3.52 | 3.96 | 1.13 | **2.80** | **2.47** | **9.32** | **3.21** | **1.95** |
| 13 | 1.81 | 3.56 | 7.95 | 3.56 | 4.11 | 1.13 | **2.83** | **2.53** | **9.58** | **3.25** | **2.03** |
| 14 | 1.82 | 3.64 | 8.27 | 3.56 | 4.16 | 1.12 | **2.86** | **2.52** | **10.61** | **3.21** | **2.03** |
| 15 | 1.82 | 3.60 | 8.86 | 3.56 | 4.05 | 1.14 | **2.86** | **2.54** | **10.65** | **3.24** | **2.05** |

The same without echo, per text:

| K | chat | code | json | math | tool | chinese |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.68 | 0.83 | 0.95 | 0.81 | 0.86 | 0.56 |
| 2 | 1.10 | 1.59 | 1.86 | 1.46 | 1.47 | 0.79 |
| 3 | 1.30 | 1.97 | 2.58 | 1.90 | 2.02 | 0.84 |
| 4 | 1.45 | 2.38 | 3.39 | 2.23 | 2.48 | 0.92 |
| 5 | 1.50 | 2.64 | 4.04 | 2.46 | 2.79 | 0.93 |
| 6 | 1.56 | 2.80 | 4.87 | 2.66 | 3.06 | 0.95 |
| 7 | 1.56 | 2.98 | 5.16 | 2.89 | 3.08 | 0.94 |
| 8 | 1.55 | 3.19 | 5.63 | 2.87 | 3.33 | 0.97 |
| 9 | 1.58 | 3.18 | 6.26 | 2.91 | 3.57 | 0.99 |
| 10 | 1.58 | 3.37 | 6.00 | 3.03 | 3.61 | 0.97 |
| 11 | 1.59 | 3.34 | 7.05 | 3.06 | 3.60 | 0.97 |
| 12 | 1.59 | 3.43 | 7.23 | 3.09 | 3.72 | 0.99 |
| 13 | 1.60 | 3.45 | 7.73 | 3.11 | 3.85 | 0.98 |
| 14 | 1.61 | 3.55 | 7.84 | 3.10 | 3.65 | 0.99 |
| 15 | 1.61 | 3.53 | 8.27 | 3.11 | 3.74 | 0.99 |

### Acceptance by depth, block of 16, every anchor (not only those that start a round)

| draft i | first i all match | i matches given the first i - 1 do | without echo: first i | without echo: i given i - 1 |
| --- | --- | --- | --- | --- |
| 1 | 0.826 | 0.826 | 0.797 | 0.797 |
| 2 | 0.661 | 0.800 | 0.605 | 0.759 |
| 3 | 0.551 | 0.834 | 0.480 | 0.793 |
| 4 | 0.469 | 0.852 | 0.388 | 0.808 |
| 5 | 0.408 | 0.869 | 0.321 | 0.828 |
| 6 | 0.360 | 0.883 | 0.271 | 0.845 |
| 7 | 0.326 | 0.904 | 0.235 | 0.866 |
| 8 | 0.296 | 0.908 | 0.204 | 0.869 |
| 9 | 0.268 | 0.905 | 0.175 | 0.860 |
| 10 | 0.246 | 0.917 | 0.154 | 0.876 |
| 11 | 0.228 | 0.926 | 0.138 | 0.897 |
| 12 | 0.211 | 0.926 | 0.123 | 0.894 |
| 13 | 0.195 | 0.925 | 0.110 | 0.894 |
| 14 | 0.180 | 0.923 | 0.100 | 0.903 |
| 15 | 0.168 | 0.931 | 0.090 | 0.905 |

### Other blocks and number formats: accepted drafts per round with all drafts of the block; in brackets the block of 16 with the same number of drafts, on the same texts

| variant | drafts | texts | all | without echo | echo | reasoning | answer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4 | 3 | 6 | **1.65** (1.75) | **1.51** (1.61) | **2.85** (2.91) | **1.79** (1.92) | **1.27** (1.36) |
| b6 | 5 | 6 | **2.06** (2.26) | **1.84** (2.04) | **4.33** (4.68) | **2.20** (2.56) | **1.56** (1.65) |
| b8 | 7 | 6 | **2.26** (2.52) | **2.00** (2.23) | **5.64** (6.26) | **2.40** (2.88) | **1.68** (1.76) |

### stale-b16: in brackets the same block with all features (3 texts)

| K | all | without echo | echo | reasoning | answer |
| --- | --- | --- | --- | --- | --- |
| 3 | **0.69** (1.38) | **0.63** (1.29) | **1.82** (2.94) | **0.63** (1.58) | **0.63** (1.23) |
| 5 | **0.83** (1.66) | **0.75** (1.53) | **2.57** (4.74) | **0.81** (1.94) | **0.74** (1.44) |
| 7 | **0.86** (1.76) | **0.78** (1.61) | **3.18** (6.06) | **0.83** (2.08) | **0.77** (1.52) |
| 11 | **0.90** (1.86) | **0.81** (1.69) | **3.37** (9.25) | **0.80** (2.08) | **0.81** (1.61) |
| 15 | **0.92** (1.89) | **0.84** (1.73) | **4.00** (9.90) | **0.89** (2.20) | **0.83** (1.64) |

## Shortcuts for the wafer

`shortcuts.py`: the block of 6 with the wafer's simplifications, accepted drafts per round as above, on the six short texts (at most 1,256 positions). `rms`: anchor embedding divided by its RMS times one constant.
`w1024`, `w512`, `w256`: context of the newest so many positions. `cell`: f16 for the features and every value between products, f16 steps, mins and means, f16 sums inside a block of 32 inputs on x / 8, f32 across blocks, also in
the head. That is the target's SUM16 variant, a stand-in for `csl/dtile.csl`, which uses another scale and multiplies by the step in f16. Vocabulary limits: ids below n, and all ids >= 200,000.

**Result.** Everything together (window 512, constant RMS, the arithmetic, ids below 114,688 and the special ones) accepts 1.95 drafts per round instead of 2.06, without echo 1.75 instead of 1.84. All of it is the short
vocabulary, which alone gives 1.94 and 1.75:

* the constant RMS changes no draft (the rows of the table have an RMS of 0.0622 to 0.0628),
* the 16-bit arithmetic changes nothing that can be measured (+0.000 with a standard error of 0.002 per anchor; largest partial sum 5,888),
* a window of 512 costs nothing (+0.018, standard error 0.012), 256 costs 8 % (json falls from 3.87 to 2.34),
* the vocabulary costs 3.5 % at 131,072 ids, 6 % at 114,688 and 98,304, and 12 % at 65,536.

In the tables a variant is followed only at the anchors its own rounds visit (about 1,000 of 2,982), the official drafter and its vocabulary limits at all of them; the last column compares at the same anchors.

**The wafer's drafter (wafer-hw-006, block of 6, without lookup) against this.** Right guesses in the first 256 tokens of every text, and per round (256 - 1 - right guesses rounds). The wafer's list are the ids below 93,184 and all from
200,000 on (95,232 in all); the CPU column next to it counts a draft between 93,184 and 98,304 as wrong, which is at most a little too strict:

| text | wafer | CPU, official drafter, all ids | CPU, f32, the wafer's list | CPU, everything together, ids below 114,688 |
|---|---|---|---|---|
| chat | 161, 1.71 | 165, 1.81 | 162, 1.72 | 162, 1.72 |
| code | 175, 2.19 | 181, 2.45 | 174, 2.15 | 174, 2.15 |
| json | 196, 3.32 | 202, 3.74 | 197, 3.34 | 200, 3.57 |
| math | 194, 3.18 | 195, 3.20 | 195, 3.20 | 195, 3.20 |
| tool | 174, 2.15 | 175, 2.16 | 175, 2.16 | 174, 2.12 |
| Chinese | 126, 0.98 | 143, 1.28 | 126, 0.98 | 131, 1.06 |
| **all** | **1,026, 2.04** | **1,061, 2.24** | **1,029, 2.04** | **1,036, 2.08** |

The wafer is within one right guess of the CPU reference in every text.

| variant | all | without echo | chat | code | json | math | tool | chinese | every anchor, without echo: matching drafts in a row, change against base (standard error) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| official drafter | **2.06** | **1.84** | 1.59 | 2.46 | 3.87 | 2.56 | 2.34 | 0.99 |  |
| ids below 65,536 and specials | **1.81** | **1.63** | 1.39 | 2.15 | 3.12 | 2.44 | 2.19 | 0.81 | -0.254 (0.018), 2531 anchors |
| ids below 98,304 and specials | **1.93** | **1.73** | 1.51 | 2.23 | 3.44 | 2.56 | 2.30 | 0.88 | -0.130 (0.013), 2531 anchors |
| ids below 114,688 and specials | **1.94** | **1.75** | 1.51 | 2.23 | 3.56 | 2.56 | 2.27 | 0.90 | -0.110 (0.012), 2531 anchors |
| ids below 131,072 and specials | **1.99** | **1.78** | 1.54 | 2.38 | 3.65 | 2.56 | 2.30 | 0.92 | -0.077 (0.011), 2531 anchors |
| cell | **2.06** | **1.85** | 1.59 | 2.46 | 3.87 | 2.59 | 2.34 | 0.99 | +0.000 (0.002), 895 anchors |
| rms | **2.06** | **1.84** | 1.59 | 2.46 | 3.87 | 2.56 | 2.34 | 0.99 | +0.000 (0.000), 896 anchors |
| w1024 | **2.06** | **1.84** | 1.59 | 2.46 | 3.87 | 2.56 | 2.34 | 0.99 | +0.000 (0.000), 2248 anchors |
| w256 | **1.90** | **1.78** | 1.58 | 2.46 | 2.34 | 2.46 | 2.34 | 1.00 | -0.063 (0.031), 918 anchors |
| w512 | **2.07** | **1.85** | 1.59 | 2.48 | 3.90 | 2.59 | 2.36 | 0.99 | +0.018 (0.012), 894 anchors |
| w512+rms+cell, ids below 114,688 and specials | **1.95** | **1.75** | 1.51 | 2.27 | 3.56 | 2.59 | 2.25 | 0.90 | -0.096 (0.022), 926 anchors |

RMS of the embedding table's rows (smallest, 1 %, 10 %, median, 90 %, 99 %, largest): whole table 0.0622, 0.0624, 0.0624, 0.0625, 0.0625, 0.0626, 0.0628; mean 0.0625. Tokens of the generated texts: 0.0623, 0.0623, 0.0624, 0.0625, 0.0626, 0.0626, 0.0628; mean 0.0625; mask token 0.0625

Generated tokens outside the short lists (they can never be drafted):

| ids below | chat | code | json | math | tool | chinese |
| --- | --- | --- | --- | --- | --- | --- |
| 65,536 | 9.8% | 8.4% | 7.2% | 2.5% | 4.5% | 16.0% |
| 98,304 | 3.9% | 5.5% | 3.3% | 1.0% | 2.1% | 9.6% |
| 114,688 | 3.9% | 5.1% | 2.5% | 0.8% | 1.6% | 7.8% |
| 131,072 | 2.3% | 2.7% | 2.0% | 0.0% | 0.6% | 6.2% |

## How the driver should mix lookup and drafts

`policies.py`: a simulation on the transcripts and the drafts of every anchor (block of 6, official arithmetic, full vocabulary), no model. Lookup as `csl/lookup.csl` (tokens known when the question is asked, longest match up
to 3, then the latest place), time as in `csl/driver.csl`: a round with a right guesses takes T + a d; wrong guesses cost nothing; the drafts are there as soon as the anchor is fed.

**Result: drafts first, lookup only behind them (policy 4).** 1,506 tokens per second on the six texts: 72 % more than the lookup of today (878) and 4 % more than drafts alone (1,451); without echo 1,419, 797 and 1,393.
It is the best or within 1 % of the best on each of the six. The last table says why: where the two disagree, the draft is right in 65 to 73 % of the cases and the lookup in 4 to 12 %, even with three matching tokens, so a lookup
that leads takes more right drafts away than it adds. Behind the last draft the lookup is free and right three times in four (358 of 468).

A rule of my own, a referee that remembers who was right when the two last disagreed and lets a 3-token match lead while the lookup wins (a counter and a second ring in the driver), is no better: 1,504 to 1,506 on the six texts
(1,487 with the most eager counter). Letting the lookup run without the doubling of today's driver gives 4 % with lookup alone (916 against 878).

The order of the policies is the same with T = 0.9 M and 1.4 M (policy 4: 1,718 and 1,271; drafts alone 1,663 and 1,218).

Limits: the numbers are a model of time, not measurements. Doc2k and doc8k have only 49 anchors each, 39 and 45 of them in the echo of the request; there policy 3 (a 3-token match before the drafts) is 5 to 6 % ahead of policy 4, and
the referee reaches it on one of the two. Longer answers that quote a document could favour the lookup more than these texts do.

T = 1.10 M, d = 0.23 M cycles, 749 MHz. Tokens per second; every text weighs by its tokens ('all' = all tokens / all time).

| policy | all six | without echo | chat | code | json | math | tool | chinese | doc2k | doc8k | right / used: lookup | drafts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no guesses | **681** | **681** | 681 | 681 | 681 | 681 | 681 | 681 | 681 | 681 | 0 / 0 | 0 / 0 |
| 1. lookup as today (doubling) | **878** | **797** | 806 | 838 | 1056 | 920 | 925 | 778 | 1694 | 2257 | 995 / 2205 | 0 / 0 |
| 1b. lookup, not limited | **916** | **827** | 824 | 871 | 1136 | 952 | 1006 | 790 | 1922 | 2350 | 995 / 2205 | 0 / 0 |
| 2. drafts only | **1451** | **1393** | 1309 | 1543 | 1832 | 1582 | 1532 | 1119 | 1761 | 1922 | 0 / 0 | 2061 / 2882 |
| 3. lookup if 3 match, else draft, else lookup | **1461** | **1413** | 1317 | 1554 | 1912 | 1666 | 1410 | 1148 | 2114 | 2644 | 601 / 856 | 1474 / 2198 |
| 4. drafts, then lookup | **1506** | **1419** | 1337 | 1588 | 2017 | 1672 | 1576 | 1139 | 2013 | 2488 | 358 / 468 | 1770 / 2580 |
| 5. referee: lookup with 3 match leads while it won the disputes (counter 0..1, from 1 on) | **1487** | **1401** | 1325 | 1571 | 2008 | 1653 | 1496 | 1145 | 2114 | 2488 | 476 / 642 | 1629 / 2408 |
| 5. referee: lookup with 3 match leads while it won the disputes (counter -1..1, from 1 on) | **1504** | **1418** | 1337 | 1582 | 2017 | 1672 | 1571 | 1139 | 2114 | 2488 | 387 / 504 | 1739 / 2545 |
| 5. referee: lookup with 3 match leads while it won the disputes (counter -2..2, from 1 on) | **1505** | **1419** | 1337 | 1582 | 2017 | 1672 | 1576 | 1139 | 2013 | 2488 | 382 / 495 | 1745 / 2554 |
| 5. referee: lookup with 3 match leads while it won the disputes (counter -1..2, from 2 on) | **1506** | **1419** | 1337 | 1588 | 2017 | 1672 | 1576 | 1139 | 2013 | 2488 | 358 / 468 | 1770 / 2580 |
| 5. referee: lookup with 3 match leads while it won the disputes (counter -3..3, from 2 on) | **1506** | **1419** | 1337 | 1588 | 2017 | 1672 | 1576 | 1139 | 2013 | 2488 | 358 / 468 | 1770 / 2580 |
| 5b. the same, any match, -1..1 from 1 on | **1500** | **1413** | 1341 | 1582 | 2008 | 1660 | 1565 | 1134 | 2013 | 2488 | 389 / 532 | 1732 / 2518 |

Where both sources have an answer and everything before is right (all anchors of the six texts):

| match length | answers | cases | lookup right | draft right |
| --- | --- | --- | --- | --- |
| 3 | the same | 2579 | 98.3% | 98.3% |
| 3 | different | 1074 | 12.2% | 72.9% |
| 2 | the same | 607 | 96.5% | 96.5% |
| 2 | different | 695 | 9.4% | 68.8% |
| 1 | the same | 713 | 92.8% | 92.8% |
| 1 | different | 2362 | 3.8% | 64.8% |
