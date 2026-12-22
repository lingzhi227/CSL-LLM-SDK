# Muse Glimmer 30B on one CS-3: results

Every number names its source. **Measured**: a run on an ALCF CS-3 (its name), the simulator or the CPU; **derived**: computed from measured numbers; **model**: `plan/cost_model.py`
or the laws in `docs/design.md`. Speeds are the wafer's own: its cycle counter between two tokens at 749 MHz, median over a reply. Records of the runs: [evidence](../evidence/README.md).

## The program

| | |
|---|---|
| Final build | run **wafer-hw-008**, 2026-12-04: the model, the DFlash drafter and lookup guesses on one wafer |
| Program | `sh models/muse/tools/build.sh` writes it to `hw/muse` (755 x 1,170 PEs of the 762 x 1,172 fabric). Its `content` in `program.json` is that of the measured program (`framework/tools/compile_key.py models/muse`) |
| Compile | 27 minutes on the cluster with 8 GB and 4 CPUs; 9,470 ELF files (measured, wafer-hw-008) |
| Load | the program about 11.5 minutes after the queue, the weights 227 s (4.00, 3.96, 4.05, 4.14, 3.84 GiB of cell words at about 120 MB/s, the embedding, the drafter's 2.8 GB) (measured, wafer-hw-008) |
| Link | least stack room 656 bytes, in the fullest cell (region 3, a query column); every other program has more (`framework/tools/mini_link.py`) |

## Speed (measured, wafer-hw-008)

48 runs: twelve texts, each without guesses, with lookup guesses, with drafts (a block of 6: the anchor and 5 drafts) and with drafts followed by lookup. 256 new tokens for the short
texts, 50 for the documents, 189 to 220 for the long prompts (they end where the answer ends). Tokens per second; in brackets the right guesses per round where it helps.

| Text | Prompt | Without guesses | Lookup | Drafts | Drafts, then lookup |
|---|---:|---:|---:|---:|---:|
| chat | 112 | 690 | 878 | 1,325 | **1,385** |
| Chinese | 104 | 690 | 850 | 1,085 | **1,150** |
| code | 129 | 689 | 850 | 1,453 | **1,480** |
| JSON | 305 | 686 | 1,138 | 1,700 | **1,946** |
| mathematics | 136 | 689 | 1,094 | 1,677 | **1,884** |
| tool call | 744 | 680 | 894 | 1,426 | **1,478** |
| *mean of the six* | | *687* | *951* | *1,444* | ***1,554*** |
| document | 2,475 | 658 | 1,617 | 1,592 | **1,824** |
| document | 7,913 | 643 | 2,153 | 1,785 | **2,512** |
| log with four hidden codes | 7,979 | 643 | 1,119 | 1,564 | **1,714** |
| | 31,981 | 593 | 1,126 | 1,457 | **1,655** |
| | 63,996 | 541 | 990 | 1,345 | **1,539** |
| | 130,583 | 459 | 817 | 1,147 | **1,284** |

* A position takes 1.09 M cycles through the five regions at short context, 1.63 M after 130,583 positions (the global layers' attention grows with the context; the window layers'
  does not). A round with a right guesses costs about T + a d, d = one region (design.md section 8).
* The second document repeats much of its text in the answer, so the lookup finds long runs; the drafter is better where the answer is new.
* Earlier builds at 112 positions: wafer-hw-004 (without the drafter) 667 tokens/s without guesses and 821 with lookup; wafer-hw-007 (with the drafter) 676 without guesses and 1,339
  with drafts and lookup ([design](design.md#11-measured-on-the-cs-3), section 11, has every build).

**Reading a prompt** (derived from wafer-hw-008: prompt tokens over the run's time minus its decoding; the host's time is included): 3,250 tokens/s at 2,475, 3,180 at 7,979, 3,010
at 31,981, 2,840 at 63,996 and 2,580 at 130,583 tokens (the average over the whole prompt). Short prompts are dominated by fixed times. wafer-hw-004 measured 3,000 / 2,800 / 2,700 /
2,500 tokens/s at 8 K / 32 K / 64 K / 130 K with the wafer's clock.

**The drafter alone on the CS-3** (draft-hw-001 to 003, the production drafter with feeders in place of the target): bit-exact against its twin in every token, feature, hidden vector
and row sum; a pass with one new context position and a block of 6 takes 305 k cycles, with three 315 k ([drafter](drafter.md#8b-measured-on-the-cs-3)). On the whole wafer
(wafer-hw-006) it accepted 1,026 drafts in the six texts where the CPU reference with the same list of 95,232 tokens accepts 1,029.

## Quality

The yardstick is **golden**: the GGUF's weights dequantised by ggml's formulas, the published formulas of the model, every intermediate value f32, on the CPU (`ref/`). Not the BF16
checkpoint: the 4-bit file is what runs. Golden itself was checked against the official code (transformers, `tests/check_official.py`, relative differences 1e-6 to 1e-5) and every
tensor of the GGUF against the BF16 checkpoint (`tests/check_gguf.py`, [ref/README.md](../ref/README.md)).

| What | Run | Result |
|---|---|---|
| six short texts against golden's greedy transcripts | wafer-hw-008 (measured) | every run equal in all 256 tokens: 1,536 tokens per mode, all four modes |
| two documents against golden | wafer-hw-008 | equal in all 50 tokens of each |
| four codes hidden at 3, 31, 64 and 93 % of logs of 7,979 to 130,583 tokens | wafer-hw-008 | 4 of 4 codes named in every answer |
| runs of a text with and without guesses | wafer-hw-008 | tokens and logit bits the same in all 36 comparisons, 0 results with a wrong tag; the same bits as wafer-hw-007 in all 48 runs (9,820 tokens) |
| **token gate**: golden reads the wafer's own tokens; each must be golden's first choice, or its second at most 0.5 logits behind | wafer-hw-002, the first whole-wafer build | **passed: 1,536 tokens, 1,534 equal, 2 near ties (0.012 and 0.008 logits), 0 failures**; largest logit difference 2.4 at isolated positions, mean size 0.024 |
| the gate on the service's replies | serve-hw-001 (program of wafer-hw-002) | **passed** on 42 of 49 requests: 9,308 tokens, 9,297 equal, 11 near ties, 0 failures. The 7 longest requests (8 K to 21 K positions) were not judged |
| the gate on golden's own transcripts (a test of the gate) | CPU | 3,072 of 3,072 tokens equal: reading a text in chunks gives the incremental run's choices |

The gate has not read wafer-hw-008's tokens itself. Its short texts equal golden's own greedy transcripts token for token, which the gate counts as equal (row above), and it has the
same bits as wafer-hw-007. At wafer-hw-002 one of the six texts left golden's transcript after 96 tokens at a near tie (golden's first two logits 0.012 apart); later builds changed
the order of some sums, and that tie fell golden's way.

**Where the logits differ most.** probe-hw-001 read h behind every region at nine positions: at the three largest logit differences h leaves golden gradually from region 1 on, and
an emulation of the wafer's roundings on the CPU makes the same error at one of them. Three runs that differ only in the order of sums (wafer-hw-003, other fill orders of the
pools) scatter by 7 to 10 % around golden at JSON token 47: the model amplifies small differences at such positions, golden's own rounding included ([lessons](lessons.md), 14).

**Numerics before the program** (`experiments/E1-numerics`, golden on the CPU, 2,071 positions of three texts): x = h (1 + w) at most 3,240, scores at most 60.0 in log2 against the
bound of 63.2, q, k, v at most 92, 27, 18; the emulation of the wafer's rounding points changed no first choice in those three texts and one in a fourth.

## The service

| What | Run | Result |
|---|---|---|
| the service from start to stop on the CS-3 (`tests/accept_on_cs3.py`) | serve-hw-001, program of wafer-hw-002, 2026-12-04 | 14 of 15 results right. The 15th: `tests/check_service.py` against the running server, 71 of 72 checks; the wrong one (`max_tokens`) was a fault of the check, which has been corrected since. Up after 12.5 minutes, short queue included; 50 requests at 571 to 882 tokens/s with lookup guesses, median 645 (without the drafter) |
| the service with the plan of the final build, on an emulated wafer (`tests/check_service.py`, `serve/fake.py`) | no hardware | 86 checks, 0 wrong |
| the host's engine and session on the emulated wafer (`tests/check_engine.py`) | no hardware | long prompts, cancelling, going back, the token log read too late |

## Open points

* **The service's acceptance on the CS-3 with the final build** (serve-hw-002) has not run. Its command is in [running on ALCF](running-on-alcf.md#5-checks); the gate then judges
  every reply (`tests/gate.py`).
* **The gate on long contexts.** Nothing beyond 2,500 positions has been judged by `tests/gate.py`: the documents (2,475 and 7,913 tokens) were compared with golden's transcripts,
  the long logs only by their codes. Golden on the CPU needs about 15 minutes per 8,000 positions with 12 threads; `ref/gpu.py` runs it on a GPU.
* Golden's comparison with BF16 arithmetic (how large the wafer's rounding error is beside the official BF16 one) has not been made; E1 lacks the tool-call text.
* At 32,000 positions a token takes about 20 k cycles more than the pool's time law says (design.md section 7). Not explained.
* Two simulator crashes that did not come back (a drafter pass with P = 0 first; a fill-order test that the program does not use).
* The closed loop with the real drafter in the simulator was never run to its end (its first token was right); the CS-3 runs wafer-hw-006 to 008 cover the same.
