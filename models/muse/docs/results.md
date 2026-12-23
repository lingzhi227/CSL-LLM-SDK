# Muse Glimmer 30B on one CS-3: results

Every number names its source. **Measured**: a run on an ALCF CS-3 (its name), the simulator or the CPU; **derived**: computed from measured numbers; **model**: `plan/cost_model.py`
or the laws in `docs/design.md`. Speeds are the wafer's own: its cycle counter between two tokens at 749 MHz, median over a reply. Records of the runs: [evidence](../evidence/README.md).

## The program

| | |
|---|---|
| Final build | run **wafer-hw-010**, 2026-12-22, compiled and packed from a clean checkout of this directory by its own guide: the model, the DFlash drafter and lookup guesses on one wafer |
| Program | `sh models/muse/tools/build.sh` writes it to `hw/muse` (755 x 1,170 PEs of the 762 x 1,172 fabric). Its `content` in `program.json` is that of the measured program (`framework/tools/compile_key.py models/muse`) |
| Compile | about 27 minutes on the cluster with 8 GB and 4 CPUs (measured) |
| Load | the program about 9.5 minutes after the queue, the weights 325 to 424 s (4.00, 3.96, 4.05, 4.14, 3.84 GiB of cell words at 48 to 113 MB/s, the embedding, the drafter's 2.8 GB) (measured, wafer-hw-010); 589 s in a later start of the service from a busy user node (36 to 53 MB/s) |
| Link | 982 classes of programs, least stack room 272 bytes, in the fullest cell; the deepest use found is 52 (`framework/tools/mini_link.py`, `tools/stack_used.py`) |

## Speed (measured, wafer-hw-010)

60 runs: twelve texts, each without guesses, with lookup guesses, with drafts (a block of 6: the anchor and 5 drafts), with drafts followed by lookup, and the last once more as the
service runs it: a guess goes in 40,000 cycles before region 0 is free, not 52,000 as in the program itself (`LEAD` in `host/engine.py`, [design](design.md#8-positions-in-flight-drafts-going-back)). 256 new tokens for the
short texts, 50 for the documents, 189 to 220 for the long prompts (they end where the answer ends). Tokens per second.

| Text | Prompt | Without guesses | Lookup | Drafts | Drafts, then lookup | As the service runs |
|---|---:|---:|---:|---:|---:|---:|
| chat | 112 | 876 | 1,110 | 1,621 | 1,642 | **1,694** |
| Chinese | 104 | 876 | 1,077 | 1,294 | 1,334 | **1,412** |
| code | 129 | 875 | 1,071 | 1,767 | 1,749 | **1,791** |
| JSON | 305 | 870 | 1,426 | 2,091 | 2,341 | **2,406** |
| mathematics | 136 | 874 | 1,376 | 2,064 | 2,277 | **2,345** |
| tool call | 744 | 859 | 1,113 | 1,739 | 1,777 | **1,809** |
| *mean of the six* | | *872* | *1,195* | *1,763* | *1,853* | ***1,909*** |
| document | 2,475 | 824 | 2,029 | 1,943 | 2,247 | **2,246** |
| document | 7,913 | 800 | 2,685 | 2,165 | 3,110 | **3,109** |
| log with four hidden codes | 7,979 | 800 | 1,393 | 1,892 | 2,084 | **2,083** |
| | 31,981 | 725 | 1,379 | 1,735 | 1,978 | **1,991** |
| | 63,996 | 660 | 1,206 | 1,602 | 1,893 | **1,893** |
| | 130,583 | 543 | 946 | 1,347 | 1,430 | **1,517** |

* A position takes 0.86 M cycles through the five regions at short context, 1.38 M after 130,583 positions (the global layers' attention grows with the context; the window layers'
  does not). A round with a right guesses costs about T + a d, d = one region (design.md section 8).
* The second document repeats much of its text in the answer, so the lookup finds long runs; the drafter is better where the answer is new.
* Earlier builds at 112 positions: wafer-hw-004 (without the drafter) 667 tokens/s without guesses and 821 with lookup; wafer-hw-008 (with the drafter) 687 without guesses and 1,554
  with drafts and lookup, as the mean of the six short texts ([design](design.md#11-measured-on-the-cs-3), section 11, has every build).

**Reading a prompt** (derived from wafer-hw-010: prompt tokens over the run's time minus its decoding; the host's time is included): 3,970 tokens/s at 2,475, 3,960 at 7,979, 3,720
at 31,981, 3,530 at 63,996 and 3,150 at 130,583 tokens (the average over the whole prompt). Short prompts are dominated by fixed times. wafer-hw-004 measured 3,000 / 2,800 / 2,700 /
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
| six short texts against golden's greedy transcripts | wafer-hw-010 (measured) | every run equal in all 256 tokens: 1,536 tokens per mode, all four modes |
| two documents against golden | wafer-hw-010 | equal in all 50 tokens of each |
| four codes hidden at 3, 31, 64 and 93 % of logs of 7,979 to 130,583 tokens | wafer-hw-010 | 4 of 4 codes named in every answer |
| runs of a text with and without guesses | wafer-hw-010 | tokens and logit bits the same in all 48 comparisons, 0 results with a wrong tag; the tokens of wafer-hw-008 in all 60 runs (12,275 tokens) and the bits of wafer-hw-009, the build before it |
| **token gate**: golden reads the wafer's own tokens; each must be golden's first choice, or its second at most 0.5 logits behind | the answers of wafer-hw-010 (read from wafer-hw-008, whose tokens are the same) | **passed: 2,455 tokens, 2,453 equal, 2 near ties, 0 failures**: the short texts, the documents and the logs of 8 K, 32 K, 64 K and 130 K |
| the gate on the service's replies | serve-hw-004 (the final build) | **passed: all 49 replies, 11,002 tokens, 10,999 equal, 3 near ties, 0 failures** |
| the gate on golden's own transcripts (a test of the gate) | CPU | 3,072 of 3,072 tokens equal: reading a text in chunks gives the incremental run's choices |

**Where the logits differ most.** probe-hw-001 read h behind every region at nine positions: at the three largest logit differences h leaves golden gradually from region 1 on, and
an emulation of the wafer's roundings on the CPU makes the same error at one of them. Three runs that differ only in the order of sums (wafer-hw-003, other fill orders of the
pools) scatter by 7 to 10 % around golden at JSON token 47: the model amplifies small differences at such positions, golden's own rounding included ([lessons](lessons.md), 14).

**Numerics before the program** (`experiments/E1-numerics`, golden on the CPU, 2,071 positions of three texts): x = h (1 + w) at most 3,240, scores at most 60.0 in log2 against the
bound of 63.2, q, k, v at most 92, 27, 18; the emulation of the wafer's rounding points changed no first choice in those three texts and one in a fourth. Over all positions of the six
short texts (part C there) the wafer's arithmetic moves the model's distribution by 7e-6 to 7e-5 nats from golden; the BF16 arithmetic in which the official code runs moves it 60 to 200 times
as much (4e-4 to 1.5e-2), and the 4-bit weights against the official ones more again (6e-3 to 4e-2).

## The service

| What | Run | Result |
|---|---|---|
| the service from start to stop on the CS-3 (`tests/accept_on_cs3.py`) | serve-hw-004, the final build, 2026-12-22 | **15 of 15 results right**: golden's prompts through the API, three conversations with the terminal client, `tests/check_service.py` against the running server (72 checks, 0 wrong). Up after 16 minutes, queue included; 48 replies of at least 24 tokens at 1,258 to 3,098 tokens/s, median 1,814 |
| the service on an emulated wafer (`tests/check_service.py`, `serve/fake.py`) | no hardware | 86 checks, 0 wrong |
| the host's engine and session on the emulated wafer (`tests/check_engine.py`) | no hardware | long prompts, cancelling, going back, the token log read too late |

## Open points

* At 32,000 positions a token takes about 20 k cycles more than the pool's time law says (design.md section 7). Not explained.
* Two simulator crashes that did not come back (a drafter pass with P = 0 first; a fill-order test that the program does not use).
* The closed loop with the real drafter in the simulator was never run to its end (its first token was right); the CS-3 runs wafer-hw-006 to 010 cover the same.
