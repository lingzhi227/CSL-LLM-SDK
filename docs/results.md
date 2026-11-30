# Results

Everything on this page was measured on an ALCF CS-3. Speeds are the wafer's own: the vocabulary head's corner PE
stamps every token with its cycle counter (749 MHz), so tok/s = 749 MHz / (cycles between consecutive tokens). The
records are in [`evidence/`](../evidence); the [evidence index](../evidence/README.md) says what each file is.

## 1. Speed against context

One run of 18,400 positions on one program load (`hwafer4l-rc1-long-hw-001`): a 15,982-token prompt, a 1,980-token
answer that ends at the model's EOS, then a tail run on past the EOS (2,419 generated tokens in all). Each column is
the median pass rate over the 1,024 positions that end there; prefill and decode take one position per pass, so the
rate is the same for both.

| Context (positions) | 1K | 2K | 3K | 4K | 5K | 6K | 7K | 8K | 9K | 10K | 11K | 12K | 13K | 14K | 15K | 16K | 17K | 18K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tok/s | 519 | 497 | 474 | 456 | 438 | 423 | 407 | 394 | 378 | 368 | 358 | 346 | 337 | 327 | 318 | 309 | 301 | 293 |

This run was rc1, the previous build, which runs the same layer programs. rc2 adds the position tag, which costs
nothing at short context and 0.27 % at 16-18K:

| Measurement | rc2 | rc1 |
|---|---|---|
| `sunny_morning`, cycles per token (median) | 1,414,886 = **530 tok/s** | 1,415,042 |
| decode from 16K to 18,496 positions (`session-rc2-hw-002`, a 2,515-token reply run to the context limit) | 298 tok/s mean, 290 at the end | |
| the acceptance conversation's last reply, 15,122 to 18,496 positions (`svc-accept-rc2-hw-002`) | 301 tok/s | |

Each pass reads every position's K and V, so the time per token grows linearly with the context, by about 8,656
cycles per 136 positions (one more position on every cache PE). At 2K context a 2,000-token reply takes about 4 s.
The prompt rate over the 15,982-token prompt was 390 positions/s (41 s).

**Where a pass goes** (short context, `hwafer4l-rc2-sunny-hw-001`): each region's 16 layers take about 345k cycles
(a GDN block about 10.7k, an attention block about 18.5k, an MLP block about 9.1k), the vocabulary head about 22k,
and the hand-offs, the token's trip through the embedding table and the loop about 12k; in all 1,414,886 cycles =
1.89 ms per token.

**The host** adds no work per token. It launches the program once per turn and reads the corner's log every 2 ms;
over the SSH tunnel the tokens reach a laptop in small bursts at the wafer's rate (the client measured 301-338 tok/s
received for replies decoded at 301-341 tok/s).

## 2. Start-up

| | rc2 (`hwafer4l-rc2-sunny-hw-001`) | rc2 (`svc-accept-rc2-hw-002`) |
|---|---|---|
| submit to ready | 918 s | 800 s |
| layer weights, per region (6.45 GB through the column heads) | 27-30 s at 219-235 MB/s | 28-29 s at 221-231 MB/s |
| vocabulary head (2.55 GB) | 24 s | 21 s |
| embedding table (packed on the host, 1.77 GB) | 79 s | 78 s |

The rest of the start-up is the cluster's: the queue and the program load, which takes a few minutes and varies
between systems and runs. The program load grows with the number of distinct PE programs (ELF files) in the
artifact.

## 3. Sessions and the service

**Session API on one load** (`tests/session_hw.py`; `session-rc2-hw-001` and `-002`):

* 5 chat turns of one conversation (`host/workloads/chat_turns.json`), each prefilling only its new tokens; decode at
  525-529 tok/s per turn, prefill of 21-28 new tokens in 38-51 ms;
* a 960 s idle hold between turns, then `stop_turn` in a running turn (asked at 32 tokens, stopped at 34);
* **a new conversation on the chip in 1.23-1.32 s**, then turns 1-3 again: bit-equal to the first time, and turn 1
  bit-equal to a fresh-load run;
* the 16K-token prompt as a new conversation, after two on-chip resets: its 1,980 tokens up to the model's EOS equal
  rc1's fresh-load long run bit for bit;
* run past EOS (`-002`), it filled the cache to exactly 18,496 positions (finish `context`), the next turn raised
  `ContextFull`, and a new conversation then ran turn 1 again, bit-equal.

The first run's verdict line says FAIL only because its long conversation ended at the model's EOS before reaching
the context limit, which that check expected; the second run, forced past EOS, passed every check.

**Acceptance of the service from a Mac** (`svc-accept-rc2-hw-002`), through the published server, launcher and
client over the SSH tunnel:

| Turn | Prompt | Reply | Decode (wafer) | Context after |
|---|---|---|---|---|
| 1 | system prompt + a 13K-token document: 11,925 tokens prefilled in 28.6 s | 592 tokens | 341 tok/s | 12,516 |
| 2 | 38 new tokens | 159 | 338 tok/s | 12,712 |
| 3 | 36 new tokens | 2,375 | 325 tok/s | 15,122 |
| 4 | 29 new tokens | 3,346, clipped at the limit | 301 tok/s | 18,496 / 18,496 |
| 5, 6 | refused: `context_length_exceeded` | | | |
| `/new` | reset on the chip in 1.236 s | | | |
| 7-10 | four short turns of a new conversation (25-53 new tokens) | 44-456 tokens | 512-529 tok/s | 96 to 821 |

The first token reached the Mac 0.12-0.21 s after a message in the resident turns. [The demo](../evidence/demo.md)
is the transcript in short.

**The three Mac commands** (`mac-scripts-cycle`): `qwen38-start` was ready in 14 minutes; `qwen38-chat` ran 3
resident turns at 521-528 tok/s with the first token on the Mac in 0.14-0.22 s, then `/new` and a fourth turn;
`qwen38-stop` stopped the service, and the account's job list showed its job as ended.

## 4. Quality gates

| Run | Generated | Wafer token = reference's top | Gate |
|---|---:|---:|---|
| `sunny_morning` | 37 | 36 (the other is an exact tie) | pass |
| 5-turn chat (rc2) | 142 | 138 | pass |
| 16K prompt to the model's EOS (rc2) | 1,980 | 1,956 | 3 near-tie positions fail |
| acceptance conversation to the context limit (rc2) | 6,472 | 6,382 | 3 near-tie positions fail |
| 16K prompt run on past EOS, two reference settings (rc1) | 2,419 | 2,396 / 2,389 | 4 fail: 2 near-ties in the answer, 2 after the EOS |

The rules, the reference, every failing position and the open item are in
[numerics and quality](numerics-and-quality.md#4-results).

## 5. Bit-exactness of the parts

The device programs were checked bit for bit against the numpy models of the engine's operation order during
development; these records are not part of this repository. At full size on the CS-3 with the checkpoint's weights:
a region of 32 blocks over 32 positions against the engine emulator, the vocabulary head (0 of 1.99 million logits
different), the embedding table (0 of 81,920 words over 32 lookups), and the paged KV pool in FP8 and f16. In the
system: the closed-loop tokens equal the emulator's, and rc2's `sunny_morning` tokens equal rc1's bit for bit at all
64 passes.
