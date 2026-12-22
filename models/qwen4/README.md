# Qwen4-35B-A3B on one Cerebras CS-3, in CSL

Qwen4-35B-A3B of Alibaba's Qwen team, a mixture-of-experts model, running entirely on one CS-3 wafer (WSE-3): all 40 layers (30 Gated DeltaNet and 10 sparse-attention layers, 256 experts
and a shared one in each), the hashed n-gram embedding with its table of 20.5 billion values, the checkpoint's own drafting layer (MTP), the embedding, the vocabulary head, the token
loop, and caches for 109,392 positions. The host writes a prompt and reads the tokens; it is not in the loop. The weights come from the BF16 checkpoint (`Qwen/Qwen4-35B-A3B`); what
does not fit in its own format is rounded (below), and what the rounding costs was measured against the exact model.

**State: runs on one CS-3; 3 of 3,280 judged tokens fail the gate** ([below](#quality)). The program of [`program.json`](program.json) ran on the CS-3 as a whole, with and without drafts, from short
chats to a 109,000-token prompt, and its tokens were judged against a reference. The chat service passed its acceptance on the CS-3
([below](#service-acceptance-on-the-cs-3)), and all tokens of the 17 requests it recorded passed the gate.

## Performance (measured on an ALCF CS-3, run `wafer-hw-019`)

Tokens per second, from the time stamps of the PE that drives the token loop (749 MHz), the first token excluded. Greedy decoding. Every prompt was decoded twice from the same state,
without and with up to 7 drafts of the drafting layer; the tokens are the same, also at two other paces of reading.

| Prompt | Prompt tokens | Decode without drafts | Decode with drafts | First token after |
|---|---:|---:|---:|---:|
| chat (an afternoon in Lisbon) | 41 | 718 | **1,231** | |
| code with explanation | 47 | 718 | **1,783** | |
| mathematics, with thinking | 92 | 718 | **1,673** | |
| Chinese text | 37 | 718 | **1,472** | |
| JSON | 51 | 718 | **2,005** | |
| questions about a text | 8,000 | 672 | **1,627** | 0.41 s |
| questions about a text | 32,000 | 662 | **1,649** | 1.76 s |
| questions about a text | 64,000 | 651 | **1,524** | 3.63 s |
| questions about a text | 100,000 | 651 | **1,545** | 5.77 s |
| questions about a text | 109,000 | 649 | **1,538** | 6.31 s |

| | |
|---|---|
| Context | 109,392 positions per conversation, what the pools of the sparse layers hold; K, V and the index keys in FP8. The Gated DeltaNet layers keep a state of fixed size |
| Reading a prompt | 19,300 tokens/s at 8,000 tokens, 17,300 at 100,000 ([below](#the-pace-of-prompt-reading)) |
| Drafts | per reply of up to 200 tokens 382 to 792 drafts fed, 91 to 131 right: 1.83 to 3.39 tokens per pass of the main model |
| Load | 33 to 35 minutes after the queue: 27 to 29 for the program (24,911 PE programs), 3.5 to 8 for 26.1 GiB of weights |
| Compile | 15 minutes on the cluster, once (`wafer-hw-018`) |

This is the third release. What it changed: powers of two in the packed weights, so that the streams behind an end of text stay inside f16 (before, some replies that went on behind their end
ran into NaN), and the pools, which now set the scores of positions that do not exist (before, a conversation after one with NaN got wrong tokens now and then). Other powers of two
round other small numbers, so five of the ten replies are not those of the release before; its speed and its distance from the reference are the same ([results](docs/results.md#2-gates)).

## Number formats and what they cost

Measured on the CPU (`experiments/E1-precision`): teacher forcing on 1,641 positions of six texts, each chain against the exact model (the published formulas in f32, the
checkpoint's BF16 weights). KL is the mean Kullback-Leibler divergence of the next-token distributions; "other first choice" the share of positions where the most likely token differs.

| What | On the wafer | KL alone | Other first choice alone |
|---|---|---:|---:|
| experts | 4-bit codes, an f16 scale per tile of 16 hidden values x 4 channels, error-compensated rounding | 0.075 | 8.65 % |
| shared expert | the same 4-bit tiles | 0.038 | 6.64 % |
| n-gram table (20.5 G values) | 2 bits per value: 4 values in a byte, a codebook of 256 for each of the 16 hash heads | 0.083 | 8.29 % |
| K, V and the index keys of the sparse layers | FP8 E4M3 with a power of two per 32 values | 0.019 | 4.69 % |
| embedding | 4 bits, a scale per token and 16 values | 0.023 | 5.24 % |
| vocabulary head | 8 bits, a scale per token and 64 values | 0.00004 | 0.37 % |
| all other matrices of the layers and of the drafting layer, norms, the router | the checkpoint's BF16 values as f16 | 0 | |
| GDN state, residual streams, sums | f32 | 0 | |
| **all together, as built** | | **0.135** | **11.64 %** |
| for comparison: Qwen's official FP8 release | | 0.031 | 6.0 % |

Why not closer to the checkpoint: FP8 experts alone would need 32 GB, and a cell of a layer has about 2 KB left; the table at 4 bits (KL 0.035) needs more PEs than the wafer has
left. The table stays on the wafer at 2 bits so that the host is not in the token loop. Activations on the wires are f16, the hidden streams f32 ([design](docs/design.md), sections 3
and 4).

## Quality

`tests/gate.py`: the reference is the model with the wafer's weights in the wafer's formats (`ref/model.py`, f32), so that only the order of the arithmetic differs. It reads the
prompt and the wafer's own tokens; at every step the wafer's token must be the reference's first choice, or within 0.5 logits of it (a near tie). Router gaps are tiny in this model
(in a chat reply 55 % of the positions have a layer whose 8th and 9th expert differ by less than 1e-3), so a failed step is tried again with the 8th and 9th expert of one such layer
exchanged (`--expert-ties 0.01`); a step that then passes is counted apart as an expert near tie.

| Run | Tokens | Result |
|---|---|---|
| five chats, `wafer-hw-019` | 956 | **3 failed**: the chat, step 93 (0.73 logits below the reference's first choice) and step 126 (its fourth choice, 1.66 below), and the mathematics, step 147 (its third choice, 1.13 below). 930 the reference's first choice, 19 near ties, 4 expert near ties |
| answers after 8,000, 32,000, 64,000, 100,000 and 109,000 tokens, `wafer-hw-019` | 1,000 | 0 failed: 992 the reference's first choice, 8 near ties (0.04 to 0.43 logits below); the reference chooses each position's blocks as the pool does (`tests/gate_long.py`) |
| the 17 requests of the service's acceptance, `service-hw-003`: talks with and without thinking, three questions about a text of 27,897 tokens, a function call | 1,324 | 0 failed: 1,314 the reference's first choice, 7 near ties, 3 expert near ties |

The failed steps of the chats come from the engine's arithmetic, not from a fault of the wafer. `tests/check_reply.py` computes a reply on the CPU with every operation of the wafer in its
order and its formats: it gives the wafer's token at every step that was computed, the failed ones among them (the [chat](evidence/check-reply-chat.json), 130 of 130, the
[mathematics](evidence/check-reply-maths.json), 150 of 150; [results](docs/results.md#2-gates)).

The long prompts hide three access codes at 10, 50 and 90 % of a text; the answers name all three at every length from 8,000 to 109,000 tokens (`wafer-hw-018`, whose replies go on
to their end) and answer the question about the `with` statement.

The same conversation gives the same tokens every time: `tests/soak.py` repeated the ten prompts for up to 1,000 tokens in random order, with drafts, with and without a host that looks at
the wafer, and right after another conversation: 1,200 replies, 1,127,160 tokens, none differs from the first reply without drafts (`soak-hw-004`, [record](evidence/soak.json)).

## Service acceptance on the CS-3

`service-hw-003`, 22 December 2026, on `cer-anl-wse001-cs-sy02`, walked as a user of this repository would: a clean export of commit 706ec56 (later commits change no program), the
program generated and checked there (`tools/build.sh`: key and content "as recorded"), and the artifact compiled for that key in `wafer-hw-018` served with
`bin/csl-llm qwen4 start --record`. Loading took 31 minutes after the queue. `tests/accept_service.py`: **OK, every check passed**
([evidence/service-acceptance](evidence/service-acceptance/acceptance.txt)):

* five turns without thinking: from the second turn on only the last answer and the new question were read (19 to 26 tokens), the rest of the conversation stayed on the wafer;
  the fifth answer quotes the first question;
* three turns with thinking (effort high), the answers sent back with their reasoning: 3 h 25 min, 3 h 1 min, 139.2 km/h; the second and third turn read 25 and 36 new tokens;
* the efforts low and xhigh: both thought and answered 17 x 23 = 391;
* a text of 27,897 tokens with three notes: all three codes; two more questions read 30 and 29 new tokens;
* a call of `get_weather` for Zurich, then an answer from its result;
* a client that left in the middle of an answer: the next request was answered.

Decoding with drafts ran at 1,175 to 2,093 tokens/s in the talks and after the long text (the server's figures); the 17 requests took 3 seconds in all. The gate of the 17
recorded requests ([requests.jsonl](evidence/service-acceptance/requests.jsonl)): 0 of 1,324 tokens failed ([14 requests](evidence/service-acceptance/gate-short.json) with
`tests/gate.py --runs requests.jsonl --longest 2048 --expert-ties 0.01`, the three on the long text with `gate_long.py`: [two](evidence/service-acceptance/gate-long.json) whose answers are
those of the first release's acceptance, and [the third](evidence/service-acceptance/gate-long-13.json)).

## The pace of prompt reading

About 19,300 tokens/s after 8,000 tokens and 17,300 after 100,000 (5.77 s): the time of the slowest stage, the drafting layer with its pool, which takes one position at a time. The
driver may feed faster (a token every 26,000 cycles, `host/wafer.py`, `Wafer.PACE`): tokens then wait in the regions, and no result depends on the pace. That was not always so. Until
21 December 2026 a pace of 45,000 cycles hid two faults, a ring of the drafting layer that could be overwritten and answers of the n-gram table that could be lost while region 1 was
busy. Both are mended, and the prompts were read again without any pace ([results](docs/results.md), `wafer-hw-009`, `-013`, `-016` and `-019`; [lessons](docs/lessons.md)). A faster drafting
layer would make prompts faster.

## How it works, in short

Each layer has its own region of 128 x 128 cells (41 slots of 129 x 129 PEs, the drafting layer included), and the 40 regions are a pipeline: a token enters a region as soon
as the one before it has left. A cell keeps its slice of all 257 experts as 4-bit codes; an expert is an index into the cell's memory, so no route depends on which experts a token
uses. A Gated DeltaNet layer keeps its state (f32) in the cells, in 8 versions, so that wrong drafts are taken back by reading an older one. The 10 sparse-attention layers and
the drafting layer each send their queries to a pool of their own (up to three in each of four free slots), which keeps K, V and the index keys of all positions and attends to
at most 512 selected blocks of 4. The n-gram table, 2 bits per value, fills most of a strip of 110 columns at the east edge, with four hash PEs; the vocabulary head, the
embedding and the driver of the token loop take the rest of that strip and free places in two slots. While a token travels through the 40 regions, the drafting layer proposes
up to 7 more, which use regions that would be idle; wrong ones are taken back, so the output never changes. [Design](docs/design.md), [the whole wafer](docs/wafer.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, checkpoint, the 4-bit codes, the table, the vocabulary, packed weights, SDK environment, one compile), then

```sh
bin/csl-llm qwen4 start         # or the model's own launcher, models/qwen4/serve/bin/qwen4
bin/csl-llm qwen4 chat
bin/csl-llm qwen4 stop
```

The server speaks OpenAI's chat completions: streaming, function calls, Qwen4's reasoning efforts (`xhigh`, `high`, `low`, `off`; OpenAI's `none` and `minimal` are off,
`medium` the server's default, `high`). A conversation stays on the wafer between turns.

Without hardware: `sh models/qwen4/tools/build.sh` (Python 3 with numpy, about two minutes) generates the layout of 755 x 1,170 PEs, checks every wire, the routes the
cells set at run time included, and compares the program's identity with `program.json`.

## Known limits

* Three failed steps in 3,280 judged tokens (above), all in two of the chats: the engine's arithmetic, activations in f16 and its own order of the sums.
* The rounding: KL 0.135 against the exact model, 11.6 % other first choices (Qwen's FP8 release: 0.031, 6.0 %). Mostly the 2-bit table and the 4-bit experts.
* 109,392 positions; the model is made for a million. The pools' memory is the limit.
* No checkpoint of the conversation: a request whose history is not the text the wafer holds (another reasoning effort, earlier reasoning dropped, an edited turn) is read again
  from position 0, at 17,000 to 19,000 tokens a second.
* Greedy decoding only, one conversation at a time, text only (the model also takes images and video).
* Loading takes about 33 minutes after the queue, most of it for the 24,911 program images.
* Reading a prompt is held to 17,000 to 19,000 tokens/s by the drafting layer (above).

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md), [lessons](docs/lessons.md); the parts: [the whole wafer](docs/wafer.md), [sparse-attention pools](docs/qsa.md), [vocabulary and driver](docs/vocab.md), [n-gram table](docs/ngram.md), [two positions in a region](docs/overlap.md) |
| `csl/` | the PE programs: cell, experts, stream, mid, router of a region; `qsa/` the pools; `ngram/` the table and its hash PEs; `vocab/` embedding, head, driver, gate |
| `gen/` | `engine.py` (the whole wafer), `region.py`, `qsa.py`, `ngram.py`, `strip.py`, `wafer.py` (hand-offs and links), `pack.py` (a layer's words) |
| `ref/` | `model.py` (torch: exact, and in the wafer's formats), `*_engine.py` (numpy, bit for bit the PE programs), `formats.py`, `ngram.py`, C kernels |
| `host/`, `serve/` | loading, turns (`wafer.py`, `service.py`); chat format, server, launcher `serve/bin/qwen4` |
| `tests/` | one-PE kernel tests (`micro/`), simulator tests, CS-3 runs (`run_wafer.py`), the gates (`gate.py`, `gate_long.py`), checks of layout, chat format and service, the service acceptance |
| `tools/` | `build.sh` (the production program), `quantize.py` (the experts' codes), `table.py` (the 2-bit table), `pack_vocab.py`, `pack_wafer.py` (packed weights), `cell_size.sh`, `strip_size.sh` (room left in the programs) |
| `experiments/`, `plan/` | precision (E1), drafts (E2), route and tree probes; cost model, floorplan search |
| `evidence/` | records of the CS-3 runs and the gates |

## License

The code is under the repository's MIT license. The weights are not included: they are Hugging Face `Qwen/Qwen4-35B-A3B`, under the licence on its model card; the codes, tables
and packed weights made from them stay under it. No Qwen code is copied here: `ref/model.py` writes the published formulas anew, and `tests/check_chat.py` loads the checkpoint's own
`encoding_qwen4.py` and `tokenization_qwen4.py` from the checkpoint's directory at run time.
