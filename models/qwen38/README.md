# Qwen3.8-27B-FP8 on one Cerebras CS-3, in CSL

## What is this

An inference engine for Qwen3.8-27B-FP8, handwritten in Cerebras CSL, that runs entirely on one CS-3 wafer
(WSE-3): all 64 layers, the vocabulary head, the embedding table, the checkpoint's MTP layer for speculative decoding
and the token loop are on the chip, and so is the KV cache. The host only starts a turn and streams the tokens back.
It is a research prototype: greedy decoding, one conversation at a time.

## Current performance

Measured on an ALCF CS-3 (release rc3, runs `int-run-001` and `int-run-002`):

| | |
|---|---|
| Decode speed, short context | 810-1,227 tok/s, 1,052 tok/s on average below position 1K, with 2.67 tokens per verify pass (3 drafts per pass) |
| Decode speed at 40K-44K positions | 565-575 tok/s at 40K-42K; 568 tok/s from position 40,417 to the limit |
| Prefill | 1,559 positions/s (a 40,417-token prompt in 25.9 s); short prompts in 9-40 ms |
| Context | 44,352 positions per conversation, FP8 KV cache |
| New conversation | reset on the chip, without reloading the program |
| Load | 34 min from start to ready: the program (16,057 PE programs) in 19 min, then 32 GB of weights |

The previous release, rc2, decoded at 530 tok/s at short context and 293 tok/s at 18K, prefilled 390 positions/s
and held 18,496 positions.

Quality: every generated token equals the same 44K program's without speculative decoding, on every input both
ran. The tokens are also checked, position by position, against a CPU reference of the model that uses the same
FP8 KV cache: a 5-turn chat and four single prompts pass with no failure, and in a 2,041-token answer to a
40K-token prompt two tokens miss the gate's 0.5-logit rule (one is the runner-up, 0.625 logits below the top; one is
third, 0.125 below), the same two as without speculative decoding. The drafts are checked against a CPU reference of the MTP layer: over the chat and the four single
prompts, 1,041 of 1,095 drafts equal the reference's, 44 more are within 0.5 logits of its top, and 10 differ by
more, numerical differences at uncertain draft steps (a draft never changes the output). See [numerics and quality](docs/numerics-and-quality.md).

## What we have done

* Wrote every PE program by hand in CSL: four regions of 16 layers each (Gated DeltaNet, attention and MLP blocks
  on the checkpoint's FP8 weights), the vocabulary head with an argmax on the wafer, and the MTP layer in its own
  region between them.
* Closed the token loop on the wafer with speculative decoding: the MTP region drafts 3 tokens, the four regions
  verify them in one pass, and the head keeps the longest correct run and rolls the rest back. The output is the
  same as plain greedy decoding.
* Fitted 44,352 positions of paged FP8 KV cache, with KV pools in the space between the regions, and kept the
  embedding table, packed losslessly, inside the regions' compute cells.
* Built the service around it: multi-turn sessions that stay resident on the chip, a new conversation reset on the
  chip, an OpenAI-compatible server with streaming, terminal clients for ALCF and a Mac with per-reply statistics,
  and a launcher.
* Checked every device program bit for bit against a numpy model of its own operation order, and the whole model
  token by token against the CPU reference.

## What's next

* Full-context KV for the MTP layer (today it attends to the last 1,664 positions).
* Stopping a reply mid-way with speculative decoding.
* A small fix to the drafts at a turn's first step.

Details: [future work](docs/future-work.md).

## How to use it

You need an ALCF account with CS-3 access. Everything goes into a directory of your project on ALCF, for example
`/projects/<your-project>/qwen38` (not your home directory: the release must be readable by your project's group).
Then, in three steps:

1. **Set up once.** Clone this repository; get the weights (Hugging Face `Qwen/Qwen3.8-27B-FP8` at revision
   `017b9c7a`, 29 GB, with its MTP layer); create the Cerebras SDK 2.10 client environment as
   [ALCF's Cerebras documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes. Then generate the
   program with `sh models/qwen38/tools/build_rc3.sh` (python3 only, about 25 minutes; it checks the program, its identity and
   the two files the host reads at load byte for byte against the release), compile it once on the cluster with
   `framework/tools/compile.py models/qwen38` (1.5 to 2.5 hours), and assemble your release directory with
   `models/qwen38/tools/make_release.py build`.
   The exact commands are in
   [running on ALCF](docs/running-on-alcf.md#1-set-up-once).
2. **Start** on the user node `cer-usn-01` (`QWEN38`: your release directory). This takes a CS-3 through the cluster
   queue, loads the program and the weights, and waits (`qwen38 status` shows queued, loading, ready):

   ```sh
   $QWEN38/bin/qwen38 start
   ```
3. **Chat:** `$QWEN38/bin/qwen38 chat`, or point any OpenAI client at the API (through an SSH tunnel from a laptop).

From a Mac with an ALCF SSH session, three scripts do the same; a session goes like this:

1. `qwen38-start`: the CS-3 is queued, loaded with the program and the weights, and waits (queued, loading, ready).
2. `qwen38-chat`: a new conversation. After each reply a table shows the tokens in and out (with the input already
   on the chip), the wafer's inference times and speeds, the round trip, the tokens per verify pass and the context
   left.
3. Ctrl+C (also during a reply), `/quit` or Ctrl-D ends the chat: the reply finishes (in MTP mode to its token
   limit), then the conversation is cleared on the chip, and the service and the CS-3 keep waiting.
4. `qwen38-chat` again starts a fresh conversation.
5. `qwen38-stop` stops the service and releases the CS-3, and says so in one line.
6. Without use, the service releases the CS-3 by itself after 30 minutes; `qwen38-chat` then says so and points to
   `qwen38-start`.
7. Next time, `qwen38-start` loads it again.

The Mac scripts, the API and the details are in [running on ALCF](docs/running-on-alcf.md).

## Known limits

* **Greedy decoding only.** Sampling parameters are accepted, ignored and reported in every response.
* **FP8 KV cache** (E4M3 with a shared exponent per 32 values), as in the CPU reference the wafer is checked against.
* **The MTP layer sees the last 1,664 positions** (its own KV window). Its drafts get worse on long conversations;
  the output does not change, only the tokens per pass.
* **A reply cannot be stopped mid-way.** With speculative decoding the wafer runs each reply to its end (an EOS or
  the token limit); Ctrl+C in the chat ends the chat after the reply.
* One conversation at a time, 44,352 positions; at the limit the reply is cut and a new conversation is needed.

## Docs

* [Overview](docs/overview.md): a summary, and the index of the design notes
* [Architecture](docs/architecture.md)
* [Numerics and quality](docs/numerics-and-quality.md)
* [Results](docs/results.md) and the [evidence](evidence/README.md) behind them
* [Running on ALCF](docs/running-on-alcf.md)
* [Developer guide](docs/developer-guide.md)
* [Future work](docs/future-work.md)

## License

MIT; see [LICENSE](../../LICENSE). Model weights and the Cerebras SDK are not included. The checkpoint is Hugging Face
`Qwen/Qwen3.8-27B-FP8`, under its publisher's license.
