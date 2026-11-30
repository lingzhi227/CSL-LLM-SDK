# Qwen3.8-27B-FP8 on one Cerebras CS-3, in CSL

## What is this

An inference engine for Qwen3.8-27B-FP8, handwritten in Cerebras CSL, that runs entirely on one CS-3 wafer
(WSE-3): all 64 layers, the vocabulary head, the embedding table and the token loop are on the chip, and so is the
KV cache. The host only starts a turn and streams the tokens back. It is a research prototype: greedy decoding,
one conversation at a time.

## Current performance

Measured on an ALCF CS-3 (release rc2):

| | |
|---|---|
| Decode speed, short context | 530 tok/s |
| Decode speed at 16K-18.5K positions | ~290-305 tok/s |
| Context | 18,496 positions per conversation |
| New conversation | reset on the chip in ~1.3 s |
| Load | ~14 min after the cluster queue |

Quality: the wafer's tokens are checked, position by position, against a CPU reference of the model that uses the
same FP8 KV cache; see [numerics and quality](docs/numerics-and-quality.md).

## What we have done

* Wrote every PE program by hand in CSL: four regions of 16 layers each (Gated DeltaNet, attention and MLP blocks
  on the checkpoint's FP8 weights), the vocabulary head with an argmax on the wafer, and an embedding table packed
  losslessly to 11 bits per value.
* Closed the token loop on the wafer: the head feeds every token it makes back into the embedding table, so the
  host does no work per token.
* Built a paged FP8 KV cache of 18,496 positions, and a position tag that starts a new conversation on the chip
  without reloading the program.
* Built the service around it: multi-turn sessions that stay resident on the chip, an OpenAI-compatible server
  with streaming, terminal clients for ALCF and a Mac, and a launcher.
* Checked every device program bit for bit against a numpy model of its own operation order, and the whole model
  token by token against the CPU reference.

## What's next

* A build with about 44K positions of context, with more KV pages between the regions.
* Speculative decoding with the checkpoint's MTP layer.
* Dataflow optimizations inside a block and across the regions (faster prefill, several conversations at once).

Details: [future work](docs/future-work.md).

## How to use it

You need an ALCF account with CS-3 access. Everything goes into a directory of yours on ALCF, for example
`/projects/<your-project>/qwen38`. Then, in three steps:

1. **Set up once.** Clone this repository; get the weights (Hugging Face `Qwen/Qwen3.8-27B-FP8` at revision
   `017b9c7a`, 29 GB: download them with `huggingface-cli` on any machine with internet and copy them over if the
   user node has none); create the Cerebras SDK 2.10 client environment as
   [ALCF's Cerebras documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes; and build the program
   into your directory: one cluster compile (about 2.5 hours) and `tools/make_release.py build`. The exact commands
   are in [running on ALCF](docs/running-on-alcf.md#1-set-up-once).
2. **Start** on the user node `cer-usn-01`, with `QWEN38` your release directory. This takes a CS-3 through the
   cluster queue and loads it in about 14 minutes (`qwen38 status` shows the progress):

   ```sh
   $QWEN38/bin/qwen38 start
   ```
3. **Chat:** `$QWEN38/bin/qwen38 chat`, or point any OpenAI client at the API (through an SSH tunnel from a laptop).

`qwen38 stop` releases the CS-3; the service also releases it by itself after 30 minutes without use. The Mac
scripts, the API and the details are in [running on ALCF](docs/running-on-alcf.md).

## Docs

* [Overview](docs/overview.md): the release in detail, and the index of the design notes
* [Architecture](docs/architecture.md)
* [Numerics and quality](docs/numerics-and-quality.md)
* [Results](docs/results.md) and the [evidence](evidence/README.md) behind them
* [Running on ALCF](docs/running-on-alcf.md)
* [Developer guide](docs/developer-guide.md)
* [Future work](docs/future-work.md)

## License

MIT; see [LICENSE](LICENSE). Model weights and the Cerebras SDK are not included. The checkpoint is Hugging Face
`Qwen/Qwen3.8-27B-FP8`, under its publisher's license.
