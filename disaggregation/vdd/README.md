# vdd: moving the decode state from a GPU to the wafer

A GPU reads a long prompt, the decode state moves over the network to the CS-3's host and into the wafer, and the wafer continues from it. The state really
moves and the wafer really continues; only the link is not what two machines in one room would have, so every stage is timed and the timeline can be computed
again under a link model (`clock.py`). Results and limits: [docs/state-transfer.md](../docs/state-transfer.md).

| Part | File | State |
|---|---|---|
| State format, deltas, checks | `state.py` | used on a CS-3 |
| Transport | `wire.py`, `send.py`, `__main__.py` | used between NERSC and ALCF: 4, 200 and 790 MB, every hash right |
| Two clocks (wall clock and virtual) | `clock.py` | tested against a pipeline with injected delays |
| Tiny hybrid model and a mock wafer | `tiny.py`, `mockwafer.py` | tested, also over three turns with deltas |
| Exact merge of partial attention answers | `merge.py` | tested: any cut gives the whole |
| Exporter for Hugging Face GPT-OSS | `export_hf.py`, `../gpu/prefill_export.py` | used with the real checkpoint on one A100 80 GB |
| Adapter for the GPT-OSS engine (`models/gptoss20b`) | `gptoss.py` | used on a CS-3 with the released program as it is |
| V1, self transfer | `self_transfer.py` | passed on a CS-3: 85, 8,000, 32,000 and 130,000 tokens |
| V2, state from a GPU | `from_gpu.py` | passed on a CS-3: 85, 8,000 and 32,000 tokens |
| Qwen3.8: recurrent state, convolution history, FP8 KV | | not written |

## Commands

    python3 -m vdd recv DIR                          receive one connection on standard input and output (run by ssh)
    python3 -m vdd send DIR --to 'ssh HOST python3 -m vdd recv OUT' [--streams N] [--log F]
    python3 -m vdd push DIR [--part K/N] [--no-commit]        the sender's side on standard input and output (run by ssh, for relay)
    python3 -m vdd relay --from 'ssh GPUHOST python3 -m vdd push DIR {part}' --to 'ssh WAFERHOST python3 -m vdd recv OUT' [--streams N]
    python3 -m vdd info DIR                          header and checks of a state on disk

    python3 -m vdd.self_transfer --dir ../hw/gptoss20b --artifact ART --model WEIGHTS --prompt prompts/long_8000.json --out v1.json      (on the CS-3's user node)
    python3 -m vdd.from_gpu --dir ../hw/gptoss20b --artifact ART --model WEIGHTS --pair prompts/long_8000.json=STATE_DIR --out v2.json

Run them from `disaggregation/`. `relay` runs on a machine that is logged in to both sites: no site needs credentials for the other, nothing listens, nothing
stays open. The prompt files come from `tools/make_prompts.py`. The engine's modules are imported from `models/gptoss20b` of this repository.

## Tests

    python3 -m unittest discover -s vdd/tests -t .

39 tests, no GPU and no CS-3: numpy for all; torch and transformers for the 4 of `test_export_hf.py` (skipped without them). `test_gptoss.py` runs the adapter
against the engine's bit-exact emulator and recorded PE memories.
