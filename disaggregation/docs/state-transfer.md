# Prefill on a GPU, decoding on the wafer: moving the decode state

A GPU reads a long prompt, the decode state moves over the network to the CS-3's host and into the wafer, and the wafer continues. The state really moves and the
wafer really continues from it. Only the link is not what two machines in one room would have: the GPU was at NERSC and the CS-3 at ALCF, 46 ms apart. So every
stage is timed, and the timeline is computed a second time with a link model ("virtual" time). Code: `vdd/`. Labels as in the [README](../README.md#labels).

This was done for GPT-OSS-20B on the released engine of this repository (`models/gptoss20b`, the program of `models/gptoss20b/program.json`), without any change
to its kernels and without a new compile: the engine's cache PEs already take a position and a filled cache from the host and start from them.

## 1. Results on the CS-3

**V1, self transfer** (runs `v1-001` and `v2-001`, 4 December 2026). On the running engine, for one prompt: the wafer reads `prompt[:-1]` itself; the cache is
read back and saved as a state; it answers (tokens A). A new conversation starts, the state goes through the same files a GPU's would, it is loaded, and the wafer
answers again (tokens B). A must equal B in every token, because both caches hold the same bits.

| Prompt | State | Every loaded bit read back equal | Tokens equal (of 200) | Equal to the record of `wafer-hw-005` | Read back | Convert | Load |
|---:|---:|---|---:|---|---:|---:|---:|
| 85 | 4 MB | yes | 200 | yes | 42.5 s | 0.04 s | 21.5 s |
| 8,000 | 200 MB | yes | 200 | yes | 43.1 s | 1.3 s | 22.2 s |
| 32,000 | 790 MB | yes | 200 | yes | 42.0 s | 5.1 s | 21.0 s |
| 130,000 | 3,198 MB | yes | 200 | yes | 44.0 s | 44.8 s | 22.0 s |

[measured on a CS-3, `data/cs3/v2-001.json`; `v1-001` passed the first prompt and then stopped in a clean-up of a temporary directory, which was fixed]

**V2, a state from a GPU** (run `v2-001`). An A100 80 GB at NERSC read the prompt with Hugging Face's implementation in BF16 and exported the state
(`gpu/prefill_export.py`, run `g6-export-80-001`). The state went over the network to ALCF; the wafer loaded it, fed the last prompt token and generated.

| Prompt | Tokens equal to the wafer's own answer (of 200) | GPU's own answer equal to the wafer's until | Values not exact in f16 | Open and check | Convert | Load |
|---:|---:|---:|---:|---:|---:|---:|
| 85 | 200 | token 73 | 4 | 0.3 s | 0.05 s | 21.9 s |
| 8,000 | 200 | token 44 | 83 | 1.1 s | 1.9 s | 21.0 s |
| 32,000 | 200 | 200 | 206 | 4.5 s | 7.1 s | 24.5 s |

[measured on a CS-3 and an A100]

The wafer continued the GPU's state with exactly the tokens it writes after reading the prompt itself. The GPU's own continuations part from them at tokens 73 and
44 for two of the three prompts. Judged by the f32 reference on a GPU (`gpu/gate_gpu.py`, run `gate-gpu-80-001`), the GPU's choice was wrong by 0.84 logits at the
second of these places and a near-tie at the first: the difference comes from the GPU's BF16 decoding, not from the state.

**The whole path, as it ran and as it would run** (`analysis/virtual_system.py`, `data/derived/virtual_system.csv`):

| Prompt | The wafer reads it itself [measured] | Wall clock of every stage, as run [measured] | vLLM prefill, one A100 40 GB [measured] | Virtual: 100 Gb/s, then the SDK path [composed] | Virtual: 100 Gb/s into the wafer's memory [composed] |
|---:|---:|---:|---:|---:|---:|
| 8,000 | 0.98 s | 65 s | 0.53 s | 22 s | **0.53 s** |
| 32,000 | 4.2 s | 190 s | 4.2 s | 21 s | 4.2 s |
| 130,000 | 20.6 s | | 48.5 s | 50 s | 48.5 s |

As it ran, for 8,000 tokens: Hugging Face prefill 2.2 s, files 1.5 s, network 37 s, open and check 1.1 s, conversion 1.9 s, SDK copies 21 s. The network stage
went through a laptop logged in to both sites, and its own network was the limit: 4, 200 and 790 MB took 3.6, 37 and 135 s (run `relay-001`, four streams for
the larger two, every hash checked).

## 2. What the numbers say

* **The transfer is correct.** Formats, positions, the rotation of the keys and the window layers are right: the wafer continues bit for bit (V1) and token for token
  (V2).
* **The time is not the link's.** The released program's loader sends the whole KV pool, 3.36 GB in 1,416 copies, whatever the context: 21 to 24.5 s at about
  150 MB/s; bulk copies reach 202 MB/s. Sending only the filled slots needs a few more exported pointers in the cache PE program and one compile, no change of the
  kernel. The conversion to the wafer's layout is slow numpy (45 s at 130,000 tokens) and can be rewritten. Reading the cache back takes 42 to 44 s.
* **For GPT-OSS-20B on this engine, one A100 is not a useful prefill partner even with a perfect link.** The A100 (vLLM) is faster than the wafer's own reading at
  8K tokens, equal at 32K, and 2.4 times slower at 130K.
* **Is loading faster than letting the wafer read?** An estimate made before the first load, with load = bytes / 202 MB/s (the best bulk rate), own prefill measured
  (`analysis/state_size.py`, `data/derived/state_load.csv`) [derived]:

  | Model | Prompt | State | Load through the SDK path | The wafer reads it itself | |
  |---|---:|---:|---:|---:|---|
  | GPT-OSS-20B | 8,000 | 0.20 GB | 1.0 s | 1.0 s | no gain |
  | | 130,000 | 3.20 GB | 15.8 s | 20.6 s | 1.3 times |
  | DeepSeek-V2-Lite | 130,000 | 4.04 GB | 20.0 s | 33.5 s | 1.7 times |
  | Qwen3.8-27B | 1,024 | 0.19 GB | 1.0 s | 0.5 s | slower: 159 MB of fixed state come with any prompt |
  | | 8,192 | 0.44 GB | 2.2 s | 4.2 s | 1.9 times |
  | | 40,417 | 1.53 GB | 7.6 s | 25.9 s | **3.4 times** |

  These loads do not include the GPU's own prefill or the network. So for GPT-OSS, prefill on a GPU cannot pay through the SDK path; for Qwen3.8 it can from about
  2,500 to 3,200 tokens on. Cerebras' production systems use another path, whose speed is not published; the virtual clock shows from which bandwidth on the
  picture changes. This is a result about our engines and the public SDK, not about the CS-3.

## 3. What is moved

`vdd/state.py`, `State.build`: one array per layer and kind (growing K and V, window K and V, latents, recurrent state, convolution history) plus the token ids,
each with data type, shape and first position. A header carries the model, the checkpoint revision, the arithmetic that produced the state, the position and a
hash of all tokens. The receiver refuses a state of another model, revision or text.

The state covers `prompt[:-1]`. The wafer feeds the last prompt token itself, so the first answer token is already the wafer's.

A GPU's KV cache (BF16 arithmetic, or another kernel) is not bit-equal to the wafer's own (f16, exact sums). Tokens from a GPU state then have to pass the engine's
gate; they need not be identical. Only the self transfer must be identical.

## 4. How it is moved

    GPU job ----> scratch disk        the job writes the state and ends; no GPU waits for a network
                    |
                    |  store and forward: Globus, scp, or  python3 -m vdd relay --streams 4 \
                    |       --from 'ssh GPU_LOGIN "cd DIR && python3 -m vdd push STATE {part}"' \
                    |       --to   'ssh CS3_USER_NODE "cd DIR && python3 -m vdd recv OUT"'
                    v
    the CS-3's project disk ----> vdd.gptoss.load() ----> wafer

* `relay` runs on a machine that is logged in to both sites. No site gets a key for the other, nothing listens on a port, nothing stays open afterwards.
* A receiver keeps `NAME.partial/` until every array has been read back and hashed; only then does `NAME/` with a manifest appear. An interrupted transfer
  continues where it stopped. `python3 -m vdd info DIR` checks every hash, whatever carried the files.
* Site rules: NERSC suggests scp below about 10 GB and Globus above, on its data transfer nodes ([scp](https://docs.nersc.gov/services/scp/),
  [DTN](https://docs.nersc.gov/systems/dtn/)). ALCF's AI testbed names Globus, scp and rsync; `/projects` is shared by its login and user nodes
  ([data management](https://github.com/argonne-lcf/user-guides/blob/main/docs/ai-testbed/data-management/data-management-overview.md)). The largest state here
  is 4 GB: Globus for whole states, `relay` for small ones and short demonstrations.

`vdd/gptoss.py` maps a state onto the engine's cache PEs: per KV group and layer, a page is 5 PEs in a column (4 cache PEs with 16 of the 64 head dimensions each,
one softmax PE), 45 pages per page row; per cache PE, in f16, every full layer as [K slots][V slots], then every window layer. Two neighbouring cache rows of a page
row and all neighbouring groups go in one copy. `read_state` is the other direction. After a load the driver's own token count restarts at 0, so its guesses see
only text after the load: the output does not change, the speed does.

## 5. Turns of an agent

After an answer only tokens go back to the GPU. It reads them together with the tool result, and `State.delta(since)` is the part the wafer lacks. The mock wafer
(`vdd/mockwafer.py`, `vdd/tiny.py`) proves the bookkeeping over three turns. On the real wafer two things limit this: the present GPT-OSS entry can only write
whole PEs, so a delta saves network time but no load time; and the wafer reads a few hundred new tokens itself in tens of milliseconds. Moving the state is
therefore for the first long prompt and for very long tool results.

## 6. How it was checked before the CS-3

* 39 unit tests (`vdd/tests/`): format, deltas, damage, refusals, transport over loopback and over a process with noise, resumption, relay through three
  processes, the two clocks against a pipeline with injected delays, the tiny hybrid model over three turns, the Hugging Face exporter (4 tests with torch).
* `vdd/tests/test_gptoss.py`: the adapter writes the same words into the same PEs as the engine's own entry (`host/device.py`, `Region.set_position`); a separate
  port of the PE program's position counters reads them back; the engine's bit-exact emulator (`models/gptoss20b/ref/region_engine.py`) decodes from them with the
  same logits; the V1 driver runs against an engine made of the emulator and recorded PE memories.
* `vdd/tests/test_export_hf.py`: the keys a GPU caches and the keys the wafer stores are rotated alike, also at position 130,000.
* `analysis/loopback.py`: a state of GPT-OSS's real size over the real transport on one machine (8,000 tokens: 0.47 to 0.74 s, `data/derived/loopback.json`):
  the protocol itself is not a bottleneck.

## 7. Not done

| | |
|---|---|
| Qwen3.8 | recurrent state, convolution history, FP8 KV cache matching the wafer's quantizer, the draft layer's cache (V4) |
| Later turns on the wafer | a delta load that writes only the new slots (V3) |
| A faster load | exported pointers for the filled slots; a faster conversion |
| Both machines in one room | everything here crossed two sites; the virtual columns are composed |

How to run V1 and V2 yourself: [reproducing.md](reproducing.md) section 3.
