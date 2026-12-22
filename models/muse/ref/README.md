# The CPU reference

golden = the weights of `KQuant-Dynamic-Q4_K_XL.gguf`, dequantised by ggml's formulas, with the official formulas, every intermediate f32. Needs numpy and gcc (AVX-512); torch only for the checks against the official code.

| file | what |
|---|---|
| `gguf.py`, `qkern.c` | the GGUF by memory map: f32 values, raw integers (`codes`), products with the codes in place |
| `model.py` | the target: teacher forcing and incremental, several sequences per call, features for the drafter |
| `dflash.py` | the drafter: context K and V once per token, blocks of any length, missing newest features, f16 |
| `checkpoint.py` | the BF16 checkpoint as f32, for comparisons |
| `official/` | the official code of the model and the drafter, Apache 2.0 (`official/NOTICE.md`) |
| `make_transcripts.py` | eight prompts with the official chat template, their greedy continuations with the five best logits, the features |
| `../experiments/A1-acceptance` | how many drafts are accepted |

## How to run

`GGUF=.../gguf/KQuant-Dynamic-Q4_K_XL.gguf`; from the repository root; threads: `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=n OMP_WAIT_POLICY=passive`.

    python -m models.muse.ref.gguf $GGUF                                                     # header and tensors
    python -m models.muse.tests.check_gguf $GGUF BF16_DIR                                    # error of every tensor against the BF16 checkpoint
    python -m models.muse.tests.check_official --bf16 BF16_DIR --layers 4                    # against the official code (torch, transformers 5.6.2)
    python -m models.muse.ref.make_transcripts prompts BF16_DIR prompts.json                 # (transformers, tokenizers, jinja2)
    python -m models.muse.ref.make_transcripts run $GGUF prompts.json OUT --only chat,code --new 512
    python -m models.muse.tests.check_golden $GGUF OUT --only chat                           # teacher forcing against the incremental run, and the BF16 checkpoint's opinion (--bf16)
    python models/muse/tests/gate.py OUT.json --gguf $GGUF --prompts P.json --out gate.json  # the token gate: golden reads the wafer's tokens (OUT.json: tests/run_wafer.py); test: tests/test_gate.py

## Facts about the files that matter for packing

* **Axis order.** A matrix is [outputs, inputs], rows contiguous. A super-block is 256 consecutive inputs of one output, a block (one `ls`, `lm`) 32 consecutive inputs, for Q6_K 16. GGUF prints the dimensions the
  other way round: `ffn_up.weight (6656, 19968)` is 19,968 outputs of 6,656 inputs. Embedding and head are [tokens, 6656].
* **attn_q and attn_k of the target are interleaved per head**: row 2 i of a head in the GGUF is row i of the official matrix, row 2 i + 1 is row i + 64, so a rope pair is (2 i, 2 i + 1). Also in the global layers,
  where nothing is rotated (there it only matters that q and k agree). attn_v, attn_gate, attn_output are in the official order. `rope_pairs` gives the map, `GGUFWeights.product` returns the official order.
* **The drafter's attn_q and attn_k are not interleaved**: official order, pairs (i, i + 64), and so are its 128-entry q and k norms.
* **Norms.** The target's four norms per layer are stored as 1 + w (the converter added the one), in f32, exactly: multiply by them. `output_norm` is the plain w of the final norm, which is not centred.
  `attn_q_norm` is 3.87 (f32 0x4077AE14) in all 128 entries of all layers, `attn_k_norm` is 1. In the drafter both are learned vectors of 128.
* **Scales.** d is f16 per 256 inputs, ls has 6 bits (Q6_K: 8 bits with sign). d ls is exact in f32 (17 to 19 bits) but not in f16.
* `output_multiplier` of the GGUF is the f32 of the config's number; the soft cap 20 tanh(x / 20) is monotone.

## What was checked

* **Files**: sha256 of the two GGUFs and the two BF16 shards on both machines that held them, as published (`docs/running-on-alcf.md` lists those of the GGUFs).
* **Dequantisation**: the C kernel's f32 values equal the numpy formula on the raw integers, bit for bit, for the first 1,024 rows of every quantised tensor of the target.
* **GGUF against BF16** (`tests/check_gguf.py`, every row of every tensor that has an original; attn_q_norm and attn_k_norm have none): relative RMS error per tensor class and format. Q4_K costs 7 to 8 %, Q5_K 3.7 %, Q6_K 2.1 %, the same everywhere, so every tensor is
  the one its name says and in the order assumed. Without undoing the interleaving, attn_q and attn_k are 1.39 to 1.41 away. The drafter's BF16 original was not downloaded: its order is
  known from the drafts themselves (12.5 to 15 matching tokens in a row against 0.1 to 0.4 with the rows taken as interleaved, on the first 50 tokens of three texts, where the model mostly repeats the request).

| tensor | format | tensors | relative rms error: mean | min | max | worst row |
|---|---|---|---|---|---|---|
| attn_gate | Q4_K | 6 | 0.0738 | 0.0734 | 0.0742 | 0.0960 |
| attn_gate | Q5_K | 20 | 0.0373 | 0.0369 | 0.0379 | 0.0445 |
| attn_gate | Q6_K | 26 | 0.0211 | 0.0207 | 0.0216 | 0.0310 |
| attn_k | Q6_K | 52 | 0.0224 | 0.0211 | 0.0258 | 0.1041 |
| attn_output | Q4_K | 6 | 0.0776 | 0.0743 | 0.0815 | 0.1112 |
| attn_output | Q5_K | 18 | 0.0388 | 0.0373 | 0.0412 | 0.0680 |
| attn_output | Q6_K | 28 | 0.0224 | 0.0213 | 0.0244 | 0.0684 |
| attn_q | Q4_K | 8 | 0.0742 | 0.0737 | 0.0746 | 0.0881 |
| attn_q | Q5_K | 16 | 0.0376 | 0.0370 | 0.0381 | 0.0499 |
| attn_q | Q6_K | 28 | 0.0214 | 0.0210 | 0.0218 | 0.0317 |
| attn_v | Q6_K | 52 | 0.0225 | 0.0214 | 0.0273 | 0.0409 |
| ffn_down | Q4_K | 11 | 0.0746 | 0.0733 | 0.0765 | 0.0973 |
| ffn_down | Q5_K | 19 | 0.0373 | 0.0367 | 0.0377 | 0.0481 |
| ffn_down | Q6_K | 22 | 0.0213 | 0.0209 | 0.0221 | 0.0445 |
| ffn_gate | Q4_K | 14 | 0.0721 | 0.0713 | 0.0740 | 0.1060 |
| ffn_gate | Q5_K | 26 | 0.0365 | 0.0362 | 0.0373 | 0.0531 |
| ffn_gate | Q6_K | 12 | 0.0207 | 0.0205 | 0.0211 | 0.0424 |
| ffn_up | Q4_K | 5 | 0.0725 | 0.0716 | 0.0738 | 0.1004 |
| ffn_up | Q5_K | 30 | 0.0366 | 0.0362 | 0.0372 | 0.0553 |
| ffn_up | Q6_K | 17 | 0.0209 | 0.0205 | 0.0213 | 0.0423 |
| output | Q5_K | 1 | 0.0368 | 0.0368 | 0.0368 | 0.0451 |
| token_embd | Q4_K | 1 | 0.0720 | 0.0720 | 0.0720 | 0.1075 |

* **Norms**: largest difference between the stored vectors and 1 + w (four norms of all layers), and between `output_norm` and w: 0.
* **Formulas against the official code** (`tests/check_official.py`, torch 2.15 and transformers 5.6.2, official files unchanged apart from imports and the name of the cache argument), largest difference
  relative to the largest value: random target (hidden 64, 8 layers, window 8, 60 tokens) 6e-6 for every layer's hidden state and the logits, 1e-5 in chunks of 17 and token by token with two sequences at once; random
  drafter (window 16, blocks of 4, 8, 16, contexts of 3 to 44) 1e-6; the first 4 layers of the BF16 checkpoint as f32 on 48 random tokens 7e-7. The rope frequencies are torch's, bit for bit.
* **The gate on golden's own transcripts** (six texts, 512 tokens each, made token by token): 3,072 of 3,072 tokens equal, 0 near ties, 0 failures. So reading a text in chunks gives the choices of the incremental run.
  Tampered tokens are found with their rank and gap, near ties are counted as such, an empty run does not pass (`tests/test_gate.py`). Not tried yet: a prompt of 8,000 tokens and `--states`.
* **Not checked**: the official cache of the drafter in its later version (the excerpt does not contain it): here the context is the 2,048 positions before a block's position, inclusive, as the mask of 5.6.2 says.
  Images. Any comparison with llama.cpp itself.
