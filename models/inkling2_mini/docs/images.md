# Images

How the engine answers questions about images, why it was built this way, and what the other engines of this repository need to take it over. The encoder on the wafer has its own page: [encoder.md](encoder.md). Scores, gate and times: [results](results.md#images).

## The idea: an image's vectors are words that the vocabulary does not have

A multimodal model of this kind puts an image into the language model in one place only: at the image's positions the encoder's vectors stand where the embedding of a token would be. So the language model needs nothing but a table that can be written while it runs.

* The PEs that hold the embedding table have room left. Every row of the strip gets a few **slots**: rows of the table without a word. Here 32 slots in each of 1,169 rows (`NI` in `gen/vocab.py`), 37,408 in all.
* A slot has an id behind the vocabulary's. The driver, the lookup of guesses, the entry line, all regions: nobody else has to know about images. The head never proposes a slot.
* The host writes vectors into free slots just before the prompt that uses them goes in. When the prompt has been read the slots are free again: the conversation's memory of the image is in the keys and values, as for words.

So the wafer has no state per image, only per conversation.

**Ids on the host** (`framework/serve/images.py`): token i of image n = 0, 1, ... is `(n + 1) * 2^20 + i`, far above every vocabulary. A conversation is a list of ids as before; the same image has the same ids, so a follow-up question finds the
image's positions in the conversation that the wafer holds, and does not read it again. `engine.Engine(..., vector=f)`: f(id) gives a vector when it is needed; the engine puts it into a slot and feeds the slot's id.

**A copy to the wafer returns before its data has landed**, and a turn is started by another PE, the driver. Without a wait a prompt can be read before all vectors of its images are there. `Strip.put_vectors` therefore reads one word back from every PE it wrote to.
Tried on the CS-3 in one program (`tests/run_model.py --unwaited 3`): of 48 answers about large images 27 changed without the wait, and none of 400 with it. The simulator does not show the fault: there a copy ends before the next command.

## Where the encoder runs

| Place | 400 x 400 pixels, 100 tokens | 1,024 x 1,024, 676 tokens | |
|---|---|---|---|
| CPU of an ALCF user node, 8 threads, f32 | 0.6 s | 5.0–5.3 s | measured; at a busier time 1.6–1.8 s and 8.3–12.1 s |
| the same in BF16 | 0.4–0.5 s | 3.1–3.3 s | measured |
| one A100, BF16 (as the checkpoint is published) | 13 ms | 25 ms (2,704 tokens: 145) | measured, with both ways between its host and the GPU (`tests/time_encoder.py`) |
| one A100, f32 | 29 ms | 140 ms (2,704 tokens: 900) | measured |
| wafer, a region of 49 x 534 PEs beside the language model | 18 ms | 152 ms (714 tokens) | measured on the CS-3 in the whole model |
| wafer, as a program of its own | 7 s and more | 7 s and more | estimated: 636 MB of weights at 87 MB/s, for every image |

**It runs on the wafer, beside the language model.** The room was there (53 x 586 PEs, the largest free rectangle of the text-only program), the whole model stays on one CS-3 without a second machine, and the encoder is 20 to 37 times faster than the CPU (against BF16 and f32).
It is not the fastest place. An A100 in BF16 needs a sixth of the wafer's time for a large image (in f32 about the same); with such a GPU in the machine that feeds the CS-3 the first token after an image of 432 to 714 tokens would come about 140 ms earlier (estimated).
The price would be a second kind of machine, and vectors further from the exact ones (BF16 1.4e-2 and 4.0e-2 on two images, the wafer's 9.0e-4 and 2.3e-3). The language side would not change: the vectors come from the host in both cases.

The encoder on the CPU (`serve/encoder.py`, exact f32) stays for images of more than 963 tokens and as the reference.

## The service

OpenAI's format: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` parts in a user's message, any number per message and conversation. Only `data:` URLs: the service never fetches anything. Errors are 400 with a sentence that says what is
wrong (not base64, not an image, too many tokens), 503 when the encoder is not there. The answer's `timings` say how many images and tokens, the seconds in the encoder and until the first token.

Preparing an image is the model's own: Inkling does **not** resize. It pads to whole tiles of 40 x 40 pixels (`images.tiles`, compared with the official processor in `tests/check_vision.py`).

## What another engine needs

| | Inkling 2 Mini | Muse Glimmer 30B | Gemma 4 26B | Qwen3.8-27B | Qwen4-35B |
|---|---|---|---|---|---|
| encoder's weights | 0.32 B | 1.92 B | 0.57 B | 0.46 B | 0.45 B |
| layers / width / MLP / heads | 23 / 1,024 / 4,096 / 16 | 50 / 1,536 / 8,960 / 16 | 27 / 1,152 / 4,304 gated / 16 | 27 / 1,152 / 4,304 / 16 | 27 / 1,152 / 4,304 / 16 |
| one token is | 40 x 40 pixels | 28 x 28 | 48 x 48, at most 280 tokens | 32 x 32 | 32 x 32 |
| attention in the encoder | all patches of an image | windows, every fourth layer all | all | all | all |
| enters the language model | embedding | embedding | embedding | embedding | embedding (and the n-gram table sees the ids) |
| positions in the language model | 1, 2, 3 ... | 1, 2, 3 ... | 1, 2, 3 ... | three-part (time, row, column) | three-part |
| mask of the language model | causal | causal | an image's tokens see each other both ways in the window layers | causal | causal |

Inkling 2 Mini came first: the smallest encoder, the largest tokens (so the fewest per image), and a language model that treats an image's positions like any others. None of the others is built. For each:

1. **Slots.** Free memory in the PEs that hold the embedding table: 2 bytes per hidden value of the PE and slot. Here 32 slots of 48 values, 3 KB. `gen/vocab.py` (`NI`), `csl/table.csl` (a second small table behind the first) and `host/engine.py` (`put_vectors`, ids to slots) are the pattern; the twin is `ref/vocab_engine.py`.
2. **Ids per image**, the store of images, the encoder as a process: `framework/serve/images.py` as it is. The model's own `images.py` (30 lines) prepares an image: size of a tile, resizing if the model does it.
3. **The chat template's** image tokens around the ids: `serve/chat.py`.
4. **The encoder.** On the CPU first (a process, `serve/encoder.py`): all tests of the language side work with it. On the wafer: a `Shape` for `vit/`. Missing there: gated MLPs and 3 x 3 pooling (Gemma), windows (Muse).
5. The rest differs by model:
   * **Muse Glimmer 30B**: nothing in the language model. The encoder is six times Inkling's; it does not fit into the free part of its wafer in this form (estimated from the weights alone: 3.8 GB).
   * **Gemma 4 26B**: an image's tokens see each other both ways in the window layers. A wave would have to hold a whole image (up to 280 tokens), or the keys and values of all its tokens must be there before the first one looks. This is the only model that needs a new mechanism on the wafer.
   * **Qwen3.8 and Qwen4**: positions with three parts. The rotary angles come from (time, row, column) instead of one index, so the position that a token carries and the one that turns its keys are no longer the same number; after an image the next word's position is not the next index. Host: three numbers per token
     (the model's `get_rope_index`). Wafer: the angles for three sections of each head.

## Tests

| | |
|---|---|
| `tests/check_official.py`, `check_vision.py` | the reference with images against the official code: the language model, the encoder image by image, and the preparation |
| `tests/test_vocab.py`, `test_loop.py` | slots in the simulator, bit for bit |
| `tests/check_chat.py`, `check_service.py` | the template with images; the service with and without an encoder |
| `tests/check_region.py`, `check_scores.py`, `vit/tests` | the encoder on the wafer: twin against exact, the range of its scores, device against twin |
| `tests/test_closed.py` on a small wafer with `--encoder` | images while the token loop runs |
| `tests/run_region.py` | the encoder's region alone on a CS-3 |
| `tests/run_model.py --images`, `gate.py --images`, `report.py` | the whole model on the CS-3 with images; the token gate; the parts of the time to the first token |
| `tests/bench_images.py`, `answer.py` | 200 questions of MMStar: make, encode, score; the exact model's own answers to them, for its score |
| `tests/encoder_share.py`, `time_encoder.py` | how much of the distance from the reference comes from the wafer's encoder; time of the reference encoder on a CPU or GPU |

## Video

Not supported. The checkpoint has a configuration for images and none for video. Single frames can be sent as images; nobody has measured how good the answers are.
