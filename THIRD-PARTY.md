# Third-party material

The code of this repository is under its MIT [LICENSE](LICENSE), except the files listed under "Files of others in this repository". Model weights, compiled
programs and the Cerebras SDK are not included.

## Checkpoints the models run

Each model's guide (`models/<model>/docs/running-on-alcf.md`) names the Hugging Face repository and the exact revision. Weights made from a checkpoint (packed,
converted to 4-bit codes, rounded to 8 bits) stay under that checkpoint's licence.

| Model | Checkpoint | Licence (model card) |
|---|---|---|
| GPT-OSS-20B | `openai/gpt-oss-20b` | Apache 2.0 |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B-FP8` | the publisher's licence on the model card |
| Gemma 4 26B-A4B | `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` and its drafter, `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant` | Apache 2.0 ([Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license)) |
| DeepSeek-V2-Lite-Chat | `deepseek-ai/DeepSeek-V2-Lite-Chat` | DeepSeek License Agreement 1.0 ([LICENSE-MODEL](https://github.com/deepseek-ai/DeepSeek-V2/blob/main/LICENSE-MODEL)): commercial use allowed, with use-based restrictions that carry over to anything made from the weights |
| Muse Glimmer 30B | `meta-models/Muse-Glimmer-30B-GGUF` (the 4-bit model and the DFlash drafter), `meta-models/Muse-Glimmer-30B` (tokenizer, chat format) | Apache 2.0 |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | Apache 2.0, with Thinking Machines' acceptable use policy |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | Apache 2.0 |

The split-decoding study also uses `openai/gpt-oss-120b` (Apache 2.0), an EAGLE-3 drafting head for it (NVIDIA's licence) and the vLLM container image (Apache 2.0),
fetched at run time ([disaggregation/docs/reproducing.md](disaggregation/docs/reproducing.md)).

## Files of others in this repository

All are Hugging Face Transformers code or model configuration under the Apache License 2.0, kept unchanged as the yardstick of a model's CPU reference. Each
directory has the licence text and a note of the origin.

| Directory | What | Origin |
|---|---|---|
| `models/qwen38/reference/sources/` | `modeling_qwen3_5.py`, `cache_utils.py`, `activations.py` | Transformers at commit 27166ea0 (URLs and sha256 in `SOURCE.json`) |
| `models/inkling2_mini/ref/official/` | `modeling_inkling2_loop.py` | Transformers main of 2026-12-03 (sha256 in its README). The image encoder came later: `tests/check_vision.py` compares with an installed Transformers of commit `96b513c3e7079de111768b5b3bfec7c424114d5d` (2026-12-18), which is not in this repository |
| `models/muse/ref/official/` | the model's and the drafter's configuration, modelling and modular files; two excerpts of the DFlash candidate generator and cache; `config.json`, `generation_config.json`, `assistant_config.json` | Transformers 5.15.0.dev0 and the model repositories (`NOTICE.md`) |

## Data in the records

* The long test prompts in the models' `evidence/` are built from Python's documentation and standard-library sources (PSF License), stored as token ids; some records
  quote short passages of them. Inkling 2 Mini's long prompts (`models/inkling2_mini/tests/long`) are source files of this project's own engines.
* `models/inkling2_mini/evidence/images/` holds the wafer's own answers to 200 questions of [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) (arXiv 2403.20330) as token ids, with the questions' index in that dataset, not the questions, their solutions or the images; `tests/bench_images.py` builds
  the questions from the dataset itself. The images of the service's tests are drawn by the tests.
* `disaggregation/sim/loads*/` are sampled from public agent traces: TraceLab and GitHub Copilot (CC BY 4.0) and Mooncake's ToolAgent trace (Apache 2.0); the
  attribution is in [disaggregation/docs/sizing.md](disaggregation/docs/sizing.md). The traces themselves are fetched by `disaggregation/data/get_traces.sh`.
* `disaggregation/data/gpu/b1-answers-001.json.gz` holds GPT-OSS-120B's answers to SPEED-Bench questions, with the questions' ids, categories and source URLs, not their text.
