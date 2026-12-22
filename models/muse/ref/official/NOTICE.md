# Files in this directory that were not written here

They are the official definition of the model and its drafter, kept as the yardstick of `ref/` (`tests/official.py` loads them, `tests/check_official.py` and
`tests/check_pool_official.py` compare golden and the pool's twin with them). They are used as they are; `tests/official.py` rewrites their imports and one argument name
in memory so that they run on transformers 5.6.2.

| File | Origin | Licence |
|---|---|---|
| `configuration_muse_glimmer.py`, `modeling_muse_glimmer.py`, `modular_muse_glimmer.py` | Hugging Face transformers, `src/transformers/models/muse_glimmer/` (main branch, version 5.15.0.dev0, copied 2026-12-03; the commit was not recorded) | Apache License 2.0, Copyright 2026 the HuggingFace Team (header of each file) |
| `configuration_muse_glimmer_assistant.py`, `modeling_muse_glimmer_assistant.py`, `modular_muse_glimmer_assistant.py` | the same, `src/transformers/models/muse_glimmer_assistant/` | Apache License 2.0, Copyright 2026 the HuggingFace Team |
| `dflash_candidate_generator.py` | excerpt (the class `DFlashTokenCandidateGenerator`) of `src/transformers/generation/candidate_generator.py`, same version | Apache License 2.0 |
| `dflash_cache_utils.py` | excerpt (the class `DFlashCache`) of `src/transformers/cache_utils.py`, same version | Apache License 2.0 |
| `config.json`, `generation_config.json` | `meta-models/Muse-Glimmer-30B` on Hugging Face, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, unchanged | Apache License 2.0 (the model's licence) |
| `assistant_config.json` | `config.json` of Meta's DFlash drafter, `meta-models/Muse-Glimmer-30B-assistant` on Hugging Face (revision not recorded) | Apache License 2.0 (the model's licence) |
| `bf16_shapes.json` | derived here: names, types and shapes of the tensors of the BF16 checkpoint (`model.safetensors.index.json` and the shards' headers) | |

`LICENSE` beside this file is the text of the Apache License 2.0. The two excerpts carry a one-line header that names their source; nothing else was added or changed.
