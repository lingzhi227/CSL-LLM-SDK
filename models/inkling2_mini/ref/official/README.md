`modeling_inkling2_loop.py` is Hugging Face Transformers' code for Inkling 2 Mini, unchanged: `src/transformers/models/inkling2_loop/modeling_inkling2_loop.py` of the main
branch as of 2026-12-03 (sha256 `ce9e8398b96e2fd0a4afb4eab5dd182dc4eda810f9e849a3ba7fb3cc29fd387d`). Copyright 2026 the HuggingFace Team, Apache License 2.0: the notice is in the file's head, the licence in `LICENSE`
(Transformers' own copy).

`shim.py` (ours) loads its text model without an installed Transformers, so that `tests/check_official.py` can compare `ref/model.py` with it.
