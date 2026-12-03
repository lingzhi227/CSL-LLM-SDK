# CPU reference: where it comes from

The checkpoint is `Qwen/Qwen3.8-27B-FP8` at revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`. Its configuration names
`Qwen3_5ForConditionalGeneration`; that is the upstream name of the implementation the Qwen3.8 checkpoint uses.

* `sources/`: unchanged files of Hugging Face Transformers, commit `27166ea03f12c940f23176a904ab1d2ff1a3dcbb`, under the bundled Apache-2.0
  [license](sources/LICENSE). URLs and hashes: `sources/SOURCE.json`.
* `full/pinned.py` takes the original model classes out of those files, checked by their hashes.
* `full/checkpoint.py` loads the original FP8 checkpoint with its group-128 W8A8 arithmetic.
* `tensors.json`: names, shapes and file offsets of the checkpoint's tensors.

Used by `tests/long_oracle.py` (the gate) and `host/ref_device.py`. Nothing here runs on the wafer, and no value computed here enters a run on the wafer.
