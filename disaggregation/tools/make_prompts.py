#!/usr/bin/env python3
"""The prompt files of the GPT-OSS-20B measurements, taken from the released engine's own record.  Standard library only.

    python3 tools/make_prompts.py --out prompts                                   # chat_lisbon, long_8000, long_32000, long_130000
    python3 tools/make_prompts.py --out prompts --gate-tokens tokens-gpu.json     # and the GPU's own answers of run g6-export-80-001, for gpu/gate_gpu.py

OUT/NAME.json = {"source", "prompt": token ids, "generated": the wafer's answer in run wafer-hw-005}.  The self transfer (vdd/self_transfer.py) compares
its answers with "generated"; gpu/prefill_export.py reads the same prompts; the vLLM and scan benchmarks use long_130000.json as text.
These are the token ids the measurements used, one for one.  models/gptoss20b/tests/make_long.py writes long prompts of the same kind, but from the
Python standard library of the machine it runs on, so its tokens can differ from these."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]                                  # disaggregation/
RECORD = HERE.parent / "models/gptoss20b/evidence/wafer-hw-005/tokens.json"
NAMES = ("chat_lisbon", "long_8000", "long_32000", "long_130000")
GPU_RUN = "g6-export-80-001"                                                # the A100 that read the prompts and exported the states for V2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--names", nargs="+", default=list(NAMES))
    p.add_argument("--gate-tokens", help="also write {gpu_NAME: {prompt, generated}} with the GPU's own answers, the input of gpu/gate_gpu.py")
    a = p.parse_args()
    rec = json.loads(RECORD.read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for n in a.names:
        r = rec[n]
        (out / f"{n}.json").write_text(json.dumps(dict(source=str(RECORD.relative_to(HERE.parent)), prompt=r["prompt"], generated=r["generated"])))
        print(f"{out / n}.json: {len(r['prompt'])} prompt tokens, {len(r['generated'])} generated")
    if a.gate_tokens:
        g = {}
        for n in a.names:
            f = HERE / f"data/gpu/{GPU_RUN}_{n}.json"
            if f.exists():
                g[f"gpu_{n}"] = dict(prompt=rec[n]["prompt"], generated=json.loads(f.read_text())["generated"])
        Path(a.gate_tokens).write_text(json.dumps(g))
        print(f"{a.gate_tokens}: {', '.join(g)}")


if __name__ == "__main__":
    main()
