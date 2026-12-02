#!/usr/bin/env python3
"""The embedding plan's input from the checkpoint: per 16-column slice of the embedding table, the number of rows that
stay raw (the 12-bit record cannot hold them; host/embed_pack12.raw_mask). tools/embed_parts.py --raws reads it; the
release's copy is tools/data/embed-raws.json (Qwen3.8-27B-FP8: 320 slices), and this tool reproduces it byte for byte
from the checkpoint (about a minute, numpy).

    python3 tools/embed_raws.py --model MODEL_DIR [--out tools/data/embed-raws.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host import embed_pack12 as P  # noqa: E402
from host.checkpoint import Checkpoint  # noqa: E402

EMBED = "model.language_model.embed_tokens.weight"


def raws(model) -> list:
    T = np.asarray(Checkpoint(model).tensor(EMBED))
    return [int(P.raw_mask(T[:, 16 * s:16 * s + 16]).sum()) for s in range(T.shape[1] // 16)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the checkpoint directory (safetensors)")
    ap.add_argument("--out", help="write the list here (default: print it)")
    a = ap.parse_args()
    text = json.dumps(raws(a.model))
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
