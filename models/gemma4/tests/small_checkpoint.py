"""A checkpoint directory with the tensors that are not quantized, a few MB: with the 4-bit form (tools/convert.py) all that ref/model.py reads, to run the gate on a machine without the 49 GB.

    python models/gemma4/tests/small_checkpoint.py MODEL OUT
"""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.ref.checkpoint import Checkpoint, P                 # noqa: E402

ck, out = Checkpoint(sys.argv[1]), Path(sys.argv[2])
big = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens")
hdr, data, at = {}, [], 0
for n in sorted(ck.map):
    if not n.startswith(P) or any(b in n for b in big): continue
    r = ck.raw(n[len(P):]); b = r.tobytes()
    hdr[n] = dict(dtype="BF16", shape=list(r.shape), data_offsets=[at, at + len(b)]); at += len(b); data.append(b)
h = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)
out.mkdir(parents=True, exist_ok=True)
(out / "small.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"".join(data))
(out / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={n: "small.safetensors" for n in hdr})) + "\n")
print(len(hdr), "tensors,", at, "bytes")
