"""Prompts of the golden model's transcripts (ref/make_transcripts.py) as the input of tests/run_wafer.py.   python models/muse/tests/make_prompts.py OUT.json TRANSCRIPTS.npz .. [--new 256]"""
import json
import sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]
new = int(a[a.index("--new") + 1]) if "--new" in a else 256
files = [f for f in a[1:] if f.endswith(".npz")]
out = []
for f in files:
    d = np.load(f)
    out.append(dict(name=Path(f).stem, tokens=d["prompt"].astype(int).tolist(), new=min(new, len(d["generated"])), stop=[200001, 200008], golden=d["generated"].astype(int).tolist()))
Path(a[0]).write_text(json.dumps(out))
print([(j["name"], len(j["tokens"]), j["new"]) for j in out])
