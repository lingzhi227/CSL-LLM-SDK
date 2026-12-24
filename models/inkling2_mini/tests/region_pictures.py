#!/usr/bin/env python3
"""Pictures with the exact encoder's vectors (NAME, NAME.npy) as files for tests/run_region.py, which has no Pillow:   python -m models.inkling2_mini.tests.region_pictures DIR OUT NAME,.."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.images import read, tiles                     # noqa: E402

if len(sys.argv) < 4: sys.exit(__doc__)
d, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for n in sys.argv[3].split(","):
    p = read((d / n).read_bytes())
    y, shape = tiles(p, 0, np.uint8)
    np.savez(out / f"{n}.npz", tiles=y, shape=shape, size=(p.height, p.width), exact=np.load(d / f"{n}.npy"))
    print(n, p.size, shape, len(y), "tokens")
