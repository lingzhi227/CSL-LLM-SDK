#!/usr/bin/env python3
"""The compile key of a layout, exactly as tools/alcf_job.py computes it for its artifact cache (KEY_FN): the SDK
name, the layout's path (relative to the repository root), the compile flags and every .csl file the layout reaches
(@set_tile_code / @import_module, recursively). A tree whose key matches compiles to the same artifact.

    python3 tools/compile_key.py debug/ib/wafer/layout.csl [--flags "..."] [--files]

--flags: the cslc flags (default: the release's, as tools/alcf_job.py submit passes them). --files: also list the
.csl files the key covers.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import alcf_job  # noqa: E402

FLAGS = ("--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --memcpy --channels=1 "
         "--params=MEMCPYH2D_DATA_1_ID:10")


def key_of(layout, flags=FLAGS):
    """The key of `layout` (relative to the repository root) under `flags`."""
    ns: dict = {}
    exec(alcf_job.KEY_FN, ns)
    return ns["key"](str(ROOT), layout, flags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", help="the layout's path relative to the repository root")
    ap.add_argument("--flags", default=FLAGS, help="the cslc flags [the release's]")
    ap.add_argument("--files", action="store_true", help="list the .csl files the key covers")
    a = ap.parse_args()
    ns: dict = {}
    exec(alcf_job.KEY_FN, ns)
    if a.files:
        for f in ns["closure"](str(ROOT), a.layout) or []:
            print(f, file=sys.stderr)
    print(key_of(a.layout, a.flags))


if __name__ == "__main__":
    main()
