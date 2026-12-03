#!/usr/bin/env python3
"""A digest of a plan.json that does not depend on the Python version that wrote it: sha256 of its JSON with sorted keys
and every float rounded to 9 significant digits. Python 3.12 changed float sum() (compensated summation), so the
cycle estimates the generators write into a plan can differ in their last digit between Python versions; everything
else in the plan, and the layout, is the same.

    python3 tools/plan_digest.py debug/ib/wafer/plan.json
"""
import hashlib
import json
import sys


def canon(v):
    if isinstance(v, float):
        return float(f"{v:.9g}")
    if isinstance(v, dict):
        return {k: canon(x) for k, x in v.items()}
    if isinstance(v, list):
        return [canon(x) for x in v]
    return v


def digest(path) -> str:
    with open(path) as f:
        text = json.dumps(canon(json.load(f)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    print(digest(sys.argv[1]))
