#!/usr/bin/env python3
"""Compile the generated program on the Cerebras cluster, from this checkout (SdkCompiler: a cluster job, no CS-3).
Run it on the ALCF user node with the Python of your Cerebras SDK 2.10 client environment, after tools/build_rc3.sh:

    nohup $SDK_PYTHON tools/compile.py > compile.log 2>&1 &      # about 1.5 hours; compile.log ends with ARTIFACT

The checkout is the compile's source directory (the layout reaches csl/ by relative paths). The compiled program,
cs_<hash>.tar.gz, is written into the checkout, and artifact.json beside it records its path, the layout, the flags
and the compile key (tools/compile_key.py; the release's is 3e9bf3e12a6464cc3d63a6d087d84ed1). tools/make_release.py
takes the artifact as --artifact.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import compile_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", nargs="?", default="debug/ib/wafer/layout.csl",
                    help="the layout, relative to the checkout [the release program's]")
    ap.add_argument("--flags", default=compile_key.FLAGS, help="the cslc flags [the release's]")
    ap.add_argument("--mem", type=int, default=48, help="the compile job's memory request in GB [48]")
    ap.add_argument("--cpu", type=int, default=4000, help="the compile job's CPU request in millicores [4000]")
    a = ap.parse_args()
    if not (ROOT / a.layout).is_file():
        raise SystemExit(f"{a.layout}: not found; run tools/build_rc3.sh first")
    from cerebras.sdk.client import SdkCompiler      # the SDK 2.10 client environment
    key = compile_key.key_of(a.layout, a.flags)
    print(f"compile key {key}; compiling {a.layout} on the cluster", flush=True)
    with SdkCompiler(disable_version_check=True, resource_cpu=a.cpu, resource_mem=a.mem << 30) as c:
        art = c.compile(str(ROOT), a.layout, a.flags + " -o out", str(ROOT))
    (ROOT / "artifact.json").write_text(json.dumps(dict(artifact=str(art), layout=a.layout, flags=a.flags,
                                                        key=key)) + "\n")
    print("ARTIFACT", art, flush=True)


if __name__ == "__main__":
    main()
