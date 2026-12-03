#!/usr/bin/env python3
"""Compile a model's generated program on the Cerebras cluster, from this checkout (SdkCompiler: a cluster job, no CS-3).
Run it on the ALCF user node with the Python of your Cerebras SDK 2.10 client environment, after the model's build command (models/*/program.json):

    nohup $SDK_PYTHON framework/tools/compile.py models/gptoss20b > compile.log 2>&1 &      # compile.log ends with ARTIFACT

The checkout is the compile's source directory. The compiled program, cs_<hash>.tar.gz, and artifact.json (its path, the layout, the flags and the compile
key) are written into artifacts/<model>/.
"""
import argparse
import json
from pathlib import Path

import compile_key

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the model's directory, e.g. models/gptoss20b")
    ap.add_argument("--mem", type=int, help="the compile job's memory request in GB [the model's]")
    ap.add_argument("--cpu", type=int, default=4000, help="the compile job's CPU request in millicores [4000]")
    a = ap.parse_args()
    p = compile_key.program(a.model)
    if not (ROOT / p["layout"]).is_file():
        raise SystemExit(f"{p['layout']} not found; first run: {p['build']}")
    from cerebras.sdk.client import SdkCompiler      # the SDK 2.10 client environment
    key = compile_key.key_of(p["layout"], p["flags"])
    out = ROOT / "artifacts" / Path(a.model).name
    out.mkdir(parents=True, exist_ok=True)
    print(f"compile key {key}{' (as recorded)' if key == p['key'] else ' (the recorded one is ' + p['key'] + ')'}; compiling {p['layout']}", flush=True)
    with SdkCompiler(disable_version_check=True, resource_cpu=a.cpu, resource_mem=(a.mem or p["compile_mem_gb"]) << 30) as c:
        art = c.compile(str(ROOT), p["layout"], p["flags"] + " -o out", str(out))
    (out / "artifact.json").write_text(json.dumps(dict(artifact=str(art), layout=p["layout"], flags=p["flags"], key=key)) + "\n")
    print("ARTIFACT", art, flush=True)


if __name__ == "__main__":
    main()
