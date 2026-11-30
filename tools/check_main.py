#!/usr/bin/env python3
"""Build check of the release's programs: every generator must still produce its plan and layout, so a
change to gen/ or csl/ cannot silently break another part of the build. Generators only, no cslc: about a
minute.

    python3 tools/check_main.py [--out debug/check-main] [--keep] [--link]

Prints one line per program and exits non-zero if any fails. --link also links every generated layout with
tools/mini_link.py (one PE per program class, cslc on this machine; minutes per program) and fails a program
whose fullest variant has less than 512 B of stack: a link failure found in minutes, not at the end of a
full-wafer compile of two hours or more.

tools/build_rc2.sh regenerates the release program itself at its recorded paths and checks it byte for byte.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = "gmgmgmam" * 4      # 16 layers per region: 3 x (GDN mixer, MLP) then (attention mixer, MLP), 4 times


def programs(out: Path):
    """(name, argv) in dependency order; later entries use earlier outputs. Together they are the release
    program: the production region (paged FP8 KV, memcpy-free cells, the position tag), the vocabulary head,
    the embedding table and the 2 x 2 wafer of regions that closes the token loop."""
    r, h, e = out / "region", out / "head", out / "embed"
    return [
        ("region (production)", ["gen/mlp.py", "--W", "320", "--H", "544", "--gdn", KINDS, "--centre",
                                 "--attn-NR", "136", "--mcfree", "--pos-tag", "--out", str(r)]),
        ("vocabulary head (production)", ["gen/lmhead.py", "--prod", "--reserve", "0", "--out", str(h)]),
        ("embedding table (production strip)", ["gen/embed.py", "--prod", "--body", "--out", str(e)]),
        ("wafer: 4 regions + head + embedding", ["gen/wafer.py", "--region", str(r), "--cols", "2", "--rows", "2",
                                                 "--handoff", "--lanes", "3", "--head", str(h), "--embed", str(e),
                                                 "--out", str(out / "wafer")]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="debug/check-main")
    ap.add_argument("--keep", action="store_true", help="keep the generated programs")
    ap.add_argument("--link", action="store_true", help="link every layout (tools/mini_link.py, >= 512 B of stack)")
    a = ap.parse_args()
    out = ROOT / a.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    failed = 0
    for name, argv in programs(out):
        t = time.monotonic()
        r = subprocess.run([sys.executable] + argv, cwd=ROOT, capture_output=True, text=True)
        ok = r.returncode == 0
        failed += not ok
        last = (r.stderr.strip().splitlines() or [""])[-1][:160]
        print(f"{'ok  ' if ok else 'FAIL'} {name:36s} {time.monotonic() - t:6.1f} s" + ("" if ok else f"  {last}"),
              flush=True)
        layout = Path(argv[argv.index("--out") + 1]) / "layout.csl"
        if ok and a.link and layout.exists():
            t = time.monotonic()
            r = subprocess.run([sys.executable, "tools/mini_link.py", str(layout), "--min-stack", "512"], cwd=ROOT,
                               capture_output=True, text=True)
            failed += r.returncode != 0
            last = ((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:160]
            print(f"{'ok  ' if r.returncode == 0 else 'FAIL'}   link {time.monotonic() - t:6.1f} s  {last}", flush=True)
    if not a.keep:
        shutil.rmtree(out, ignore_errors=True)
    print("all programs build" if not failed else f"{failed} program(s) fail to build")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
