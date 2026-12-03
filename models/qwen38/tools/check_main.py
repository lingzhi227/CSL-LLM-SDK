#!/usr/bin/env python3
"""Build check of the release's programs: every generator must still produce its plan and layout, and every
run-time queue rebind or route change in a layout must have its declared protocol (tools/protocol_check.py,
gen/protocols.py), so a change to gen/ or csl/ cannot silently break another part of the build. Generators only, no
cslc: a few minutes.

    python3 tools/check_main.py [--out debug/check-main] [--keep] [--link]

Prints one line per program and exits non-zero if any fails. --link also links every generated layout with
framework/tools/mini_link.py (one PE per program class, cslc on this machine; minutes per program) and fails a program
whose fullest variant has less than 512 B of stack: a link failure found in minutes, not at the end of a
full-wafer compile of about two hours.

The whole wafer needs the embedding plan (~20 min): tools/build_rc3.sh regenerates the release program at its
recorded paths and checks it byte for byte and its compile key; tools/ci_integrated.py generates it and checks its
links, routes, protocols, lanes and memory budget (~45 min).
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT.parents[1]                      # the repository
KINDS = "gmgmgmam" * 4      # 16 layers per region: 3 x (GDN mixer, MLP) then (attention mixer, MLP), 4 times


def programs(out: Path):
    """(name, argv): the release's region (tools/build_rc3.sh's flags), the vocabulary head and the MTP region."""
    return [
        ("region (production)", ["gen/mlp.py", "--W", "320", "--H", "544", "--gdn", KINDS, "--centre",
                                 "--attn-NR", "136", "--mcfree", "--embed-cells", "603", "--embed-idle", "10616",
                                 "--pos-tag", "--embed-rt", "--mtp-k", "3", "--loop-tag", "--cell-share-tiles",
                                 "--cell-lean-load", "--head-q-share", "--dsr-diet", "--attn-band-diet", "--attn-pipe",
                                 "--out", str(out / "region")]),
        ("vocabulary head (production)", ["gen/lmhead.py", "--prod", "--out", str(out / "head")]),
        ("MTP region (production)", ["gen/mtp.py", "--NR", "208", "--loop", "--wafer", "--kv-window",
                                     "--out", str(out / "mtp")]),
    ]


def run(argv):
    t = time.monotonic()
    r = subprocess.run([sys.executable] + argv, cwd=ROOT, capture_output=True, text=True)
    last = ((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:160]
    return r.returncode == 0, time.monotonic() - t, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="debug/check-main")
    ap.add_argument("--keep", action="store_true", help="keep the generated programs")
    ap.add_argument("--link", action="store_true", help="link every layout (framework/tools/mini_link.py, >= 512 B of stack)")
    a = ap.parse_args()
    out = ROOT / a.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    failed = 0
    for name, argv in programs(out):
        ok, s, last = run(argv)
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:30s} {s:6.1f} s" + ("" if ok else f"  {last}"), flush=True)
        layout = Path(argv[argv.index("--out") + 1]) / "layout.csl"
        if not ok:
            continue
        ok, s, last = run(["tools/protocol_check.py", str(layout)])
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'}   protocols {s:6.1f} s" + ("" if ok else f"  {last}"), flush=True)
        if a.link:
            ok, s, last = run([str(SDK / "framework/tools/mini_link.py"), str(layout.resolve()), "--min-stack", "512"])
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'}   link {s:6.1f} s  {last}", flush=True)
    if not a.keep:
        shutil.rmtree(out, ignore_errors=True)
    print("all programs build" if not failed else f"{failed} check(s) fail")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
