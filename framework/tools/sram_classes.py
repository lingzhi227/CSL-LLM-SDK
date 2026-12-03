#!/usr/bin/env python3
"""Per-program SRAM room of a compiled CS-3 layout (fabric 762 x 1172): every ELF of out/bin by its
source program (the .csl file of the PE) with its low-section end (framework/tools/elf_inventory.py) and the
room left for the stack below 48 KiB.

    python3 framework/tools/sram_classes.py debug/prod/out [--min-stack 512] [--json tests/result-sram-X.json]

Prints one line per program: ELF variants, PEs, the largest low-section end and the smallest stack
room, the ELF and first PE (program coordinates = physical - (4, 1)) of the fullest variant. Exit
status 1 if any program has less than --min-stack bytes of room.

--json also writes the classes as a link report (`classes()` below, plus the PE-weighted sum of the
low-section ends per program), which a memory budget can then use without the ELFs or the SDK.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elf_inventory import admit_wse3_sram, inventory, placement  # noqa: E402

SRAM = 49152


def classes(out_dir):
    """{program: dict(variants, pes, end, used, elf, pe)} over out_dir/bin/*.elf. `end` is the largest
    low-section end of the program's variants, `used` the sum over its PEs of each variant's end."""
    cls = collections.defaultdict(lambda: dict(variants=0, pes=0, end=0, used=0, elf="", pe=None))
    for elf in sorted((Path(out_dir) / "bin").glob("*.elf")):
        data = elf.read_bytes()
        pl = placement(data)
        end = admit_wse3_sram(inventory(data))["low_section_end"]   # (its 4 KiB stack gate is not used here)
        pes = sum(w * h for _, _, w, h in pl["rectangles"])
        c = cls[Path(pl["source"]).name]
        c["variants"] += 1
        c["pes"] += pes
        c["used"] += pes * end
        if end > c["end"]:
            x, y = pl["rectangles"][0][:2]
            c.update(end=end, elf=elf.name, pe=(x - 4, y - 1))
    return dict(cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="compile output dir (contains bin/*.elf)")
    ap.add_argument("--min-stack", type=int, default=512)
    ap.add_argument("--json", help="also write the classes as a link report (JSON)")
    a = ap.parse_args()
    cls = classes(a.out)
    bad = False
    print(f"{'program':24} {'variants':>8} {'PEs':>8} {'low end':>8} {'stack room':>10}  fullest")
    for name, c in sorted(cls.items(), key=lambda kv: -kv[1]["end"]):
        room = SRAM - c["end"]
        bad |= room < a.min_stack
        print(f"{name:24} {c['variants']:8d} {c['pes']:8d} {c['end']:8d} {room:10d}  {c['elf']} at {c['pe']}"
              + ("   < min" if room < a.min_stack else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(
            source=str(Path(a.out).resolve()), sram=SRAM,
            note="low_section_end per ELF (framework/tools/elf_inventory.py); used = sum over PEs; room = sram - end",
            programs=dict(sorted(cls.items()))), indent=1) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
