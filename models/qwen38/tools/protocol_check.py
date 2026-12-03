#!/usr/bin/env python3
"""Static check of run-time reconfiguration: every queue rebound and every route changed while a program runs must
have a declared protocol (gen/protocols.py; the table of docs/pipeline.md §3a), and that protocol must hold for the
program at hand (its plan.json).

What it does, per layout:
  * the programs: every .csl file the layout places (@set_tile_code), and every module each one reaches through
    @import_module (resolved from the placing program's directory, as cslc does);
  * the reconfiguration sites: calls of input_queue_config.encode_input_queue, output_queue_config.
    encode_output_queue, color_config.reset_routes / set_io_direction / clear_io_direction, @queue_flush in those
    modules (comments skipped);
  * errors (exit 1): a module with such a site that gen/protocols.py does not declare ("undeclared"), or a declared
    protocol whose check fails on the plan ("protocol"), e.g. a --pipeline program without its credits.
Colors: on WSE-3 a color has one route per router with at most one input direction, so the routes of one color form
trees with a single sender; a color can only carry a second flow if something reconfigures it at run time, which is
one of the sites above. (framework/tools/route_check.py checks the routes themselves.)

    python3 tools/protocol_check.py debug/b16/wafer/layout.csl [--plan PLAN] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen.protocols import PROTOCOLS  # noqa: E402

TILE = re.compile(r'@set_tile_code\([^;]*?"([^"]+\.csl)"', re.S)
IMPORT = re.compile(r'@import_module\(\s*"([^"<>]+\.csl)"')
SITE = re.compile(r"\b(encode_input_queue|encode_output_queue|reset_routes|set_io_direction|clear_io_direction"
                  r"|@queue_flush)\s*\(")


def strip_line_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def reached(program: Path) -> set:
    """The .csl files a program reaches (itself and its @import_module closure, relative paths resolved from the
    program's own directory)."""
    seen, todo = set(), [program.resolve()]
    while todo:
        f = todo.pop()
        if f in seen or not f.exists():
            continue
        seen.add(f)
        for m in IMPORT.findall(strip_line_comments(f.read_text())):
            todo.append((program.parent / m).resolve())
    return seen


def sites(module: Path) -> list:
    """(line number, call) of every run-time reconfiguration in a module."""
    out = []
    for k, line in enumerate(module.read_text().splitlines(), 1):
        for m in SITE.finditer(line.split("//", 1)[0]):
            out.append((k, m.group(1)))
    return out


def check(layout: Path, plan: dict) -> dict:
    text = layout.read_text()
    programs = sorted({(layout.parent / p).resolve() for p in TILE.findall(strip_line_comments(text))})
    modules = {}                                        # module -> programs that reach it
    for prog in programs:
        for m in reached(prog):
            modules.setdefault(m, set()).add(prog)
    rel = lambda p: os.path.relpath(p, ROOT)            # noqa: E731
    found, errors = [], []
    for m in sorted(modules):
        s = sites(m)
        if not s:
            continue
        name = rel(m)
        proto = PROTOCOLS.get(name)
        entry = dict(module=name, sites=[f"{k}: {c}" for k, c in s], programs=sorted(rel(p) for p in modules[m]))
        if proto is None:
            entry["status"] = "undeclared"
            errors.append(f"undeclared run-time reconfiguration in {name} (lines {', '.join(str(k) for k, _ in s)}): "
                          "declare its protocol in gen/protocols.py")
        else:
            problems = proto.check(plan)
            entry.update(protocol=proto.protocol, in_flight=proto.in_flight, status="fail" if problems else "ok",
                         problems=problems)
            errors += [f"{name}: {p}" for p in problems]
        found.append(entry)
    errors += folded_mq_roles(text, plan)
    return dict(layout=rel(layout), programs=len(programs), modules=len(modules), reconfiguring=found, errors=errors)


def folded_mq_roles(text: str, plan: dict) -> list:
    """Every folded MQ head of the plan (credit merge_on_free_queue / merge_on_scale_queue) has mq_own / mq_scale = 1
    in the layout's role arrays (gen/handoff.py role_function). Without the field csl/lib/handoff.csl takes the
    exact-norm MQ: the scale queue rebinds at the last norm, before the pass's last scale is in."""
    c = ((plan.get("wafer") or {}).get("handoff") or {}).get("credit") or {}
    nr = int((plan.get("wafer") or {}).get("NR", 1))
    out = []
    for key, field in (("merge_on_free_queue", "MQ_OWN"), ("merge_on_scale_queue", "MQ_SCALE")):
        heads = c.get(key, [])
        if not heads:
            continue
        m = re.search(r"const HO_" + field + r" = \[(\d+)\]u16\{([^}]*)\};", text)
        vals = [int(v) for v in m.group(2).split(",")] if m else []
        rx = len(vals) // nr if vals else 0
        for rg, x in heads:
            if not vals or vals[rg * rx + x] != 1:
                out.append(f"folded MQ head [{rg}, {x}] ({key}): the hand-off role in the layout has no {field.lower()}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", type=Path)
    ap.add_argument("--plan", type=Path, help="plan.json (default: beside the layout)")
    ap.add_argument("--json", type=Path, help="write the full report here")
    a = ap.parse_args()
    plan_p = a.plan or a.layout.parent / "plan.json"
    plan = json.loads(plan_p.read_text()) if plan_p.exists() else {}
    r = check(a.layout.resolve(), plan)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
    for e in r["reconfiguring"]:
        print(f"{e['status']:10s} {e['module']:32s} {e.get('protocol', '-')}  ({len(e['sites'])} sites, "
              f"{len(e['programs'])} programs)")
    for err in r["errors"]:
        print("ERROR", err)
    print(("ok" if not r["errors"] else f"FAIL ({len(r['errors'])})") +
          f": {r['programs']} programs, {r['modules']} modules, {len(r['reconfiguring'])} reconfigure at run time")
    return 1 if r["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
