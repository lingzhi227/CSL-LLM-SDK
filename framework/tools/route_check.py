#!/usr/bin/env python3
"""Route-level check of a generated layout: every router as it stands once the program has started, i.e. the
layout's color configs (framework/tools/elf_model.py's walker) plus, with --embed, the embedding holders' run-time route
tables (the spec.json rtab the host uploads; csl/lib/embed_holder.csl start() sets them and leaves teardown).

Errors (exit 1):
  twice        a color configured twice at one PE
  untiled      color configs at a PE without tile code (cslc: "no @set_tile_code called for coordinates"; a route
               generated off the program, e.g. b16-holder-diet's detour on row -1, 280 PEs)
  unheld       a table color the layout does not hold in teardown at that PE (start() would rewrite a live route);
               a holder whose module holds its colors itself (rt_mask, the standalone's stand-ins) holds those
  clash        a table route on a color the layout also routes at that PE
  send         a PE sends a color toward a neighbour that does not take it from that side: no route there, the
               color held in teardown without a table entry, or its rx excludes the direction (a wavelet that can
               never leave: whatever is behind it on that color stalls; b16-session-hw-002's hang was 404 of these
               plus 84 links cut at region 0's heads)
  cut          a run-time table route takes a color from a side whose neighbour does not send it there (an
               embedding link cut: its words never arrive)
Warnings:
  receive      a layout route takes a color from a side whose neighbour does not send it there (a dead input:
               harmless unless the PE waits on it; colors set by memcpy, e.g. the heads' streaming H2D color 10 of
               memcpy-free regions, show here)
  skipped      config texts the parser does not read, and the --exclude colors (memcpy's)

A router with switch positions (.switches .posN) counts every position's rx and tx as a route it may take: a gather through
switched routers is not a send without a receiver. Whether a position is ever reached is not checked.

    python3 framework/tools/route_check.py debug/b16/wafer/layout.csl --embed debug/b16/emb --exclude 10,20,21,22,23
    python3 framework/tools/route_check.py LAYOUT --walk-cache W.pkl.gz     # reuse a walk (the b16 wafer walks in ~10 min;
                                                                  # walked again when the layout is not the cached one)
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf_model as E  # noqa: E402
from mini_link import Header, strip_comments  # noqa: E402

STEP = {"EAST": (1, 0), "WEST": (-1, 0), "NORTH": (0, -1), "SOUTH": (0, 1)}
OPP = {"EAST": "WEST", "WEST": "EAST", "NORTH": "SOUTH", "SOUTH": "NORTH"}
RT_MASK = re.compile(r"\.rt_mask\s*=\s*(0x[0-9a-fA-F]+|\d+)")
RX_NAME = {1: "RAMP", 2: "EAST", 3: "WEST", 4: "NORTH", 5: "SOUTH"}      # host/embed_rt.py
TX_BITS = ((0x100, "RAMP"), (0x200, "EAST"), (0x400, "WEST"), (0x800, "NORTH"), (0x1000, "SOUTH"))
CONFIG = re.compile(r"\s*@get_color\((\d+)\)\s*,\s*\.\{\s*\.routes\s*=\s*\.\{\s*\.rx\s*=\s*\.\{([^}]*)\}\s*,"
                    r"\s*\.tx\s*=\s*\.\{([^}]*)\}\s*\}(.*)\}\s*$", re.S)   # re.S: a filter config spans lines
SWITCH = re.compile(r"\.pos\d\s*=\s*\.\{([^}]*)\}")                        # .switches = .{ .pos1 = .{ .rx = NORTH }, ... }


def walk(layout: Path) -> dict:
    """{pes: {(x, y): (program file, [config text ids])}, texts: [..], tiles: {(x, y): (program path, parameter
    text id)}} of the layout (the parameter text is framework/tools/elf_model.py's canonical key: the evaluated values)."""
    text = layout.read_text()
    head, body = text.split("\nlayout {", 1)
    header = Header(head)
    canon = E.Canon(header)
    header.env.update({k: v for k, v in canon.env.items() if callable(v)})
    flat = strip_comments(body)
    w = E.Walker(header, canon)
    w.walk(E.parse(flat, 0, flat.rindex("}")), dict(header.env), {})
    texts = [None] * len(w.texts)
    for s, k in w.texts.items():
        texts[k] = s
    return dict(pes={q: (prog.split("/")[-1], list(w.colors.get(q, ()))) for q, (prog, _) in w.tiles.items()},
                texts=texts, orphans=sorted(q for q in w.colors if q not in w.tiles), tiles=dict(w.tiles))


def decode_entry(e: int):
    return e & 0x1F, RX_NAME.get((e >> 5) & 0x7, "NONE"), frozenset(n for b, n in TX_BITS if e & b)


def check(wk: dict, rtab: list, exclude: set, examples: int = 8) -> dict:
    texts, pes = wk["texts"], wk["pes"]
    parsed, skipped = {}, collections.Counter()
    for k in {k for _, cs in pes.values() for k in cs}:
        m = CONFIG.match(texts[k])
        if not m:
            skipped[texts[k][:100]] += 1
            continue
        sp = lambda s: frozenset(t.strip() for t in s.split(",") if t.strip())  # noqa: E731
        rx, tx = sp(m.group(2)), sp(m.group(3))
        for pos in SWITCH.findall(m.group(4)):            # switch positions: routes the router may take at run time
            for kind, d in re.findall(r"\.(rx|tx)\s*=\s*(\w+)", pos):
                rx, tx = (rx | {d}, tx) if kind == "rx" else (rx, tx | {d})
        parsed[k] = (int(m.group(1)), rx, tx, "teardown = true" in m.group(4))
    err = collections.defaultdict(list)
    warn = collections.defaultdict(list)
    orphans = wk.get("orphans", [])
    if isinstance(orphans, list) and orphans:       # (a walk cached by an older version holds a count)
        err["untiled"] = [tuple(q) for q in orphans]
    final = collections.defaultdict(dict)       # (x, y) -> color -> (rx, tx, source)
    held = collections.defaultdict(set)
    for q, (prog, key) in (wk.get("tiles") or {}).items():     # module holds (embed_holder.csl rt_mask)
        m = RT_MASK.search(texts[key])
        if m:
            mask = int(m.group(1), 0)
            held[q] |= {c for c in range(24) if (mask >> c) & 1}
    for q, (prog, cs) in pes.items():
        seen = collections.Counter()
        for k in cs:
            if k not in parsed:
                continue
            c, rx, tx, td = parsed[k]
            seen[c] += 1
            if c in exclude:
                continue
            if td and rx == {"RAMP"} and not tx:
                held[q].add(c)
            else:
                final[q][c] = (rx, tx, "layout")
        for c, n in seen.items():
            if n > 1:
                err["twice"].append((q, c, prog))
    for e in rtab:
        q = (e[0], e[1])
        for v in e[2:]:
            c, rx, tx = decode_entry(v)
            if c not in held.get(q, ()):
                err["unheld"].append((q, c, pes.get(q, ("-",))[0]))
            if c in final[q]:
                err["clash"].append((q, c, pes.get(q, ("-",))[0]))
            final[q][c] = (frozenset([rx]), tx, "table")
    prog_of = lambda q: pes.get(q, ("-",))[0]  # noqa: E731
    for q, byc in final.items():
        for c, (rx, tx, src) in byc.items():
            for d in tx & set(STEP):
                n = (q[0] + STEP[d][0], q[1] + STEP[d][1])
                nb = final.get(n, {}).get(c)
                if n not in pes:
                    continue                        # off the program rectangle (memcpy's edge columns)
                if nb is None or OPP[d] not in nb[0]:
                    why = "held, no entry" if c in held.get(n, ()) else ("no route" if nb is None else
                                                                         f"rx {','.join(sorted(nb[0]))}")
                    err["send"].append((q, c, d, n, why, src, prog_of(q), prog_of(n)))
            for d in rx & set(STEP):
                n = (q[0] + STEP[d][0], q[1] + STEP[d][1])
                nb = final.get(n, {}).get(c)
                if n in pes and (nb is None or OPP[d] not in nb[1]):
                    (err["cut"] if src == "table" else warn["receive"]).append((q, c, d, n, src, prog_of(q), prog_of(n)))

    def summary(lst, key):
        return [dict(n=n, what=list(k), e_g=str(ex[k])) for k, n in collections.Counter(map(key, lst)).most_common(examples)
                for ex in [{key(t): t for t in reversed(lst)}]]
    out = dict(
        errors={k: len(v) for k, v in err.items()}, warnings={k: len(v) for k, v in warn.items()},
        send=summary(err["send"], lambda t: (t[4], t[5], t[6], t[7], t[1])),
        receive=summary(warn["receive"], lambda t: (t[4], t[5], t[6], t[1])),
        cut=summary(err["cut"], lambda t: (t[4], t[5], t[6], t[1])),
        twice=[str(t) for t in err["twice"][:examples]], unheld=[str(t) for t in err["unheld"][:examples]],
        clash=[str(t) for t in err["clash"][:examples]], untiled=[str(t) for t in err["untiled"][:examples]],
        skipped=dict(texts=sum(skipped.values()), examples=list(skipped)[:3], colors=sorted(exclude)),
        pes=len(pes), table_pes=len(rtab), held_pes=len(held))
    out["ok"] = not any(out["errors"].values())
    out["send_at"] = [list(map(str, t[:5])) for t in err["send"][:examples]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("layout")
    ap.add_argument("--embed", help="the embedding parts dir (gen/wafer.py --embed-cells): its spec.json rtab")
    ap.add_argument("--exclude", default="20,21,22,23",
                    help="colors not checked (memcpy's, and any the compile flags give memcpy, e.g. 10)")
    ap.add_argument("--walk-cache", help="a .pkl.gz to reuse (written if missing, or if it holds another layout's "
                    "walk: it is keyed on the layout's sha256)")
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()
    t0 = time.monotonic()
    cache = Path(a.walk_cache) if a.walk_cache else None
    sha = hashlib.sha256(Path(a.layout).read_bytes()).hexdigest()
    wk = pickle.load(gzip.open(cache)) if cache and cache.exists() else None
    if wk is None or wk.get("layout_sha256") != sha:         # no cache, or another layout's walk
        wk = walk(Path(a.layout))
        wk["layout_sha256"] = sha
        if cache:
            pickle.dump(wk, gzip.open(cache, "wb"))
    rtab = json.loads((Path(a.embed) / "spec.json").read_text()).get("rtab", []) if a.embed else []
    rep = check(wk, rtab, {int(c) for c in a.exclude.split(",") if c})
    rep.update(layout=a.layout, embed=a.embed, seconds=round(time.monotonic() - t0))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    print("ROUTES OK" if rep["ok"] else f"ROUTES BROKEN: {rep['errors']}")
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
