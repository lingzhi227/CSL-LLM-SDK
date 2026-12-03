#!/usr/bin/env python3
"""CI of the integrated build (docs/integrated-build.md §8): generate the whole wafer of §3, the MTP region and its
lanes included, check it, and print the budget report.

    python3 tools/ci_integrated.py [--out debug/ci] [--cache debug/ci-cache] [--json REPORT.json] [--rebudget]

~45 min on the workstation, ~25 min when the embedding plan is cached. Exit status 1 if anything is red.

1. Generate: the §3 region (gen/mlp.py), the vocabulary head (gen/lmhead.py --prod), the MTP region
   (gen/mtp.py --NR 208 --loop --wafer --kv-window: the 1,664-position MTP KV window), the embedding plan on
   the placement (tools/embed_parts.py, ~18 min; cached under --cache by a hash of its inputs and of gen/*.py), the
   wafer (gen/wafer.py ... --pipeline --verify 3 --self-check --mtp <the MTP region>: the MTP region in its rectangle
   with its y / g / e lanes, the e relay and the tag route).
2. Checks: framework/tools/mini_link.py --fast on every class of the wafer, framework/tools/route_check.py (with the embedding's route
   tables), tools/protocol_check.py.
3. The lanes: plan.json's wafer.mtp against the colors the placement reserves for them (gen/floorplan
   MTP_LANE_COLORS: the embedding plan and the far pools keep those free).
4. The new roles' queues and microthreads (ROLES): at every PE that runs one, its ids are not another role's there
   (the program's parameters as cslc evaluates them), but for the shares the design names.
5. Budget: stack room per program (least over its classes; programs named by directory: mlp/head.csl and
   lmhead/head.csl are different programs); colors per column in the middle strip, per area.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import pickle
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT.parents[1] / "framework/tools"                  # the repository's
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(TOOLS))

PY = sys.executable
KINDS = "gmgmgmam" * 4
REGION = ["--W", "320", "--H", "544", "--gdn", KINDS, "--centre", "--attn-NR", "136", "--mcfree",
          "--embed-cells", "603", "--embed-idle", "10616", "--pos-tag", "--embed-rt", "--mtp-k", "3", "--loop-tag",
          "--cell-share-tiles", "--cell-lean-load", "--head-q-share", "--dsr-diet", "--attn-band-diet",
          "--attn-pipe"]                                                                            # §3
REGION_WHEN = ["--holder-diet"]            # taken where gen/mlp.py still has it (trees before main 1c2f812, where the
                                           # holder diet became the one version): the same holder code either way
MTP = ["--NR", "208", "--loop", "--wafer", "--kv-window"]                                     # §3, §5 window
PLACEMENT = "v3p-final-b16-trim"
BANDS = "tools/data/v3p-final-b16-trim-bands.json"
RAWS = "tools/data/embed-raws.json"
WAFER = ["--cols", "2", "--rows", "2", "--handoff", "--lanes", "3", "--floorplan", PLACEMENT, "--far-bands", BANDS,
         "--pipeline", "--verify", "3", "--self-check"]
MIDDLE_ROWS = (565, 608)
USER_COLORS = range(20)                    # 20 .. 23: memcpy's
MIN_STACK = 512
SRAM = 49152
HEAD_X, HEAD_Y, HEAD_W, HEAD_XR = 697, 583, 58, 28        # the vocabulary head row (gen/floorplan HEAD, HEAD_YH, HEAD_XR)
MTP_X, MTP_Y = 188, 565                                   # the MTP rectangle's origin (gen/floorplan MTP_RECT)

# The new roles (docs/integrated-build.md §4): at each PE that runs one, the role's input / output queues and
# microthread must not be another role's there. pes: wafer (x, y) -> bool; program: the source's last two path parts;
# roles: parameter paths of the new roles; share: (role path, field) -> the parameter paths whose id it shares by
# design; unused: (role path, field) -> (parameter path, value) at which that id is not used (the e chain's first head
# receives nothing). Parameters that name a header constant (gen/lmhead's res = LM_RES_HEAD) are read from it.
ROLES = [
    dict(part="e send (region 0 heads)", pes=lambda q: q[1] == 20 + 272 and q[0] < 348, program="mlp/head.csl",
         roles=["e_res"], share={}, unused={("e_res", "iq"): ("ho.e_s_fc", "0"), ("e_res", "oq_r"): ("ho.e_s_fc", "0")},
         note="the queues and microthread --head-q-share frees (q.*_free); the chain's first head only sends"),
    dict(part="vocabulary heads: y receive, g chain", pes=lambda q: q[1] == HEAD_Y and HEAD_X <= q[0] < HEAD_X + HEAD_W,
         program="lmhead/head.csl", roles=["res.ho2", "res.g", "res.rep"],
         share={("res.ho2", "oq_s"): ("res.ho.oq_s",), ("res.g", "oq_s"): ("res.ho.oq_s",),
                ("res.g", "oq_r"): ("res.ho.oq_s",)},
         note="ho2 the MTP y lane's receive, g the g chain (its send on ho's unused oq_s), rep the deciding head's report"),
    dict(part="corner: arrival report", pes=lambda q: q == (HEAD_X + HEAD_XR, HEAD_Y), program="lmhead/corner.csl",
         roles=["res.rep"], share={}, note="the deciding head's 1-word report (a data task)"),
    dict(part="MTP heads: y send", pes=lambda q: q[1] == MTP_Y and MTP_X < q[0] <= MTP_X + 320, program="mlp/head.csl",
         roles=["ho_res"], share={("ho_res", "ut"): ("a_mc_res.ut",)},
         note="the hand-off send role on the y chain (its microthread A.mcast's, as in the regions' heads)"),
]
# Reds with a known fix under way: reported as PENDING, not counted. Remove an entry when its
# fix lands.
KNOWN: list = []


def run(argv, log: Path, cwd=ROOT) -> bool:
    with open(log, "w") as f:
        r = subprocess.run(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode == 0


def tail(log: Path, n: int = 1) -> str:
    lines = log.read_text().strip().splitlines() if log.exists() else []
    return " | ".join(lines[-n:])[:300]


def digest(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p).encode())
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- generation
def generate(out: Path, cache: Path, rep: dict) -> bool:
    steps = rep["steps"] = {}

    def step(name, argv, log):
        t = time.monotonic()
        ok = run([PY] + argv, out / log)
        steps[name] = dict(ok=ok, seconds=round(time.monotonic() - t), last="" if ok else tail(out / log, 3))
        print(f"{'ok  ' if ok else 'FAIL'} {name:26s} {steps[name]['seconds']:5d} s", flush=True)
        return ok

    have = subprocess.run([PY, "gen/mlp.py", "--help"], cwd=ROOT, capture_output=True, text=True).stdout
    region = REGION + [f for f in REGION_WHEN if f in have]
    rep["region_flags"] = region
    if not (step("region (§3)", ["gen/mlp.py"] + region + ["--out", str(out / "region")], "region.log")
            and step("vocabulary head", ["gen/lmhead.py", "--prod", "--out", str(out / "head")], "head.log")
            and step("MTP region", ["gen/mtp.py"] + MTP + ["--out", str(out / "mtp")], "mtp.log")):
        return False
    key = digest([out / "region/plan.json", ROOT / BANDS, ROOT / RAWS] + sorted((ROOT / "gen").glob("*.py")))
    emb = cache / f"emb-{key}"
    t = time.monotonic()
    cached = (emb / "parts.pkl.gz").exists()
    if not cached:
        for old in cache.glob("emb-*"):                           # one plan in the cache
            shutil.rmtree(old, ignore_errors=True)
        emb.mkdir(parents=True)
        if not run([PY, "tools/embed_parts.py", "--placement", PLACEMENT, "--region-plan", str(out / "region/plan.json"),
                    "--raws", RAWS, "--far-bands", BANDS, "--out", str(emb)], out / "emb.log"):
            steps["embedding plan"] = dict(ok=False, seconds=round(time.monotonic() - t), last=tail(out / "emb.log", 3))
            print("FAIL embedding plan", flush=True)
            return False
    steps["embedding plan"] = dict(ok=True, seconds=round(time.monotonic() - t), cached=cached)
    print(f"ok   {'embedding plan':26s} {steps['embedding plan']['seconds']:5d} s{' (cached)' if cached else ''}",
          flush=True)
    rep["emb_dir"] = str(emb)
    rep["embedding"] = dict(checks=json.loads((emb / "spec.json").read_text()).get("checks"), placement=PLACEMENT)
    return step("wafer (§3, --mtp)", ["gen/wafer.py", "--region", str(out / "region"), "--head", str(out / "head"),
                                      "--embed-cells", str(emb), "--mtp", str(out / "mtp"), "--out", str(out / "wafer")]
                + WAFER, "wafer.log")


# ---------------------------------------------------------------------------------------------- checks
def checks(out: Path, rep: dict) -> None:
    jobs = {
        "link wafer": [PY, str(TOOLS / "mini_link.py"), str(out / "wafer/layout.csl"), "--fast", "--keep"],
        "routes wafer": [PY, str(TOOLS / "route_check.py"), str(out / "wafer/layout.csl"), "--embed", rep["emb_dir"],
                         "--walk-cache", str(out / "wafer-walk.pkl.gz"), "--json", str(out / "routes.json")],
        "protocols wafer": [PY, "tools/protocol_check.py", str(out / "wafer/layout.csl")],
    }
    res = rep["checks"] = {}

    def one(name):
        t = time.monotonic()
        log = out / (re.sub(r"\W+", "-", name).strip("-") + ".log")
        ok = run(jobs[name], log)
        res[name] = dict(ok=ok, seconds=round(time.monotonic() - t), last=tail(log))
        print(f"{'ok  ' if ok else 'FAIL'} {name:26s} {res[name]['seconds']:5d} s  {res[name]['last'][:110]}", flush=True)

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(one, jobs))


# ---------------------------------------------------------------------------------------------- budget
def program_rooms(link_out: Path) -> dict:
    """{dir/program: (least room, variants)} over a kept mini_link output's ELFs."""
    from elf_inventory import admit_wse3_sram, inventory, placement
    best: dict = {}
    for elf in (link_out / "bin").glob("*.elf"):
        data = elf.read_bytes()
        src = "/".join(Path(placement(data)["source"]).parts[-2:])
        end = admit_wse3_sram(inventory(data))["low_section_end"]
        room, n = best.get(src, (SRAM, 0))
        best[src] = (min(room, SRAM - end), n + 1)
    return best


def color_use(wk: dict, rtab: list) -> dict:
    """{(x, y): set(colors)}: every color a PE's layout configures (routes and teardown holds) and its table entries."""
    import route_check as RC
    use = collections.defaultdict(set)
    for q, (_, ks) in wk["pes"].items():
        for k in ks:
            m = RC.CONFIG.match(wk["texts"][k])
            if m:
                use[q].add(int(m.group(1)))
    for e in rtab:
        for v in e[2:]:
            use[(e[0], e[1])].add(v & 0x1F)
    return use


def fields(text: str, path: str = "") -> dict:
    """{dotted path: value text} of a parameter struct as framework/tools/elf_model.py prints it (`.{.a=1,.b=.{.c=2}}`)."""
    text = text.strip()
    if text.startswith("."):
        text = text[1:]
    if not (text.startswith("{") and text.endswith("}")):
        return {path: text} if path else {}
    out, depth, start = {}, 0, 1
    parts = []
    for i, ch in enumerate(text):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if (ch == "," and depth == 1) or (i == len(text) - 1):
            parts.append(text[start:i])
            start = i + 1
    for p in parts:
        m = re.match(r"\s*\.(\w+)\s*=\s*(.*)$", p, re.S)
        if m:
            out.update(fields(m.group(2), f"{path}.{m.group(1)}" if path else m.group(1)))
    return out


def id_kind(path: str):
    """'iq' / 'oq' / 'ut' for a queue or microthread field, else None (colors c_*, declared-free *_free, flags)."""
    name = path.rsplit(".", 1)[-1]
    if name.startswith("c_") or name.endswith("_free") or name.endswith("_shared"):
        return None
    if name == "rep":
        return "oq"                                             # the deciding head's report queue (res.rep)
    for k in ("iq", "oq", "ut"):
        if name == k or name.startswith(k + "_") or name.endswith("_" + k) or name.endswith("f" + k):
            return k
    return None


def header_consts(layout: Path) -> dict:
    """{name: struct text} of the layout header's one-line struct constants (const NAME = .{ ... };)."""
    out = {}
    with open(layout) as f:
        for ln in f:
            if ln.startswith("layout {"):
                break
            m = re.match(r"const (\w+)\s*(?::[^=]*)?=\s*(\.\{.*\});\s*$", ln)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def role_check(d: dict, tiles: dict, texts: list, errors: list, consts: dict) -> dict:
    """The new roles' ids against every other role's at each PE of d (ROLES)."""
    sel = [(q, t) for q, t in tiles.items() if d["pes"](q) and "/".join(Path(t[0]).parts[-2:]) == d["program"]]
    if not sel:
        errors.append(f"roles {d['part']}: no {d['program']} PE")
        return dict(part=d["part"], pes=0)
    ids = collections.Counter()
    clashes = collections.Counter()
    example = {}
    for q, (_, key) in sel:
        f = fields(texts[key])
        for p, v in list(f.items()):                            # parameters that name a header constant
            if v in consts:
                del f[p]
                f.update(fields(consts[v], p))
        skip = {(r, fl) for (r, fl), (pp, pv) in d.get("unused", {}).items() if f.get(pp) == pv}
        own, other = [], []
        for p, v in f.items():
            if not v.isdigit():
                continue
            k = id_kind(p)
            if k is None:
                continue
            role = next((r for r in d["roles"] if p == r or p.startswith(r + ".")), None)
            (own if role else other).append((role, p, k, int(v)))
        for role, p, k, v in own:
            if (k != "ut" and v < 2) or (role, p.rsplit(".", 1)[-1]) in skip:
                continue                                        # memcpy's queues: never a role's; unused here
            ids[(p, v)] += 1
            shared = d["share"].get((role, p.rsplit(".", 1)[-1]), ())
            hit = [op for _, op, ok, ov in other if ok == k and ov == v and op not in shared]
            if hit:
                clashes[(p, v, hit[0])] += 1
                example.setdefault((p, v, hit[0]), q)
    for (p, v, op), n in clashes.items():
        errors.append(f"roles {d['part']}: {p} = {v} is also {op} at {n} PEs, e.g. {example[(p, v, op)]}")
    return dict(part=d["part"], program=d["program"], pes=len(sel), note=d["note"],
                ids={f"{p}={v}": n for (p, v), n in sorted(ids.items())}, clashes=len(clashes))


def lane_check(out: Path, rep: dict) -> None:
    """plan.json's MTP lanes against the colors the placement reserves for them."""
    from gen import floorplan as F
    C = F.MTP_LANE_COLORS
    m = json.loads((out / "wafer/plan.json").read_text())["wafer"].get("mtp")
    if not m:
        rep["errors"].append("wafer: no MTP region (gen/wafer.py --mtp)")
        return
    ln, relay = m["lanes"], m.get("relay", {})
    built = dict(e_chain=tuple(ln["e"]["chain"]), e_in=relay.get("c_in"), e=relay.get("c_out"),
                 y_chain=tuple(ln["y"]["chain"]), y=ln["y"]["color"], g_chain=tuple(ln["g"]["chain"]),
                 g=ln["g"]["color"], tag=m["colors"]["tag"]["color"])
    rep["lanes"] = dict(built=built, relay=relay, tag_hops=m["colors"]["tag"].get("hops"), y_peel=ln["y"].get("peel"))
    for k, v in built.items():
        want = C.get(k)
        if want is not None and (tuple(want) if isinstance(want, (tuple, list)) else want) != v:
            rep["errors"].append(f"lanes: {k} built on {v}, the placement reserves {want}")
    if tuple(relay.get("pe", ())) != tuple(F.MTP_E_RELAY):
        rep["errors"].append(f"lanes: the e relay at {relay.get('pe')}, the placement reserves {F.MTP_E_RELAY}")


def budget(out: Path, rep: dict) -> None:
    from gen import floorplan as F
    fp = F.get_placement(PLACEMENT).fp
    errors = rep["errors"]
    # ---- stack room per program (the kept link output, then removed: it is large)
    old = rep.get("stack", [])
    rooms = rep["stack"] = []
    lo = out / "wafer/layout-link-out"
    if lo.exists():
        for prog, (room, n) in sorted(program_rooms(lo).items(), key=lambda kv: kv[1][0]):
            rooms.append(dict(program=prog, classes=n, room=room))
        shutil.rmtree(lo, ignore_errors=True)
        (out / "wafer/layout-link.csl").unlink(missing_ok=True)
    else:
        rooms += old                                          # --rebudget: the last run's rooms
    if not rooms:
        errors.append("link wafer: no link output")
    errors += [f"stack: {r['program']} has {r['room']} B (< {MIN_STACK})" for r in rooms if r["room"] < MIN_STACK]
    # ---- lanes and roles
    lane_check(out, rep)
    wk = pickle.load(gzip.open(out / "wafer-walk.pkl.gz"))
    consts = header_consts(out / "wafer/layout.csl")
    rep["roles"] = [role_check(d, wk["tiles"], wk["texts"], errors, consts) for d in ROLES]
    # ---- middle strip columns
    use = color_use(wk, json.loads((Path(rep["emb_dir"]) / "spec.json").read_text()).get("rtab", []))
    y0, y1 = MIDDLE_ROWS
    cols = []
    for x in range(fp.extent[0]):
        u, least = set(), len(USER_COLORS)
        for y in range(y0, y1 + 1):
            cs = use.get((x, y), set()) & set(USER_COLORS)
            u |= cs
            least = min(least, len(USER_COLORS) - len(cs))
        cols.append(dict(x=x, used_any=len(u), free_all_rows=len(USER_COLORS) - len(u), least_free_pe=least))
    M = F.MTP_RECT
    areas = [("M0w", 0, 7), ("west bands", 8, M.x - 1), ("MTP rectangle", M.x, M.x + M.w - 1),
             ("east bands", M.x + M.w, 689), ("M1e", 690, fp.extent[0] - 1)]
    rep["middle_strip"] = [dict(area=a, x=f"{lo_}..{hi}", min_free_all_rows=min(c["free_all_rows"] for c in cols[lo_:hi + 1]),
                                min_free_pe=min(c["least_free_pe"] for c in cols[lo_:hi + 1]),
                                max_used_any=max(c["used_any"] for c in cols[lo_:hi + 1])) for a, lo_, hi in areas]
    (out / "middle-strip-columns.json").write_text(json.dumps(cols) + "\n")
    for name, c in rep["checks"].items():
        if not c["ok"] and not (name.startswith("link") and "classes" in c["last"]):
            errors.append(f"{name}: {c['last'][:200]}")


def report(rep: dict) -> None:
    print("\n== stack room per program (least over its classes; floor 512 B)")
    for r in sorted(rep.get("stack", []), key=lambda r: r["room"])[:16]:
        print(f"   {r['program']:28s} {r['classes']:5d} classes {r['room']:7d} B")
    print("\n== middle strip, rows 565..608 (20 user colors): free on every row of a column (min), at a PE (min)")
    for a in rep.get("middle_strip", []):
        print(f"   {a['area']:14s} {a['x']:>9s}  {a['min_free_all_rows']:3d}  {a['min_free_pe']:3d}")
    print(f"\n== MTP lanes as built: {rep.get('lanes')}")
    print("\n== new roles: ids at their PEs (count of PEs), clashes with other roles")
    for r in rep.get("roles", []):
        print(f"   {r['part']:38s} {r.get('pes', 0):4d} PEs  clashes {r.get('clashes')}  {r.get('ids')}")
    print()
    for e, owner in rep.get("pending", []):
        print(f"PENDING ({owner.split(':')[0]}) {e}")
    for e in rep.get("errors", []):
        print("RED", e)
    print("CI GREEN" if not rep.get("errors") else f"CI RED ({len(rep['errors'])})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="debug/ci")
    ap.add_argument("--cache", default="debug/ci-cache", help="the embedding plan's cache (kept between runs)")
    ap.add_argument("--json", help="write the report here (default OUT/report.json)")
    ap.add_argument("--rebudget", action="store_true", help="recompute the budget, lanes and roles of the last run in "
                    "OUT (the links and checks as they were)")
    a = ap.parse_args()
    out, cache = (ROOT / a.out).resolve(), (ROOT / a.cache).resolve()
    t0 = time.monotonic()
    if a.rebudget:
        rep = json.loads((out / "report.json").read_text())
        rep["errors"] = []
        budget(out, rep)
    else:
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        cache.mkdir(parents=True, exist_ok=True)
        rep = dict(errors=[])
        if generate(out, cache, rep):
            checks(out, rep)
            budget(out, rep)
        else:
            rep["errors"].append("generation failed: " + "; ".join(f"{k}: {v['last']}" for k, v in rep["steps"].items()
                                                                    if not v["ok"]))
        rep["seconds"] = round(time.monotonic() - t0)
    rep["pending"] = [(e, o) for e in rep["errors"] for k, o in KNOWN if k in e]
    rep["errors"] = [e for e in rep["errors"] if not any(k in e for k, _ in KNOWN)]
    report(rep)
    print(f"{rep.get('seconds')} s")
    Path(a.json or out / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
