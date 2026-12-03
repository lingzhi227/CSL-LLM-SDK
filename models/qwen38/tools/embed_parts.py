#!/usr/bin/env python3
"""Build the cell-holder embedding for a placement once (gen/embed_cells.production(...).build(), ~17 min) and
save what gen/wafer.py --embed-cells places: wafer_parts (parts.pkl.gz) and the plan's spec.json (for
gen/embed_cells.tab_uploads on the host).

    python3 tools/embed_parts.py --region-plan debug/real/kv136mcfe/plan.json --raws debug/ch/raws.json \\
        --out debug/emb/b16-cells
    python3 tools/embed_parts.py --from-plan debug/emb/b16-cells --out debug/emb/b16-cells   # parts + spec again
        from the saved plan (plan.pkl.gz, no replan: after a change to wafer_parts / rt_spec)
"""
import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen import embed_cells as EC  # noqa: E402
from gen import embed_holders as EH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", default="v3p-final-b16")
    ap.add_argument("--region-plan", help="gen/mlp.py --mcfree --embed-cells N plan.json")
    ap.add_argument("--raws", help="json list: raw rows per slice (gen/embed_cells.py --raws)")
    ap.add_argument("--from-plan", help="a dir with a saved plan.pkl.gz (and spec.json): rebuild parts and spec "
                    "from it instead of planning (its build options are kept)")
    ap.add_argument("--V", type=int, default=248_320)
    ap.add_argument("--kinds", default="cell,whole,gdn_idle,gap")
    ap.add_argument("--zone-colors", default="8")
    ap.add_argument("--NT", type=int, default=32)
    ap.add_argument("--far-bands", help="plan against the wafer's far KV sub-pools (gen/wafer.py --far-bands)")
    ap.add_argument("--standalone", help="also write the plan's standalone test program (gen/embed_cells.emit_layout: "
                    "holder stand-ins with the plan's route tables, region 0's heads, the token source; no regions) "
                    "and its spec.json to this dir (tests/test_embed_holders.py: the CS-3 check of a holder plan at scale)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.from_plan:                                 # the saved plan: parts and spec again, no replan
        with gzip.open(Path(a.from_plan) / "plan.pkl.gz", "rb") as f:
            saved = pickle.load(f)
        hp, rt, zone_colors, head_tok = saved["hp"], saved["rt"], saved["zone_colors"], saved["head_tok"]
        build = json.loads((Path(a.from_plan) / "spec.json").read_text())["build"]
        a.placement, a.region_plan, a.kinds, a.zone_colors, a.far_bands = (
            build[k] for k in ("placement", "region_plan", "kinds", "zone_colors", "far_bands"))
    else:
        assert a.region_plan and a.raws, "--region-plan and --raws (or --from-plan)"
        pl = EC.production(a.placement, ROOT / a.region_plan, a.V, json.loads(Path(a.raws).read_text()),
                           gap_column=True, kinds=a.kinds.split(","),
                           zone_colors=[int(c) for c in a.zone_colors.split(",")], far_bands=a.far_bands)
        hp = pl.build()
        rt, zone_colors, head_tok = pl.rt_info(), pl.zone_colors, pl.head_tok
        with gzip.open(out / "plan.pkl.gz", "wb") as f:  # the built plan and its run-time routes (spec, analyses)
            pickle.dump(dict(hp=hp, rt=rt, zone_colors=zone_colors, head_tok=head_tok), f,
                        protocol=pickle.HIGHEST_PROTOCOL)
    chk = EC.verify(hp, head_tok)
    parts = EC.wafer_parts(hp, rt, zone_colors, head_tok)
    with gzip.open(out / "parts.pkl.gz", "wb") as f:
        pickle.dump(parts, f, protocol=pickle.HIGHEST_PROTOCOL)
    spec = EH.spec_of(hp, a.NT, a.V)
    spec.update(EC.rt_spec(hp, rt, head_tok))      # run-time routes: the route tables, the tab rectangles
    spec["checks"], spec["zone_colors"], spec["rt_cfg"] = chk, zone_colors, True
    for sl, o in zip(spec["slices"], hp.slices):    # the holders' token colors (their tabs carry them)
        sl["tok_in"] = [hp.tok_in[q] for q in o]
        sl["tok_out"] = [hp.tok_out.get(q, -1) for q in o]
    spec["build"] = dict(placement=a.placement, region_plan=a.region_plan, kinds=a.kinds, zone_colors=a.zone_colors,
                         far_bands=a.far_bands)
    (out / "spec.json").write_text(json.dumps(spec) + "\n")
    if a.standalone:                                # the standalone test program of this plan
        import os
        sd = Path(a.standalone).resolve()
        sd.mkdir(parents=True, exist_ok=True)
        prog_dir = os.path.relpath(ROOT / "csl" / "embed", sd)
        (sd / "layout.csl").write_text(EC.emit_layout(hp, prog_dir, a.NT, zone_colors, head_tok, 0, rt))
        (sd / "spec.json").write_text(json.dumps(dict(spec, gap=0)) + "\n")
    print(json.dumps(dict(out=str(out), seconds=round(time.monotonic() - t0), stats=hp.stats, checks=chk,
                          cells=len(parts["cells"]), programs=len(parts["programs"]), routes=len(parts["routes"]),
                          heads=len(parts["heads"]), zone_colors=parts["zone_colors"]), indent=1))


if __name__ == "__main__":
    main()
