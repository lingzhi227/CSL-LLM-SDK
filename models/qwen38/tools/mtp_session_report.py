#!/usr/bin/env python3
"""Acceptance and decode rate of a CS-3 session with MTP drafts (tests/session_hw.py record; docs/integrated-build.md
§1.1 "Record"): per turn E (tokens per pass), the accepted-draft histogram and the tokens per pass (host/mtp_log
fields, recomputed from the corner log and checked against the record's), and the decode rate against context: the
passes in bins of --bin positions, tokens over the TSC time from a pass's certain token to the next pass's
(the corner log's output TSCs, --hz).

    python3 tools/mtp_session_report.py --record runs/int-run-001/result-session-int-hw.json --out OUT.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host import mtp_log as ML  # noqa: E402


def parts(record):
    """(name, turn records) of every conversation in the record."""
    out = [("main", record.get("turns", []))]
    out += [(f"single:{k}", [v]) for k, v in (record.get("singles") or {}).items()]
    if record.get("long"):
        out.append(("long", [record["long"]]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--hz", type=float, default=749e6, help="the corner's TSC rate (cycles/s)")
    ap.add_argument("--bin", type=int, default=1000, help="positions per decode-rate bin")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    record = json.loads(a.record.read_text())
    res, bins = [], {}
    hist_all, tok_all, pass_all = [0] * (a.k + 1), 0, 0
    for name, turns in parts(record):
        for t in turns:
            if not t.get("entries"):
                continue
            p0, n_prompt, ent = int(t["first_position"]), int(t["n_prompt"]), t["entries"]
            acc = ML.turn_acceptance(ent, p0, n_prompt, int(t["emitted"]), a.k)
            same = acc["passes"] == t.get("mtp_passes", acc["passes"])
            certs = [e for e in ent if ML.kind(int(e[1])) == "certain"]
            for ps, c0, c1 in zip(acc["passes"], certs, certs[1:]):     # pass i: certain i -> certain i + 1
                dt = (int(c1[3]) - int(c0[3])) % (1 << 32)
                b = bins.setdefault(ps["first_position"] // a.bin * a.bin, [0, 0, 0])
                b[0] += len(ps["emitted"])
                b[1] += dt
                b[2] += 1
            for i, v in enumerate(acc["hist"]):
                hist_all[i] += v
            tok_all += sum(acc["tokens_per_pass"])
            pass_all += len(acc["passes"])
            dec_s = sum((int(c1[3]) - int(c0[3])) % (1 << 32) for c0, c1 in zip(certs, certs[1:])) / a.hz
            dec_tok = sum(len(ps["emitted"]) for ps in acc["passes"][:-1])
            res.append(dict(part=name, turn=t.get("turn"), first_position=p0, n_prompt=n_prompt,
                            emitted=len(acc["emitted_ids"]), passes=len(acc["passes"]), E=acc["E"], hist=acc["hist"],
                            tokens_per_pass=acc["tokens_per_pass"], record_agrees=same,
                            decode_tok_s=round(dec_tok / dec_s, 1) if dec_s else None))
    rate = [dict(positions=[b0, b0 + a.bin - 1], passes=v[2], tokens=v[0],
                 tok_s=round(v[0] / (v[1] / a.hz), 1) if v[1] else None) for b0, v in sorted(bins.items())]
    out = dict(record=str(a.record), turns=res, hist=hist_all, E=round(tok_all / max(1, pass_all), 3), passes=pass_all,
               decode_by_context=rate)
    for r in res:
        print(f"{r['part']:>24} turn {r['turn']}: at {r['first_position']}, {r['passes']} passes, E {r['E']}, "
              f"hist {r['hist']}, decode {r['decode_tok_s']} tok/s{'' if r['record_agrees'] else ' (record DIFFERS)'}")
    print(f"all: {pass_all} passes, E {out['E']}, hist {hist_all}")
    for r in rate:
        print(f"  positions {r['positions'][0]:>6} ..: {r['passes']} passes, {r['tok_s']} tok/s")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
