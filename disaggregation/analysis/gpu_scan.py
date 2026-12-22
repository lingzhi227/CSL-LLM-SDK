#!/usr/bin/env python3
"""Measured KV-scan times on A100s (data/gpu/g2-*.json): the best implementation per model, card, batch and context, against the lower bound
the first estimate used.  Writes data/derived/gpu_scan.csv."""
import csv
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK = {"40": 1555e9, "80": 2039e9}


def load():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data/gpu/g2-*.json"))):
        if not Path(f).name.startswith(("g2-scan", "g2-cuda")):     # sweeps, mixers and so on have other formats and other readers
            continue
        d = json.load(open(f))
        card = "80" if "80GB" in d["device"] else "40"
        for r in d["rows"]:
            how = "cuda kernel" if r["variant"] == "cuda" else f"pytorch {r['variant']}, {r.get('mode', 'eager')}"
            rows.append(dict(run=Path(f).stem, card=card, model=r["model"], batch=r["batch"], context=r["context"], how=how, blocks_per_warp=r.get("blocks_per_warp", ""),
                             kv_bytes=int(r["kv_bytes"]), kernel_us=r["pipelined_us"], handshake_us=r["handshake_us"]))
    return rows


def best(rows, key="handshake_us"):
    out = {}
    for r in rows:
        k = (r["card"], r["model"], r["batch"], r["context"])
        if k not in out or r[key] < out[k][key]:
            out[k] = r
    return out


def scan_us(table, card, model, T, batch=1, key="handshake_us"):
    """Best measured time at context T, linear between measured contexts."""
    pts = sorted((k[3], v[key]) for k, v in table.items() if k[:3] == (card, model, batch))
    if not pts or T > pts[-1][0]:
        return None
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if a <= T <= b:
            return x + (y - x) * (T - a) / (b - a)
    return pts[0][1]


def main():
    rows = load()
    t = best(rows)
    with open(ROOT / "data/derived/gpu_scan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["card_GB", "model", "batch", "context", "lower_bound_us", "best_kernel_us", "best_handshake_us", "best_implementation", "blocks_per_warp", "kernel_over_bound",
                    "pytorch_eager_kernel_us", "pytorch_graph_kernel_us"])
        for (card, m, B, T), r in sorted(t.items()):
            lb = r["kv_bytes"] / PEAK[card] * 1e6
            alt = {h: min((x["kernel_us"] for x in rows if (x["card"], x["model"], x["batch"], x["context"]) == (card, m, B, T) and x["how"].endswith(h)), default="") for h in ("eager", "graph")}
            w.writerow([card, m, B, T, round(lb, 1), r["kernel_us"], r["handshake_us"], r["how"], r["blocks_per_warp"], round(r["kernel_us"] / lb, 2), alt["eager"], alt["graph"]])
            if B == 1 and T >= 1024:
                print(f"{card} GB {m:17s} {T:7d}  bound {lb:7.1f}  best kernel {r['kernel_us']:8.1f} (x{r['kernel_us'] / lb:4.1f})  handshake {r['handshake_us']:8.1f}  {r['how']} {r['blocks_per_warp']}   eager {alt['eager']} graph {alt['graph']}")


if __name__ == "__main__":
    main()
