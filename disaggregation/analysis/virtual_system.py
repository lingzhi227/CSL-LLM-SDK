#!/usr/bin/env python3
"""The virtual disaggregated system (prefill on a GPU, decoding on the wafer), run V2 of 4 December 2026: what the stages really took, and what the same work would take over
other links.  Time until the wafer can feed the last prompt token; the wafer reading the prompt itself is the thing to beat.  Writes data/derived/virtual_system.csv.

real            wall clock of every stage as it ran: Hugging Face prefill and export on one A100 80 GB, files, relay through a laptop logged in to both sites, files, conversion, SDK copies
virtual, SDK    vLLM's measured prefill on one A100 40 GB, the state streamed layer by layer over 100 Gb/s (ASSUMED 12.5 GB/s, 10 us), then the SDK host path as measured.  Files and the
                layout conversion are left out: an engineered system would not have them
virtual, direct the same without the SDK host path: the link ends in the wafer's memory (ASSUMED; that is what an RDMA path like the vendor's would do)
The virtual columns contain measured and modelled parts; the table says which."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vdd.clock import LINKS, Item, Stage, replay            # noqa: E402


def main():
    v = json.load(open(ROOT / "data/cs3/v2-001.json"))
    own = {r["prompt_file"][:-5]: r for r in v["self_transfer"]}
    relay = {r["prompt"]: r["seconds"] for r in json.load(open(ROOT / "data/gpu/relay-001.json"))["rows"]}
    vl = {r["context"]: r["ttft_s"] for r in json.load(open(ROOT / "data/gpu/g1-oss-40-001.json"))["rows"] if r["batch"] == 1}
    near = {"long_8000": 8192, "long_32000": 32768, "long_130000": 130000}
    out = []
    for name, ctx in near.items():
        o = own[name]
        n = o["state_bytes"]
        items = [Item(f"layer.{i}", n // 12) for i in range(12)]
        pre, link = vl[ctx], LINKS["100 GbE RoCE"]
        gpu = Stage("gpu", seconds={i.name: pre / 12 for i in items})                              # the layers leave one after the other
        load = Stage("sdk", seconds={i.name: o["seconds"]["wafer_load"] / 12 for i in items})
        r = dict(prompt=o["prompt_tokens"], state_MB=round(n / 1e6), wafer_reads_it_itself_s=round(o["prefill_cycles"] / 749e6, 2), gpu_prefill_vllm_s=round(pre, 2),
                 virtual_sdk_s=round(replay([gpu, Stage("net", **link), load], items)["seconds"], 2), virtual_direct_s=round(replay([gpu, Stage("net", **link)], items)["seconds"], 2))
        f = ROOT / f"data/gpu/g6-export-80-001_{name}.json"
        if f.exists():
            g, w = json.load(open(f)), next(x for x in v["results"] if x["prompt_file"] == name + ".json")
            st = dict(real_gpu_prefill_hf_s=g["prefill_s"], real_gpu_to_files_s=round(g["to_cpu_s"] + g["save_s"], 2), real_network_s=relay[name], real_open_and_check_s=w["seconds"]["open_state"],
                      real_convert_s=w["seconds"]["convert"], real_wafer_load_s=w["seconds"]["wafer_load"])
            r.update(st, real_total_s=round(sum(st.values()), 1))
        out.append(r)
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(ROOT / "data/derived/virtual_system.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
