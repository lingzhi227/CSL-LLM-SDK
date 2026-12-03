"""Run one workload through the host loop and compare with its expected ids.

    python models/qwen38/host/generate.py --model MODEL_DIR --workload models/qwen38/host/workloads/sunny_morning.json \
        --device reference --reference models/qwen38/reference --tensors models/qwen38/reference/tensors.json --out result.json

Devices: `reference` (host/ref_device.py, CPU, torch), `emu` (host/emu_device.py: numpy
emulator of the engine's numerics, `--emu-cache` from `python3 -m host.emu_device prepare`) and
`wafer` (CS-3, host/wafer_device.py: a gen/wafer.py plan + artifact). With a gen/wafer.py --head plan
the wafer makes the token itself (one launch and a 1-word read per position) and the host head is
not loaded (`--check-head` also runs it on the wafer's last h). With a --head --embed plan (the closed
token loop) the host writes the prompt once, launches one f_run per position and reads the tokens back. `--head-order engine` gives the host
head the wafer head's order (the emulator run to compare a wafer run with). `--trace FILE.npz` records h after every layer at every
position (bf16 bits, `h[position]` of shape (64, 5120)) for per-layer comparisons.

KV format of the reference device: `--kv bf16` (default, the official bf16 cache) or `--kv fp8` (the
device's FP8 KV codec, ref/kv_pages.py via host/kv_codec.py: the model as the engine defines it).

Oracle mode: `--force RUN.json` feeds that run's generated ids instead of the argmax
and reports the first step where the run's token is not among this device's
tied-maximum ids (host.loop.tie_aware_divergence); use it with the reference device
to gate a wafer run on its own prefix.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from host.checkpoint import Checkpoint                                             # noqa: E402
from host.config import ModelConfig
from host.loop import GATE_DELTA, compare, gate_divergence, generate, tie_aware_divergence
from host.ref_device import KV_FORMATS
from host.vocab import Embedding, Head


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--device", choices=["reference", "emu", "wafer"], default="reference")
    p.add_argument("--plan", type=Path, help="wafer: plan.json of the gen/wafer.py program")
    p.add_argument("--artifact", help="wafer: the compiled artifact (CS-3)")
    p.add_argument("--mode", choices=["hw"], default="hw", help="wafer: CS-3 only (framework/tools/alcf_job.py passes --mode hw)")
    p.add_argument("--emu-cache", type=Path, help="emu: prepared cell tiles (python3 -m host.emu_device prepare)")
    p.add_argument("--emu-plan", type=Path, help="emu: region plan.json of the reduction orders (default: production)")
    p.add_argument("--emu-layers", type=int, help="emu: only the first N layers (region test vectors; use with --force)")
    p.add_argument("--emu-fold", action="store_true", help="emu: folded RMSNorm numerics (docs/speed-path.md §3)")
    p.add_argument("--trace", type=Path, help="npz of h after every layer at every position")
    p.add_argument("--reference", type=Path, help="models/qwen38/reference")
    p.add_argument("--tensors", type=Path, help="models/qwen38/reference/tensors.json")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--kv", choices=KV_FORMATS, default="bf16",
                   help="reference: KV cache format (fp8 = the device's E4M3 + E8M0-per-32-dims codec)")
    p.add_argument("--stream-head", action="store_true", help="no resident f32 lm_head copy (saves 5 GB of RAM)")
    p.add_argument("--head-order", choices=["host", "engine"], default="host",
                   help="host/vocab.Head order: numpy's, or the on-wafer head's (bit-exact with the device)")
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--ignore-eos", action="store_true",
                   help="wafer closed loop: run every pass of the budget (length tests); the ids are cut at EOS as usual")
    p.add_argument("--force", type=Path, help="oracle mode: a run's result JSON whose generated ids are fed")
    p.add_argument("--check-head", action="store_true",
                   help="wafer with the head on it: also run the host head (--head-order) on the wafer's last h")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.kv != "bf16" and a.device != "reference":
        p.error("--kv applies to the reference device")

    work = json.loads(a.workload.read_text())
    cfg = ModelConfig.load(a.model)
    ckpt = Checkpoint(a.model)
    embedding = Embedding(ckpt)
    on_wafer = a.device == "wafer" and bool(json.loads(a.plan.read_text())["wafer"].get("head"))
    head = None
    if not on_wafer or a.check_head:          # a wafer with the head reads the token from the wafer
        head = Head(ckpt, cfg, resident=not a.stream_head, order=a.head_order)
        log(f"head ({a.head_order} order) loaded in {head.load_seconds:.1f} s")
    if a.device == "reference":
        from host.ref_device import ReferenceDevice
        t0 = time.monotonic()
        device = ReferenceDevice(a.model, a.reference, a.tensors, threads=a.threads, trace=a.trace is not None,
                                 kv=a.kv)
        log(f"reference device loaded in {time.monotonic() - t0:.1f} s (KV {a.kv})")
    elif a.device == "emu":
        from host.emu_device import EmuDevice
        t0 = time.monotonic()
        emu_plan = None
        if a.emu_plan:
            from gen.mlp import plan_from_json
            emu_plan = plan_from_json(json.loads(a.emu_plan.read_text()))
        device = EmuDevice(a.model, a.emu_cache, trace=a.trace is not None, plan=emu_plan, n_layers=a.emu_layers,
                           fold=a.emu_fold)
        log(f"emulator loaded in {time.monotonic() - t0:.1f} s")
    close = None
    if a.device == "wafer":                     # CS-3: the program loaded, every region's weights uploaded
        from host.wafer_device import open_wafer
        t0 = time.monotonic()
        device, close = open_wafer(a.plan, a.artifact, ckpt, log=log)
        wafer_load = dict(device.load_summary(), total_s=round(time.monotonic() - t0, 1))
        log(f"wafer loaded in {wafer_load['total_s']} s: {wafer_load}")

    force = json.loads(a.force.read_text())["generated_ids"] if a.force else None
    try:
        if a.device == "wafer" and device.embed:     # the closed token loop: the host only launches
            assert force is None and not a.check_head, "the closed loop runs the wafer's own tokens"
            result = device.generate_closed(work["prompt_ids"], a.max_new_tokens or work["max_new_tokens"],
                                            cfg.eos_ids, ignore_eos=a.ignore_eos)
            log(f"closed loop: {len(result['generated_ids'])} tokens, {result['passes']} passes in "
                f"{result['host_s']:.3f} s ({result['host_ms_per_pass']:.2f} ms per pass), "
                f"{result['cycles_per_pass']['median']:.0f} cycles per pass on the wafer")
        else:
            result = generate(device, embedding, head, work["prompt_ids"],
                              a.max_new_tokens or work["max_new_tokens"], cfg.eos_ids, force_ids=force, log=log)
        if a.device == "wafer" and device.handoff:   # the last pass's cycles from the heads' TSCs
            plan_json = json.loads(a.plan.read_text())
            result["wafer_cycles"] = device.pass_cycles(len(plan_json["kinds"]))
            log(f"last pass cycles: {result['wafer_cycles']}")
    finally:
        if close is not None:
            close()                             # release the system
    expected = work.get("expected_ids")
    if force is not None:
        first = tie_aware_divergence(force, result)
        gate_first, near = gate_divergence(force, result)
        result.update(oracle_for=str(a.force), tie_aware_pass=first is None, first_divergence=first,
                      gate_pass=gate_first is None, gate_first_divergence=gate_first, gate_near_ties=near,
                      gate_delta=GATE_DELTA)
        log(("forced run agrees (tie-aware)" if first is None else f"strict tie-aware: diverges at generated index {first}")
            + (f"; gate (near-tie {GATE_DELTA}): pass, near-ties at {near}" if gate_first is None else
               f"; gate (near-tie {GATE_DELTA}): FAIL at generated index {gate_first}"))
    elif expected is not None:
        first = compare(result["generated_ids"], expected)
        result.update(matches_expected=first is None, first_divergence=first)
        log("matches expected" if first is None else f"differs from expected at generated index {first}")
    result.update(workload=work["name"], device=a.device, head="wafer" if on_wafer else a.head_order)
    if a.device == "wafer":
        result["wafer_load"] = wafer_load       # program load + every upload; the cells' load per region
    if on_wafer and a.check_head:
        result["head_check_agrees"] = all(s["head_check"]["agrees"] for s in result["steps"] if "head_check" in s)
    if a.device == "reference":
        result.update(kv=a.kv, kv_fp8_writes=device.kv_writes)
    if a.trace is not None:
        import numpy as np
        np.savez_compressed(a.trace, **{f"h{p}": v for p, v in sorted(device.trace.items())})
        result.update(trace=str(a.trace))
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result.get("tie_aware_pass", result.get("matches_expected", True)) else 1


if __name__ == "__main__":
    sys.exit(main())
