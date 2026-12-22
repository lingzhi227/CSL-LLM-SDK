# Developer guide

How the source is organized, how to regenerate, check, compile and run the program, how to test without hardware,
and what we learned about keeping compile time under control. Commands run from
`models/qwen38/`; those that start with `framework/` run from the repository root.

## 1. Map of the source

**Device programs (`csl/`).** 46 files of this model, and five shared ones of the repository:

| Directory | Programs |
|---|---|
| `csl/mlp/` | the region's PEs: `head.csl` (residual stream, RMSNorm, quantization, hand-off), `cell.csl` (the FP8 tiles of all 16 layers and the embedding table's rows), `rowend.csl` (row-end work of every block), `normroot.csl`, `relay.csl`, `idle.csl`, `idle_holder.csl`, and `qwen_math.csl` |
| `csl/gdn/` | the Gated DeltaNet band (`region_vz_ver.csl`, `region_qk_ver.csl`, `region_ba.csl`), the state PEs (`region_state_ver.csl`), the position tag's relay (`tag_relay.csl`) and their math modules |
| `csl/attn/` | the attention band (`region_band.csl`), the paged KV cache (`cache_kv.csl`, `softmax_kv.csl`, `kv_fill.csl`) and their math modules |
| `csl/lmhead/` | the vocabulary head (`head.csl`, `cell.csl`, `rowend.csl`) and its corner with the token loop (`corner.csl`, `verdict.csl`) |
| `csl/mtp/` | the MTP region (`cell.csl`, `rowend.csl`, `loader.csl`, `lane_rx.csl`) |
| `csl/lib/` | this model's shared modules: `fp8.csl` (quantize, decode), `lut.csl` (SiLU and gate tables), `headnorm.csl`, `handoff.csl`, `postag.csl`, `ring_slot.csl`, `cellload.csl` (memcpy-free cell load), `embed_holder.csl`, `embed_decode.csl`, and the stand-ins `no_memcpy.csl`, `no_embed.csl` that `mlp/cell.csl` selects at compile time |
| `framework/csl/lib/` | the repository's: `collectives.csl` (multicast, chain and tree reductions), `reduce_op.csl`, `runctl.csl` (launches and passes), `vecmath.csl`, `prof.csl` (optional stage stamps) |

Every CSL file starts with a header comment: what the PE does, which colors and queues it uses, the order of its
dataflow and its completion signal.

**Generators (`gen/`).** Plain Python (no numpy, no SDK). Each emits a `layout.csl` and a `plan.json`; the host
rebuilds the geometry from `plan.json`, so a compiled layout and its plan belong together.

| File | Builds |
|---|---|
| `gen/mlp.py` | one region: roles, tile shapes, colors, queues, collectives, the GDN band area (`gen/region_band.py`, `gen/gdn.py`, `gen/gdn_band.py`), the attention area (`gen/region_attn.py`, `gen/attn_band.py`, `gen/attn.py`, `gen/kv_pool.py`), the position tag (`gen/ptag.py`) and the memcpy-free cells (`gen/mcfree.py`) |
| `gen/lmhead.py` | the vocabulary head |
| `gen/embed.py` | the embedding table |
| `gen/wafer.py` | the wafer: four region copies in a snake, the hand-offs (`gen/handoff.py`), the head, the table, the idle PEs |
| `gen/collectives.py` | the color registry, line collectives (multicast, chain and tree reductions), routes and their checks |
| `gen/weights.py` | checkpoint tensors -> per-PE words (shared by the uploads, the emulator and the tests) |
| `gen/floorplan.py` | rectangle helpers that `gen/wafer.py` uses, and the floorplans (the release's is `v3p-final-b16-trim`) |

**Host (`host/`), references (`ref/`), service (`serve/`).** See [architecture, section 9](architecture.md#9-the-host-side).
`ref/` holds numpy models of every device program in the engine's exact operation order; the device is bit-exact
with them. `host/emu_device.py` runs the 64 layers with those models (the emulator), and `host/ref_device.py` runs
the pinned Transformers reference.

**Tools (`tools/`).**

| Tool | Does |
|---|---|
| `tools/build_rc3.sh` | regenerates the release program and checks it against the release (layout, plan, compile key, the host's load inputs) |
| `framework/tools/compile.py`, `framework/tools/compile_key.py`, `tools/plan_digest.py` | compile the program on the cluster from a checkout; a layout's compile key; a plan's version-independent digest |
| `tools/embed_parts.py`, `tools/embed_raws.py` | the embedding plan (which holder keeps which rows, the routes); its input from the checkpoint |
| `tools/check_main.py` | generates the release's region, head and MTP region and checks their protocols; `--link` also link-checks them |
| `tools/ci_integrated.py` | the whole wafer: generation, link, routes, protocols, the MTP lanes and the memory budget (~45 minutes) |
| `tools/mtp_draft_check.py`, `tools/mtp_session_report.py` | a CS-3 session's drafts against the reference MTP; its tokens per pass and decode rate |
| `framework/tools/mini_link.py` | links one PE of every program class with `cslc` in minutes and reports the stack room (`framework/tools/sram_classes.py`, `framework/tools/elf_inventory.py`) |
| `framework/tools/alcf_job.py` | ALCF jobs: compile on the cluster (with an artifact cache), run a test on a CS-3, simulations on the user node, fetch the results |
| `tools/make_release.py` | assembles and checks a researcher release on ALCF |
| `tools/make_workload.py`, `tools/make_chat_turns.py` | build `host/workloads/*.json` from chat messages with the checkpoint's template and tokenizer |

## 2. Environment

| For | Needs |
|---|---|
| generators, `build_rc3.sh`, `check_main.py` | Python 3.10 or newer, standard library only (the ALCF user node's python3 3.11 works). The layout is the same with any of them; `plan.json`'s cycle estimates can differ in the last digit (Python 3.12 changed how `sum()` adds floats), so plans are compared with `tools/plan_digest.py` |
| host code, emulator, stub tests | Python 3 with numpy and jinja2 (`tests/check_tokenizer.py` also `tokenizers`) and the checkpoint |
| link check, simulator | Cerebras SDK 2.10.1 (`cslc`, `cs_python`; `CSLC` or `--sdk` point at it, default `~/cerebras/sdk/2.10.1`). `cs_python` runs in a container that mounts only the working directory: set `SINGULARITY_BIND` for a checkpoint elsewhere |
| CS-3 runs | an ALCF account with CS-3 access and the SDK 2.10 client (`cerebras_sdk`, `cerebras_appliance` 2.10.0) on the user node |
| the CPU-reference gate | torch, `tokenizers`, about 30 GB of RAM; the reference is in [`reference/`](../reference/PROVENANCE.md) |

The SDK itself is not part of this repository.

## 3. Generating the program

```sh
sh tools/build_rc3.sh
```

runs the generators of the release and checks the result against the release (about 25 minutes, most of it the
embedding plan):

```sh
K=gmgmgmamgmgmgmamgmgmgmamgmgmgmam      # per region: 3 x (GDN, MLP) then (attention, MLP), 4 times
python3 gen/mlp.py --W 320 --H 544 --gdn $K --centre --attn-NR 136 --mcfree --embed-cells 603 --embed-idle 10616 \
    --pos-tag --embed-rt --mtp-k 3 --loop-tag --cell-share-tiles --cell-lean-load --head-q-share --dsr-diet \
    --attn-band-diet --attn-pipe --out debug/ib/region
python3 gen/lmhead.py --prod --out debug/ib/head
python3 gen/mtp.py --NR 208 --loop --wafer --kv-window --out debug/ib/mtp-w
python3 tools/embed_parts.py --placement v3p-final-b16-trim --region-plan debug/ib/region/plan.json \
    --raws tools/data/embed-raws.json --far-bands tools/data/v3p-final-b16-trim-bands.json \
    --out debug/ib-cache/emb-ab7b8a75b319e15e
python3 gen/wafer.py --region debug/ib/region --head debug/ib/head --embed-cells debug/ib-cache/emb-ab7b8a75b319e15e \
    --mtp debug/ib/mtp-w --out debug/ib/wafer --cols 2 --rows 2 --handoff --lanes 3 --floorplan v3p-final-b16-trim \
    --far-bands tools/data/v3p-final-b16-trim-bands.json --pipeline --verify 3 --self-check
```

The output paths are part of the result: the layout reaches the PE programs through relative paths
(`../../../csl/...`), `plan.json` records the head's, the MTP region's and the embedding plan's directories, and
the compile key hashes the layout's path. They are the paths of the build that was compiled.

| Output | Check |
|---|---|
| `debug/ib/wafer/layout.csl` | sha256 `3d790e6efda0e4dea2739d6e0c3cc54cb75eafbca37b7e9876a532835172fe83`; the whole program: `program.json`, checked by `framework/tools/compile_key.py models/qwen38` |
| `debug/ib/wafer/plan.json` | `tools/plan_digest.py` `ad144efbd74be6827090002482c354bdf6dbd4f10e841eb94700ae2000364e3b`: the floats rounded to 9 digits, because the cycle estimates in a plan differ in their last digit between Python versions before and after 3.12 |
| `debug/ib/mtp-w/plan.json` | sha256 `beafe539a7430bc2e345a882c3a6c43e487093033fd0b1c1ed9bf118ce345779` (read by the host at load) |
| `debug/ib-cache/emb-ab7b8a75b319e15e/spec.json` | sha256 `f7096cb951eeac68f58284d26d03802770ae5bb674bdb169fe3c7a52bce77fd8` (read by the host at load) |

`tools/data/embed-raws.json` is the embedding plan's input from the checkpoint; `tools/embed_raws.py --model M`
recomputes it. Generator options that the release does not use stay available (`--attn-kv f16`, `--fold`,
`--profile`, smaller regions for the simulator). Some outputs need PE programs that are not in this repository:
programs of options the release does not use, and the component generators run as scripts (`python3 gen/gdn.py`,
`gen/gdn_band.py`, `gen/attn.py`, `gen/attn_band.py`, `gen/kv_pool.py`), whose standalone test programs use
feeder and probe PEs of the development tree's component tests. Imported as modules, as the region generator does,
they need nothing else.

**Before changing anything in `gen/` or `csl/`,** run `python3 tools/check_main.py` (seconds): every program must
still generate. `tools/ci_integrated.py` checks the whole wafer.

## 4. The link check

The generators catch geometry, color and route errors, but not link or memory failures: a PE program that does not
fit its 48 KB, or leaves too little stack. A full-wafer compile finds those only at its end, after two hours or more.
`framework/tools/mini_link.py` finds them in minutes:

```sh
python3 framework/tools/mini_link.py models/qwen38/debug/ib/wafer/layout.csl --fast --min-stack 512
python3 tools/check_main.py --link          # every program of the release
```

It walks the layout as `cslc` would, collects every distinct (program, parameters) class, and links a small layout
with one PE of each class. A PE's memory depends only on its program and its parameters, not on its routes or its
position, so the stack room it reports equals the full link's. The release program has 3,078 classes; its fullest
variant leaves 528 B of stack (rc2). Keep at least 512 B.

## 5. Compiling on the cluster

A full-wafer program compiles on the cluster's management node through `cerebras.sdk.client.SdkCompiler`, not on a
workstation. The release was compiled with

```
--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --memcpy --channels=1 --params=MEMCPYH2D_DATA_1_ID:10
```

(the last parameter names the color on which the heads stream the memcpy-free cells' weights) and a 48 GB memory
request, in 1.5 to 2.5 hours. From a checkout on the user node, `framework/tools/compile.py` does it with the SDK
client ([running on ALCF, section 1c](running-on-alcf.md#1-set-up-once)). From a development machine,
`framework/tools/alcf_job.py` does it with an artifact cache:

```sh
python3 framework/tools/alcf_job.py submit rc3-build-001 --layout models/qwen38/debug/ib/wafer/layout.csl \
    --flags=--params=MEMCPYH2D_DATA_1_ID:10 --compile-mem 48 --compile-only
```

It ships the committed tree (`git archive HEAD` of this repository) plus the layout's directory to a fresh run
directory on ALCF and starts a detached job there. The job:

1. computes the **compile key**: a hash of the `.csl` files the layout reaches (its programs and, recursively,
   their imports; path and bytes), the layout path, the flags and the SDK name (`KEY_FN` in the tool,
   `framework/tools/compile_key.py`);
2. reuses a cached artifact with that key if there is one; waits if another run is building the same key; or
   compiles and adds the artifact to the cache;
3. for a run (not `--compile-only`), takes a CS-3 slot and runs the test with `--mode hw --artifact ...`, under a
   watchdog that stops the client if its log stalls (time waiting in the cluster queue does not count, the program load has its own limit).

`--reuse-only` fails instead of compiling (use it for a test-only change), `--no-reuse` forces a build, `status`
shows a run, `fetch` copies its result files to `runs/NAME/`, `rerun` runs the test again on the same artifact.
Any change to a `.csl` file the layout reaches, even a comment, means a new compile; other `.csl` files, Python,
tests and docs do not change the key.

The tool reads its site settings from the environment ([running on ALCF, section 1](running-on-alcf.md#1-set-up-once)):
`CSL_ALCF_SESSION` (a session helper: `sh HELPER host CMD` runs CMD on `cer-usn-01` over an SSH connection you
opened and authenticated; the tool never logs in), `CSL_ALCF_PROJECT` (required: your directory on ALCF),
`CSL_ALCF_PYTHON` (required to submit: your SDK client's python), `CSL_ARTIFACT_CACHE`, `CSL_CS3_SLOTS`,
`CSL_SIM_NODES`, `CSL_PACK_VIA`. The tool's docstring describes each, and a command that misses a required
one stops with a message naming it. (The records in `evidence/` were made with the authors' own settings, whose
paths they show.)

**The release's identity** is in `program.json`. The release `rc3` was compiled in its own repository, where its key was
`3e9bf3e12a6464cc3d63a6d087d84ed1`. Here five shared modules moved to `framework/csl/lib/`, which changes import paths and so the key, but not the
program: the layout is byte-identical and the `content` digest (the program without its files' places) is the same. Compiled from a checkout of this
repository (2026-12-03, 2.5 hours on a shared cluster), all 16,057 PE programs load the same bytes as the released ones, and the files that place them
on the wafer are equal (`framework/tools/compare_artifacts.py` compares the programs).

## 6. Running on the CS-3

`host.generate` runs one workload in the closed loop and records the tokens and every pass's cycles:

```sh
python3 framework/tools/alcf_job.py submit rc3-sunny-001 --layout models/qwen38/debug/ib/wafer/layout.csl \
    --flags=--params=MEMCPYH2D_DATA_1_ID:10 --compile-mem 48 --load-limit 2700 --watchdog 600 --deadline 3600 \
    --include models/qwen38/debug/ib/mtp-w/plan.json --include models/qwen38/debug/ib-cache/emb-ab7b8a75b319e15e/spec.json \
    --test "models/qwen38/host/generate.py --model $QWEN38_MODEL \
            --workload models/qwen38/host/workloads/sunny_morning.json --device wafer \
            --plan models/qwen38/debug/ib/wafer/plan.json --out result-sunny.json"
python3 framework/tools/alcf_job.py status rc3-sunny-001
python3 framework/tools/alcf_job.py fetch rc3-sunny-001
```

A job gets the committed tree, the layout's directory and what `--include` names: here the two generated files that the host reads at the load.

The program load takes about 20 minutes (170 s plus 0.06 s for each of the 16,057 programs) and the client prints nothing during it: `--load-limit` is its limit, and
`--watchdog` counts only after it. `tests/session_hw.py` runs the session test (turns, idle hold, stop, on-chip resets, `--long` to the
context limit). On a user node with the SDK client, the same commands run directly with `--mode hw --artifact
cs_*.tar.gz`.

`host.generate` exits non-zero for `sunny_morning` on an FP8-KV build: its expected ids are the bf16-KV
reference's, which differs at an exact tie (generated index 15). Judge FP8-KV runs with the gate (section 8).

## 7. Tests without hardware

| Test | Checks | Needs |
|---|---|---|
| `python3 tests/test_session.py` | the resident session on the corner model: turns, the context limit, long prompts, stop, hold, reset and reload, timing | numpy |
| `python3 tests/test_serve.py --model M` | chat template and tokenizer against the reference's ids, the scheduler, HTTP and SSE, the Responses API, on mock devices | numpy, jinja2, the checkpoint's tokenizer files |
| `python3 tests/test_service.py --model M` | the service on the stub session: resident turns, the context limit, stop and cancel, the reload policy, HTTP, the launcher as a process | as above |
| `python3 tests/check_tokenizer.py --model M` | `serve/bpe.py` against Hugging Face `tokenizers` | `tokenizers` |
| `python3 tests/dry_load.py --plan debug/ib/wafer/plan.json --model M` | the host side of a CS-3 load against a stand-in runtime: packs all of it (about 32 GB) and checks every transfer's shape and rectangle, then a reset (4 minutes on the ALCF user node, longer with the checkpoint on a network disk; the checkpoint is memory-mapped) | numpy, the checkpoint |
| `cs_python tests/test_region_gdn.py --plan PLAN` | a region program, a wafer of regions, the head and the closed loop at reduced size in the SDK simulator, bit for bit against `ref/` | SDK |

Each prints a JSON verdict (`--out` for a file). The recorded results of the release are `tests/result-*.json`.

The simulator test runs a region, or a reduced wafer with the head and the closed loop, at small size. Expect it
to be slow: the SDK simulator models every PE cycle by cycle. In a check of this release on a 36-core workstation
(the simulator's default 4 threads), a single 16 x 34 region compiled in 16 s and the reduced closed loop below in
67 s, but the closed loop's start-up (`f_init`) alone did not finish within an hour. Run these on a machine you can
leave for hours, or on the ALCF user node with `framework/tools/alcf_job.py sim` (see its docstring), and raise `--threads`
where the machine allows.

```sh
# one region with a GDN and an MLP layer (16 x 34 PEs)
python3 gen/mlp.py --W 16 --H 34 --gdn gm --out debug/r16 --compile
cs_python tests/test_region_gdn.py --plan debug/r16/plan.json --passes 2

# the closed loop at reduced size: one region of 16 x 136 PEs with attention, a reduced head and table
python3 gen/mlp.py --W 16 --H 136 --gdn gmgmgmam --attn-NR 8 --out debug/cl/region
python3 gen/lmhead.py --C 7 --K 40 --D 256 --R 6 --M 32 --V 180 --reserve 0 --out debug/cl/head
python3 gen/embed.py --prod --rows 9 --heads 0:16 --extras 16: --xtok 37 --NX 5 --NTAB 160 --L 3 \
    --body --out debug/cl/embed                # a 16-slice table under the region's 16 heads
python3 gen/wafer.py --region debug/cl/region --cols 1 --rows 1 --handoff --lanes 1 \
    --head debug/cl/head --embed debug/cl/embed --embed-y 138 --out debug/cl/wafer --compile
cs_python tests/test_region_gdn.py --plan debug/cl/wafer/plan.json --passes 5
```

The faster checks of the device programs are the link check (section 4) and `tools/build_rc3.sh`.

The test's docstring lists its options (passes, positions, the loop and reset modes).

## 8. The CPU-reference gate

`tests/long_oracle.py` teacher-forces a run's tokens through the CPU reference and applies both rules
([numerics and quality](numerics-and-quality.md#3-the-cpu-reference-gate)):

```sh
python3 tests/long_oracle.py --model M --reference reference --tensors reference/tensors.json \
    --kv fp8 --run RESULT.json --out ORACLE.json
```

The defaults are the release setting (chunks of 256, 14 threads); a result is reproducible only at its own setting.
`--prompt WORKLOAD.json --prefix-cache DIR` builds the prompt's part ahead of the run (it depends only on the prompt),
so the gate after the run processes only the chunks with generated positions: about 16 minutes instead of an hour for
a 16K-token prompt. `--run` also takes a session test's conversation.

The emulator gives the engine's own tokens without hardware:

```sh
python3 -m host.emu_device prepare --model M --cache CACHE        # once: the cell tiles of 64 layers, ~25 GB
python3 -m host.generate --model M --workload host/workloads/sunny_morning.json --device emu \
    --emu-cache CACHE --out emu.json
```

## 9. Packaging a release

`tools/make_release.py` assembles a release directory on ALCF from a commit and a compiled artifact (it runs its
commands on the user node through `QWEN38_ALCF`, default `ssh cer-usn-01`). The release goes to `--base` or
`QWEN38_RELEASE_BASE`, and the checkpoint is `--model` or `QWEN38_MODEL`; both are required, and
[running on ALCF, section 1](running-on-alcf.md#1-set-up-once) has the whole sequence:

```sh
C=/path/on/ALCF/to/CSL-LLM-SDK              # the clone that generated and compiled the program; the two commands run from the repository root
python3 models/qwen38/tools/make_release.py build rc3 --commit HEAD --plan $C/models/qwen38/debug/ib/wafer/plan.json \
    --artifact $C/artifacts/qwen38/cs_XXXX.tar.gz --host-input-ref $C/models/qwen38 \
    --venv-from /path/to/your/sdk-2.10-venv --prepare "sh tools/build_rc3.sh" [--group GROUP]
python3 models/qwen38/tools/make_release.py check rc3          # permissions, no reads outside the release, the host inputs, dry load, stub run
```

`code` replaces only the code of an existing release (host-side fixes, same artifact).

## 10. What compiles cost, and how we kept it down

A full-wafer compile takes 80-150 minutes on the cluster, depending on its load, and a program load another
10-20 minutes, so one hardware iteration of the whole program is about three hours with the CPU gate. What helped:

* **Build the whole program only at milestones.** Collect all pending device-side changes into one build. Verify
  everything else at region level (a region compiles in under 30 minutes) or in the simulator.
* **Never recompile for host-side or test changes.** The compile key and the artifact cache make a test-only change
  reuse the existing artifact (`--reuse-only`).
* **Make protocol and test parameters run-time data**, not compile-time constants: ring sizes (up to a maximum),
  prompt length, EOS ids, the KV capacity in use, test and debug switches. Each release candidate is then built once,
  at the maximum values.
* **Link-check before every full compile** (`framework/tools/mini_link.py`): a link failure then costs minutes, not hours.
* **CPU for the compiler:** four times the cores (16 instead of 4) bought only 17 % on a full-size region, on a shared
  management node; the default stays at 4.
* **Load time grows with the number of distinct PE programs.** Every distinct set of per-PE constants (routes, roles)
  is its own ELF; a variant with 17,724 ELFs took 18 minutes to load. Turning per-PE constants into data the PE reads
  at start-up would cut both compile and load time ([future work](future-work.md)).

## 11. Conventions and WSE-3 rules

* **One source of truth per decision.** Geometry, colors, queue IDs and task IDs are decided once in `gen/` and
  passed to CSL as parameters; CSL files have no magic numbers.
* **WSE-3 rules:** one receive direction per color per PE; each output queue is bound to one color; queues 0-1 and
  colors 20-23 belong to memcpy; the command stream is a per-PE fence (unblock it only after the local work is done).
* **Give every asynchronous operation that can overlap another its own microthread** (`.ut_id`). The default
  microthread is the queue ID, so an input queue N and an output queue N in flight together collide.
* **No f32 FMA in hot loops:** `@fmacs` is 3.6 times slower than `@fmachs` (f16 operands, f32 accumulation).
* **Numerics:** the original model's (section 1 of [numerics](numerics-and-quality.md)); any deliberate deviation is
  documented with its effect.
* **Test every kernel in the simulator against `ref/` before it runs on hardware.** Record cycles from the device's
  cycle counter, not wall time.
* **Debugging a stall:** in the simulator a real deadlock stops by itself ("no data movement"); a run still going is
  busy, not stuck. Use the SDK's trace output and `<debug>` / `<simprint>` instrumentation on a small run rather than
  guessing; trace coordinates are physical (program x + 4, y + 1).

Measured CS-3 constants that the cost models use: 2.0-2.33 cycles per hop, about 57 cycles for a task round trip,
about 12 cycles per receive-add-forward stage of a reduction chain, `@fmachs` 0.57 cycles per element, the FP8 tile
decode plus FMA 1.61 cycles per weight, a host launch 0.56 ms.

## 12. Design notes and provenance in comments

The source comments cite the design notes in this repository by name and section, for example `docs/lmhead.md §7`;
the [overview](overview.md#documentation) lists them. Comments that cite `docs/integrated-build.md`,
`docs/pipeline.md` or `docs/dataflow.md` refer to development notes that are not published: the integrated build
(the MTP region, its lanes, the two-source head and the draft chain), region pipelining and the block dataflow.
[Architecture](architecture.md) sections 6 and 11 summarize what the release builds from them. The notes are the development notes edited for outside
readers: process history is removed, and parts about work that is not in the release are shortened and say so.
The CSL files keep their comments unchanged, because any change to a `.csl` file changes the compile key; where a
CSL comment describes an option of the development tree (for example `--mtp-k`), the note it cites explains the
difference.

Comments and notes also name the experiment or CS-3 run that established a number, for example `kv-pages-hw-001`.
Those are provenance labels of the development records; the runs behind this release's numbers are in
[`evidence/`](../evidence).
