# Developer guide

How the source is organized, how to regenerate, check, compile and run the program, how to test without hardware,
and what we learned about keeping compile time under control. Commands run from the
repository root.

## 1. Map of the source

**Device programs (`csl/`).** Exactly the 41 files the release program compiles:

| Directory | Programs |
|---|---|
| `csl/mlp/` | the region's PEs: `head.csl` (residual stream, RMSNorm, quantization, hand-off), `cell.csl` (the FP8 tiles of all 16 layers), `rowend.csl` (row-end work of every block), `normroot.csl`, `idle.csl`, and `qwen_math.csl` |
| `csl/gdn/` | the Gated DeltaNet band (`region_vz.csl`, `region_qk.csl`, `region_ba.csl`), the state PEs (`region_state.csl`), the position tag's relay (`tag_relay.csl`) and their math modules |
| `csl/attn/` | the attention band (`region_band.csl`), the paged KV cache (`cache_kv.csl`, `softmax_kv.csl`, `kv_fill.csl`) and their math modules |
| `csl/lmhead/` | the vocabulary head (`head.csl`, `cell.csl`, `rowend.csl`) and its corner with the token loop (`corner.csl`) |
| `csl/embed/` | the embedding table (`table.csl`) |
| `csl/lib/` | shared modules: `fp8.csl` (quantize, decode), `vecmath.csl`, `lut.csl` (SiLU and gate tables), `collectives.csl` (multicast, chain and tree reductions), `headnorm.csl`, `handoff.csl`, `runctl.csl` (launches and passes), `cellload.csl` (memcpy-free cell load), `reduce_op.csl`, `prof.csl` (optional stage stamps), and the stand-ins `no_memcpy.csl`, `no_embed.csl`, `embed_holder.csl` that `mlp/cell.csl` selects at compile time |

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
| `gen/floorplan.py` | rectangle helpers that `gen/wafer.py` uses, and the larger-context floorplans (not used by the release; [future work](future-work.md)) |

**Host (`host/`), references (`ref/`), service (`serve/`).** See [architecture, section 9](architecture.md#9-the-host-side).
`ref/` holds numpy models of every device program in the engine's exact operation order; the device is bit-exact
with them. `host/emu_device.py` runs the 64 layers with those models (the emulator), and `host/ref_device.py` runs
the pinned Transformers reference.

**Tools (`tools/`).**

| Tool | Does |
|---|---|
| `tools/build_rc2.sh` | regenerates the release program and checks it byte for byte |
| `tools/check_main.py` | generates every program of the release; `--link` also link-checks them |
| `tools/mini_link.py` | links one PE of every program class with `cslc` in minutes and reports the stack room (`tools/sram_classes.py`, `tools/elf_inventory.py`) |
| `tools/alcf_job.py` | ALCF jobs: compile on the cluster (with an artifact cache), run a test on a CS-3, simulations on the user node, fetch the results |
| `tools/make_release.py` | assembles and checks a researcher release on ALCF |
| `tools/make_workload.py`, `tools/make_chat_turns.py` | build `host/workloads/*.json` from chat messages with the checkpoint's template and tokenizer |

## 2. Environment

| For | Needs |
|---|---|
| generators, `build_rc2.sh`, `check_main.py` | Python 3.12 or newer, standard library only. Python 3.11 generates the same `layout.csl`, but its `plan.json` differs in two predicted-cost fields in the last digit (Python 3.12 changed how `sum()` adds floats) |
| host code, emulator, stub tests | Python 3 with numpy and jinja2 (`tests/check_tokenizer.py` also `tokenizers`) and the checkpoint |
| link check, simulator | Cerebras SDK 2.10.1 (`cslc`, `cs_python`; `CSLC` or `--sdk` point at it, default `~/cerebras/sdk/2.10.1`). `cs_python` runs in a container that mounts only the working directory: set `SINGULARITY_BIND` for a checkpoint elsewhere |
| CS-3 runs | an ALCF account with CS-3 access and the SDK 2.10 client (`cerebras_sdk`, `cerebras_appliance` 2.10.0) on the user node |
| the CPU-reference gate | torch, the reference [`models/qwen38-singlewse/reference`](https://github.com/lingzhi227/csl-llm-sdk/tree/main/models/qwen38-singlewse/reference) of csl-llm-sdk (`CSL_LLM_SDK` below: a checkout of that repository), about 30 GB of RAM |

The SDK itself is not part of this repository.

## 3. Generating the program

```sh
sh tools/build_rc2.sh
```

runs the four generators of the release and checks the result against the release's hashes:

```sh
K=gmgmgmamgmgmgmamgmgmgmamgmgmgmam      # per region: 3 x (GDN, MLP) then (attention, MLP), 4 times
python3 gen/mlp.py --W 320 --H 544 --gdn $K --centre --attn-NR 136 --mcfree --pos-tag --out debug/real/kv136mcf-ptag
python3 gen/lmhead.py --prod --reserve 0 --out debug/lmhead/prod-rc
python3 gen/embed.py --prod --body --out debug/emb/prod-rc
python3 gen/wafer.py --region debug/real/kv136mcf-ptag --cols 2 --rows 2 --handoff --lanes 3 \
    --head debug/lmhead/prod-rc --embed debug/emb/prod-rc --out debug/real/hwafer4l-rc2
```

The output paths are part of the result: the layout reaches the PE programs through relative paths
(`../../../csl/...`), and `plan.json` records the head's and the table's build directories.

| Output | sha256 |
|---|---|
| `debug/real/hwafer4l-rc2/layout.csl` | `9dbf0aa77a2c79589512d45346ecb68363441d905cac5f27fbdcc473d7fe80fa` |
| `debug/real/hwafer4l-rc2/plan.json` | `2e0f0059b7f87d8decac76b86f5c48cb3b5130553fb953de74368ea8a50edb1a` (the release's `build/plan.json`) |

Generator options that the release does not use stay available (`--attn-kv f16`, `--fold`, `--profile`, smaller
regions for the simulator). The region's and the head's own layouts compile from this repository as they are, so a
region can be checked on its own (a full-size region compiles in under 30 minutes). Some outputs need PE programs
that are not in this repository: `gen/mlp.py --split` (`csl/mlp/rowhelp.csl`), the standalone `layout.csl` that
`gen/embed.py` writes beside its `body.csl` (the wafer uses only the body), and the component generators run as
scripts (`python3 gen/gdn.py`, `gen/gdn_band.py`, `gen/attn.py`, `gen/attn_band.py`, `gen/kv_pool.py`), whose
standalone test programs use feeder and probe PEs of the development tree's component tests. Imported as modules,
as the region generator does, they need nothing else.

**Before changing anything in `gen/` or `csl/`,** run `python3 tools/check_main.py` (about a minute): every program
must still generate.

## 4. The link check

The generators catch geometry, color and route errors, but not link or memory failures: a PE program that does not
fit its 48 KB, or leaves too little stack. A full-wafer compile finds those only at its end, after two hours or more.
`tools/mini_link.py` finds them in minutes:

```sh
python3 tools/mini_link.py debug/real/hwafer4l-rc2/layout.csl --min-stack 512
python3 tools/check_main.py --link          # every program of the release
```

It walks the layout as `cslc` would, collects every distinct (program, parameters) class, and links a small layout
with one PE of each class. A PE's memory depends only on its program and its parameters, not on its routes or its
position, so the stack room it reports equals the full link's. The release program has 3,078 classes; its fullest
variant leaves 528 B of stack. Keep at least 512 B.

## 5. Compiling on the cluster

A full-wafer program compiles on the cluster's management node through `cerebras.sdk.client.SdkCompiler`, not on a
workstation. The release was compiled with

```
--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --memcpy --channels=1 --params=MEMCPYH2D_DATA_1_ID:10
```

(the last parameter names the color on which the heads stream the memcpy-free cells' weights) and a 48 GB memory
request, in 2 h 20 min. `tools/alcf_job.py` does it:

```sh
python3 tools/alcf_job.py submit rc2-build-001 --layout debug/real/hwafer4l-rc2/layout.csl \
    --flags=--params=MEMCPYH2D_DATA_1_ID:10 --compile-mem 48 --compile-only
```

It ships the committed tree (`git archive HEAD` of this repository) plus the layout's directory to a fresh run
directory on ALCF and starts a detached job there. The job:

1. computes the **compile key**: a hash of every `.csl` file shipped (path and bytes), the layout path, the flags
   and the SDK name (`KEY_FN` in the tool);
2. reuses a cached artifact with that key if there is one; waits if another run is building the same key; or
   compiles and adds the artifact to the cache;
3. for a run (not `--compile-only`), takes a CS-3 slot and runs the test with `--mode hw --artifact ...`, under a
   watchdog that stops the client if its log stalls (time waiting in the cluster queue does not count).

`--reuse-only` fails instead of compiling (use it for a test-only change), `--no-reuse` forces a build, `status`
shows a run, `fetch` copies its result files to `runs/NAME/`, `rerun` runs the test again on the same artifact.
The key covers every `.csl` file in the tree, used or not, so any change to a `.csl` file, even a comment, means a
new compile; changes to Python, tests or docs do not.

The tool reads its site settings from the environment ([running on ALCF, section 1](running-on-alcf.md#1-set-up-once)):
`QWEN38_ALCF_SESSION` (a session helper: `sh HELPER host CMD` runs CMD on `cer-usn-01` over an SSH connection you
opened and authenticated; the tool never logs in), `QWEN38_ALCF_PROJECT` (required: your directory on ALCF),
`QWEN38_ALCF_PYTHON` (required to submit: your SDK client's python), `QWEN38_ARTIFACT_CACHE`, `QWEN38_CS3_SLOTS`,
`QWEN38_SIM_NODES`, `QWEN38_PACK_VIA`. The tool's docstring describes each, and a command that misses a required
one stops with a message naming it. (The records in `evidence/` were made with the authors' own settings, whose
paths they show.)

**The release's key.** With the full development tree, the key of the release build is
`449cf37f82b5187dc957e102bbd439e2`. This directory leaves out the development tree's unused `.csl` files (component
tests, benchmarks, parked experiments), so the same command computes a different key here and compiles anew; the
41 compiled files and the layout are byte-identical to the release's.

## 6. Running on the CS-3

`host.generate` runs one workload in the closed loop and records the tokens and every pass's cycles:

```sh
python3 tools/alcf_job.py submit rc2-sunny-001 --layout debug/real/hwafer4l-rc2/layout.csl \
    --flags=--params=MEMCPYH2D_DATA_1_ID:10 --compile-mem 48 --watchdog 1800 --deadline 3600 \
    --test "-m host.generate --model $QWEN38_MODEL \
            --workload host/workloads/sunny_morning.json --device wafer \
            --plan debug/real/hwafer4l-rc2/plan.json --out tests/result-sunny.json"
python3 tools/alcf_job.py status rc2-sunny-001
python3 tools/alcf_job.py fetch rc2-sunny-001
```

Set the watchdog above the program load (about 15 minutes): the client prints nothing while the cluster loads the
program. `tests/session_hw.py` runs the session test (turns, idle hold, stop, on-chip resets, `--long` to the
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
| `python3 tests/dry_load.py --plan debug/real/hwafer4l-rc2/plan.json --model M` | the host side of a CS-3 load against a stand-in runtime: packs all 30.6 GB and checks every transfer's shape and rectangle, then a reset (4 minutes on the ALCF user node, longer with the checkpoint on a network disk; the checkpoint is memory-mapped) | numpy, the checkpoint |
| `cs_python tests/test_region_gdn.py --plan PLAN` | a region program, a wafer of regions, the head and the closed loop at reduced size in the SDK simulator, bit for bit against `ref/` | SDK |

Each prints a JSON verdict (`--out` for a file). The recorded results of the release are `tests/result-*.json`.

The simulator test runs a region, or a reduced wafer with the head and the closed loop, at small size. Expect it
to be slow: the SDK simulator models every PE cycle by cycle. In a check of this release on a 36-core workstation
(the simulator's default 4 threads), a single 16 x 34 region compiled in 16 s and the reduced closed loop below in
67 s, but the closed loop's start-up (`f_init`) alone did not finish within an hour. Run these on a machine you can
leave for hours, or on the ALCF user node with `tools/alcf_job.py sim` (see its docstring), and raise `--threads`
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

The faster checks of the device programs are the link check (section 4) and `tools/build_rc2.sh`.

The test's docstring lists its options (passes, positions, the loop and reset modes).

## 8. The CPU-reference gate

`tests/long_oracle.py` teacher-forces a run's tokens through the CPU reference and applies both rules
([numerics and quality](numerics-and-quality.md#3-the-cpu-reference-gate)):

```sh
python3 tests/long_oracle.py --model M --reference CSL_LLM_SDK/models/qwen38-singlewse/reference \
    --tensors CSL_LLM_SDK/models/qwen38-singlewse/configs/tensors.json --kv fp8 --run RESULT.json --out ORACLE.json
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
python3 tools/make_release.py build rc2 --commit HEAD --plan RUN/debug/real/hwafer4l-rc2/plan.json \
    --artifact RUN/cs_XXXX.tar.gz --venv-from /path/to/your/sdk-2.10-venv [--group GROUP]
python3 tools/make_release.py check rc2          # permissions, no reads outside the release, dry load, stub run
```

`code` replaces only the code of an existing release (host-side fixes, same artifact).

## 10. What compiles cost, and how we kept it down

A full-wafer compile takes 80-150 minutes on the cluster (the release: 2 h 20 min), and a program load another
10-20 minutes, so one hardware iteration of the whole program is about three hours with the CPU gate. What helped:

* **Build the whole program only at milestones.** Collect all pending device-side changes into one build. Verify
  everything else at region level (a region compiles in under 30 minutes) or in the simulator.
* **Never recompile for host-side or test changes.** The compile key and the artifact cache make a test-only change
  reuse the existing artifact (`--reuse-only`).
* **Make protocol and test parameters run-time data**, not compile-time constants: ring sizes (up to a maximum),
  prompt length, EOS ids, the KV capacity in use, test and debug switches. Each release candidate is then built once,
  at the maximum values.
* **Link-check before every full compile** (`tools/mini_link.py`): a link failure then costs minutes, not hours.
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
the [overview](overview.md#documentation) lists them. The notes are the development notes edited for outside
readers: process history is removed, and parts about work that is not in the release are shortened and say so.
The CSL files keep their comments unchanged, because any change to a `.csl` file changes the compile key; where a
CSL comment describes an option of the development tree (for example `--mtp-k`), the note it cites explains the
difference.

Comments and notes also name the experiment or CS-3 run that established a number, for example `kv-pages-hw-001`.
Those are provenance labels of the development records; the runs behind this release's numbers are in
[`evidence/`](../evidence).
