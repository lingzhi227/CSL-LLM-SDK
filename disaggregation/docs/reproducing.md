# Reproducing the measurements

Three kinds of work: GPU runs on a Slurm cluster (section 2), CS-3 runs at ALCF (section 3), and tables and figures on any machine (section 4). Section 5 lists
every run with its machine time. Commands run from `disaggregation/` unless they say otherwise.

## 1. What you need

| For | Needs |
|---|---|
| tables, figures, tests | Python 3.11 or newer with numpy (tables), matplotlib (figures), torch and transformers (4 tests); `requirements.txt` has the versions |
| GPU runs | a Slurm cluster with nodes of four A100 SXM4 (40 GB for most runs, 80 GB for a few), CUDA 12 or newer with `nvcc`, a CUDA-aware MPI (Cray MPICH on Perlmutter) and two nodes on one network for the coupled runs, a container runtime for vLLM (Shifter on Perlmutter). The scripts in `gpu/` are written for NERSC Perlmutter. All runs of section 5 took about 10 node-hours, plus about 2 for B1 and B2 |
| CS-3 runs | access to ALCF's CS-3 cluster, the Cerebras SDK client 2.10 in a Python environment, the GPT-OSS-20B program of this repository compiled by you (`models/gptoss20b/program.json`), and the GPT-OSS-20B weights. V1, V2 and W2 together took about 0.6 hours of CS-3 time |

Weights, all from Hugging Face, unchanged. The GPU runs expect them in `$DISAGG_ROOT/weights/<directory>`:

| Directory | Repository | Size | Used by |
|---|---|---:|---|
| `gpt-oss-20b` | `openai/gpt-oss-20b`, revision `6cee5e81ee83917806bbde320786a8fb61efebee` (also the CS-3 runs) | 14 GB | G1, G6, gate, S1, B1 |
| `qwen38-27b` | `Qwen/Qwen3.8-27B` (BF16); the runs record the revision only as `1d4bf0f2` | 54 GB | G1, S1 |
| `dsv2-lite-chat` | `deepseek-ai/DeepSeek-V2-Lite-Chat`; revision not recorded | 31 GB | G1 |
| `gpt-oss-120b` | `openai/gpt-oss-120b`; revision not recorded | 65 GB | B1, B2 |
| `gpt-oss-120b-eagle3-v3` | `nvidia/gpt-oss-120b-Eagle3-v3`; revision not recorded | 1.6 GB | B2 |

The KV scans and the coupled runs need no weights: their keys and values are random numbers of the models' shapes.

## 2. GPU runs

### 2a. Set up once

```sh
git clone https://github.com/lingzhi227/CSL-LLM-SDK $SCRATCH/csl-llm-sdk      # on the cluster's scratch disk; a whole clone, since some programs use models/gptoss20b
cd $SCRATCH/csl-llm-sdk/disaggregation
cat > cluster.env <<EOF
DISAGG_ACCOUNT=<your Slurm account>
DISAGG_ROOT=$PWD
DISAGG_TORCH_BIN=<bin directory of a Python with PyTorch>     # optional; the measurements used PyTorch 2.13.0 with CUDA 13.0
EOF
mkdir -p weights runs && python3 tools/make_prompts.py --out prompts --gate-tokens prompts/tokens-gpu.json
```

`gpu/env.sh` documents the variables; `DISAGG_VLLM_IMAGE` defaults to the vLLM 0.19.0 image (by digest) that every vLLM measurement used. Put the weights in
`weights/` (table above). The Qwen3.8 prompt for the speculation runs: `python3 gpu/spec_decode.py prompt prompts/long_130000.json weights/gpt-oss-20b
weights/qwen38-27b prompts/qwen_long.json`.

`tools/make_prompts.py` writes the prompt files that the measurements used, token for token, from `models/gptoss20b/evidence/wafer-hw-005/tokens.json`:
`chat_lisbon` (85 tokens), `long_8000`, `long_32000`, `long_130000`. The scans and vLLM runs use `long_130000.json` as text; for the other models they take the ids
modulo their vocabulary (`--vocab`) or re-encode the text (`spec_decode.py prompt`).

**Build the CUDA programs** into `$DISAGG_ROOT/runs/` (on Perlmutter: `module load PrgEnv-gnu cudatoolkit cray-mpich`; `CC` is the Cray compiler wrapper):

```sh
cd $DISAGG_ROOT/runs
nvcc -O3 -std=c++17 -arch=sm_80 ../gpu/scan_kernel.cu -o scan_kernel                     # ./scan_kernel check && ./scan_kernel bench scan.json
for p in split_run scan_fp8; do nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c ../gpu/$p.cu && CC $p.o -o $p -L$CUDA_HOME/lib64 -lcudart; done
for p in border_run scan_nvlink; do nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c ../gpu/$p.cu && CC $p.o -o $p -L$CUDA_HOME/lib64 -lcudart -lpthread; done
nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c ../gpu/users_run.cu && CC users_run.o -o users_run -L$CUDA_HOME/lib64 -lcudart -lcublas
```

Each `.cu` file's first lines give its build and run commands; `scan_kernel check`, `scan_fp8 check` and `split_run` compare their results with double precision.

### 2b. Three ways to start a run

All three create `$DISAGG_ROOT/runs/NAME/` with the program's output and `job.out`, and give the cards back when the command ends.

| Script | For | Example |
|---|---|---|
| `gpu/salloc_run.sh NAME CARD NGPU MINUTES COMMAND...` | one process, PyTorch or a CUDA program | `sh gpu/salloc_run.sh g2-scan-40-001 40 1 10 python3 ../../gpu/scan_bench.py --batches 1 4 16 --out scan.json` |
| `gpu/salloc_vllm.sh NAME CARD NGPU MINUTES python3 ...` | vLLM in its container | `sh gpu/salloc_vllm.sh g1-oss-40-001 40 1 20 python3 -u ../../gpu/vllm_decode.py --model ../../weights/gpt-oss-20b --text ../../prompts/long_130000.json --out g1.json --contexts 1024 8192 32768 65536 130000 --batches 1 4` |
| `gpu/salloc_mpi.sh NAME CARD NODES MINUTES STEPS.sh` | MPI programs on one or two nodes; `STEPS.sh` holds the `srun` lines | `sh gpu/salloc_mpi.sh g4a-001 40 1 10 steps-g4a.sh` |

CARD is 40 or 80 (GB). The `chain-*.sh` and `spec-chain.sh` scripts start several runs one after the other, as they were run. Only some command lines were kept
(the chain and steps scripts); for the other runs, the record names the program and its main settings, and its rows show which contexts, batches and users ran.

### 2c. The runs, by experiment

| Experiment | Runs | Program | Start |
|---|---|---|---|
| G2: one KV scan, PyTorch variants | `g2-scan-40-001/002`, `g2-scan-80-001/002` | `gpu/scan_bench.py` | `salloc_run.sh` |
| G2: the CUDA kernel | `g2-cuda-40-002/003`, `g2-cuda-80-001` | `runs/scan_kernel` | `salloc_run.sh` (`chain-001.sh` for the 80 GB one) |
| G2: the scan in the wafer's FP8 format | `g2-fp8-40-001` | `runs/scan_fp8` | `salloc_run.sh` |
| G2: the KV server at many sizes | `g2-sweep-40-001/002` | `runs/split_run sweep` | `salloc_mpi.sh ... 1 ... steps-sweep.sh` |
| X0: attention layers without the scan | `g2-mixer-40-001` | `gpu/mixer_bench.py` | `salloc_run.sh` |
| X0: the scan on four cards over NVLink | `g2-nvlink-4x40-001/002` | `runs/scan_nvlink` | `salloc_mpi.sh ... whole ... steps-nvlink.sh` |
| G1: GPU-only decoding | `g1-oss-40-001`, `g1-dsv2-40-001`, `g1-qwen-2x40-001`, `g1-qwen-80-001` | `gpu/vllm_decode.py` | `salloc_vllm.sh`; `chain-001.sh` |
| G1 with Qwen3.8's draft layer | `g1-qwen-2x40-spec0..3-001` | `gpu/spec_decode.py run` | `spec-chain.sh` |
| G6: prefill and state export | `g6-export-80-001` | `gpu/prefill_export.py --model ../../weights/gpt-oss-20b --prompts ../../prompts/chat_lisbon.json ../../prompts/long_8000.json ../../prompts/long_32000.json --out state --new 200` | `salloc_run.sh`, one 80 GB card (the BF16 weights are 42 GB) |
| Gate of the GPU's own tokens | `gate-gpu-80-001` | `gpu/gate_gpu.py --model ../../weights/gpt-oss-20b --tokens ../../prompts/tokens-gpu.json --out gate.json` | `salloc_run.sh`, one 80 GB card |
| G3: the hops | `g3-local-001`, `g3-net-001` | `runs/split_run echo`, `parts` | `salloc_mpi.sh` with `steps-g3-local.sh` (1 node), `steps-g3-net.sh` (2 nodes) |
| G4a, G4b: coupled step, four placements | `g4a-001`, `g4b-001` | `runs/split_run run` | `steps-g4a.sh` (1 node), `steps-g4b.sh` (2 nodes) |
| X4: the border | `x4-parts-001`, `x4-run-001` | `runs/border_run` | `salloc_mpi.sh ... whole ...` with `steps-x4-parts.sh`, `steps-x4-run.sh` |
| X2: several users | `x2-dev-001..003`, `x2-run-001` | `runs/users_run` | `steps-x2-dev.sh`, `steps-x2-dev3.sh`, `steps-x2-run.sh` (2 nodes, see 2d) |
| X1 and X4b: heads over four cards | `x1-dev-001..005`, `x1-run-001` | `runs/users_run` | `steps-x1-dev.sh`, `steps-x1-dev3.sh`, `steps-x1-run.sh` (2 nodes) |
| S1: server tables | `s1-oss-40-002..004`, `s1-qwen-4x40-001/002`, `s1-mix-*`, `s1-uneven-*` | `gpu/vllm_serve.py` | `salloc_vllm.sh` |
| S1: validation | `s1-replay*-oss-001`, `s1-replay*-qwen-*-001` | `gpu/replay_vllm.py --loads ../../sim/loads3/*.json` | `salloc_vllm.sh` |
| B1: the 120B's answers | `b1-answers-001` | `gpu/draft_prompts.py` (login node, needs SPEED-Bench), then `gpu/draft_answers.py --model ../../weights/gpt-oss-120b --prompts ... --out answers.json --tp 4` | `salloc_vllm.sh`, four 40 GB cards |
| B1: drafters | `b1-score-20b-001`, `b1-score-120b-001` | `gpu/draft_score.py --model ../../weights/gpt-oss-20b --answers ../b1-answers-001/answers.json --out score`; for the 120B also `--hot` | `salloc_run.sh`, one 40 GB card |
| B2: the 120B alone and with EAGLE-3 | `b2-none-001`, `b2-eagle3-k3/k5/k7-001` | `gpu/spec_120b.py` | `chain-b2.sh` |
| B2: time of a check (not run yet) | `b2-check-k*-001`, `b2-serve-001` | `gpu/verify_time.py`, `gpu/vllm_serve.py` | `chain-b2v.sh`, `chain-b2.sh` |

### 2d. Coupled runs: parts first, then the prediction, then the run

For every coupled experiment the parts were measured alone, the prediction was made from them and kept, and only then did the coupled run start. To repeat one
honestly, keep that order:

| Experiment | Parts | Prediction | Coupled run | Comparison |
|---|---|---|---|---|
| G4a, G4b | `split_run parts` (in `steps-g3-*.sh`) | `analysis/g4a_predict.py PARTS.json OUT.csv [--wafer]` | `steps-g4a.sh`, `steps-g4b.sh` | `analysis/g4a_compare.py` |
| X4 | `steps-x4-parts.sh` | `analysis/x4_predict.py predict` | `steps-x4-run.sh` | `x4_predict.py compare` |
| X2 | `steps-x2-dev.sh` (also makes the list with `analysis/x2_users.py make`) | `x2_users.py predict` | `steps-x2-run.sh` | `x2_users.py compare` |
| X1 | `steps-x1-dev.sh` | `x2_users.py predict x1` | `steps-x1-run.sh` | `x2_users.py compare x1` |
| X4b | `steps-x1-dev.sh` (`x4b_heads.py make` writes the list) | `x4b_heads.py predict` | `steps-x1-run.sh` | `x4b_heads.py compare` |

The two-node steps scripts of X2 and X1 take two whole nodes (`sh gpu/salloc_mpi.sh NAME 40 2 MINUTES steps-x1-run.sh`) and place five processes themselves
through a host file: the clock (the wafer's stand-in) alone on the first node, the four card processes on the second. The run lists the programs read are
`data/derived/x2-runs.txt`, `x1-runs.txt`, `x4b-runs.txt` and the test lists `*-test.txt`. Copy a run's result file from `runs/NAME/` to `data/gpu/NAME_<file>.json`
before the comparison.

## 3. CS-3 runs

### 3a. The program

The CS-3 runs use the released GPT-OSS-20B program of this repository as it is: build and compile it as
[models/gptoss20b/docs/running-on-alcf.md](../../models/gptoss20b/docs/running-on-alcf.md) section 1 says (`sh models/gptoss20b/tools/build.sh` ends with "as
recorded" twice; `framework/tools/compile.py models/gptoss20b` prints the artifact). The 4 December runs used the program of `program.json`; their records do not
name the artifact file, but their answers equal the record of run `wafer-hw-005` token for token (V1, `equal_to_record`). On the user node:

```sh
cd $P/CSL-LLM-SDK/disaggregation
python3 tools/make_prompts.py --out prompts
```

### 3b. V1, self transfer (about 25 minutes on a system: 7 to 9 for the program, 4 for the weights, about 2 per prompt, 4 for the 130K prompt)

Directly on the user node, with the settings of `serve.env` (`GPTOSS_PYTHON`, `GPTOSS_ARTIFACT`, `GPTOSS_MODEL`):

```sh
$GPTOSS_PYTHON -m vdd.self_transfer --dir ../hw/gptoss20b --artifact $GPTOSS_ARTIFACT --model $GPTOSS_MODEL \
    --prompt prompts/chat_lisbon.json prompts/long_8000.json prompts/long_32000.json prompts/long_130000.json --new 200 --out v1.json --work $P/tmp
```

or from your own machine through the job tool (it finds the compiled program in its cache by the compile key):

```sh
python3 disaggregation/tools/make_prompts.py --out disaggregation/prompts
python3 framework/tools/alcf_job.py submit split-v1-001 --layout hw/gptoss20b/layout.csl --channels 16 --compile-mem 64 --reuse-only \
    --include disaggregation/prompts --deadline 3600 \
    --test "disaggregation/cs3/vdd_job.py self_transfer --dir hw/gptoss20b --model $GPTOSS_MODEL --prompt disaggregation/prompts/chat_lisbon.json disaggregation/prompts/long_8000.json disaggregation/prompts/long_32000.json disaggregation/prompts/long_130000.json --new 200 --out v1.json"
```

Pass: every line printed says `"equal": true, "loaded_bits_equal": true, "equal_to_record": true`, and the exit code is 0. `data/cs3/v2-001.json` (key
`self_transfer`) is the record to compare with: the same tokens, `copies` 1,416, `copied_bytes` 3,359,612,160, load 21 to 22 s.

### 3c. V2, states from a GPU

1. On the GPU cluster, run G6 (section 2c): `runs/g6-export-80-001/state/<prompt>/` holds the three states (0.99 GB in all), `<prompt>.json` the GPU's own tokens.
2. Move them to ALCF, with Globus or scp, or with `python3 -m vdd relay` from a machine logged in to both sites ([state-transfer.md](state-transfer.md) section 4).
   `python3 -m vdd info DIR` checks every hash on arrival. Copy each `<prompt>.json` next to its state directory as `<state>.json` so that the driver also
   compares with the GPU's tokens.
3. On the user node:

```sh
$GPTOSS_PYTHON -m vdd.from_gpu --dir ../hw/gptoss20b --artifact $GPTOSS_ARTIFACT --model $GPTOSS_MODEL \
    --self prompts/chat_lisbon.json prompts/long_8000.json prompts/long_32000.json prompts/long_130000.json \
    --pair prompts/chat_lisbon.json=$STATES/chat_lisbon prompts/long_8000.json=$STATES/long_8000 prompts/long_32000.json=$STATES/long_32000 \
    --new 200 --out v2.json
```

This is run `v2-001` (V1 and V2 on one load, about 21 minutes after the queue). Pass: `equal_to_wafers_own_until` is 200 for every pair. The GPU's own tokens
may part earlier (73 and 44 in `v2-001`); `gpu/gate_gpu.py` judges such places against the f32 reference.

### 3d. W2, round trips through the SDK host path

The probe runs on a small program of its own (`cs3/bench/`: 320 x 545 PEs with 1,024 words each, a buffer `buf` and an empty function `f_noop`):

```sh
python3 framework/tools/alcf_job.py submit split-w2-001 --layout disaggregation/cs3/bench/layout.csl --channels 8 \
    --flags=--params=W:320,H:545,N:1024 --test "disaggregation/cs3/host_roundtrip.py --out w2.json"
```

Run `w2-001` used the compiled program of run `io-bench-c8-hw-001` (the same layout, 8 channels); about 2 minutes on a system after the load. The result is
`data/cs3/w2-001_host-roundtrip.json`.

## 4. Tables, figures, tests

```sh
sh analysis/make_tables.sh            # about 20 s, numpy; afterwards `git status data/derived` shows no change
sh analysis/make_figures.sh           # matplotlib; the placement figure takes half a minute
python3 -m unittest discover -s vdd/tests -t .
```

`make_tables.sh` says which tables it does not make and why (predictions kept as they were made; the first two validations of S1; tables that need the traces).
`analysis/draft_lengths.py` recomputes the `text` rows of `b1_lengths.csv` only when given the prompt token ids (`gpu/draft_prompts.py`).
The traces for S1 (`sim/traces.py`, `sim/cluster.py`): `sh data/get_traces.sh` fetches about 0.7 GB at pinned versions and checks their hashes.

## 5. The runs and their machine time

Perlmutter, 4 December 2026. Node-hours are elapsed time x GPUs / 4 (whole nodes: x nodes); one node-hour is charged the same on 40 and 80 GB nodes.

| Run | Cards | Elapsed | Node-hours | What |
|---|---|---:|---:|---|
| `g2-scan-40-001` | 1 x 40 GB | 3 min 53 s | 0.016 | G2, PyTorch variants, three models |
| `g6-export-80-001` | 1 x 80 GB | 4 min 08 s | 0.017 | G6, GPT-OSS states for V2 |
| `g2-scan-40-002` | 1 x 40 GB | 1 min 32 s | 0.006 | G2, a better layout of the PyTorch graph variant |
| `g2-cuda-40-001` | 1 x 40 GB | 1 min 55 s | 0.008 | G2, the first CUDA kernel; not used (its merge step was serial) |
| `g2-cuda-40-002` | 1 x 40 GB | 6 min 05 s | 0.025 | G2, the kernel with a parallel merge |
| `gate-gpu-80-001` | 1 x 80 GB | 3 min 47 s | 0.016 | the GPU's own tokens against the f32 reference |
| `g2-cuda-40-003` | 1 x 40 GB | 5 min 42 s | 0.024 | G2, kernel variants by blocks per warp |
| `g1-oss-40-001` | 1 x 40 GB | 13 min 23 s | 0.056 | G1, GPT-OSS-20B |
| `g1-dsv2-40-001` | 1 x 40 GB | 2 min 19 s | 0.010 | G1, DeepSeek-V2-Lite, up to 16K tokens (more does not fit) |
| `g1-qwen-2x40-001` | 2 x 40 GB | 13 min 17 s | 0.111 | G1, Qwen3.8-27B on two cards |
| `g1-qwen-80-001` | 1 x 80 GB | 18 min 55 s | 0.079 | G1, Qwen3.8-27B on one card (54 GB of weights) |
| `g2-cuda-80-001` | 1 x 80 GB | 7 min 51 s | 0.033 | G2, the CUDA kernel on an 80 GB card |
| `g2-scan-80-001` | 1 x 80 GB | 10 min 29 s | 0.044 | G2, PyTorch variants on the 80 GB card; stopped by its limit, complete except batch 16 at long context |
| `g2-scan-80-002` | 1 x 80 GB | 1 min 37 s | 0.007 | the missing model, DeepSeek |
| `g3-local-001` | 2 x 40 GB | 0 min 22 s | 0.003 | G3 in one node, parts of G4a |
| `g3-net-001` | 2 nodes | 0 min 35 s | 0.019 | G3 between two nodes, parts of G4b |
| `g4a-001` | 2 x 40 GB | 2 min 42 s | 0.022 | G4a, 112 coupled configurations in one node |
| `g4b-001` | 2 nodes | 2 min 49 s | 0.094 | G4b, the same in two nodes |
| `g2-sweep-40-001` | 1 x 40 GB | 0 min 30 s | 0.002 | the KV server at 34 sizes; showed steps in the kernel |
| `g2-sweep-40-002` | 1 x 40 GB | 0 min 51 s | 0.004 | the same with seven more kernel sizes |
| `s1-oss-40-002` | 1 x 40 GB | 17 min 33 s | 0.073 | S1 inputs, GPT-OSS-20B |
| `s1-qwen-4x40-001` | 4 x 40 GB | 10 min 35 s | 0.176 | S1 inputs, Qwen3.8-27B; the reading rows with 0 and 32K old tokens hit leftovers in the cache and are not used |
| `s1-oss-40-003` | 1 x 40 GB | 32 min 14 s | 0.134 | S1 tables, GPT-OSS |
| `s1-qwen-4x40-002` | 4 x 40 GB | 45 min 03 s | 0.751 | S1 tables, Qwen3.8 up to 250K tokens; ended by its limit, two rows missing |
| `g2-fp8-40-001` | 1 x 40 GB | 0 min 58 s | 0.004 | the scan in the wafer's FP8 format |
| `s1-oss-40-004` | 1 x 40 GB | 18 min 12 s | 0.076 | S1 tables, GPT-OSS, reading after 114K tokens |
| `g1-qwen-2x40-spec0..3-001` | 2 x 40 GB | 8 to 9 min each | 0.279 | G1, Qwen3.8 with its draft layer |
| `s1-replay-qwen-tracelab-001`, `s1-replay-qwen-copilot-001`, `s1-replay-oss-001` | 4, 4, 1 x 40 GB | 49, 55, 85 min | 2.096 | S1 validation, first version |
| `s1-mix-qwen-001`, `s1-mix-oss-001` | 4, 1 x 40 GB | 15, 8 min | 0.285 | S1, steps that read and write |
| `g2-mixer-40-001` | 1 x 40 GB | 0 min 27 s | 0.002 | X0, attention layers without the scan |
| `g2-nvlink-4x40-001/002` | 4 x 40 GB | 16 s, 10 s | 0.007 | X0, the scan on four cards over NVLink |
| `s1-replay2-oss-001`, `s1-replay2-qwen-001` | 1, 4 x 40 GB | 61, 80 min | 1.588 | S1 validation, second version |
| `s1-uneven-qwen-001`, `s1-uneven-oss-001` | 4, 1 x 40 GB | 12, 15 min | 0.270 | S1, conversations of different lengths |
| `s1-replay3-oss-001`, `s1-replay3-qwen-001` | 1, 4 x 40 GB | 58, 76 min | 1.511 | S1 validation, third version |
| `x4-parts-001` | 4 x 40 GB | 1 min 03 s | 0.018 | X4, the KV server alone on one and four cards |
| `x4-run-001` | 4 x 40 GB | 5 min 34 s | 0.093 | X4, 480 coupled runs |
| `x2-dev-001..003` | 2 nodes | 5, 6, 3 min | 0.454 | X2, parts and test runs at 32K tokens |
| `x2-run-001` | 2 nodes | 10 min 48 s | 0.360 | X2, 436 coupled runs |
| `x1-dev-001..005` | 2 nodes | 3 to 4 min each | 0.578 | X1, first tests, requests as CUDA graphs, parts, 196 test runs |
| `x1-run-001` | 2 nodes | 16 min 53 s | 0.563 | X1, 706 coupled runs; X4b, 240 runs |
| **sum** | | | **about 10** | (a few failed or cancelled starts are left out) |
| `b1-answers-001` | 4 x 40 GB | | | B1, the 120B's answers (81 s of generation) |
| `b1-score-20b-001`, `b1-score-120b-001` | 1 x 40 GB | | | B1, the drafters (67 s and 716 s of scoring) |
| `b2-none-001`, `b2-eagle3-k3/k5/k7-001` | 4 x 40 GB | at most 20 min each | | B2 |

CS-3 at ALCF, 4 December 2026:

| Run | What | System time |
|---|---|---:|
| `v1-001` | V1, self transfer | 14 min, of which 12 loading; the first prompt passed, then the script stopped in the clean-up of a temporary directory on NFS (fixed) |
| `w2-001` | W2, host round trips | about 2 min |
| `v2-001` | V1 with four prompts and V2 with three GPU states on one load | about 21 min |
