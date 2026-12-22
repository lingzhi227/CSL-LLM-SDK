# Settings of the GPU cluster runs, read by salloc_run.sh, salloc_mpi.sh and salloc_vllm.sh.  The scripts are written for NERSC Perlmutter
# (Slurm constraints gpu&hbm40g / gpu&hbm80g, queues shared_interactive and interactive, Shifter for the vLLM container).
# Set the variables in your shell, or in a file cluster.env next to this directory's parent (disaggregation/cluster.env), which is read if it exists:
#
#   DISAGG_ACCOUNT      the Slurm account your GPU hours are charged to (required)
#   DISAGG_ROOT         your copy of disaggregation/ on the cluster, on a scratch disk (required).  Runs write to $DISAGG_ROOT/runs/NAME/;
#                       weights are expected in $DISAGG_ROOT/weights/ and prompt files in $DISAGG_ROOT/prompts/ (docs/reproducing.md)
#   DISAGG_TORCH_BIN    optional: the bin directory of a Python with PyTorch, put first on PATH by salloc_run.sh
#   DISAGG_VLLM_IMAGE   optional: the vLLM container; the default is the image all vLLM measurements used (vLLM 0.19.0)
f="$(cd "$(dirname "$0")/.." && pwd)/cluster.env"
[ -f "$f" ] && . "$f"
: "${DISAGG_ACCOUNT:?set DISAGG_ACCOUNT to your Slurm account (gpu/env.sh)}"
: "${DISAGG_ROOT:?set DISAGG_ROOT to your copy of disaggregation/ on the cluster (gpu/env.sh)}"
DISAGG_VLLM_IMAGE=${DISAGG_VLLM_IMAGE:-vllm/vllm-openai@sha256:7a0f0fdd2771464b6976625c2b2d5dd46f566aa00fbc53eceab86ef50883da90}
export DISAGG_ACCOUNT DISAGG_ROOT DISAGG_VLLM_IMAGE
