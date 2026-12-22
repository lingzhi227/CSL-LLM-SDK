#!/bin/sh
# Two MPI ranks, one GPU each, on one or two nodes, for one script of srun lines:  sh salloc_mpi.sh NAME CARD NODES MINUTES STEPS.sh
# whole: one node with its four GPUs (1 node-hour per hour).  One node: shared_interactive, two GPUs (0.5 node-hours per hour).  Two nodes: interactive, both nodes whole (2 node-hours per hour), so only for what needs the network.
# The script runs in runs/NAME on the compute node's allocation and the cards go back when it ends.
set -u
NAME=$1 CARD=$2 NODES=$3 MIN=$4 STEPS=$5
. "$(dirname "$0")/env.sh"; D=$DISAGG_ROOT; mkdir -p "$D/runs/$NAME" && cd "$D/runs/$NAME" || exit 1
export OMP_NUM_THREADS=1 MPICH_OFI_NIC_POLICY=GPU
if [ "$NODES" = whole ]; then R="-q interactive -N 1 -n 5 -c 24 --gpus 4"; elif [ "$NODES" = 1 ]; then R="-q shared_interactive -N 1 -n 2 -c 32 --gpus 2"; else R="-q interactive -N $NODES --ntasks-per-node ${TASKS:-1} -c ${CPUS:-128} --gpus-per-node 4"; fi
echo "start $(date -u +%FT%TZ): $STEPS on $NODES node(s)" > job.out
salloc -A "$DISAGG_ACCOUNT" -C "gpu&hbm${CARD}g" $R -t "$MIN" -J "wgs-$NAME" sh "$D/gpu/$STEPS" >> job.out 2>&1
echo "end $(date -u +%FT%TZ) code $?" >> job.out
