# X4, first job: the KV server alone (one card, four cards) and the messages alone.  Whole node
B=$DISAGG_ROOT/runs/border_run
export MPICH_GPU_SUPPORT_ENABLED=0
for c in 1 4; do srun -n 2 -c 64 --gpus 4 --cpu-bind=cores $B parts $c parts-$c.json; done
