# X4, second job: the coupled step around the predicted border.  Predictions were committed before (data/derived/x4_prediction.csv)
B=$DISAGG_ROOT/runs/border_run
export MPICH_GPU_SUPPORT_ENABLED=0
for c in 1 4; do srun -n 2 -c 64 --gpus 4 --cpu-bind=cores $B run $c run-$c.json; done
