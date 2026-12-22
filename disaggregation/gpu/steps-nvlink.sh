# four cards of one node, one process
srun -n 1 -c 128 --gpus 4 --cpu-bind=none $DISAGG_ROOT/runs/scan_nvlink nvlink.json
