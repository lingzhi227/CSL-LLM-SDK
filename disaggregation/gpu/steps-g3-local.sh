# G3 in one node and the parts of G4a
B=$DISAGG_ROOT/runs/split_run
srun -n 1 sh -c 'hostname; nvidia-smi topo -m; taskset -cp $$'
MPICH_GPU_SUPPORT_ENABLED=0 srun -n 2 --cpu-bind=cores $B echo echo-host.json
MPICH_GPU_SUPPORT_ENABLED=1 srun -n 2 --cpu-bind=cores $B echo echo-gpu.json
MPICH_GPU_SUPPORT_ENABLED=0 srun -n 2 --cpu-bind=cores $B parts parts.json
