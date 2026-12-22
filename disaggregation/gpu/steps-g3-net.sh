# G3 between two nodes over Slingshot, and the parts of G4b.  Core 49 is in the NUMA domain of GPU 0 (checked with the topology print)
B=$DISAGG_ROOT/runs/split_run
srun -N 1 -n 1 sh -c 'hostname; nvidia-smi topo -m; ls /sys/class/cxi 2>/dev/null | tr "\n" " "'
R="srun -N 2 -n 2 --ntasks-per-node 1 --cpu-bind=map_cpu:49"
srun -N 2 -n 2 --ntasks-per-node 1 sh -c 'echo $(hostname) $(cat /etc/cray/xname 2>/dev/null)'
MPICH_GPU_SUPPORT_ENABLED=0 $R $B echo echo-host.json
MPICH_GPU_SUPPORT_ENABLED=1 $R $B echo echo-gpu.json
MPICH_GPU_SUPPORT_ENABLED=0 $R $B parts parts.json
