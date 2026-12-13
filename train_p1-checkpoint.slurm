#!/bin/bash
#SBATCH --job-name=Climate 
#SBATCH -p NVgpu
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=1 
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=72:00:00
#SBATCH --output=./log/Climate_P1-%j.out
#SBATCH --error=./log/Climate_P1-%j.err
#SBATCH --exclusive
#SBATCH --exclude=hpc-gpu_7_m7

export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=^lo,docker0
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_ALGO=Ring
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_SOCKET_NTHREADS=2


NODE_COUNT=5
MASTER_PORT=29500


module load gpu/cuda/cuda-12.2
module load container/singularity/3.5.3

nodes=$(scontrol show hostnames $SLURM_JOB_NODELIST)
echo "Allocated nodes: $nodes"

node_array=($nodes)
num_nodes=${#node_array[@]}

if [ $num_nodes -ne $NODE_COUNT ]; then
    echo "Error: Expected $NODE_COUNT nodes, but got $num_nodes"
    exit 1
fi



master_node=${node_array[0]}
echo "Master node: $master_node"

for ((i=0; i<$num_nodes; i++)); do
    node=${node_array[$i]}
    rank=$i
    echo "Launching task on node $node (rank $rank)"

    # bash -c "source activate py39 && cd ~/Climate-Langya_V4/ && \
     srun --nodes=1 --ntasks=1 -w $node \
        singularity exec --nv --bind /work/wanghy2022/三维变量处理_CMIP/滑动处理/:/mnt ~/env_v2.sif \
        bash -c "cd ~/Climate-Langya_V4/ && \
                 torchrun --nnodes=$NODE_COUNT \
                          --node_rank=$rank \
                          --nproc_per_node=4 \
                          --master_addr=$master_node \
                          --master_port=$MASTER_PORT \
                          main_p1.py" &
done






wait
echo "All tasks completed."



