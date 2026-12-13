#!/bin/bash
#SBATCH --job-name=Climate
#SBATCH -p NVgpu
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=72:00:00
#SBATCH --output=./log/Climate_P3-%j.out
#SBATCH --error=./log/Climate_P3-%j.err
#SBATCH --exclusive
#SBATCH --exclude=hpc-gpu_7_m7

module load gpu/cuda/cuda-12.2
module load container/singularity/3.5.3

# ================== 关键环境变量（宿主机 export） ==================
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=^lo,docker0
export PYTHONUNBUFFERED=1

# MASTER 节点：第一个节点
MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n 1)
export MASTER_ADDR

# 固定端口（或你也可以随机）
export MASTER_PORT=29500

echo "MASTER_ADDR=$MASTER_ADDR"
echo "MASTER_PORT=$MASTER_PORT"
echo "SLURM_NODELIST=$SLURM_NODELIST"

# ================== 关键：用 srun 启动 ==================
srun singularity exec --nv --bind /sharedata/uyangyi211136/XDA19060104Private:/mnt/ \
  ~/env_v2.sif \
  torchrun \
    --nnodes=5 \
    --nproc_per_node=4 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    main_p3.py
