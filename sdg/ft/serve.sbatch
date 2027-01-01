#!/bin/bash
#SBATCH -J serve-e2e-docs
#SBATCH -N1 --gres=gpu:b200:1 --cpus-per-task=16 --mem=128G --time=7-00:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# Usage: sbatch serve.sbatch [run_name] [port]
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
RUN=${1:-qwen3-8b-e2edocs-ep2}; PORT=${2:-8000}
echo "SERVER: http://$(hostname -i | awk '{print $1}'):$PORT/v1  model=e2e-docs-qwen3-8b"
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared \
  vllm serve $SDG/ft/runs/$RUN/hf --served-model-name e2e-docs-qwen3-8b \
  --host 0.0.0.0 --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.90 --dtype bfloat16
