#!/bin/bash
#SBATCH -J serve
#SBATCH -N1 --cpus-per-task=16 --mem=256G --time=7-00:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# Generic vLLM OpenAI-compatible server.
# Usage: sbatch -J serve-NAME --gres=gpu:b200:N serve_model.sbatch MODEL_PATH SERVED_NAME PORT [extra vllm args]
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
MODEL=$1; NAME=$2; PORT=$3; shift 3
# FlashInfer (vLLM 0.11 default on Blackwell) crashes under concurrent load: aligned_alloc buffer overflow.
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}
echo "SERVER: http://$(hostname -i | awk '{print $1}'):$PORT/v1  model=$NAME"
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared \
  vllm serve $MODEL --served-model-name $NAME --host 0.0.0.0 --port $PORT "$@"
