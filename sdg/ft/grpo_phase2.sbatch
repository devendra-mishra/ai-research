#!/bin/bash
#SBATCH -J grpo-p2
#SBATCH -N1 --gres=gpu:b200:8 --cpus-per-task=96 --mem=2000G --time=02:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# Phase 2: --pack-groups --fused-is --async-rollout (one-step-off-policy, judge in background).
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
OUT=$SDG/ft/runs/grpo-phase2
mkdir -p $OUT
export JUDGE_API_KEY=$(cat $HOME/.secrets/blaze_key)
export JUDGE_URL=https://fast.blazeinfer.ai/v1 JUDGE_MODEL=${JUDGE_MODEL:-deepseek-ai/deepseek-v4.1-flash}
export HF_HOME=$SDG/models/hf TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
# GPU util/memory every 2 s, timestamped (runs on the node, outside the container)
(command -v nvidia-smi >/dev/null && nvidia-smi dmon -s um -d 2 -o T > $OUT/gpu_dmon.txt 2>&1) &
DMON=$!
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
set -e
cd $SDG/ft
$SDG/ft/venv/bin/python -m accelerate.commands.launch --config_file fsdp2_grpo.yaml grpo_train.py \
  --model $SDG/ft/runs/qwen3-8b-e2edocs-ep2/hf --data $SDG/data/grpo/train.jsonl --out $OUT \
  --accum 2 --max-steps 30 --save-every 100000 --trace-step 20 --pack-groups --fused-is --async-rollout"
kill $DMON 2>/dev/null; pkill -f "nvidia-smi dmon" 2>/dev/null
