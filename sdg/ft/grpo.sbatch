#!/bin/bash
#SBATCH -J grpo
#SBATCH -N1 --gres=gpu:b200:8 --cpus-per-task=96 --mem=2000G --time=3-00:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# GRPO with a Token Factory (BlazeInfer) judge as the reward.
# Usage: sbatch grpo.sbatch RUN_NAME [extra grpo_train.py args]
#   8 GPUs x 8 completions x 2 accumulation = 128 completions (16 questions x 8 answers) per step
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
RUN=$1; shift
# key goes into the environment only (Pyxis passes it into the container); never on a command line or in logs
export JUDGE_API_KEY=$(cat $HOME/.secrets/blaze_key)
export JUDGE_URL=https://fast.blazeinfer.ai/v1 JUDGE_MODEL=${JUDGE_MODEL:-deepseek-ai/deepseek-v4.1-flash}
export HF_HOME=$SDG/models/hf TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export VLLM_ATTENTION_BACKEND=TRITON_ATTN   # FlashInfer crashes under load on B200 with vLLM 0.11
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
set -e
cd $SDG/ft
$SDG/ft/venv/bin/python -m accelerate.commands.launch --config_file fsdp2_grpo.yaml grpo_train.py \
  --model $SDG/ft/runs/qwen3-8b-e2edocs-ep2/hf --data $SDG/data/grpo/train.jsonl --out $SDG/ft/runs/grpo-$RUN \
  --accum 2 $*"
