#!/bin/bash
#SBATCH -J sft-qwen3-8b
#SBATCH -N1 --gres=gpu:b200:8 --cpus-per-task=64 --mem=0 --time=06:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# Usage: sbatch train.sbatch [run_name] [extra train_sft.py args]
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
RUN=${1:-qwen3-8b-e2edocs}; shift || true
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
set -e
export HF_HOME=$SDG/models/hf TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
cd $SDG/ft
$SDG/ft/venv/bin/python -m accelerate.commands.launch --config_file fsdp2.yaml train_sft.py \
  --model $SDG/models/Qwen3-8B --data $SDG/data --out $SDG/ft/runs/$RUN $*
python3 merge_dcp.py $SDG/models/Qwen3-8B $SDG/ft/runs/$RUN
ls -lh $SDG/ft/runs/$RUN/hf"
