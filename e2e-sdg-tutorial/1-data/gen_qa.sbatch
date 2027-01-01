#!/bin/bash
#SBATCH -J gen-qa
#SBATCH -N1 --gres=gpu:b200:8 --cpus-per-task=64 --mem=0 --time=12:00:00
#SBATCH -o /shared/%u/sdg/logs/%x-%j.out
# Usage: sbatch gen_qa.sbatch <out_subdir> [extra args, e.g. --limit 20]
SDG=${SDG:-/shared/$USER/sdg}
OUT=$SDG/out/${1:-full}; shift || true
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared \
  bash -c "export HF_HOME=$SDG/models/hf VLLM_WORKER_MULTIPROC_METHOD=spawn; nvidia-smi -L; \
  python3 $SDG/scripts/gen_qa.py --docs $SDG/docs --model $SDG/models/Qwen3-235B-A22B-Instruct-2507-FP8 --out $OUT $*"
