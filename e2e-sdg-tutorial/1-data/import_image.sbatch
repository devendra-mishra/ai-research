#!/bin/bash
#SBATCH -J import-vllm
#SBATCH -N1 --cpus-per-task=32 --time=02:00:00
#SBATCH -o /shared/%u/sdg/logs/%x-%j.out
SDG=${SDG:-/shared/$USER/sdg}
set -e
export ENROOT_CACHE_PATH=$SDG/images/.cache ENROOT_TEMP_PATH=/tmp
enroot import -o $SDG/images/vllm-0.11.0.sqsh docker://vllm/vllm-openai:v0.11.0
ls -lh $SDG/images/
