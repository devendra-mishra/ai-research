#!/bin/bash
#SBATCH -J rag-index
#SBATCH -N1 --gres=gpu:b200:1 --cpus-per-task=16 --mem=128G --time=01:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
cd $SDG/rag && python3 build_index.py --docs $SDG/docs --embed-model $SDG/models/Qwen3-Embedding-8B --out $SDG/rag/index"
