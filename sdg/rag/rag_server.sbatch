#!/bin/bash
#SBATCH -J rag-server
#SBATCH -N1 --gres=gpu:b200:1 --cpus-per-task=16 --mem=128G --time=7-00:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# Usage: sbatch rag_server.sbatch UPSTREAM_URL UPSTREAM_MODEL [PORT]
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
export INDEX_DIR=$SDG/rag/index EMBED_MODEL=$SDG/models/Qwen3-Embedding-8B RERANK_MODEL=${RERANK_MODEL-$SDG/models/Qwen3-Reranker-8B} RERANK_CANDIDATES=${RERANK_CANDIDATES:-30} UPSTREAM_URL=$1 UPSTREAM_MODEL=$2
PORT=${3:-8020}
echo "SERVER: http://$(hostname -i | awk '{print $1}'):$PORT/v1  model=e2e-docs-rag  upstream=$1 ($2)"
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
cd $SDG/rag && python3 -m uvicorn rag_server:app --host 0.0.0.0 --port $PORT --workers 1"
