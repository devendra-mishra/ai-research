#!/bin/bash
#SBATCH -J grpo-data
#SBATCH -N1 --gres=gpu:b200:8 --cpus-per-task=64 --mem=512G --time=03:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
export SDG=$SDG; cd $SDG/rag
for i in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=\$i python3 build_grpo_data.py --shard \$i --nshards 8 --out $SDG/data/grpo > $SDG/logs/grpo-data-shard\$i.log 2>&1 & done
wait
cat $SDG/data/grpo/part-*.jsonl > $SDG/data/grpo/train.jsonl
python3 -c \"
import json; rows=[json.loads(l) for l in open('$SDG/data/grpo/train.jsonl')]
print('rows', len(rows), 'abstain', sum(r['abstain'] for r in rows), 'gold_in_ctx (non-abstain)', sum(r['gold_in_ctx'] for r in rows if not r['abstain']), '/', sum(not r['abstain'] for r in rows))
\"
tail -2 $SDG/logs/grpo-data-shard*.log"
