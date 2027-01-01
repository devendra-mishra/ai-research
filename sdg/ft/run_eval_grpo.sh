#!/bin/bash
# Evaluate GRPO checkpoints behind the RAG servers; Token Factory judges only.
cd ~/sdg/ft; export BLAZE_API_KEY=$(cat ~/.secrets/blaze_key)
O=eval/grpo; mkdir -p $O/gptoss $O/deepseek
for p in 8102 8103 8104; do until curl -sf -m5 http://10.0.12.51:$p/v1/models >/dev/null; do sleep 10; done; done
for p in 8002 8003 8004; do until curl -sf -m5 http://10.0.12.51:$p/v1/models >/dev/null; do sleep 10; done; done
echo "servers up $(date +%H:%M)"
python3 eval_remote.py --config eval_config_grpo_gptoss.json --data ../data/eval.jsonl --out $O/gptoss --workers 16
cp $O/gptoss/answers_*.jsonl $O/deepseek/
python3 eval_remote.py --config eval_config_grpo_deepseek.json --data ../data/eval.jsonl --out $O/deepseek --workers 16
echo ALL_DONE
