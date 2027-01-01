#!/bin/bash
#SBATCH -J eval-sft
#SBATCH -N1 --gres=gpu:b200:4 --cpus-per-task=64 --mem=0 --time=03:00:00
#SBATCH -o /shared/slinky-slurm-894/home/admin-894/sdg/logs/%x-%j.out
# Usage: sbatch eval.sbatch [run_name]
SDG=/shared/slinky-slurm-894/home/admin-894/sdg
RUN=${1:-qwen3-8b-e2edocs-ep2}
E=$SDG/ft/eval/$RUN; mkdir -p $E
srun --container-image=$SDG/images/vllm-0.11.0.sqsh --container-mounts=/shared:/shared bash -c "
export HF_HOME=$SDG/models/hf VLLM_WORKER_MULTIPROC_METHOD=spawn
cd $SDG/ft
CUDA_VISIBLE_DEVICES=0 python3 eval_gen.py $SDG/models/Qwen3-8B $SDG/data/eval.jsonl $E/answers_base.jsonl > $E/gen_base.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 eval_gen.py $SDG/ft/runs/$RUN/hf $SDG/data/eval.jsonl $E/answers_ft.jsonl > $E/gen_ft.log 2>&1 &
wait; tail -1 $E/gen_base.log $E/gen_ft.log
python3 eval_judge.py $SDG/models/Qwen3-235B-A22B-Instruct-2507-FP8 $E base ft 2>&1 | grep -v -E 'INFO|WARNING'
"
