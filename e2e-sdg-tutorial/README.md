# Docs assistant on TIR Slurm Cluster, evaluated with TIR Token Factory

Companion code for the guide "Build a docs assistant on TIR Slurm Cluster and evaluate it with Token Factory".
It turns a documentation site into synthetic Q&A, fine-tunes Qwen3-8B, serves it with vLLM, adds retrieval with a
reranker, and scores every stage with Token Factory models (OpenAI-compatible, `https://fast.blazeinfer.ai/v1`) as judges.

Tested on one TIR Slurm Cluster worker with 8x NVIDIA B200, vLLM 0.11.0 (PyTorch 2.8, CUDA 12.8), TRL 0.24.0.

## Layout on the cluster

All scripts read `SDG`, your working folder on a mounted volume (default `/shared/$USER/sdg`).

```bash
export SDG=/shared/$USER/sdg
mkdir -p $SDG/{docs,images,models,logs,out,scripts,data,ft,rag}
cp 1-data/*                 $SDG/scripts/
cp 2-finetune/* 3-serve/* 4-eval/*   $SDG/ft/
cp 5-rag/* 6-grpo/build_grpo_data.*   $SDG/rag/
cp 6-grpo/grpo* 6-grpo/fsdp2_grpo.yaml $SDG/ft/
```

| Folder | Step | Main files |
| --- | --- | --- |
| `1-data` | Import the vLLM image, download models, generate Q&A | `import_image.sbatch`, `download_model.py`, `gen_qa.py`, `gen_qa.sbatch` |
| `2-finetune` | Full fine-tune with TRL + FSDP2, merge shards | `prep_data.py`, `train_sft.py`, `fsdp2.yaml`, `train.sbatch`, `merge_dcp.py` |
| `3-serve` | Any model as an OpenAI-compatible endpoint | `serve_model.sbatch` |
| `4-eval` | Answer + judge through any OpenAI-compatible endpoints | `eval_remote.py`, `eval_config.example.json` |
| `5-rag` | Embedding index, reranker, RAG proxy, recall test | `build_index.py`, `rag_server.py`, `rag_prompt.py`, `rag_recall.py`, `*.sbatch` |
| `6-grpo` | GRPO on the RAG prompts, Token Factory judge as reward | `build_grpo_data.py`, `grpo_train.py`, `fsdp2_grpo.yaml`, `*.sbatch` |

## Quick run

```bash
sbatch $SDG/scripts/import_image.sbatch                       # once
sbatch $SDG/scripts/gen_qa.sbatch test --limit 20             # read the output, then:
sbatch $SDG/scripts/gen_qa.sbatch full
python3 $SDG/ft/prep_data.py $SDG/out/full/train.jsonl $SDG/data 300
sbatch $SDG/ft/train.sbatch qwen3-8b-e2edocs --epochs 2
sbatch -J serve-ft --gres=gpu:b200:1 $SDG/ft/serve_model.sbatch $SDG/ft/runs/qwen3-8b-e2edocs/hf e2e-docs-qwen3-8b 8000 --max-model-len 16384
sbatch $SDG/rag/build_index.sbatch
sbatch $SDG/rag/rag_server.sbatch http://<worker-ip>:8000/v1 e2e-docs-qwen3-8b 8020
export TOKEN_FACTORY_API_KEY="<your-api-key>"
cd $SDG/ft && python3 eval_remote.py --config eval_config.json --data $SDG/data/eval.jsonl --out eval/run1 --workers 16
# GRPO (reads TOKEN_FACTORY_API_KEY, passed to the job's environment only)
sbatch $SDG/rag/build_grpo_data.sbatch
sbatch $SDG/ft/grpo.sbatch long --epochs 2                    # checkpoints every 50 steps
python3 $SDG/ft/merge_dcp.py $SDG/ft/runs/qwen3-8b-e2edocs/hf $SDG/ft/runs/grpo-long/ckpt-200   # writes ckpt-200/hf
```

Keep API keys in environment variables; configs only name the variable (`api_key_env`).
