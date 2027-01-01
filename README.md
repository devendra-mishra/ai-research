# ai-research

Build a documentation assistant from a docs site, end to end, on a Slurm GPU cluster: generate synthetic Q&A,
fine-tune **Qwen3-8B**, serve it with **vLLM**, add retrieval with a reranker (RAG), improve it further with
**GRPO** (reinforcement learning with an LLM judge as the reward), and score every stage with LLM judges.

The worked example is the [E2E Cloud documentation](https://docs.e2enetworks.com) (the MyAccount and TIR
platforms and their APIs). Everything was run on one Slurm worker with 8× NVIDIA B200, managed by
[Slinky](https://github.com/SlinkyProject/slurm-operator) (Slurm on Kubernetes).

## Results

300 held-out questions, answered at temperature 0 and scored 1–5 against the documentation's reference answer.

**Fine-tuning alone** (judge: Qwen3-235B-A22B-Instruct-2507)

| Model | Mean | Scored 4–5 | Scored 1 (wrong) |
|---|---|---|---|
| Qwen3-8B base | 2.26 | 11.3% | 32.7% |
| SFT model | 2.83 | 29.7% | 17.7% |

**With RAG + reranker** (judge: GPT OSS 120B, which played no part in training)

| Model | Mean | Scored 4–5 | Scored 1 (wrong) |
|---|---|---|---|
| SFT model | 4.05 | 72.3% | 3.0% |
| **SFT + GRPO (step 200)** | **4.44** | **83.7%** | **0.3%** |

Fine-tuning teaches the style and structure of the docs, but an 8B model still gets many facts wrong on its own.
Retrieval fixes most of that, and GRPO on top teaches the model to use the retrieved excerpts better. The full
evaluation, including a second judge and a check that GRPO wasn't just rewarded for longer answers, is in
[`sdg/ft/hf/MODEL_CARD_GRPO.md`](sdg/ft/hf/MODEL_CARD_GRPO.md).

## Pipeline

```
docs (Markdown)
   │  1. gen_qa.py         a large model on vLLM writes grounded Q&A pairs per doc section
   ▼
train / eval split
   │  2. train_sft.py      full fine-tune of Qwen3-8B with TRL + FSDP2, then merge shards
   ▼
SFT model ──► 3. vLLM      OpenAI-compatible endpoint
   │
   │  5. RAG               Qwen3-Embedding index + Qwen3 reranker, served as an OpenAI-compatible proxy
   ▼
   │  6. grpo_train.py     GRPO on RAG prompts, LLM judge score as the reward
   ▼
GRPO model
        4. eval_remote.py  answers + LLM-judge scores for any set of OpenAI-compatible endpoints, at every stage
```

## Repository layout

| Path | What it is |
|---|---|
| [`e2e-sdg-tutorial/`](e2e-sdg-tutorial/) | **Start here.** Clean, numbered companion code for the guide, one folder per stage (`1-data` … `6-grpo`), with a quick-run script. Paths are configurable through `$SDG`. |
| [`sdg/`](sdg/) | The original working code the tutorial came from, including every eval config used for the results above and Hugging Face publishing. It has paths hardcoded for the cluster it ran on. |
| `sdg/gen_qa.py` | Synthetic Q&A generation from Markdown docs with vLLM |
| `sdg/ft/` | SFT and GRPO training (`train_sft.py`, `grpo_train.py`, FSDP2 configs, `grpo_perf.py` timing, `grpo_phase*.sbatch` speed comparisons), shard merging, serving, and evaluation (`eval_remote.py`, `eval_gen.py`, `eval_judge.py`, `eval_config_*.json`) |
| `sdg/ft/hf/` | Model and dataset cards, scripts to publish to the Hugging Face Hub, and client snippets (Python, curl, offline vLLM) |
| `sdg/rag/` | Embedding index, reranker, RAG proxy server, recall measurement, and GRPO data builder |

## Quick start

Full instructions are in [`e2e-sdg-tutorial/README.md`](e2e-sdg-tutorial/README.md). In short:

```bash
export SDG=/shared/$USER/sdg          # working folder on a shared volume
# copy the tutorial scripts into $SDG (see the tutorial README), then:

sbatch $SDG/scripts/import_image.sbatch                    # import the vLLM container, once
sbatch $SDG/scripts/gen_qa.sbatch full                     # 1. generate Q&A
python3 $SDG/ft/prep_data.py $SDG/out/full/train.jsonl $SDG/data 300
sbatch $SDG/ft/train.sbatch qwen3-8b-e2edocs --epochs 2    # 2. fine-tune
sbatch $SDG/ft/serve_model.sbatch <model-dir> <name> 8000  # 3. serve
sbatch $SDG/rag/build_index.sbatch                         # 5. RAG index + proxy
sbatch $SDG/rag/rag_server.sbatch http://<worker-ip>:8000/v1 <name> 8020
python3 $SDG/ft/eval_remote.py --config eval_config.json \
  --data $SDG/data/eval.jsonl --out eval/run1              # 4. evaluate
sbatch $SDG/rag/build_grpo_data.sbatch                     # 6. GRPO
sbatch $SDG/ft/grpo.sbatch long --epochs 2
```

## GRPO speed options

`sdg/ft/grpo_train.py` has optional flags to make GRPO training faster. All are off by default, so a plain run
behaves as before. Each flag builds on the one above it:

| Flag | What it does | Needs |
|---|---|---|
| `--pack-groups` | Each micro-batch holds whole prompt groups with padding trimmed, and skips groups where every answer got the same reward (zero advantage, so no gradient). The loss is unchanged. | — |
| `--fused-is` | Drops the separate pass that recomputes old log-probs, and takes the importance-sampling ratio against vLLM's log-probs from the loss forward pass instead. | `--pack-groups` |
| `--async-rollout` | Runs the judge in the background while the model trains, so training uses rewards from one step behind (one-step off-policy). This does change the training dynamics. | `--pack-groups --fused-is` |
| `--trace-step N` | Records a CPU/CUDA Chrome trace of step N (counting from 1). | timing on |
| `--no-phase-timing` | Turns off the per-GPU timing logs. | — |

Timing logs are on by default. `grpo_perf.py` writes one file per GPU to
`<out>/performance/<SLURM_JOB_ID>/rank-<N>.jsonl`, with timings only: no prompts, responses or error text.

To compare them, the `grpo_phase*.sbatch` scripts each run 30 timed steps from the same SFT checkpoint and record
GPU use with `nvidia-smi dmon`:

| Script | Flags |
|---|---|
| `grpo_phase0.sbatch` | baseline (same settings as the main GRPO run) |
| `grpo_phase1b.sbatch` | `--pack-groups` |
| `grpo_phase1c.sbatch` | `--pack-groups --fused-is` |
| `grpo_phase2.sbatch` | `--pack-groups --fused-is --async-rollout` |

These scripts have the cluster's paths written in and read the judge key from `$HOME/.secrets/blaze_key`.
Change `SDG` and the key path before you run them elsewhere.

## Requirements

- A Slurm cluster with GPUs and Pyxis/enroot for containers (tested on 8× B200)
- vLLM 0.11.0 (PyTorch 2.8, CUDA 12.8), TRL 0.24.0, Accelerate with FSDP2
- An OpenAI-compatible endpoint for the judge models (the results above used E2E Token Factory)

**API keys** stay in environment variables. Eval configs only name the variable to read
(`"api_key_env": "BLAZE_API_KEY"`), so no secrets live in this repo.

## License

The tutorial code is licensed under Apache 2.0 (see [`e2e-sdg-tutorial/LICENSE`](e2e-sdg-tutorial/LICENSE)).
