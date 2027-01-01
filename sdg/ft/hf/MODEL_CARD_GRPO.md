---
license: apache-2.0
base_model: {{SFT_REPO}}
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- e2e-cloud
- e2e-networks
- documentation-assistant
- rag
- grpo
- vllm
datasets:
- {{DATASET_REPO}}
---

# E2E Cloud Docs Assistant (Qwen3-8B, RAG + GRPO)

A RAG-tuned version of [{{SFT_REPO}}](https://huggingface.co/{{SFT_REPO}}), a Qwen3-8B fine-tune for
[E2E Cloud](https://docs.e2enetworks.com) (the **MyAccount** and **TIR** platforms and their APIs). It was trained with
**GRPO** (reinforcement learning) to answer from documentation excerpts retrieved for each question. The reward was
the score an LLM judge gave its answers.

**Use this model with retrieval.** It expects documentation excerpts in every request (see
[Prompt format](#prompt-format)). For questions without retrieval, use the SFT model.

| On 300 held-out questions, with the same retrieval pipeline | Mean (1–5) | Scored 4–5 | Scored 1 |
|---|---|---|---|
| SFT model + RAG + reranker | 4.05 | 72.3% | 3.0% |
| **This model + RAG + reranker** | **4.44** | **83.7%** | **0.3%** |

These scores come from GPT OSS 120B, which played no part in training (details under [Evaluation](#evaluation)).

## Prompt format

The model was trained on exactly this prompt. Put the instructions in the system prompt and the retrieved excerpts
before the question:

```python
SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.\n\n"
          "Answer using the documentation excerpts provided with the question. Rely on them for every "
          "E2E-specific detail (UI labels, steps, parameters, endpoints, limits, values). If the excerpts do "
          "not contain the answer, say that the documentation provided does not cover it instead of guessing.")


def build_messages(question, sections):
    """sections: retrieved doc sections, best first, each a dict with platform, title, url, text."""
    ctx = "\n\n---\n\n".join(
        f"[{n}] {s['platform']} · {s['title']}\nSource: {s['url']}\n\n{s['text']}"
        for n, s in enumerate(sections, 1))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Documentation excerpts:\n\n{ctx}\n\n===\n\nQuestion: {question}"}]
```

In training, `sections` held the top 4 doc sections (up to about 6,000 tokens). They were retrieved with
[Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) over the top 30 candidates, then reranked with
[Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B). Any retriever works, but answer quality depends on
whether the right section is in the excerpts.

## Run with vLLM

The model is a standard Qwen3 checkpoint (bf16, 16.4 GB). It was tested with **vLLM 0.11.0**. RAG prompts are long,
so allow at least 8k tokens of context:

```bash
pip install "vllm==0.11.0"
vllm serve {{MODEL_REPO}} --served-model-name e2e-docs-rag --max-model-len 16384 --port 8000
```

On Blackwell GPUs (B200/GB200) with vLLM 0.11, set `VLLM_ATTENTION_BACKEND=TRITON_ATTN` first. The default FlashInfer
backend crashed under concurrent load in our tests.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
sections = [{"platform": "TIR", "title": "Nodes", "url": "https://docs.e2enetworks.com/...", "text": "..."}]
r = client.chat.completions.create(model="e2e-docs-rag", temperature=0, max_tokens=640,
                                   messages=build_messages("How do I launch a notebook in TIR?", sections))
print(r.choices[0].message.content)
```

Use temperature 0, as in the evaluation. The bundled chat template turns thinking off by default. Docker and Slurm
commands are the same as on the [SFT model card](https://huggingface.co/{{SFT_REPO}}#run-with-vllm), with
`--max-model-len 16384`.

## Training procedure

**Stage 1, SFT:** full-parameter SFT of Qwen3-8B on 6,927 synthetic Q&A pairs from
[{{DATASET_REPO}}](https://huggingface.co/datasets/{{DATASET_REPO}}). See [{{SFT_REPO}}](https://huggingface.co/{{SFT_REPO}}).

**Stage 2, GRPO on RAG prompts:**

- **Prompts:** the same 6,927 training questions. Each prompt was built the way the RAG server builds it: retrieve,
  rerank, keep the top 4 sections.
  - The question's source section was in the excerpts for 93% of prompts.
  - About 10% of prompts (727) had every section from the source page removed, so that the right answer is to say
    the documentation does not cover it.
- **Rewards** (weights 1.0 / 0.5 / 0.2):
  - **Judge:** DeepSeek V4.1 Flash on E2E Token Factory (BlazeInfer) scores each answer 1–5 against the reference
    answer, mapped to 0–1. On the abstention prompts this is replaced by 1 if the answer declines and 0 if it doesn't.
  - **Grounding:** the share of the answer's specifics (bold UI labels, `code` spans, URLs) that appear in the
    excerpts.
  - **Length:** 1 up to max(600 characters, 2.5× the reference), then falling to 0.

| | |
|---|---|
| Trainer | TRL 0.24 `GRPOTrainer`, DAPO loss, no KL penalty (`beta=0`), vLLM colocated generation |
| Hardware | 8× NVIDIA B200, FSDP2 |
| Batch | 16 questions × 8 sampled answers = 128 completions per step |
| LR | 1e-6 constant, 10 warmup steps |
| Sampling | temperature 0.9, up to 640 new tokens, prompts up to 7,168 tokens |
| Steps | 200 (this checkpoint), about 2 hours |

The run was stopped at step ~219, when sampling entropy had fallen from 0.36 to 0.07. Checkpoints 100, 150 and 200
were evaluated, and 200 scored best.

## Evaluation

There are 300 held-out questions, not used in SFT or GRPO. Each model answered with the same retrieval pipeline at
temperature 0, and two judges on E2E Token Factory scored each answer 1–5 against the documentation's reference
answer:

- **GPT OSS 120B** never scored answers during training, so it gives the independent result.
- **DeepSeek V4.1 Flash** was the training reward, so the model may have learned its preferences.

| Model (all with RAG + reranker) | GPT OSS 120B mean | 4–5 | 1 | DeepSeek V4.1 mean | 4–5 | 1 |
|---|---|---|---|---|---|---|
| SFT model | 4.05 | 72.3% | 3.0% | 3.81 | 68.4% | 7.8% |
| GRPO step 100 | 4.29 | 80.3% | 1.3% | 4.00 | 74.9% | 7.0% |
| GRPO step 150 | 4.38 | 83.0% | 1.0% | 4.17 | 79.3% | 6.0% |
| **GRPO step 200 (this model)** | **4.44** | **83.7%** | **0.3%** | **4.19** | **77.0%** | **4.3%** |

**Answer length:** GRPO answers are a little longer (median 281 vs 220 characters). To check that the judges weren't
simply rewarding length, we looked at the 96 questions where the GRPO answer was no longer than the SFT answer. The
gain held: GPT OSS 4.23 → 4.47, DeepSeek 3.86 → 4.35.

**Head to head (GPT OSS):** this model scored higher on 102 questions, lower on 30, and tied on 168.

**Limitations:**

- The held-out questions come from the same documentation pages as the training data.
- The model still gets facts wrong when retrieval misses the right section.
- Abstention on uncovered questions has not been evaluated separately.

## Disclaimer

This is an unofficial fine-tune, trained on docs.e2enetworks.com as of December 2026. Product details may have
changed since. Link users to the source pages.
