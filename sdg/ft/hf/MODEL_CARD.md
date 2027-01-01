---
license: apache-2.0
base_model: Qwen/Qwen3-8B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- e2e-cloud
- e2e-networks
- documentation-assistant
- sft
- vllm
datasets:
- {{DATASET_REPO}}
---

# E2E Cloud Docs Assistant (Qwen3-8B SFT)

A full-parameter fine-tune of [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) that answers questions about
[E2E Cloud](https://docs.e2enetworks.com): the **MyAccount** and **TIR** platforms and their APIs. It follows the style
of the documentation: numbered steps for procedures, **bold** UI labels, and `backticks` for parameters and endpoints.

> **Limitations:** this is an 8B model trained on synthetic Q&A. It knows the docs' structure and style but still
> gets specific facts wrong. In our evaluation it scored 4 or 5 out of 5 on about 30% of held-out questions and
> was wrong on about 18%. Do not treat its answers as authoritative. For production, pair it with retrieval over
> the live docs (RAG) and link users to the source pages.

## System prompt

Every request should include the system prompt the model was trained with:

```python
SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.")
```

## Run with vLLM

The model is a standard Qwen3 checkpoint (bf16, 16.4 GB), so any recent vLLM can serve it (Qwen3 support began in
v0.8.5). The commands below were tested with **vLLM 0.11.0** on an NVIDIA B200, loading the model straight from
this repo.

**Hardware:** one GPU with **24 GB or more** (e.g. L4/A10G 24 GB at a shorter context, A100/H100/H200/B200 for
throughput). For two smaller GPUs, add `--tensor-parallel-size 2`.

### 1. Start an OpenAI-compatible server

**pip**

```bash
pip install "vllm==0.11.0"
vllm serve {{MODEL_REPO}} \
  --served-model-name e2e-docs-qwen3-8b \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

**Docker**

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:v0.11.0 \
  --model {{MODEL_REPO}} --served-model-name e2e-docs-qwen3-8b --max-model-len 8192
```

**Slurm with Pyxis/enroot**

```bash
srun --gres=gpu:1 --container-image=vllm/vllm-openai:v0.11.0 \
  vllm serve {{MODEL_REPO}} --served-model-name e2e-docs-qwen3-8b \
  --host 0.0.0.0 --port 8000 --max-model-len 8192
```

The server is ready when the log shows `Application startup complete`. Check it with
`curl http://localhost:8000/v1/models`.

### 2. Send requests

Always send the **system prompt** (see `SYSTEM` above) and use **temperature 0**, which is how the model was
evaluated. You don't need to pass `enable_thinking`: the bundled chat template turns thinking off by default,
and the model was not trained to think.

**curl**

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "e2e-docs-qwen3-8b",
    "temperature": 0,
    "max_tokens": 512,
    "messages": [
      {"role": "system", "content": "You are the E2E Cloud documentation assistant. Answer questions about E2E Networks'"'"' MyAccount and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, bold for UI labels and backticks for parameters, values and endpoints."},
      {"role": "user", "content": "How do I create a project in MyAccount?"}
    ]
  }' | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

**Python (OpenAI client, streaming)**

```python
from openai import OpenAI

SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.")

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

stream = client.chat.completions.create(
    model="e2e-docs-qwen3-8b",
    messages=[{"role": "system", "content": SYSTEM},
              {"role": "user", "content": "How do I launch a notebook in TIR?"}],
    temperature=0,
    max_tokens=512,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

### 3. Offline batch inference (no server)

```python
from vllm import LLM, SamplingParams

SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.")
questions = [
    "How do I attach a block storage volume to a node in MyAccount?",
    "What is a model endpoint in TIR?",
]

llm = LLM(model="{{MODEL_REPO}}", max_model_len=8192)
params = SamplingParams(temperature=0, max_tokens=512)
outputs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in questions],
                   params)
for q, o in zip(questions, outputs):
    print(f"Q: {q}\nA: {o.outputs[0].text}\n")
```

### Useful options

| Option | When to use it |
|---|---|
| `--max-model-len 8192` | Plenty for Q&A (training used 2,048 tokens). Lower it, e.g. to 4096, on 24 GB GPUs. |
| `--gpu-memory-utilization 0.90` | Share of GPU memory vLLM may use for weights and KV cache. Lower it if other processes share the GPU. |
| `--tensor-parallel-size N` | Split the model across N GPUs. |
| `--max-num-seqs 64` | Cap on concurrent sequences; lower it to reduce memory spikes under heavy load. |
| `--api-key <secret>` | Require `Authorization: Bearer <secret>` on every request. Use it whenever the port is reachable by others. |
| `--host 0.0.0.0` | Listen on all interfaces, not just localhost (e.g. inside containers or clusters). |
| `VLLM_ATTENTION_BACKEND=TRITON_ATTN` | **On Blackwell GPUs (B200/GB200) with vLLM 0.11**, set this environment variable before `vllm serve`. The default FlashInfer backend crashed under concurrent load in our tests with `aligned_alloc … Buffer overflow`. |

## Run with Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{{MODEL_REPO}}")
model = AutoModelForCausalLM.from_pretrained("{{MODEL_REPO}}", dtype="bfloat16", device_map="auto")
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "How do I delete a reserved IP?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=512)[0][ids.shape[1]:], skip_special_tokens=True))
```

## Training data

[{{DATASET_REPO}}](https://huggingface.co/datasets/{{DATASET_REPO}}) has 7,227 synthetic single-turn Q&A pairs.
They were generated by Qwen3-235B-A22B-Instruct-2507-FP8 from 1,510 pages (1,759 sections) of
docs.e2enetworks.com, using the site's Markdown page copies. Each answer is grounded in one documentation section;
pairs with malformed output, references to "the passage", or duplicate questions were filtered out.
By source section: TIR 2,724 · MyAccount 2,465 · API reference 2,038.

## Training procedure

| | |
|---|---|
| Method | Full-parameter SFT (TRL 0.24 `SFTTrainer`), loss on assistant tokens only |
| Hardware | 8× NVIDIA B200, FSDP2 with activation checkpointing |
| Data | 6,927 train / 300 held-out eval (random split) |
| Epochs | 2 (a 3-epoch run overfit: eval loss rose from 1.07 to 1.29) |
| LR / schedule | 1e-5, cosine, 3% warmup |
| Global batch | 64 (4 per device × 8 GPUs × 2 accumulation) |
| Max length | 2,048 tokens |
| Precision | bf16 mixed precision (fp32 master weights) |
| Train time | ~2 minutes |
| Final eval loss | 1.094 |

## Evaluation

300 held-out questions, answered at temperature 0 by each model, then scored 1–5 against the documentation's
reference answer by Qwen3-235B-A22B-Instruct-2507 (LLM-as-judge, heavy penalty for invented specifics).

| Model | Mean score | Scored 4–5 | Scored 1 (wrong/invented) |
|---|---|---|---|
| Qwen3-8B (base, same system prompt) | 2.26 | 11.3% | 32.7% |
| **This model** | **2.83** | **29.7%** | **17.7%** |

Head-to-head on the same questions: this model scored higher on 147, lower on 51, and tied on 102.
The held-out questions come from the same documentation pages as the training data, so this measures
recall of documented facts, not generalisation to undocumented topics.

## Disclaimer

This is an unofficial fine-tune. The documentation it was trained on reflects docs.e2enetworks.com as of
December 2026, and product details may have changed since.
