#!/usr/bin/env python3
"""GRPO on the RAG prompts (TRL GRPOTrainer, vLLM colocate generation, FSDP2).

Rewards (weights 1.0 / 0.5 / 0.2):
  judge      Token Factory (BlazeInfer) judge, JUDGE_MODEL at JUDGE_URL, scores the answer 1-5 against the reference,
             mapped to 0-1. Default DeepSeek V4.1 Flash; GPT OSS 120B is kept out of training as the independent
             evaluation judge.
             On abstention prompts (source page removed) it is replaced by: 1 if the answer declines, else 0.
  grounding  share of the answer's specifics (bold UI labels, `code` spans, URLs) found in the retrieved context.
  length     1 up to max(600 chars, 2.5x the reference), then falls linearly to 0 at twice that.
Key: JUDGE_API_KEY (a Token Factory API key), read from the environment, never from a file in the repo.

Launch: accelerate launch --config_file fsdp2_grpo.yaml grpo_train.py --model ... --data ... --out ...
"""
import argparse, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max-steps", type=int, default=-1)
ap.add_argument("--lr", type=float, default=1e-6)
ap.add_argument("--beta", type=float, default=0.0)  # >0 needs a reference model; TRL 0.24 cannot FSDP2-wrap it
ap.add_argument("--num-generations", type=int, default=8)
ap.add_argument("--bs", type=int, default=8, help="completions per GPU per micro-step")
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--save-every", type=int, default=50)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

JUDGE_URL = os.environ.get("JUDGE_URL", "https://fast.blazeinfer.ai/v1").rstrip("/")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "deepseek-ai/deepseek-v4.1-flash")
JUDGE_KEY = os.environ["JUDGE_API_KEY"]
JUDGE_MAX_TOKENS = int(os.environ.get("JUDGE_MAX_TOKENS", 2048))  # reasoning models think before the JSON
JUDGE_PROMPT = """You are grading an AI assistant's answer to a customer question about E2E Cloud (E2E Networks).
Compare the candidate answer with the reference answer, which is taken from the official documentation.

Question: {q}

Reference answer: {ref}

Candidate answer: {ans}

Score the candidate from 1 to 5:
5 = fully correct and complete; matches all key facts of the reference
4 = correct, minor omission
3 = partly correct; misses or blurs an important fact
2 = mostly wrong or generic, with little of the reference's specific content
1 = wrong, invented E2E-specific facts (UI labels, endpoints, limits), or a refusal
Penalise invented specifics heavily. Return only JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""
DECLINE = re.compile(r"(does not|doesn't|do not|don't|not) (cover|contain|include|mention|provide|describe)|"
                     r"no information|not (covered|mentioned|included|provided|described)", re.I)
pool = ThreadPoolExecutor(64)


def text_of(c):
    return c[0]["content"] if isinstance(c, list) else c


def judge_one(q, ref, ans):
    body = {"model": JUDGE_MODEL, "temperature": 0.0, "max_tokens": JUDGE_MAX_TOKENS,
            "messages": [{"role": "user", "content": JUDGE_PROMPT.format(q=q, ref=ref, ans=ans)}]}
    for attempt in range(4):
        try:
            req = urllib.request.Request(JUDGE_URL + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {JUDGE_KEY}"})
            t = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"] or ""
            m = re.search(r'"score"\s*:\s*([1-5])', t)
            return (int(m.group(1)) - 1) / 4 if m else None
        except Exception:
            time.sleep(2 ** attempt)
    return None  # TRL ignores None (NaN) for this reward


def judge_reward(prompts, completions, question, reference, abstain, **kw):
    out = [None] * len(completions)
    futs = {}
    for i, (c, q, ref, ab) in enumerate(zip(completions, question, reference, abstain)):
        ans = text_of(c)
        if ab:
            out[i] = 1.0 if DECLINE.search(ans) else 0.0
        else:
            futs[i] = pool.submit(judge_one, q, ref, ans)
    for i, f in futs.items():
        out[i] = f.result()
    return out


SPEC = re.compile(r"\*\*([^*\n]{2,80})\*\*|`([^`\n]{2,120})`|(https?://[^\s)>\]]+)")


def grounding_reward(completions, context, **kw):
    out = []
    for c, ctx in zip(completions, context):
        ans, low = text_of(c), ctx.lower()
        specs = [next(g for g in m.groups() if g) for m in SPEC.finditer(ans)]
        specs = [s.strip().rstrip(".,;:").lower() for s in specs if s.strip()]
        out.append(1.0 if not specs else sum(s in low for s in specs) / len(specs))
    return out


def length_reward(completions, reference, **kw):
    out = []
    for c, ref in zip(completions, reference):
        cap = max(600, 2.5 * len(ref))
        n = len(text_of(c))
        out.append(1.0 if n <= cap else max(0.0, 1.0 - (n - cap) / cap))
    return out


class DCPCheckpoint(TrainerCallback):
    """Every N steps each rank writes its FSDP shard (torch DCP); merge later with merge_dcp.py."""
    def __init__(self, out, every):
        self.out, self.every = out, every

    def on_step_end(self, a, state, control, model=None, **kw):
        if state.global_step % self.every == 0:
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint.state_dict import get_model_state_dict
            d = f"{self.out}/ckpt-{state.global_step}"
            sd = {k: v.to(torch.bfloat16) for k, v in get_model_state_dict(model).items()}  # bf16: half the disk
            dcp.save({"model": sd}, checkpoint_id=f"{d}/pytorch_model_fsdp_0")


class JsonlLog(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, a, state, control, logs=None, **kw):
        if state.is_world_process_zero and logs:
            with open(self.path, "a") as f:
                f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa")
ds = load_dataset("json", data_files=args.data)["train"].shuffle(seed=42)
if args.limit:
    ds = ds.select(range(args.limit))
ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "question", "reference", "context", "abstain")])

cfg = GRPOConfig(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    learning_rate=args.lr,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=10,
    beta=args.beta,
    num_generations=args.num_generations,
    per_device_train_batch_size=args.bs,
    gradient_accumulation_steps=args.accum,
    max_prompt_length=7168,           # long RAG prompts: the default (512) would cut off the documentation
    max_completion_length=640,
    temperature=0.9,
    mask_truncated_completions=True,
    reward_weights=[1.0, 0.5, 0.2],
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=0.35,
    bf16=True,
    gradient_checkpointing=False,     # FSDP activation checkpointing (fsdp2_grpo.yaml)
    logging_steps=1,
    log_completions=True,
    num_completions_to_print=1,
    save_strategy="no",
    report_to="none",
    seed=42,
)
trainer = GRPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                      reward_funcs=[judge_reward, grounding_reward, length_reward],
                      callbacks=[DCPCheckpoint(args.out, args.save_every), JsonlLog(f"{args.out}/metrics.jsonl")])
trainer.train()
DCPCheckpoint(args.out, 1).on_step_end(None, trainer.state, None, model=trainer.model)  # final shard
trainer.accelerator.wait_for_everyone()
if trainer.accelerator.is_main_process:
    tok.save_pretrained(f"{args.out}/ckpt-{trainer.state.global_step}")
    print("final checkpoint:", f"{args.out}/ckpt-{trainer.state.global_step}")
