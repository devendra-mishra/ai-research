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
ap.add_argument("--pack-groups", action="store_true",
                help="Exact-loss speedup: one micro-batch = whole prompt groups, padding trimmed, zero-advantage groups skipped")
ap.add_argument("--fused-is", action="store_true",
                help="With --pack-groups: no separate old-logprob pass; vLLM IS ratio from the loss forward")
ap.add_argument("--async-rollout", action="store_true",
                help="With --pack-groups --fused-is: one-step-off-policy; judge runs in the background during training")
ap.add_argument("--no-phase-timing", action="store_true", help="Disable per-rank performance logs")
ap.add_argument("--trace-step", type=int, default=0, help="Optional one-based step for CPU/CUDA Chrome trace")
args = ap.parse_args()
if args.async_rollout and not (args.pack_groups and args.fused_is):
    ap.error("--async-rollout requires --pack-groups and --fused-is")
if args.fused_is and not args.pack_groups:
    ap.error("--fused-is requires --pack-groups")
if args.trace_step < 0 or (args.trace_step and args.no_phase_timing):
    ap.error("--trace-step requires timing and a nonnegative step")
perf = None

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
PREFETCH = {}  # (question, reference, answer) -> [futures] started by --async-rollout before the batch is scored


def prefetch_judge(questions, references, abstains, answers):
    for q, ref, ab, ans in zip(questions, references, abstains, answers):
        if not ab:
            PREFETCH.setdefault((q, ref, ans), []).append(pool.submit(judge_one, q, ref, ans))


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
        except Exception as exc:
            if perf is not None:
                perf.failure(attempt, exc)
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
            waiting = PREFETCH.get((q, ref, ans))
            futs[i] = waiting.pop() if waiting else pool.submit(judge_one, q, ref, ans)
            if waiting is not None and not waiting:
                PREFETCH.pop((q, ref, ans), None)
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



class GroupPackedGRPOTrainer(GRPOTrainer):
    """Same loss and gradients as GRPOTrainer (DAPO loss), less compute.

    * Rows that cannot change the loss are dropped: advantage 0 (all answers to the prompt scored the same) or
      no unmasked completion token. The DAPO normaliser (num_items_in_batch, a global token count) is unchanged,
      so the summed loss is identical.
    * The remaining rows are gathered from all ranks, sorted by length and split evenly over every
      (micro-batch, rank) slot. Ranks synchronise on every forward/backward, so the step costs what the
      busiest rank does; balancing makes that the average. Neighbours in length order share a slot, so
      padding stays small.
    * A slot left with no row runs one tiny fully-masked row, because FSDP needs every rank to make the same
      forward/backward calls.
    """

    def _prepare_inputs(self, generation_batch):
        if not self.model.training:
            return super()._prepare_inputs(generation_batch)
        if self._step % (self.args.steps_per_generation * self.num_iterations) == 0 or self._buffered_inputs is None:
            m = self._metrics["train"]
            if self.async_rollout:
                nxt = self._launch(generation_batch)  # batch k+1: generated now, judged during this step's training
                cur = self._pending if self._pending is not None else self._launch(generation_batch)  # bootstrap
                self._pending = nxt
                generation_batch, self._forced = cur["inputs"], cur["gen"]
                m["async/staleness"].append(float(self.state.global_step - cur["step"]))
            before = {k: len(v) for k, v in m.items() if k.startswith("sampling/")}
            self._skip_old = self.fused_is
            try:
                out = self._generate_and_score_completions(generation_batch)
            finally:
                self._skip_old = False
                self._forced = None
            if self.fused_is:  # TRL's sampling/* values here came from placeholder old logprobs
                for k in [k for k in m if k.startswith("sampling/")]:
                    del m[k][before.get(k, 0):]
            self._buffered_inputs = self._pack(out)
        inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
        self._step += 1
        return inputs

    fused_is = False
    async_rollout = False
    _pending = None
    _forced = None
    _skip_old = False
    _cur_inputs = None
    _sampling = None

    def _launch(self, inputs):
        """Generate with the current weights (vLLM syncs them first if they changed) and start the judge calls."""
        prompts = [x["prompt"] for x in inputs]
        gen = GRPOTrainer._generate_single_turn(self, prompts, None)  # (prompt_ids, completion_ids, logprobs, kw)
        answers = self.processing_class.batch_decode(gen[1], skip_special_tokens=True)
        prefetch_judge([x["question"] for x in inputs], [x["reference"] for x in inputs],
                       [x["abstain"] for x in inputs], answers)
        return {"inputs": inputs, "gen": gen, "step": self.state.global_step}

    def _generate_single_turn(self, prompts, images):
        if self._forced is not None:  # scoring a batch generated one step earlier
            assert len(self._forced[1]) == len(prompts)
            return self._forced
        return super()._generate_single_turn(prompts, images)

    def _generate(self, prompts, images):
        res = super()._generate(prompts, images)
        self._sampling = res[3]  # vLLM per-token logprobs of the sampled tokens (after temperature)
        return res

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *a, **kw):
        if self._skip_old and not torch.is_grad_enabled():
            # the old-logprob pass: not needed, the IS ratio is computed from the loss forward
            return torch.zeros(input_ids.size(0), logits_to_keep, device=input_ids.device), None
        logps, ent = super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep,
                                                                 *a, **kw)
        inp, self._cur_inputs = self._cur_inputs, None
        if inp is not None and torch.is_grad_enabled():
            d = logps.detach() - inp["sampling_logps"]
            inp["importance_sampling_ratio"] = torch.exp(d).clamp(max=self.vllm_importance_sampling_cap)
            mask = inp["completion_mask"].bool()
            if mask.any():
                m, r = self._metrics["train"], torch.exp(d[mask])
                m["sampling/sampling_logp_difference/mean"].append(d[mask].abs().mean().item())
                m["sampling/sampling_logp_difference/max"].append(d[mask].abs().max().item())
                m["sampling/importance_sampling_ratio/min"].append(r.min().item())
                m["sampling/importance_sampling_ratio/mean"].append(r.mean().item())
                m["sampling/importance_sampling_ratio/max"].append(r.max().item())
                m["sampling/is_capped_frac"].append((r > self.vllm_importance_sampling_cap).float().mean().item())
        return logps, ent

    def _compute_loss(self, model, inputs):
        if "sampling_logps" in inputs:
            self._cur_inputs = inputs  # filled in by the next logprob call (the loss forward)
        return super()._compute_loss(model, inputs)

    def _pack(self, b):
        import torch.distributed as dist
        S, P, r = self.args.steps_per_generation, self.accelerator.num_processes, self.accelerator.process_index
        dev = b["advantages"].device
        extra = [k for k in ("old_per_token_logps", "importance_sampling_ratio", "ref_per_token_logps")
                 if b.get(k) is not None and not (self.fused_is and k != "ref_per_token_logps")]
        if self.fused_is:
            slp = self._sampling
            assert slp is not None and len(slp) == b["advantages"].size(0), "vLLM sampling logprobs missing"
        total = b["prompt_mask"].numel() + b["completion_mask"].numel()
        mine = []
        for i in range(b["advantages"].size(0)):
            cm = b["completion_mask"][i]
            if b["advantages"][i] == 0 or cm.sum() == 0:
                continue
            pm = b["prompt_mask"][i].bool()
            c = int(((b["completion_ids"][i] != self.pad_token_id) | cm.bool()).nonzero()[-1]) + 1
            mine.append({"p": b["prompt_ids"][i][pm].cpu(), "c": b["completion_ids"][i][:c].cpu(),
                         "cm": cm[:c].cpu(), "adv": float(b["advantages"][i]),
                         **{k: b[k][i][:c].cpu() for k in extra}})
            if self.fused_is:
                v = torch.tensor(slp[i][:c], dtype=torch.float32)
                mine[-1]["sampling_logps"] = torch.cat([v, v.new_zeros(c - len(v))])
        allrows = [None] * P
        dist.all_gather_object(allrows, mine)
        rows = [x for part in allrows for x in part]  # same order on every rank
        rows.sort(key=lambda x: len(x["p"]) + len(x["c"]))  # stable, so identical on every rank
        nb = S * P
        q, rem = divmod(len(rows), nb)
        bounds, at = [], 0
        for k in range(nb):
            n = q + (k < rem)
            bounds.append((at, at + n))
            at += n
        out, slots = [], 0
        for j in range(S):
            lo, hi = bounds[j * P + r]
            keys = extra + (["sampling_logps"] if self.fused_is else [])
            mb = self._collate(rows[lo:hi], keys, dev) if hi > lo else self._placeholder(b, extra)
            slots += mb["prompt_ids"].numel() + mb["completion_ids"].numel()
            mb["num_items_in_batch"] = b["num_items_in_batch"]
            out.append(mb)
        m = self._metrics["train"]
        m["efficiency/live_row_frac"].append(len(rows) / (b["advantages"].size(0) * P))
        m["efficiency/trained_slot_frac"].append(slots / total)
        return out

    def _collate(self, rows, extra, dev):
        from trl.trainer.utils import pad
        t = lambda v: v.to(dev)
        mb = {"prompt_ids": pad([t(x["p"]) for x in rows], padding_value=self.pad_token_id, padding_side="left"),
              "prompt_mask": pad([t(torch.ones_like(x["p"])) for x in rows], padding_value=0, padding_side="left"),
              "completion_ids": pad([t(x["c"]) for x in rows], padding_value=self.pad_token_id, padding_side="right"),
              "completion_mask": pad([t(x["cm"]) for x in rows], padding_value=0, padding_side="right"),
              "advantages": torch.tensor([x["adv"] for x in rows], device=dev)}
        for k in extra:
            mb[k] = pad([t(x[k]) for x in rows], padding_value=0.0, padding_side="right")
        return mb

    def _placeholder(self, b, extra):
        # Last 8 prompt tokens + 2 completion tokens, all masked: zero loss, tiny compute. Width 2, not 1:
        # TRL treats width-1 tensors as sequence-level and would log them without the mask.
        mb = {"prompt_ids": b["prompt_ids"][:1, -8:], "prompt_mask": b["prompt_mask"][:1, -8:].clone().fill_(1),
              "completion_ids": b["completion_ids"][:1, :2],
              "completion_mask": torch.zeros_like(b["completion_mask"][:1, :2]),
              "advantages": torch.zeros_like(b["advantages"][:1])}
        for k in extra:
            mb[k] = b[k][:1, :2]
        if self.fused_is:
            mb["sampling_logps"] = torch.zeros(1, 2, device=b["advantages"].device)
        return mb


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
GroupPackedGRPOTrainer.fused_is = args.fused_is
GroupPackedGRPOTrainer.async_rollout = args.async_rollout
trainer = (GroupPackedGRPOTrainer if args.pack_groups else GRPOTrainer)(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                      reward_funcs=[judge_reward, grounding_reward, length_reward],
                      callbacks=[DCPCheckpoint(args.out, args.save_every), JsonlLog(f"{args.out}/metrics.jsonl")])
if not args.no_phase_timing:
    import grpo_perf
    try:
        perf = grpo_perf.Timer(args.out, trainer.accelerator.process_index,
                               trainer.accelerator.num_processes, torch, args.trace_step)
    except OSError as exc:
        print("Timing output unavailable:", type(exc).__name__)
    if perf is not None:
        judge_one = perf.judge(judge_one)
        for i, fn in enumerate(trainer.reward_funcs):
            trainer.reward_funcs[i] = perf.phase(fn.__name__)(fn)
        for callback in trainer.callback_handler.callbacks:
            if isinstance(callback, DCPCheckpoint):
                perf.wrap(callback, "on_step_end", "checkpoint")
        grpo_perf.install(trainer, perf, TrainerCallback)
        if trainer.accelerator.is_main_process:
            print("GRPO timing directory:", perf.path, flush=True)
trainer.train()
DCPCheckpoint(args.out, 1).on_step_end(None, trainer.state, None, model=trainer.model)  # final shard
trainer.accelerator.wait_for_everyone()
if trainer.accelerator.is_main_process:
    tok.save_pretrained(f"{args.out}/ckpt-{trainer.state.global_step}")
    print("final checkpoint:", f"{args.out}/ckpt-{trainer.state.global_step}")
