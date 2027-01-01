#!/usr/bin/env python3
"""Full-parameter SFT of a causal LM on the docs Q&A data with TRL + FSDP2 (launched by accelerate)."""
import argparse, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--bs", type=int, default=4, help="per-device batch size")
ap.add_argument("--accum", type=int, default=2)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa")
ds = load_dataset("json", data_files={"train": f"{args.data}/train.jsonl", "eval": f"{args.data}/eval.jsonl"})
ds = ds.remove_columns(["source", "platform", "id"])

cfg = SFTConfig(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.0,
    per_device_train_batch_size=args.bs,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=args.accum,
    max_length=2048,
    completion_only_loss=True,        # loss on the assistant answer only
    bf16=True,
    gradient_checkpointing=False,     # done by FSDP activation checkpointing (see fsdp2.yaml)
    eval_strategy="steps",
    eval_steps=25,
    logging_steps=5,
    save_strategy="no",               # save once at the end
    report_to="none",
    dataloader_num_workers=4,
    seed=42,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["eval"],
                     processing_class=tok)
trainer.train()
metrics = trainer.evaluate()
trainer.log_metrics("eval", metrics)
# Save sharded weights with torch DCP (each rank writes its own shard; merged later by merge_dcp.py).
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict
trainer.accelerator.wait_for_everyone()
dcp.save({"model": get_model_state_dict(trainer.model)}, checkpoint_id=f"{args.out}/pytorch_model_fsdp_0")
trainer.accelerator.wait_for_everyone()
if trainer.accelerator.is_main_process:
    tok.save_pretrained(args.out)
trainer.accelerator.wait_for_everyone()
