#!/usr/bin/env python3
"""Merge FSDP sharded (DCP) checkpoint into a HF bf16 safetensors model.
Usage: merge_dcp.py BASE_MODEL RUN_DIR   (writes RUN_DIR/hf)"""
import os, sys, glob, torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
from transformers import AutoModelForCausalLM, AutoTokenizer

base, run = sys.argv[1], sys.argv[2]
dcp = glob.glob(os.path.join(run, "pytorch_model_fsdp_*"))[0]
tmp = os.path.join(run, "full_state.pt")
dcp_to_torch_save(dcp, tmp)
sd = torch.load(tmp, map_location="cpu", weights_only=False)
sd = sd.get("model", sd)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
missing, unexpected = model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=False)
print("missing:", missing, "unexpected:", unexpected)
assert not missing and not unexpected, "state dict mismatch"
out = os.path.join(run, "hf")
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(run if os.path.exists(os.path.join(run, "tokenizer_config.json")) else base).save_pretrained(out)
os.remove(tmp)
print("saved", out)
