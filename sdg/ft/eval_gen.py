#!/usr/bin/env python3
"""Answer the held-out questions with a model (vLLM). Usage: eval_gen.py MODEL EVAL_JSONL OUT_JSONL"""
import json, sys
from vllm import LLM, SamplingParams

model, data, out = sys.argv[1:4]
rows = [json.loads(l) for l in open(data)]
llm = LLM(model=model, tensor_parallel_size=1, max_model_len=8192, dtype="bfloat16",
          gpu_memory_utilization=0.85, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=1024)
outs = llm.chat([r["prompt"] for r in rows], sp, use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False})
with open(out, "w") as f:
    for r, o in zip(rows, outs):
        f.write(json.dumps({"id": r["id"], "question": r["prompt"][-1]["content"],
                            "reference": r["completion"][0]["content"], "source": r["source"],
                            "answer": o.outputs[0].text.strip()}, ensure_ascii=False) + "\n")
print("wrote", len(rows), out)
