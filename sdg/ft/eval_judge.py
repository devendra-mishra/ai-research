#!/usr/bin/env python3
"""LLM-as-judge: score candidate answers against the reference. Usage: eval_judge.py JUDGE OUT_DIR NAME1 NAME2 ..."""
import json, re, sys
from collections import defaultdict
from vllm import LLM, SamplingParams

judge, out_dir, names = sys.argv[1], sys.argv[2], sys.argv[3:]
PROMPT = """You are grading an AI assistant's answer to a customer question about E2E Cloud (E2E Networks).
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

sets = {n: [json.loads(l) for l in open(f"{out_dir}/answers_{n}.jsonl")] for n in names}
convs, keys = [], []
for n, rows in sets.items():
    for i, r in enumerate(rows):
        convs.append([{"role": "user", "content": PROMPT.format(q=r["question"], ref=r["reference"], ans=r["answer"])}])
        keys.append((n, i))
llm = LLM(model=judge, tensor_parallel_size=4, enable_expert_parallel=True, max_model_len=16384,
          gpu_memory_utilization=0.9, seed=0)
outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False)
scores = defaultdict(list)
for (n, i), o in zip(keys, outs):
    m = re.search(r'"score"\s*:\s*([1-5])', o.outputs[0].text)
    s = int(m.group(1)) if m else None
    sets[n][i]["score"] = s
    sets[n][i]["judge"] = o.outputs[0].text.strip()
    if s:
        scores[n].append(s)
summary = {}
for n in names:
    v = scores[n]
    summary[n] = {"mean": round(sum(v) / len(v), 3), "pct_4plus": round(100 * sum(x >= 4 for x in v) / len(v), 1),
                  "pct_1": round(100 * sum(x == 1 for x in v) / len(v), 1), "n": len(v)}
    with open(f"{out_dir}/judged_{n}.jsonl", "w") as f:
        for r in sets[n]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
