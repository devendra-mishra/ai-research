#!/usr/bin/env python3
"""Turn out/full/train.jsonl into TRL prompt/completion splits (train + held-out eval)."""
import json, random, sys, os

SYSTEM = ("You are the E2E Cloud documentation assistant. Answer questions about E2E Networks' MyAccount "
          "and TIR platforms and their APIs accurately and concisely, using numbered steps for procedures, "
          "bold for UI labels and backticks for parameters, values and endpoints.")

src, out_dir = sys.argv[1], sys.argv[2]
n_eval = int(sys.argv[3]) if len(sys.argv) > 3 else 300
rows = [json.loads(l) for l in open(src)]
random.seed(42)
random.shuffle(rows)
os.makedirs(out_dir, exist_ok=True)


def conv(r):
    q, a = r["messages"][0]["content"], r["messages"][1]["content"]
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
            "completion": [{"role": "assistant", "content": a}],
            "source": r["source"], "platform": r["platform"], "id": r["id"]}


for name, part in (("eval", rows[:n_eval]), ("train", rows[n_eval:])):
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
        for r in part:
            f.write(json.dumps(conv(r), ensure_ascii=False) + "\n")
    print(name, len(part))
json.dump({"system": SYSTEM}, open(os.path.join(out_dir, "system_prompt.json"), "w"), indent=2)
