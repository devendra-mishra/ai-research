#!/usr/bin/env python3
"""Endpoint-based eval: answer held-out questions with any OpenAI-compatible endpoints, then score them with
an LLM judge endpoint. Standard library only, so it runs on the login node, a laptop, or CI.

Usage:
  python3 eval_remote.py --config eval_config.json --data eval.jsonl --out eval_out/ [--limit N] [--workers 32]

Config (JSON):
{
  "candidates": [
    {"name": "ft",   "base_url": "http://10.0.12.51:8000/v1", "model": "e2e-docs-qwen3-8b"},
    {"name": "base", "base_url": "http://10.0.12.52:8001/v1", "model": "qwen3-8b-base",
     "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}},
    {"name": "gpt",  "base_url": "https://api.openai.com/v1", "model": "gpt-x", "api_key_env": "OPENAI_API_KEY"}
  ],
  "judge": {"base_url": "http://10.0.12.53:8002/v1", "model": "qwen3-235b-judge"},
  "system_prompt_file": "../data/system_prompt.json"     (optional; defaults to the prompt inside eval.jsonl)
}
Answers already on disk are reused (delete answers_<name>.jsonl to regenerate).
"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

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


def chat(ep, messages, max_tokens, temperature=0.0, retries=4, timeout=300):
    body = {"model": ep["model"], "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    body.update(ep.get("extra_body", {}))
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(ep["api_key_env"]) if ep.get("api_key_env") else ep.get("api_key")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = ep["base_url"].rstrip("/") + "/chat/completions"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            text = d["choices"][0]["message"]["content"] or ""
            return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S).strip()
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            err = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
            if attempt == retries - 1:
                return f"__ERROR__ {err}"
            time.sleep(2 ** attempt)


def pmap(fn, items, workers, label):
    out, t0 = [None] * len(items), time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(fn, items)):
            out[i] = res
            if (i + 1) % 50 == 0 or i + 1 == len(items):
                print(f"  {label}: {i+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    os.makedirs(args.out, exist_ok=True)
    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    sys_prompt = None
    if cfg.get("system_prompt_file"):
        p = os.path.join(os.path.dirname(os.path.abspath(args.config)), cfg["system_prompt_file"])
        sys_prompt = json.load(open(p))["system"]

    def prompt_of(r):
        msgs = [m for m in r["prompt"] if m["role"] != "system"]
        sp = sys_prompt or next((m["content"] for m in r["prompt"] if m["role"] == "system"), None)
        return ([{"role": "system", "content": sp}] if sp else []) + msgs

    # 1) candidate answers
    answers = {}
    for c in cfg["candidates"]:
        path = os.path.join(args.out, f"answers_{c['name']}.jsonl")
        if os.path.exists(path) and sum(1 for _ in open(path)) == len(rows):
            answers[c["name"]] = [json.loads(l) for l in open(path)]
            print(f"[{c['name']}] reusing {path}")
            continue
        print(f"[{c['name']}] generating with {c['model']} @ {c['base_url']}")
        outs = pmap(lambda r: chat(c, prompt_of(r), c.get("max_tokens", 1024)), rows, args.workers, c["name"])
        answers[c["name"]] = [{"id": r["id"], "question": r["prompt"][-1]["content"],
                               "reference": r["completion"][0]["content"], "source": r["source"], "answer": a}
                              for r, a in zip(rows, outs)]
        with open(path, "w") as f:
            for a in answers[c["name"]]:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")

    # 2) judge
    judge, summary = cfg["judge"], {}
    for name, recs in answers.items():
        print(f"[judge] scoring {name} with {judge['model']}")
        def score(a):
            if a["answer"].startswith("__ERROR__"):
                return None, "candidate error"
            t = chat(judge, [{"role": "user", "content": JUDGE_PROMPT.format(
                q=a["question"], ref=a["reference"], ans=a["answer"])}], judge.get("max_tokens", 256))
            m = re.search(r'"score"\s*:\s*([1-5])', t)
            return (int(m.group(1)) if m else None), t
        res = pmap(score, recs, args.workers, f"judge:{name}")
        with open(os.path.join(args.out, f"judged_{name}.jsonl"), "w") as f:
            for a, (s, t) in zip(recs, res):
                f.write(json.dumps({**a, "score": s, "judge": t}, ensure_ascii=False) + "\n")
        v = [s for s, _ in res if s]
        summary[name] = {"n_scored": len(v), "n_failed": len(res) - len(v),
                         "mean": round(sum(v) / max(len(v), 1), 3),
                         "pct_4plus": round(100 * sum(x >= 4 for x in v) / max(len(v), 1), 1),
                         "pct_1": round(100 * sum(x == 1 for x in v) / max(len(v), 1), 1),
                         "hist": {k: v.count(k) for k in range(1, 6)}}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
