#!/usr/bin/env python3
"""Retrieval recall on the held-out questions: is the section each question was generated from in the top k?
Usage: rag_recall.py RAG_URL EVAL_JSONL QA_RAW_JSONL OUT_JSON [rerank:true|false] [candidates]"""
import hashlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

url, eval_path, raw_path, out = sys.argv[1:5]
rerank = sys.argv[5].lower() == "true" if len(sys.argv) > 5 else None
cands = int(sys.argv[6]) if len(sys.argv) > 6 else None
# map question id -> (page url, chunk_id) using the generator's raw output (same id formula as gen_qa.py)
gold = {}
for l in open(raw_path):
    r = json.loads(l)
    if "question" in r and "dropped" not in r:
        gold[hashlib.sha1((r["url"] + r["question"]).encode()).hexdigest()[:16]] = (r["url"], r["chunk_id"])
rows = [json.loads(l) for l in open(eval_path)]


def ask(r):
    req = urllib.request.Request(url.rstrip("/") + "/retrieve", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"query": r["prompt"][-1]["content"], "k": 20, "rerank": rerank,
                                                  "candidates": cands}).encode())
    return json.load(urllib.request.urlopen(req, timeout=120))["hits"]


with ThreadPoolExecutor(16) as ex:
    hits = list(ex.map(ask, rows))
ks = [1, 3, 4, 5, 10, 20]
res = {"n": len(rows), "page_recall": {}, "chunk_recall": {}}
per_q = []
for r, h in zip(rows, hits):
    gurl, gcid = gold[r["id"]]
    page_rank = next((i + 1 for i, x in enumerate(h) if x["url"] == gurl), None)
    chunk_rank = next((i + 1 for i, x in enumerate(h) if x["url"] == gurl and x["chunk_id"] == gcid), None)
    per_q.append({"id": r["id"], "page_rank": page_rank, "chunk_rank": chunk_rank})
for k in ks:
    res["page_recall"][f"@{k}"] = round(100 * sum(1 for p in per_q if p["page_rank"] and p["page_rank"] <= k) / len(rows), 1)
    res["chunk_recall"][f"@{k}"] = round(100 * sum(1 for p in per_q if p["chunk_rank"] and p["chunk_rank"] <= k) / len(rows), 1)
json.dump({**res, "per_question": per_q}, open(out, "w"), indent=1)
print(json.dumps(res, indent=2))
