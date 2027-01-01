#!/usr/bin/env python3
"""Build GRPO prompts: for every training question, retrieve + rerank exactly like rag_server.py and build the same
RAG prompt. About ABSTAIN_RATE of prompts have every section from the question's source page removed, so the
right behaviour there is to say the documentation provided does not cover it.

Usage (one process per GPU): build_grpo_data.py --shard I --nshards N --out DIR
Output: DIR/part-I.jsonl with prompt, reference, context, abstain, gold_in_ctx, question, id.
"""
import argparse, hashlib, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from embedder import Embedder
from reranker import Reranker
from rag_prompt import doc_text, build_context, augment_messages

SDG = os.environ.get("SDG", "/shared/slinky-slurm-894/home/admin-894/sdg")
ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, required=True)
ap.add_argument("--nshards", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--candidates", type=int, default=30)
ap.add_argument("--abstain-rate", type=float, default=0.10)
ap.add_argument("--ctx-tokens", type=int, default=6000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# source section of each question (same id formula as gen_qa.py)
gold = {}
for l in open(f"{SDG}/out/full/qa_raw.jsonl"):
    r = json.loads(l)
    if "question" in r and "dropped" not in r:
        gold[hashlib.sha1((r["url"] + r["question"]).encode()).hexdigest()[:16]] = (r["url"], r["chunk_id"])

rows = [json.loads(l) for l in open(f"{SDG}/data/train.jsonl")]
rows = rows[args.shard::args.nshards]
chunks = [json.loads(l) for l in open(f"{SDG}/rag/index/chunks.jsonl")]
mat = torch.from_numpy(np.load(f"{SDG}/rag/index/embeddings.npy")).to("cuda")
emb = Embedder(f"{SDG}/models/Qwen3-Embedding-8B")
rr = Reranker(f"{SDG}/models/Qwen3-Reranker-8B")
print(f"shard {args.shard}: {len(rows)} questions", flush=True)

out = open(f"{args.out}/part-{args.shard}.jsonl", "w")
for n, r in enumerate(rows):
    q = r["prompt"][-1]["content"]
    gurl, gcid = gold[r["id"]]
    qv = torch.from_numpy(emb.embed_queries([q])).to("cuda")
    top = torch.topk((mat @ qv.T).squeeze(1), k=args.candidates)
    hits = [chunks[i] for i in top.indices.tolist()]
    scores = rr.score(q, [doc_text(h) for h in hits])
    hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]
    # deterministic ~10% abstention cases: drop every section of the source page
    abstain = int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 1000 < args.abstain_rate * 1000
    if abstain:
        hits = [h for h in hits if h["url"] != gurl]
    hits = hits[:args.k]
    ctx, n_used = build_context(hits, emb.tok, args.ctx_tokens)
    used = hits[:n_used]
    out.write(json.dumps({
        "prompt": augment_messages(r["prompt"], ctx),
        "reference": r["completion"][0]["content"],
        "context": ctx,
        "abstain": abstain,
        "gold_in_ctx": any(h["url"] == gurl and h["chunk_id"] == gcid for h in used),
        "question": q,
        "id": r["id"],
    }, ensure_ascii=False) + "\n")
    if n % 200 == 0:
        print(f"shard {args.shard}: {n}/{len(rows)}", flush=True)
out.close()
print(f"shard {args.shard}: done", flush=True)
