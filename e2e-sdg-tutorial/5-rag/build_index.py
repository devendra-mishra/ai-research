#!/usr/bin/env python3
"""Build the RAG index: chunk the docs exactly like gen_qa.py and embed each chunk with Qwen3-Embedding.

Usage: build_index.py --docs DIR --embed-model PATH --out DIR
Writes OUT/chunks.jsonl and OUT/embeddings.npy (float32, L2-normalised).
"""
import argparse, glob, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.join(os.environ.get("SDG", "/shared/" + os.environ.get("USER", "") + "/sdg"), "scripts"))
from gen_qa import parse_page, chunk_body  # same chunking as the training data
from embedder import Embedder

ap = argparse.ArgumentParser()
ap.add_argument("--docs", required=True)
ap.add_argument("--embed-model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

chunks = []
for f in sorted(glob.glob(os.path.join(args.docs, "*.md"))):
    meta, body = parse_page(f)
    for i, ch in enumerate(chunk_body(body)):
        chunks.append({"idx": len(chunks), "url": "https://docs.e2enetworks.com" + meta["url"],
                       "title": meta["title"], "platform": meta["platform"], "section": meta["section"],
                       "description": meta.get("description", ""), "chunk_id": i, "text": ch})
print("chunks:", len(chunks), flush=True)

emb = Embedder(args.embed_model)
docs = [f"{c['platform']} · {c['title']}\n{c['description']}\n\n{c['text']}" for c in chunks]
vecs = emb.embed_docs(docs, batch=args.batch)
np.save(os.path.join(args.out, "embeddings.npy"), vecs)
with open(os.path.join(args.out, "chunks.jsonl"), "w") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print("saved", vecs.shape, "to", args.out)
