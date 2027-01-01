#!/usr/bin/env python3
"""OpenAI-compatible RAG proxy: retrieves doc sections for the last user message, adds them to the prompt and
forwards the request to an upstream chat endpoint (the fine-tuned model on vLLM).

Env: INDEX_DIR, EMBED_MODEL, UPSTREAM_URL (…/v1), UPSTREAM_MODEL, [UPSTREAM_KEY], [RAG_K=4],
     [CONTEXT_TOKENS=6000], [SERVED_NAME=e2e-docs-rag],
     [RERANK_MODEL] (enables reranking), [RERANK_CANDIDATES=20] (embedding hits passed to the reranker)
Endpoints: GET /v1/models
           POST /v1/chat/completions   extra body fields: rag_k, rag_disable, rag_rerank (bool), rag_candidates
           POST /retrieve {"query": "...", "k": 10, "rerank": true, "candidates": 20}   (for recall measurement)
"""
import asyncio, json, os, sys
import numpy as np, torch, httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embedder import Embedder
from reranker import Reranker
from rag_prompt import doc_text, build_context as _build_context, augment_messages

INDEX = os.environ["INDEX_DIR"]
UPSTREAM, UP_MODEL = os.environ["UPSTREAM_URL"].rstrip("/"), os.environ["UPSTREAM_MODEL"]
UP_KEY = os.environ.get("UPSTREAM_KEY")
K, CTX_TOKENS = int(os.environ.get("RAG_K", 4)), int(os.environ.get("CONTEXT_TOKENS", 6000))
NAME = os.environ.get("SERVED_NAME", "e2e-docs-rag")

chunks = [json.loads(l) for l in open(f"{INDEX}/chunks.jsonl")]
emb = Embedder(os.environ["EMBED_MODEL"])
mat = torch.from_numpy(np.load(f"{INDEX}/embeddings.npy")).to("cuda")
RERANK_MODEL = os.environ.get("RERANK_MODEL")
reranker = Reranker(RERANK_MODEL) if RERANK_MODEL else None
CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", 20))
lock = asyncio.Lock()
client = httpx.AsyncClient(timeout=600)
app = FastAPI()

async def retrieve(query, k, rerank=None, candidates=None):
    rerank = (reranker is not None) if rerank is None else (rerank and reranker is not None)
    n = max(k, candidates or CANDIDATES) if rerank else k
    async with lock:  # one GPU holds both models; serialise access
        q = await asyncio.to_thread(emb.embed_queries, [query])
        scores = (mat @ torch.from_numpy(q).to("cuda").T).squeeze(1)
        top = torch.topk(scores, k=min(n, len(chunks)))
        hits = [{**chunks[i], "score": round(s, 4), "embed_rank": r + 1}
                for r, (s, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()))]
        if rerank:
            rs = await asyncio.to_thread(reranker.score, query, [doc_text(h) for h in hits])
            for h, r in zip(hits, rs):
                h["rerank_score"] = round(r, 4)
            hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    return hits[:k]


def build_context(hits):
    return _build_context(hits, emb.tok, CTX_TOKENS)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "rag"}]}


@app.post("/retrieve")
async def retrieve_ep(req: Request):
    b = await req.json()
    hits = await retrieve(b["query"], int(b.get("k", 10)), b.get("rerank"), b.get("candidates"))
    keys = ("idx", "url", "title", "chunk_id", "score", "embed_rank", "rerank_score")
    return {"hits": [{k: h[k] for k in keys if k in h} for h in hits]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    msgs = body.get("messages", [])
    k = int(body.pop("rag_k", K))
    disable = bool(body.pop("rag_disable", False))
    rerank, cands = body.pop("rag_rerank", None), body.pop("rag_candidates", None)
    if body.get("stream"):
        return JSONResponse({"error": "streaming is not supported by the RAG proxy yet"}, status_code=400)
    sources = []
    if not disable and msgs:
        qi = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        hits = await retrieve(msgs[qi]["content"], k, rerank, cands)
        ctx, n_used = build_context(hits)
        sources = [{k_: h[k_] for k_ in ("url", "title", "chunk_id", "score", "rerank_score") if k_ in h}
                   for h in hits[:n_used]]
        msgs = augment_messages(msgs, ctx)
    body.update(messages=msgs, model=UP_MODEL)
    headers = {"Authorization": f"Bearer {UP_KEY}"} if UP_KEY else {}
    r = await client.post(f"{UPSTREAM}/chat/completions", json=body, headers=headers)
    out = r.json()
    if r.status_code == 200:
        out["model"] = NAME
        out["rag_sources"] = sources
    return JSONResponse(out, status_code=r.status_code)
