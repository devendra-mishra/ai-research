#!/usr/bin/env python3
"""Generate grounded Q&A fine-tuning data from E2E Cloud docs (Markdown) with vLLM.

Usage (inside the vLLM container):
  python3 gen_qa.py --docs DIR --model PATH --out DIR [--limit N] [--tp 8]
"""
import argparse, glob, hashlib, json, os, random, re, sys, time

SYSTEM = """You create supervised fine-tuning data for an AI assistant that helps customers of E2E Cloud \
(E2E Networks), whose two platforms are MyAccount (general cloud: nodes, storage, networking, databases, \
billing) and TIR (AI/ML platform: notebooks, training, inference, model endpoints).

You are given one section of the official documentation. Write question-answer pairs that a real customer \
might ask, answered ONLY with facts stated in the section.

Rules:
- Questions must sound like real users: varied phrasing, some short, some with context about what they are \
trying to do. Mix how-to, conceptual, troubleshooting, limits/defaults, and comparison questions where the \
section supports them. Name the product or platform in the question when it would otherwise be ambiguous.
- NEVER refer to "the section", "the document", "the passage", "the text", or "above" in questions or answers.
- Answers must be accurate, self-contained, and helpful: give steps as numbered lists, exact UI labels in \
bold, exact parameter names, values and endpoints in backticks. Do not invent features, numbers, prices, \
limits, or URLs that are not in the section. Do not pad with generic advice.
- Each pair must cover a different fact or task; do not repeat the same question in other words.
- For API reference sections, the question must name the platform and the operation or resource \
(e.g. "In the MyAccount API, which fields are required to restore a DBaaS cluster from a snapshot?"), and the \
answer should give the HTTP method and endpoint path when they are in the section.
- If the section has too little substance for the requested count, return fewer pairs.

Return ONLY a JSON object: {"pairs": [{"question": "...", "answer": "..."}]}"""

USER_TMPL = """Platform: {platform}
Page: {title}
Page URL: https://docs.e2enetworks.com{url}
Page summary: {description}

--- DOCUMENTATION SECTION ---
{chunk}
--- END ---

Write up to {n} question-answer pairs grounded in this section. Return only the JSON object."""

BANNED = re.compile(r"\bthis (section|document|passage|text|page|excerpt)\b"
                    r"|\bthe (section|document|passage|excerpt|provided text|given text)\b"
                    r"|\b(mentioned|described|listed|shown) above\b|\bthe above\b", re.I)


def parse_page(path):
    raw = open(path, encoding="utf-8").read()
    meta, body = {}, raw
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if m:
        body = m.group(2)
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"')
    name = os.path.basename(path)[:-3]
    meta.setdefault("url", "/" + name.replace("__", "/") + "/")
    meta.setdefault("title", name.split("__")[-1].replace("-", " "))
    if "platform" not in meta:
        meta["platform"] = "TIR" if "tir" in name.split("__")[:2] else "MyAccount"
    meta["section"] = name.split("__")[0]  # api / tir / myaccount
    return meta, body.strip()


def chunk_body(body, max_words=1100, min_words=60):
    """Split on H2 headings, merge small neighbours, hard-split very long sections."""
    parts = re.split(r"\n(?=## )", body)
    chunks, cur = [], ""
    for p in parts:
        if len((cur + "\n" + p).split()) <= max_words:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    out = []
    for c in chunks:
        words = c.split()
        if len(words) <= max_words * 1.5:
            out.append(c)
        else:  # split long section on paragraph boundaries
            buf = ""
            for para in c.split("\n\n"):
                if len((buf + para).split()) > max_words and buf:
                    out.append(buf.strip()); buf = ""
                buf += para + "\n\n"
            if buf.strip():
                out.append(buf.strip())
    return [c for c in out if len(c.split()) >= min_words]


def n_pairs(chunk, section):
    w = len(chunk.split())
    n = max(2, min(8, round(w / 110)))
    return min(n, 4) if section == "api" else n


def extract_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def absolutize(text):
    """Turn site-relative Markdown links into absolute docs URLs."""
    return re.sub(r"\]\((/[^)\s]*)\)", r"](https://docs.e2enetworks.com\1)", text)


def norm(q):
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only N random pages (test run)")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.docs, "*.md")))
    random.seed(args.seed)
    if args.limit:
        files = random.sample(files, min(args.limit, len(files)))

    jobs = []
    for f in files:
        meta, body = parse_page(f)
        for i, ch in enumerate(chunk_body(body)):
            jobs.append({"meta": meta, "chunk": ch, "chunk_id": i, "n": n_pairs(ch, meta["section"])})
    print(f"pages={len(files)} chunks={len(jobs)} target_pairs~{sum(j['n'] for j in jobs)}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, enable_expert_parallel=True,
              max_model_len=16384, gpu_memory_utilization=0.90, seed=args.seed)
    sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=4096)

    convs = [[{"role": "system", "content": SYSTEM},
              {"role": "user", "content": USER_TMPL.format(
                  platform=j["meta"]["platform"], title=j["meta"]["title"], url=j["meta"]["url"],
                  description=j["meta"].get("description", ""), chunk=j["chunk"], n=j["n"])}]
             for j in jobs]
    t0 = time.time()
    outs = llm.chat(convs, sp, use_tqdm=True)
    print(f"generation took {time.time()-t0:.0f}s", flush=True)

    stats = {"chunks": len(jobs), "bad_json": 0, "raw_pairs": 0, "dropped_banned": 0,
             "dropped_short": 0, "dropped_dup": 0, "kept": 0}
    seen = set()
    raw_f = open(os.path.join(args.out, "qa_raw.jsonl"), "w")
    train_f = open(os.path.join(args.out, "train.jsonl"), "w")
    for j, o in zip(jobs, outs):
        text = o.outputs[0].text
        obj = extract_json(text)
        if not obj or not isinstance(obj.get("pairs"), list):
            stats["bad_json"] += 1
            raw_f.write(json.dumps({"url": j["meta"]["url"], "chunk_id": j["chunk_id"], "error": "bad_json",
                                    "output": text[:2000]}) + "\n")
            continue
        for p in obj["pairs"]:
            q, a = str(p.get("question", "")).strip(), absolutize(str(p.get("answer", "")).strip())
            stats["raw_pairs"] += 1
            rec = {"question": q, "answer": a, "url": "https://docs.e2enetworks.com" + j["meta"]["url"],
                   "title": j["meta"]["title"], "platform": j["meta"]["platform"],
                   "product": j["meta"].get("product"), "content_type": j["meta"].get("content_type"),
                   "section": j["meta"]["section"], "chunk_id": j["chunk_id"]}
            if len(q) < 12 or len(a) < 25:
                stats["dropped_short"] += 1; rec["dropped"] = "short"
            elif BANNED.search(q) or BANNED.search(a):
                stats["dropped_banned"] += 1; rec["dropped"] = "banned_phrase"
            elif norm(q) in seen:
                stats["dropped_dup"] += 1; rec["dropped"] = "duplicate"
            else:
                seen.add(norm(q)); stats["kept"] += 1
                train_f.write(json.dumps({
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    "source": rec["url"], "platform": rec["platform"], "product": rec["product"],
                    "id": hashlib.sha1((rec["url"] + q).encode()).hexdigest()[:16]}, ensure_ascii=False) + "\n")
            raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    raw_f.close(); train_f.close()
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
