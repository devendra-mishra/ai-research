"""The RAG prompt, shared by rag_server.py (serving) and build_grpo_data.py (GRPO training data), so the model is
trained on exactly the prompt it is served with."""

RAG_INSTRUCTIONS = """

Answer using the documentation excerpts provided with the question. Rely on them for every E2E-specific \
detail (UI labels, steps, parameters, endpoints, limits, values). If the excerpts do not contain the answer, \
say that the documentation provided does not cover it instead of guessing."""


def doc_text(c):
    """Text a section is embedded and reranked as."""
    return f"{c['platform']} · {c['title']}\n{c['description']}\n\n{c['text']}"


def build_context(hits, tok, ctx_tokens=6000):
    """Join sections in rank order until the token budget is reached (at least one). Returns (text, n_used)."""
    parts, used = [], 0
    for n, h in enumerate(hits, 1):
        ntok = len(tok(h["text"], add_special_tokens=False).input_ids)
        if parts and used + ntok > ctx_tokens:
            break
        parts.append(f"[{n}] {h['platform']} · {h['title']}\nSource: {h['url']}\n\n{h['text']}")
        used += ntok
    return "\n\n---\n\n".join(parts), len(parts)


def augment_messages(msgs, ctx):
    """Add the RAG instructions to the system prompt and the excerpts to the last user message."""
    msgs = [dict(m) for m in msgs]
    qi = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    if msgs[0]["role"] == "system":
        msgs[0]["content"] += RAG_INSTRUCTIONS
    else:
        msgs.insert(0, {"role": "system", "content": RAG_INSTRUCTIONS.strip()})
        qi += 1
    msgs[qi]["content"] = f"Documentation excerpts:\n\n{ctx}\n\n===\n\nQuestion: {msgs[qi]['content']}"
    return msgs
