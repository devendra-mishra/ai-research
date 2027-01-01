"""Qwen3-Embedding wrapper (last-token pooling, L2-normalised), per the model card's Transformers recipe."""
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

QUERY_INSTRUCT = ("Given a question from an E2E Cloud customer, retrieve the documentation passages "
                  "that answer the question")


class Embedder:
    def __init__(self, path, device="cuda", max_length=4096):
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModel.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.device, self.max_length = device, max_length

    @torch.inference_mode()
    def _embed(self, texts, batch):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state[:, -1]  # left padding -> last token is the real last token
            out.append(F.normalize(h.float(), p=2, dim=1).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    def embed_docs(self, texts, batch=16):
        return self._embed(texts, batch)

    def embed_queries(self, queries, batch=64):
        return self._embed([f"Instruct: {QUERY_INSTRUCT}\nQuery:{q}" for q in queries], batch)
