"""Qwen3-Reranker wrapper, following the model card's Transformers recipe: the model is asked whether the document
meets the query, and the relevance score is P("yes") from the next-token logits for "yes" vs "no"."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

INSTRUCT = "Given a question from an E2E Cloud customer, judge whether the documentation passage answers it"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
          "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Reranker:
    def __init__(self, path, device="cuda", max_length=4096):
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.device, self.max_length = device, max_length

    @torch.inference_mode()
    def score(self, query, docs, doc_tokens=1536, batch_tokens=24576):
        """Return a relevance score in [0, 1] for each doc.
        Docs are cut to `doc_tokens`, sorted by length and packed into batches of about `batch_tokens`
        (padded) tokens, so little compute is spent on padding."""
        head = self.tok.encode(f"<Instruct>: {INSTRUCT}\n<Query>: {query}\n<Document>: ", add_special_tokens=False)
        seqs = []
        for d in docs:
            body = self.tok.encode(d, add_special_tokens=False)[:doc_tokens]
            seqs.append(self.prefix_ids + head + body + self.suffix_ids)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        scores = [0.0] * len(seqs)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and len(seqs[order[j]]) * (j - i + 1) <= batch_tokens:
                j += 1
            idx = order[i:j]
            enc = self.tok.pad({"input_ids": [seqs[k] for k in idx]}, padding=True,
                               return_tensors="pt").to(self.device)
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]  # LM head on the last position only
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            for k, s in zip(idx, torch.softmax(pair, dim=1)[:, 1].tolist()):
                scores[k] = s
            i = j
        return scores
