"""Pick the remembered facts that are relevant to a message, so a long memory doesn't fill the prompt.

A small embedding model (BAAI/bge-small-en-v1.5, 33M parameters, runs on the CPU in a few
milliseconds) turns each fact and the message into a vector; the facts whose vectors point
the same way as the message's are the most related. Fact vectors are cached, so each fact
is only embedded once per server run.

    ranker = FactRanker()
    ranker.rank("what should I get my dog for christmas?", facts, limit=30)
"""

import threading

import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained to put this before a search query (not before the things searched).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class FactRanker:
    def __init__(self, model_id: str = DEFAULT_EMBED_MODEL, device: str = "cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.cache: dict[str, torch.Tensor] = {}
        self.lock = threading.Lock()

    @torch.inference_mode()
    def embed(self, texts: list[str]) -> torch.Tensor:
        """One unit-length vector per text (the [CLS] token's final state, as bge intends)."""
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to(self.device)
        vectors = self.model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu()

    def rank(self, query: str, facts: list[dict], limit: int) -> list[dict]:
        """The `limit` facts most related to `query`, in their original order."""
        if len(facts) <= limit:
            return facts
        with self.lock:
            missing = list({f["text"] for f in facts if f["text"] not in self.cache})
            for i in range(0, len(missing), 64):
                chunk = missing[i:i + 64]
                self.cache.update(zip(chunk, self.embed(chunk)))
            fact_vecs = torch.stack([self.cache[f["text"]] for f in facts])
            query_vec = self.embed([QUERY_PREFIX + query])[0]
        scores = fact_vecs @ query_vec  # cosine similarity, since all vectors are unit length
        keep = sorted(scores.topk(limit).indices.tolist())
        return [facts[i] for i in keep]
