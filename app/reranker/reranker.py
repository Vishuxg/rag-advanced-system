from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List
import os

from sentence_transformers import CrossEncoder

from app.core.config import settings


class Reranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.reranker_model
        self.model = CrossEncoder(self.model_name)

    def rerank(self, query: str, docs: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not docs:
            return []

        pairs = [(query, d["text"]) for d in docs]
        scores = self.model.predict(pairs)

        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        out = []
        for doc, score in ranked[:top_k]:
            item = dict(doc)
            item["rerank_score"] = float(score)
            out.append(item)
        return out


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker(os.getenv("RERANKER_MODEL", settings.reranker_model))