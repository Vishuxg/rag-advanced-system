from __future__ import annotations

from typing import Any, Dict, List
from collections import defaultdict

from app.retrieval.bm25 import BM25Store
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import VectorStore


def reciprocal_rank_fusion(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    k: int = 60,
) -> List[Dict[str, Any]]:
    fused = defaultdict(float)
    by_id: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        doc_id = item["id"]
        fused[doc_id] += 1.0 / (k + rank)
        by_id[doc_id] = item

    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item["id"]
        fused[doc_id] += 1.0 / (k + rank)
        by_id[doc_id] = item

    ranked_ids = sorted(fused.items(), key=lambda x: x[1], reverse=True)

    out = []
    for doc_id, score in ranked_ids:
        item = dict(by_id[doc_id])
        item["hybrid_score"] = float(score)
        out.append(item)
    return out


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_store: BM25Store, embedder: Embedder):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.embedder = embedder

    def search(self, query: str, top_k: int = 8, candidate_k: int | None = None) -> List[Dict[str, Any]]:
        candidate_k = candidate_k or max(top_k * 2, 12)

        query_embedding = self.embedder.embed([query])[0]
        vector_results = self.vector_store.search(query_embedding, k=candidate_k)
        bm25_results = self.bm25_store.search(query, k=candidate_k)

        fused = reciprocal_rank_fusion(vector_results, bm25_results)
        return fused[:top_k]