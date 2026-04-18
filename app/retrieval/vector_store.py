from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import json
import pickle

import faiss
import numpy as np


@dataclass
class SearchResult:
    id: str
    text: str
    source: str = ""
    page: int = -1
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "score": float(self.score),
        }


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.records: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, records: List[Dict[str, Any]]) -> None:
        if len(records) == 0:
            return
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype("float32")
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"Embedding dim mismatch: got {embeddings.shape[1]}, expected {self.dim}")

        self.index.add(embeddings)
        self.records.extend(records)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype("float32")

        scores, indices = self.index.search(query_embedding, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            item = dict(self.records[idx])
            item["score"] = float(score)
            results.append(item)
        return results

    def save(self, index_path: str | Path, records_path: str | Path) -> None:
        index_path = Path(index_path)
        records_path = Path(records_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        records_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path))
        with open(records_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, index_path: str | Path, records_path: str | Path) -> "VectorStore":
        index = faiss.read_index(str(index_path))
        with open(records_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        store = cls(index.d)
        store.index = index
        store.records = records
        return store