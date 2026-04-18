from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json
import pickle
import re

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class BM25Store:
    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records
        self.tokenized = [_tokenize(r["text"]) for r in records]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        query_tokens = _tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self.records, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        out = []
        for rec, score in ranked[:k]:
            item = dict(rec)
            item["score"] = float(score)
            out.append(item)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Store":
        with open(path, "rb") as f:
            return pickle.load(f)