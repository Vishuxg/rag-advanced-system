from __future__ import annotations

from functools import lru_cache
from typing import List
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        self.model = SentenceTransformer(self.model_name)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder(os.getenv("EMBEDDING_MODEL", settings.embedding_model))