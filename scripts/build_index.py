from __future__ import annotations

from pathlib import Path
from typing import List, Dict
import json
import os

import numpy as np

from app.core.config import settings
from app.retrieval.bm25 import BM25Store
from app.retrieval.embedder import get_embedder
from app.retrieval.vector_store import VectorStore
from app.utils.helpers import load_jsonl, ensure_dir
from app.utils.logger import get_logger

logger = get_logger(__name__)


def build_index(
    processed_chunks_path: str | Path = settings.processed_data_dir / "chunks.jsonl",
    embeddings_dir: str | Path = settings.embeddings_dir,
) -> None:
    processed_chunks_path = Path(processed_chunks_path)
    embeddings_dir = ensure_dir(embeddings_dir)

    records = load_jsonl(processed_chunks_path)
    if not records:
        raise ValueError(f"No records found at {processed_chunks_path}")

    embedder = get_embedder()
    texts = [r["text"] for r in records]
    embeddings = embedder.embed(texts)

    vector_store = VectorStore(dim=embeddings.shape[1])
    vector_store.add(embeddings, records)

    faiss_path = embeddings_dir / "faiss.index"
    records_path = embeddings_dir / "records.json"
    bm25_path = embeddings_dir / "bm25.pkl"

    vector_store.save(faiss_path, records_path)

    bm25_store = BM25Store(records)
    bm25_store.save(bm25_path)

    logger.info(f"Saved FAISS index to {faiss_path}")
    logger.info(f"Saved records to {records_path}")
    logger.info(f"Saved BM25 store to {bm25_path}")


if __name__ == "__main__":
    build_index()