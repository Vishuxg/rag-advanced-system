from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import os

from app.core.config import settings
from app.llm.finetuned_model import get_finetuned_llm
from app.processing.context_compressor import compress_context
from app.processing.query_rewriter import rewrite_query
from app.reranker.reranker import get_reranker
from app.retrieval.bm25 import BM25Store
from app.retrieval.embedder import get_embedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import VectorStore
from app.utils.helpers import load_json
from app.utils.logger import get_logger
from app.llm.base_model import get_base_llm

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    query: str
    rewritten_query: str
    answer: str
    retrieved: List[Dict[str, Any]]
    reranked: List[Dict[str, Any]]
    context: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "rewritten_query": self.rewritten_query,
            "answer": self.answer,
            "retrieved": self.retrieved,
            "reranked": self.reranked,
            "context": self.context,
        }




class RAGPipeline:
    def __init__(
        self,
        vector_index_path: str | Path | None = None,
        vector_records_path: str | Path | None = None,
        bm25_path: str | Path | None = None,
    ):
        self.embedder = get_embedder()
        self.reranker = get_reranker()
        self.llm = get_base_llm()

        self.vector_index_path = Path(vector_index_path or settings.embeddings_dir / "faiss.index")
        self.vector_records_path = Path(vector_records_path or settings.embeddings_dir / "records.json")
        self.bm25_path = Path(bm25_path or settings.embeddings_dir / "bm25.pkl")

        self.hybrid_retriever = self._load_retriever()

    def _load_retriever(self) -> HybridRetriever:
        if not self.vector_index_path.exists():
            raise FileNotFoundError(f"Missing vector index: {self.vector_index_path}")
        if not self.vector_records_path.exists():
            raise FileNotFoundError(f"Missing vector records: {self.vector_records_path}")
        if not self.bm25_path.exists():
            raise FileNotFoundError(f"Missing BM25 store: {self.bm25_path}")

        vector_store = VectorStore.load(self.vector_index_path, self.vector_records_path)
        bm25_store = BM25Store.load(self.bm25_path)
        return HybridRetriever(vector_store=vector_store, bm25_store=bm25_store, embedder=self.embedder)

    def answer(self, query: str, top_k: int | None = None) -> Dict[str, Any]:
        top_k = top_k or settings.top_k_retrieval

        rewritten = rewrite_query(query)
        retrieved = self.hybrid_retriever.search(rewritten, top_k=top_k)
        reranked = self.reranker.rerank(rewritten, retrieved, top_k=settings.top_k_rerank)
        context = compress_context(rewritten, reranked, max_chars=settings.max_context_chars)
        answer = self.llm.generate(query=query, context=context)

        result = PipelineResult(
            query=query,
            rewritten_query=rewritten,
            answer=answer,
            retrieved=retrieved,
            reranked=reranked,
            context=context,
        )
        return result.to_dict()  
    