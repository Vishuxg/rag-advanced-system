from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="RAG Advanced System",
    version="1.0.0",
    description="Hybrid RAG + reranking + fine-tuned LLM",
)

app.include_router(router, prefix="/api")