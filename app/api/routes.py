from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Any, Dict

from app.core.pipeline import RAGPipeline

router = APIRouter()
pipeline: RAGPipeline | None = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)


def get_pipeline() -> RAGPipeline:
    global pipeline
    if pipeline is None:
        pipeline = RAGPipeline()
    return pipeline


@router.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@router.post("/query")
def query(req: QueryRequest) -> Dict[str, Any]:
    try:
        rag = get_pipeline()
        return rag.answer(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))