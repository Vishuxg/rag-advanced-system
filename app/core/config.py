from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from app.utils.helpers import env_int, ensure_dir
from dotenv import load_dotenv
import os

load_dotenv()


@dataclass
class Settings:
    project_root: Path = Path(os.getenv("PROJECT_ROOT", ".")).resolve()
    raw_data_dir: Path = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
    processed_data_dir: Path = Path(os.getenv("PROCESSED_DATA_DIR", "data/processed"))
    embeddings_dir: Path = Path(os.getenv("EMBEDDINGS_DIR", "data/embeddings"))
    finetuned_model_dir: Path = Path(os.getenv("FINETUNED_MODEL_DIR", "models/finetuned"))

    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    base_llm_model: str = os.getenv("BASE_LLM_MODEL", "google/flan-t5-base")

    top_k_retrieval: int = env_int("TOP_K_RETRIEVAL", 15)
    top_k_rerank: int = env_int("TOP_K_RERANK", 7)
    max_context_chars: int = env_int("MAX_CONTEXT_CHARS", 5000)

    def __post_init__(self) -> None:
        self.raw_data_dir = ensure_dir(self.raw_data_dir)
        self.processed_data_dir = ensure_dir(self.processed_data_dir)
        self.embeddings_dir = ensure_dir(self.embeddings_dir)
        self.finetuned_model_dir = ensure_dir(self.finetuned_model_dir)


settings = Settings()