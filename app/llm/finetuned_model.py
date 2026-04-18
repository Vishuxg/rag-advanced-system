from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

from app.core.config import settings
from app.llm.prompt_templates import answer_prompt


class FineTunedLLM:
    def __init__(self, base_model_name: str | None = None, finetuned_dir: str | None = None):
        self.base_model_name = base_model_name or settings.base_llm_model
        self.finetuned_dir = Path(finetuned_dir or settings.finetuned_model_dir)

        model_path = self.finetuned_dir if (self.finetuned_dir.exists() and any(self.finetuned_dir.iterdir())) else self.base_model_name

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

        device = 0 if torch.cuda.is_available() else -1
        self.generator = pipeline(
            "text2text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device,
        )

    def generate(self, query: str, context: str, max_new_tokens: int = 256) -> str:
        prompt = answer_prompt(query, context)
        result = self.generator(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_return_sequences=1,
        )
        return result[0]["generated_text"].strip()


@lru_cache(maxsize=1)
def get_finetuned_llm() -> FineTunedLLM:
    return FineTunedLLM(
        base_model_name=os.getenv("BASE_LLM_MODEL", settings.base_llm_model),
        finetuned_dir=os.getenv("FINETUNED_MODEL_DIR", str(settings.finetuned_model_dir)),
    )