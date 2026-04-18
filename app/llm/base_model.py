from __future__ import annotations

from functools import lru_cache
import os
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os
import torch


class BaseLLM:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("BASE_LLM_MODEL")

        print(f"\nLoading model: {self.model_name}")

        # tokenizer (always from base)
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        device = 0 if torch.cuda.is_available() else -1

        # 🔥 CHECK IF FINETUNED MODEL
        if self.model_name and "finetuned" in self.model_name:
            print("Loading LoRA fine-tuned model...")

            base_model = AutoModelForCausalLM.from_pretrained("gpt2")

            self.model = PeftModel.from_pretrained(
                base_model,
                self.model_name
            )

        else:
            print("Loading base model...")
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)

        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device,
        )
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
)

from app.core.config import settings
from app.llm.prompt_templates import answer_prompt

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os
import torch


class BaseLLM:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("BASE_LLM_MODEL")

        print(f"\nLoading model: {self.model_name}")

        # tokenizer (always from base)
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        device = 0 if torch.cuda.is_available() else -1

        # 🔥 CHECK IF FINETUNED MODEL
        if self.model_name and "finetuned" in self.model_name:
            print("Loading LoRA fine-tuned model...")

            base_model = AutoModelForCausalLM.from_pretrained("gpt2")

            self.model = PeftModel.from_pretrained(
                base_model,
                self.model_name
            )

        else:
            print("Loading base model...")
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)

        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device,
        )
    def generate(self, query: str, context: str, max_new_tokens: int = 150) -> str:
        prompt = answer_prompt(query, context)

        
        max_input_tokens = 800

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens
        )

        input_text = self.tokenizer.decode(
            inputs["input_ids"][0],
            skip_special_tokens=True
        )

        result = self.generator(
            input_text,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_return_sequences=1,
        )

        output = result[0]["generated_text"]

        
        if output.startswith(input_text):
            output = output[len(input_text):]

        return output.strip()


@lru_cache(maxsize=1)
def get_base_llm() -> BaseLLM:
    return BaseLLM()