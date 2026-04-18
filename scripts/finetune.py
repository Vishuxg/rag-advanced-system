from __future__ import annotations

from pathlib import Path
from typing import Dict
import os

from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from app.core.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ----------------------------
# FORMAT DATA
# ----------------------------
def format_example(example: Dict[str, str]) -> str:
    prompt = example.get("prompt") or example.get("instruction") or ""
    context = example.get("context", "")
    response = example.get("response") or example.get("output") or ""

    return f"""Instruction: {prompt}
Context: {context}
Response: {response}"""


# ----------------------------
# MAIN FINETUNE FUNCTION
# ----------------------------
def finetune(
    train_file: str | Path,
    output_dir: str | Path = settings.finetuned_model_dir,
    base_model_name: str = settings.base_llm_model,
    max_length: int = 512,
):
    train_file = str(train_file)
    output_dir = str(output_dir)

    logger.info(f"Loading dataset from {train_file}")
    dataset = load_dataset("json", data_files={"train": train_file})["train"]

    logger.info(f"Loading model: {base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token  # IMPORTANT for GPT2

    model = AutoModelForCausalLM.from_pretrained(base_model_name)

    # ----------------------------
    # LoRA CONFIG (FIXED)
    # ----------------------------
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,  # ✅ FIXED
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["c_attn"],  # ✅ GPT2 uses this
    )

    model = get_peft_model(model, lora_config)

    # ----------------------------
    # TOKENIZATION
    # ----------------------------
    def preprocess(example):
        text = format_example(example)

        tokenized = tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )

        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_dataset = dataset.map(
        preprocess,
        remove_columns=dataset.column_names,
    )

    # ----------------------------
    # TRAINING
    # ----------------------------
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        report_to="none",
        fp16=False,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        
    )

    logger.info("Starting training...")
    trainer.train()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info(f"Saved fine-tuned model to {output_dir}")


# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m scripts.finetune data/train.jsonl")

    finetune(sys.argv[1])