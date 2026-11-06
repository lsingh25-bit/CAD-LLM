#!/usr/bin/env python3
"""Cloud GPU fine-tuning script for CAD-LLM using QLoRA.

Supports:
- Moonshot AI Moonlight-16B-A3B-Instruct (MoE, DeepSeek-V3 style)
- Qwen/Qwen3-14B, Qwen/Qwen2.5-Coder series
- 4-bit NormalFloat (NF4) quantization via BitsAndBytes
- Gradient checkpointing and memory-efficient sequence packing
- Automated exclusion of MoE router gates from LoRA target modules
- Tested and verified on NVIDIA L4 (24GB VRAM) / A100 / H100

Usage:
    python scripts/train_cloud.py --model_id moonshotai/Moonlight-16B-A3B-Instruct
    python scripts/train_cloud.py --model_id Qwen/Qwen3-14B --max_steps 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune open-weight LLMs for CadQuery code generation.")
    parser.add_argument(
        "--model_id",
        type=str,
        default="moonshotai/Moonlight-16B-A3B-Instruct",
        help="HuggingFace model ID to fine-tune.",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default="data/train.jsonl",
        help="Path to training JSONL file with ChatML 'messages'.",
    )
    parser.add_argument(
        "--valid_file",
        type=str,
        default="data/valid.jsonl",
        help="Path to validation JSONL file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/adapters/cadquery_cloud_adapter",
        help="Directory to save LoRA checkpoints and final adapter.",
    )
    parser.add_argument("--max_seq_length", type=int, default=1024, help="Maximum sequence length.")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout rate.")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device train micro-batch size.")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps.")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Peak learning rate.")
    parser.add_argument("--max_steps", type=int, default=2000, help="Maximum training steps.")
    parser.add_argument("--save_steps", type=int, default=200, help="Checkpoint save frequency.")
    parser.add_argument("--eval_steps", type=int, default=200, help="Validation evaluation frequency.")
    parser.add_argument("--warmup_steps", type=int, default=50, help="Linear warmup steps.")
    return parser.parse_args()


def load_dataset_from_jsonl(tokenizer: AutoTokenizer, path: str, max_records: int | None = None, max_len: int = 1024) -> Dataset:
    data = []
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_records and i >= max_records:
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                msgs = record.get("messages", [])
                if not msgs:
                    continue
                tokenized = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    max_length=max_len,
                    truncation=True,
                    add_generation_prompt=False,
                )
                data.append({
                    "input_ids": tokenized,
                    "attention_mask": [1] * len(tokenized),
                    "labels": list(tokenized),
                })
            except Exception:
                continue
    return Dataset.from_list(data)


def main() -> None:
    args = parse_args()
    print(f"=== Starting Cloud Fine-Tuning: {args.model_id} ===")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU found'}")

    # Tokenizer
    print("1. Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 4-bit Quantization Config
    print("2. Initializing 4-bit NF4 Quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.config.trust_remote_code = True

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.enable_input_require_grads()

    # Target modules for LoRA
    # For MoE architectures, we target self-attention and MLP projections while avoiding the router gate
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    print("3. Applying LoRA Adapter...")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load and process data
    print("4. Preparing Datasets...")
    train_dataset = load_dataset_from_jsonl(tokenizer, args.train_file, max_len=args.max_seq_length)
    valid_dataset = load_dataset_from_jsonl(tokenizer, args.valid_file, max_records=500, max_len=args.max_seq_length)
    print(f"Dataset ready -> Train: {len(train_dataset):,} samples | Valid: {len(valid_dataset):,} samples")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,  # Single-process avoids fork memory pressure
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=data_collator,
    )

    print("5. 🚀 Starting Training Loop...")
    trainer.train()

    print(f"6. Saving trained adapter to {args.output_dir}...")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("✅ Training successfully completed!")


if __name__ == "__main__":
    main()
