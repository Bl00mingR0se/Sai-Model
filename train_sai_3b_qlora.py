#!/usr/bin/env python3
# Copyright 2026 Bl00mingR0se
# SPDX-License-Identifier: Apache-2.0
"""QLoRA fine-tuning script for pocket Sai (Qwen/Qwen2.5-Coder-3B-Instruct).
Run on a free Colab T4 GPU (or any CUDA GPU with >= 12 GB VRAM).

Install:
  pip install -q torch transformers datasets peft trl bitsandbytes accelerate

Run:
  python3 train_sai_3b_qlora.py --data sai_train.jsonl --out sai_3b_lora
"""
import argparse
import os
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sai_train.jsonl")
    ap.add_argument("--out", default="sai_3b_lora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(f"halt: missing dataset file: {args.data}")

    ds = load_dataset("json", data_files=args.data, split="train")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def fmt(example):
        text = tok.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = ds.map(fmt, remove_columns=ds.column_names)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    sft_cfg = SFTConfig(
        output_dir=args.out + "_ckpt",
        dataset_text_field="text",
        max_seq_length=args.max_len,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True,
        logging_steps=25,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tok,
    )
    trainer.train()

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved LoRA adapter to: {args.out}")


if __name__ == "__main__":
    main()