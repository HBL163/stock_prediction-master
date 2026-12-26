#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""涨停复盘垂直 LLM LoRA 微调脚本（需要 NVIDIA GPU）。

用法示例（数据由 scripts/limitup/build_finetune_data.py 生成）：
  python finetune/train_lora.py \
    --base-model Qwen/Qwen2.5-1.5B-Instruct \
    --train-file data/finetune/train.jsonl \
    --val-file data/finetune/val.jsonl \
    --output-dir finetune/output/limitup-lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model


class ChatSFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int):
        self.items = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        eos = tokenizer.eos_token_id
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            messages = row.get("messages") or []
            if len(messages) < 2:
                continue
            prompt_ids = tokenizer.apply_chat_template(
                messages[:-1], add_generation_prompt=True, tokenize=True
            )
            full_ids = tokenizer.apply_chat_template(messages, tokenize=True)
            if isinstance(full_ids, dict):
                full_ids = full_ids.get("input_ids")
            if not isinstance(prompt_ids, list):
                prompt_ids = list(prompt_ids)
            if not isinstance(full_ids, list):
                full_ids = list(full_ids)
            if full_ids[: len(prompt_ids)] != prompt_ids:
                # 兜底：模板不支持完整对话时，在 prompt 后拼接助手回复
                reply = tokenizer(str(messages[-1].get("content") or ""), add_special_tokens=False)["input_ids"]
                full_ids = list(prompt_ids) + list(reply)
                if eos is not None:
                    full_ids.append(eos)
            labels = [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids):])
            ids = full_ids[: max_length]
            labels = labels[: max_length]
            if not any(x != -100 for x in labels):
                continue
            self.items.append(
                {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def make_collate(pad_id: int):
    def collate(batch):
        max_len = max(int(x["input_ids"].shape[0]) for x in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for x in batch:
            pad = max_len - int(x["input_ids"].shape[0])
            out["input_ids"].append(torch.cat([x["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
            out["attention_mask"].append(torch.cat([x["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
            out["labels"].append(torch.cat([x["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        return {k: torch.stack(v) for k, v in out.items()}

    return collate


def main() -> None:
    parser = argparse.ArgumentParser(description="涨停复盘垂直 LLM LoRA 微调")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-file", default="data/finetune/train.jsonl")
    parser.add_argument("--val-file", default="data/finetune/val.jsonl")
    parser.add_argument("--output-dir", default="finetune/output/limitup-lora")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("需要 NVIDIA GPU 才能微调（本机/免费 Actions runner 无 GPU）。请使用 AutoDL/Colab 等 GPU 环境。")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_kwargs = {"torch_dtype": dtype, "device_map": "auto", "trust_remote_code": True}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = ChatSFTDataset(args.train_file, tokenizer, args.max_length)
    val_path = Path(args.val_file)
    val_ds = ChatSFTDataset(args.val_file, tokenizer, args.max_length) if val_path.exists() else None
    if len(train_ds) == 0:
        raise SystemExit(f"训练集为空：{args.train_file}")

    ta_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        save_strategy="epoch",
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
    )
    if val_ds is not None and len(val_ds) > 0:
        ta_kwargs["eval_strategy"] = "epoch"
    try:
        training_args = TrainingArguments(**ta_kwargs)
    except TypeError:  # 兼容旧版 transformers
        ta_kwargs.pop("eval_strategy", None)
        if val_ds is not None and len(val_ds) > 0:
            ta_kwargs["evaluation_strategy"] = "epoch"
        training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if (val_ds is not None and len(val_ds) > 0) else None,
        data_collator=make_collate(tokenizer.pad_token_id),
    )
    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("LoRA 适配器已保存到", args.output_dir)


if __name__ == "__main__":
    main()
