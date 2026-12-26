#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在验证集上评估微调后的垂直 LLM（JSON 解析率 + 晋级预测重叠情况）。"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _parse_json(text: str):
    text = str(text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="finetune/output/limitup-lora")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-dir", default="")
    parser.add_argument("--data", default="data/finetune/val.jsonl")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=700)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model if not args.adapter_dir else args.base_model, trust_remote_code=True)
    model_path = args.base_model if args.adapter_dir else args.model
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto", trust_remote_code=True,
    )
    if args.adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = rows[: args.limit]
    parsed = 0
    task_ok = Counter()
    task_total = Counter()
    hit5_sum = 0.0
    for row in rows:
        msgs = row["messages"]
        prompt = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = _parse_json(text)
        target = _parse_json(msgs[-1]["content"])
        task = row.get("task") or "unknown"
        task_total[task] += 1
        if pred is not None and target is not None:
            parsed += 1
            task_ok[task] += 1
            if task == "promotion":
                p_codes = {x.get("code") for x in pred.get("focus_stocks") or [] if isinstance(x, dict)}
                t_codes = {x.get("code") for x in target.get("focus_stocks") or [] if isinstance(x, dict)}
                if t_codes:
                    hit5_sum += len(p_codes & t_codes) / len(t_codes)
    metrics = {
        "samples": len(rows),
        "json_parsed": parsed,
        "json_parsed_rate": round(parsed / max(1, len(rows)), 4),
        "by_task_parsed": {k: f"{task_ok[k]}/{task_total[k]}" for k in sorted(task_total)},
        "promotion_overlap_ratio_avg": round(hit5_sum / max(1, task_total.get("promotion", 0)), 4)
        if task_total.get("promotion")
        else None,
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
