#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把回填的历史涨停池转换成垂直 LLM 微调数据集（chat JSONL）。

任务类型：
1. 涨停复盘（review）：输入当日涨停池事实 → 输出结构化复盘 JSON（情绪、连板梯队、
   主线题材、封单强度、次日观察重点）；
2. 次日晋级预测（promotion）：输入当日涨停池事实 → 输出次日最可能继续涨停的
   股票与数据依据（训练目标来自下一交易日实际涨停名单，只用于监督学习标签）。

输出：data/finetune/train.jsonl、val.jsonl、stats.json（按日期切分，最后 10% 为验证集）。
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CN_TZ = timezone(timedelta(hours=8))

SYSTEM_PROMPT = (
    "你是A股涨停复盘垂直分析助手。只能依据用户给出的同花顺涨停池事实做归纳，"
    "不得编造新闻、政策、涨幅或股票代码；所有输出必须是单个 JSON 对象，不要输出 Markdown；"
    "内容仅用于研究参考，不构成投资建议。"
)

TASK_REVIEW = "review"
TASK_PROMOTION = "promotion"


def _parse_time_min(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        h, m, s = [int(x) for x in text.split(":")]
    except (ValueError, TypeError):
        return None
    return max(0.0, h * 60 + m + s / 60 - (9 * 60 + 30))


def _day_themes(stocks: list[dict[str, Any]], top_n: int = 10) -> list[dict[str, Any]]:
    members: dict[str, list[str]] = {}
    for s in stocks:
        for kw in s.get("reasons") or []:
            if not kw:
                continue
            members.setdefault(kw, []).append(s.get("name") or "")
    themes = [
        {"keyword": kw, "count": len(names), "stocks": names[:8]}
        for kw, names in members.items()
    ]
    themes.sort(key=lambda t: (-t["count"], t["keyword"]))
    return themes[:top_n]


def _ladder(stocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[int, list[str]] = {}
    for s in stocks:
        h = int(s.get("boards") or 0)
        if h >= 1:
            groups.setdefault(h, []).append(s.get("name") or "")
    rows = []
    for h in sorted(groups, reverse=True):
        names = groups[h]
        rows.append(
            {
                "height": h,
                "label": "首板" if h == 1 else f"{h}板",
                "count": len(names),
                "stocks": names[:12],
            }
        )
    return rows


def rank_focus_stocks(stocks: list[dict[str, Any]], themes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """规则打分：连板高度、封单/流通市值、题材热度、早封板、开板次数。"""
    heat = {t["keyword"]: t["count"] for t in themes}
    scored = []
    for s in stocks:
        boards = float(s.get("boards") or 0)
        seal = float(s.get("seal_to_cap_pct") or 0)
        minutes = _parse_time_min(s.get("first_limit_up_time"))
        early_bonus = 8.0 if (minutes is not None and minutes <= 5) else (3.0 if minutes is not None and minutes <= 60 else 0.0)
        th = max([heat.get(k, 0) for k in (s.get("reasons") or [])] or [0])
        open_times = float(s.get("open_times") or 0)
        score = boards * 3.0 + seal * 1.2 + th * 0.6 + early_bonus - open_times * 1.0
        scored.append((score, s))
    scored.sort(key=lambda x: (-x[0], -(x[1].get("seal_amount") or 0), x[1].get("code") or ""))
    return [s for _, s in scored]


def day_facts(day: dict[str, Any]) -> dict[str, Any]:
    """把历史日数据压缩为给模型的事实 JSON。"""
    stocks = day.get("stocks") or []
    themes = _day_themes(stocks, top_n=10)
    stats = day.get("stats") or {}
    _ = stats
    ladder = _ladder(stocks)
    ranked = rank_focus_stocks(stocks, themes)
    compact_stocks = [
        {
            "code": s.get("code"),
            "name": s.get("name"),
            "high_days": s.get("high_days"),
            "type": s.get("limit_up_type"),
            "first": s.get("first_limit_up_time"),
            "seal_cap_pct": s.get("seal_to_cap_pct"),
            "open": s.get("open_times"),
            "turnover": s.get("turnover_rate"),
            "reason": s.get("reason"),
        }
        for s in ranked[:30]
    ]
    if len(ranked) > 30:
        compact_stocks.append({"_note": f"其余 {len(ranked) - 30} 只未列出"})
    total = len(stocks)
    first = sum(1 for s in stocks if int(s.get("boards") or 0) == 1)
    multi = sum(1 for s in stocks if int(s.get("boards") or 0) >= 2)
    max_board = max([int(s.get("boards") or 0) for s in stocks] or [0])
    return {
        "trade_date": day.get("trade_date"),
        "summary": {
            "total": total,
            "first_board": first,
            "multi_board": multi,
            "max_board": max_board,
            "type_counts": dict(Counter(s.get("limit_up_type") or "" for s in stocks if s.get("limit_up_type"))),
            "early_seal_count": sum(
                1 for s in stocks
                if (lambda m: m is not None and m <= 30)(_parse_time_min(s.get("first_limit_up_time")))
            ),
            "reopened_count": sum(1 for s in stocks if (s.get("open_times") or 0) > 0),
        },
        "ladder": ladder,
        "themes": themes,
        "stocks": compact_stocks,
    }


def _reason_text(stock: dict[str, Any], themes: list[dict[str, Any]]) -> str:
    heat = {t["keyword"]: t["count"] for t in themes}
    parts = []
    if stock.get("boards") and int(stock["boards"]) >= 2:
        parts.append(f"{stock.get('high_days')}，连板高度居前")
    if stock.get("seal_to_cap_pct") is not None:
        parts.append(f"封单/流通市值 {stock['seal_to_cap_pct']}%")
    reasons = stock.get("reasons") or []
    if reasons:
        top_kw = max(reasons, key=lambda k: heat.get(k, 0))
        parts.append(f"所属题材「{top_kw}」当日 {heat.get(top_kw, 0)} 只涨停")
    minutes = _parse_time_min(stock.get("first_limit_up_time"))
    if minutes is not None and minutes <= 5:
        parts.append("开盘即封板（早封板）")
    if (stock.get("open_times") or 0) > 0:
        parts.append(f"盘中开板 {stock['open_times']} 次")
    return "；".join(parts) or "涨停池数据有限，待核实"


def build_examples_for_day(
    day: dict[str, Any],
    next_day: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """生成一个交易日的 SFT 样本（review + promotion）。"""
    facts = day_facts(day)
    trade_date = facts["trade_date"]
    stocks = day.get("stocks") or []
    themes = _day_themes(stocks, top_n=10)
    ranked = rank_focus_stocks(stocks, themes)
    examples: list[dict[str, Any]] = []

    # 任务 1：涨停复盘
    top_themes = [t for t in themes if t["count"] >= 2][:5] or themes[:3]
    strong_seal = sorted(
        [s for s in stocks if s.get("seal_to_cap_pct") is not None],
        key=lambda s: (-(s.get("seal_to_cap_pct") or 0), s.get("code") or ""),
    )[:5]
    focus = ranked[:5]
    overview = (
        f"{trade_date} 同花顺涨停池共 {facts['summary']['total']} 只涨停，"
        f"首板 {facts['summary']['first_board']} 只、连板 {facts['summary']['multi_board']} 只，"
        f"最高 {facts['summary']['max_board']} 板。"
    )
    review_target = {
        "market_overview": overview,
        "ladder": [{"label": l["label"], "count": l["count"], "stocks": l["stocks"][:8]} for l in facts["ladder"][:6]],
        "main_themes": [
            {"theme": t["keyword"], "count": t["count"], "stocks": t["stocks"][:6]} for t in top_themes
        ],
        "strong_seal": [
            {"code": s.get("code"), "name": s.get("name"), "seal_cap_pct": s.get("seal_to_cap_pct")}
            for s in strong_seal
        ],
        "next_day_focus": [
            {"code": s.get("code"), "name": s.get("name"), "reason": _reason_text(s, themes)} for s in focus
        ],
        "risk_note": "以上为基于同花顺涨停池数据的规则复盘，不含预测，不构成投资建议。",
    }
    examples.append(
        {
            "task": TASK_REVIEW,
            "trade_date": trade_date,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "请基于以下涨停池事实生成结构化涨停复盘 JSON（market_overview、ladder、main_themes、strong_seal、next_day_focus、risk_note）：\n"
                    + json.dumps(facts, ensure_ascii=False),
                },
                {"role": "assistant", "content": json.dumps(review_target, ensure_ascii=False)},
            ],
        }
    )

    # 任务 2：次日晋级预测（需要下一交易日实际涨停名单作为监督标签）
    if next_day is not None:
        next_codes = {s.get("code") for s in (next_day.get("stocks") or [])}
        promoted = [s for s in ranked if s.get("code") in next_codes]
        if promoted:
            focus_target = [
                {"code": s.get("code"), "name": s.get("name"), "logic": _reason_text(s, themes)}
                for s in promoted[:6]
            ]
            note = (
                f"次日（{next_day.get('trade_date')}）共 {len(promoted)} 只继续涨停，"
                "以上为当日数据可观察到的连板/封单/题材依据；仅供研究，不构成投资建议。"
            )
        else:
            focus_target = []
            note = f"次日（{next_day.get('trade_date')}）无涨停晋级，情绪走弱，谨慎追高；仅供研究，不构成投资建议。"
        promotion_target = {
            "focus_stocks": focus_target,
            "watch_themes": [t["keyword"] for t in themes[:3]],
            "note": note,
        }
        examples.append(
            {
                "task": TASK_PROMOTION,
                "trade_date": trade_date,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": "请根据以下涨停池事实预测次日最可能继续涨停的涨停股（最多 6 只），输出 JSON（focus_stocks、watch_themes、note）：\n"
                        + json.dumps(facts, ensure_ascii=False),
                    },
                    {"role": "assistant", "content": json.dumps(promotion_target, ensure_ascii=False)},
                ],
            }
        )
    return examples


def load_news_sft_examples(path: str | Path) -> list[dict[str, Any]]:
    """读取每日新闻简报 SFT 记录（data/news_sft.jsonl），转换为 chat 训练样本。"""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("task") != "news_brief":
            continue
        messages = rec.get("messages") or []
        completion = str(rec.get("completion") or "")
        if len(messages) < 2 or not completion:
            continue
        rows.append(
            {
                "task": "news_brief",
                "trade_date": str(rec.get("trade_date") or ""),
                "messages": list(messages) + [{"role": "assistant", "content": completion}],
            }
        )
    return rows


def build_dataset(
    history_full: dict[str, Any],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
    extra_review_examples: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    days = history_full.get("days") or {}
    dates = sorted(days)
    examples: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        nxt = days.get(dates[i + 1]) if i + 1 < len(dates) else None
        examples.extend(build_examples_for_day(days[d], nxt))
    if extra_review_examples:
        examples.extend(extra_review_examples)
    random.Random(seed).shuffle(examples)
    val_count = max(0, int(round(len(dates) * val_ratio)))
    val_dates = set(dates[-val_count:]) if val_count else set()
    train = [e for e in examples if e["trade_date"] not in val_dates]
    val = [e for e in examples if e["trade_date"] in val_dates]
    by_task = Counter(e["task"] for e in examples)
    stats = {
        "generated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
        "source_days": len(dates),
        "date_range": [dates[0], dates[-1]] if dates else [],
        "examples_total": len(examples),
        "train": len(train),
        "val": len(val),
        "validation_dates": sorted(val_dates),
        "by_task": dict(by_task),
        "avg_chars": round(sum(len(json.dumps(e["messages"], ensure_ascii=False)) for e in examples) / max(1, len(examples)), 1),
        "note": "SFT 数据集由同花顺历史涨停池回填数据生成，仅用于垂直 LLM 微调研究；不构成投资建议。",
    }
    return train, val, stats


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成涨停复盘垂直 LLM 微调数据集")
    parser.add_argument("--history", default=str(ROOT / "data" / "limitup_history_full.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "finetune"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--news-sft", default=str(ROOT / "data" / "news_sft.jsonl"), help="每日新闻简报SFT记录")
    args = parser.parse_args()
    history = json.loads(Path(args.history).read_text(encoding="utf-8"))
    news_examples = load_news_sft_examples(args.news_sft)
    train, val, stats = build_dataset(history, val_ratio=args.val_ratio, extra_review_examples=news_examples)
    stats["news_brief_examples"] = len(news_examples)
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
