#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""回填同花顺历史涨停池，生成用于垂直 LLM 微调的历史数据集。

同花顺涨停池接口支持 date=YYYYMMDD 查询历史交易日（实测约 2026 年初以来）。
本脚本从 --end 日期向前逐日查询工作日，收集到 --days 个交易日为止，
保存每个交易日的完整涨停股特征与次日晋级标签所需数据。

用法：
  python scripts/limitup/backfill_history.py --days 130 --end 20261225 \
      --output data/limitup_history_full.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR / "valuation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collect_limit_up import fetch_limit_up_pool  # noqa: E402
from limit_up import analyze_limit_up, parse_pool_rows  # noqa: E402

KEEP_FIELDS = [
    "code", "name", "high_days", "boards", "limit_up_type", "first_limit_up_time",
    "last_limit_up_time", "open_times", "change_pct", "turnover_rate",
    "float_market_cap", "seal_amount", "seal_to_cap_pct", "reason", "reasons",
]


def _slim_stock(stock: dict[str, Any]) -> dict[str, Any]:
    out = {k: stock.get(k) for k in KEEP_FIELDS}
    if isinstance(out.get("seal_amount"), float):
        out["seal_amount"] = round(out["seal_amount"], 1)
    if isinstance(out.get("float_market_cap"), float):
        out["float_market_cap"] = round(out["float_market_cap"], 1)
    return out


def backfill(end_date: str, days: int, max_empty_weekdays: int = 25) -> dict[str, Any]:
    end = date(int(end_date[:4]), int(end_date[4:6]), int(end_date[6:]))
    cursor = end
    collected: dict[str, Any] = {}
    empty_streak = 0
    tried = 0
    while len(collected) < days and empty_streak < max_empty_weekdays:
        if cursor.weekday() >= 5:  # 周末直接跳过
            cursor -= timedelta(days=1)
            continue
        date_arg = cursor.strftime("%Y%m%d")
        tried += 1
        try:
            info = fetch_limit_up_pool(date_arg)
        except Exception as exc:  # noqa: BLE001 - 单日失败按非交易日/重试处理
            print(f"[回填] {date_arg} 获取失败: {type(exc).__name__}: {exc}", flush=True)
            info = []
            time.sleep(1.0)
        trade_date, stocks = parse_pool_rows(info)
        if not stocks:
            empty_streak += 1
        else:
            empty_streak = 0
            trade_date = trade_date or cursor.strftime("%Y-%m-%d")
            report = analyze_limit_up(stocks, trade_date)
            collected[trade_date] = {
                "trade_date": trade_date,
                "stocks": [_slim_stock(s) for s in stocks],
                "stats": report["stats"],
            }
            print(f"[回填] {trade_date} 涨停 {len(stocks)} 只（已收集 {len(collected)}/{days} 个交易日，尝试 {tried} 天）", flush=True)
        cursor -= timedelta(days=1)
    return {
        "meta": {
            "source": "同花顺涨停池公开接口（历史回填）",
            "end_date": end_date,
            "requested_days": days,
            "collected_days": len(collected),
            "tried_weekdays": tried,
            "note": "历史涨停池用于构建垂直 LLM 微调数据集与模型回测；完整特征仅包含接口返回字段。",
        },
        "days": {d: collected[d] for d in sorted(collected)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="回填同花顺历史涨停池")
    parser.add_argument("--end", default=date.today().strftime("%Y%m%d"), help="回填结束日期 YYYYMMDD（默认今天）")
    parser.add_argument("--days", type=int, default=130, help="需要收集的交易日数量（默认 130）")
    parser.add_argument("--output", default=str(ROOT / "data" / "limitup_history_full.json"))
    args = parser.parse_args()
    if not (args.end.isdigit() and len(args.end) == 8):
        raise SystemExit("--end 格式应为 YYYYMMDD")
    payload = backfill(args.end, args.days)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    dates = sorted(payload["days"])
    print(f"完成：{len(dates)} 个交易日，{dates[0] if dates else '-'} ~ {dates[-1] if dates else '-'} -> {out}")


if __name__ == "__main__":
    main()
