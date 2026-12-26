#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""采集上一交易日同花顺涨停池，生成涨停逻辑汇总与名单。

默认不传 --date：请求同花顺涨停池最新一个交易日的数据（周末/节假日自动
回退到上一交易日）。传入 --date YYYYMMDD 可指定交易日。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR / "valuation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ths_data  # noqa: E402
from limit_up import (  # noqa: E402
    analyze_limit_up,
    build_markdown,
    load_history,
    parse_pool_rows,
    previous_day_summary,
    update_history,
    write_csv,
    write_json,
)

LIMIT_UP_API = "https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool"
LIMIT_UP_FIELDS = "199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004"
PAGE_SIZE = 100
MAX_PAGES = 20


def fetch_limit_up_pool(date: str | None = None) -> list[dict[str, Any]]:
    """分页获取同花顺涨停池原始记录；date 为空时取最新交易日。"""
    all_info: list[dict[str, Any]] = []
    total = None
    for page in range(1, MAX_PAGES + 1):
        params: dict[str, Any] = {
            "page": page,
            "limit": PAGE_SIZE,
            "field": LIMIT_UP_FIELDS,
            "filter": "HS,GEM2STAR",
            "order_field": "330324",
            "order_type": 0,
        }
        if date:
            params["date"] = date
        resp = ths_data.ths_get(
            LIMIT_UP_API,
            params=params,
            headers={"Referer": "https://data.10jqka.com.cn/"},
        )
        payload = resp.json()
        if payload.get("status_code") != 0:
            raise RuntimeError(f"同花顺涨停池接口返回异常：{payload.get('status_code')}")
        data = payload.get("data") or {}
        info = data.get("info") or []
        if total is None:
            total = int((data.get("page") or {}).get("total") or 0)
        if not info:
            break
        all_info.extend(info)
        if len(all_info) >= total:
            break
    if total is not None and len(all_info) < total:
        raise RuntimeError(f"同花顺涨停池分页不完整：期望 {total} 条，实际 {len(all_info)} 条")
    return all_info


def main() -> None:
    parser = argparse.ArgumentParser(description="采集上一交易日同花顺涨停池并生成涨停逻辑汇总")
    parser.add_argument("--date", default="", help="指定交易日 YYYYMMDD（默认取同花顺最新交易日）")
    parser.add_argument("--output", default=str(ROOT / "site" / "limitup"), help="输出目录（默认 site/limitup）")
    parser.add_argument(
        "--history",
        default=str(ROOT / "data" / "limitup_history.json"),
        help="历史摘要文件（默认 data/limitup_history.json）",
    )
    args = parser.parse_args()

    date_arg = args.date.strip()
    if date_arg and not (date_arg.isdigit() and len(date_arg) == 8):
        raise SystemExit("--date 格式应为 YYYYMMDD，例如 20261225")

    raw_info = fetch_limit_up_pool(date_arg or None)
    trade_date, stocks = parse_pool_rows(raw_info)
    if date_arg:
        expected = f"{date_arg[:4]}-{date_arg[4:6]}-{date_arg[6:]}"
        if trade_date and trade_date != expected:
            raise RuntimeError(f"同花顺返回的数据日期 {trade_date} 与请求日期 {expected} 不一致")
        trade_date = trade_date or expected
    if not trade_date:
        raise RuntimeError("同花顺涨停池未返回有效交易日数据")
    if not stocks:
        raise RuntimeError(f"{trade_date} 同花顺涨停池无涨停个股（可能为非交易日），未生成快照")

    history_path = Path(args.history)
    history = load_history(history_path)
    prev_summary = previous_day_summary(history, trade_date)
    report = analyze_limit_up(stocks, trade_date, prev_summary=prev_summary)

    output_dir = Path(args.output)
    write_json(report, output_dir / "limitup.json")
    write_csv(stocks, output_dir / "limitup.csv")
    update_history(history, report)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(build_markdown(report))


if __name__ == "__main__":
    main()
