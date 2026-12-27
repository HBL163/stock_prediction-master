#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""涨停股低位首板放量筛选（纯规则筛选，仅用于复盘信息汇总，不构成投资建议）。

筛选条件（针对前一交易日涨停股）：
1. 最近一个月（20 个交易日）首次涨停：涨停日之前 20 个交易日内无涨停；
2. 涨停日成交量 ≥ 涨停日前 20 个交易日平均成交量的 2 倍；
3. 最近一个月（涨停日前 20 个交易日）每日成交均价的最大值与最小值波动 ≤ 10%；
4. 最近 5 年最高价（前复权）≥ 最近一个月（涨停日前 20 个交易日）平均成交均价的 3 倍。
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CN_TZ = timezone(timedelta(hours=8))

DEFAULT_CRITERIA: dict[str, Any] = {
    "month_trading_days": 20,
    "volume_ratio_min": 2.0,
    "price_fluctuation_max_pct": 10.0,
    "five_year_high_multiple_min": 3.0,
    "five_year_years": 5,
}

CRITERIA_TEXT = [
    "最近一个月（20个交易日）首次涨停（涨停日前20个交易日无涨停）",
    "涨停日成交量 ≥ 前20个交易日平均成交量 × 2",
    "涨停日前20个交易日每日成交均价最大值与最小值波动 ≤ 10%（(max-min)/min）",
    "近5年最高价（前复权） ≥ 涨停日前20个交易日平均成交均价 × 3",
]


def _round(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def limit_up_pct(code: str, name: str = "") -> float:
    """按板块与 ST 标记估算涨停幅度阈值（%）。"""
    c = str(code or "").strip().zfill(6)
    n = str(name or "").upper()
    if "ST" in n:
        return 5.0
    if c.startswith(("300", "301", "688", "689")):
        return 20.0
    if c.startswith(("4", "8", "92")):
        return 30.0
    return 10.0


def is_limit_up_bar(bar: dict[str, Any], threshold_pct: float) -> bool:
    """按涨跌幅近似判断日线是否涨停（容忍 0.3 个百分点四舍五入误差）。"""
    try:
        return float(bar.get("change_pct") or 0) >= float(threshold_pct) - 0.3
    except (TypeError, ValueError):
        return False


def daily_avg_price(bar: dict[str, Any]) -> float:
    """日成交均价：优先 成交额/成交量（东方财富成交量单位为手），缺失时用 (高+低+收)/3 近似。"""
    volume = float(bar.get("volume") or 0)
    amount = float(bar.get("amount") or 0)
    if volume > 0 and amount > 0:
        price = amount / (volume * 100.0)
        if price > 0:
            return price
    high = float(bar.get("high") or 0)
    low = float(bar.get("low") or 0)
    close = float(bar.get("close") or 0)
    return (high + low + close) / 3.0


def _years_before(date_str: str, years: int) -> str:
    d = datetime.strptime(date_str, "%Y-%m-%d").date()
    try:
        return d.replace(year=d.year - years).isoformat()
    except ValueError:  # 2月29日
        return d.replace(year=d.year - years, day=28).isoformat()


def evaluate_stock(
    stock: dict[str, Any],
    history: dict[str, Any] | None,
    trade_date: str,
    criteria: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对单只涨停股计算四项指标并给出是否同时满足。"""
    c = {**DEFAULT_CRITERIA, **(criteria or {})}
    month_days = int(c["month_trading_days"])
    code = str(stock.get("code") or "").strip().zfill(6)
    name = str(stock.get("name") or "")
    row: dict[str, Any] = {
        "code": code,
        "name": name,
        "high_days": stock.get("high_days") or "",
        "boards": stock.get("boards"),
        "passed": False,
        "checks": {
            "first_limit_up_in_month": False,
            "volume_ratio_2x": False,
            "price_fluctuation_within_10pct": False,
            "five_year_high_3x": False,
        },
        "failed_checks": [],
        "metrics": {},
        "data_source": None,
        "bars_count": 0,
        "latest_date": None,
    }
    if not history or not history.get("bars"):
        row["failed_checks"].append("无历史日线数据（数据获取失败）")
        return row
    bars = [
        b for b in (history.get("bars") or [])
        if isinstance(b, dict) and b.get("date") and b.get("date") <= trade_date
    ]
    bars.sort(key=lambda b: b["date"])
    row["data_source"] = history.get("source")
    row["bars_count"] = len(bars)
    row["latest_date"] = bars[-1]["date"] if bars else None
    if len(bars) < month_days + 1:
        row["failed_checks"].append(f"历史日线不足 {month_days + 1} 个交易日，无法判断")
        return row
    current = bars[-1]
    if current["date"] != trade_date:
        row["failed_checks"].append(f"日线最新日期 {current['date']} 与交易日 {trade_date} 不一致")
        return row

    threshold = limit_up_pct(code, name)
    prior_month = bars[:-1][-month_days:]
    prior_limit_ups = [b for b in prior_month if is_limit_up_bar(b, threshold)]

    first_ok = len(prior_limit_ups) == 0
    volumes = [float(b.get("volume") or 0) for b in prior_month if float(b.get("volume") or 0) > 0]
    avg_volume = sum(volumes) / len(volumes) if volumes else 0.0
    day_volume = float(current.get("volume") or 0)
    volume_ratio = day_volume / avg_volume if avg_volume > 0 else None
    volume_ok = volume_ratio is not None and volume_ratio >= float(c["volume_ratio_min"])

    # 近一个月横盘以涨停日之前的20个交易日衡量（避免把涨停日突破本身算入波动）
    avg_prices = [daily_avg_price(b) for b in prior_month]
    avg_prices = [p for p in avg_prices if p > 0]
    if avg_prices:
        max_price = max(avg_prices)
        min_price = min(avg_prices)
        fluctuation_pct = (max_price - min_price) / min_price * 100.0 if min_price > 0 else None
        month_avg_price = sum(avg_prices) / len(avg_prices)
    else:
        max_price = min_price = fluctuation_pct = month_avg_price = None
    price_ok = fluctuation_pct is not None and fluctuation_pct <= float(c["price_fluctuation_max_pct"]) + 1e-9

    five_year_start = _years_before(trade_date, int(c["five_year_years"]))
    five_year_bars = [b for b in bars if b["date"] >= five_year_start]
    highs = [float(b.get("high") or 0) for b in five_year_bars if float(b.get("high") or 0) > 0]
    five_year_high = max(highs) if highs else None
    multiple = (
        five_year_high / month_avg_price
        if five_year_high and month_avg_price and month_avg_price > 0
        else None
    )
    five_ok = multiple is not None and multiple >= float(c["five_year_high_multiple_min"])

    row["checks"] = {
        "first_limit_up_in_month": first_ok,
        "volume_ratio_2x": volume_ok,
        "price_fluctuation_within_10pct": price_ok,
        "five_year_high_3x": five_ok,
    }
    row["failed_checks"] = [
        label for ok, label in (
            (first_ok, "最近一个月内已有涨停（非首次）"),
            (volume_ok, "涨停日成交量未达前20日均量2倍"),
            (price_ok, "涨停日前20日成交均价波动超过10%"),
            (five_ok, "5年最高价未达近月均价3倍"),
        )
        if not ok
    ]
    row["metrics"] = {
        "limit_up_threshold_pct": threshold,
        "prior_limit_up_count_in_month": len(prior_limit_ups),
        "prior_limit_up_dates_in_month": [b["date"] for b in prior_limit_ups],
        "day_volume": _round(day_volume, 0),
        "avg_volume_prev20": _round(avg_volume, 0),
        "volume_ratio": _round(volume_ratio, 2),
        "month_avg_price_max": _round(max_price, 3),
        "month_avg_price_min": _round(min_price, 3),
        "month_avg_price_fluctuation_pct": _round(fluctuation_pct, 2),
        "month_avg_price": _round(month_avg_price, 3),
        "latest_avg_price": _round(daily_avg_price(current), 3),
        "five_year_high": _round(five_year_high, 3),
        "five_year_high_multiple": _round(multiple, 2),
        "five_year_start": five_year_start,
    }
    row["passed"] = all(row["checks"].values())
    return row


def screen_stocks(
    stocks: list[dict[str, Any]],
    histories: dict[str, dict[str, Any] | None],
    trade_date: str,
    primary_boards: dict[str, Any] | None = None,
    criteria: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """批量筛选涨停股，返回可直接写 JSON 的筛选报告。"""
    primary_boards = primary_boards or {}
    criteria = {**DEFAULT_CRITERIA, **(criteria or {})}
    rows: list[dict[str, Any]] = []
    for stock in stocks or []:
        code = str(stock.get("code") or "").strip().zfill(6)
        row = evaluate_stock(stock, histories.get(code), trade_date, criteria)
        info = primary_boards.get(code) or {}
        row["primary_board"] = info.get("board") if isinstance(info, dict) else (info or "")
        row["reason"] = stock.get("reason") or ""
        rows.append(row)
    rows.sort(key=lambda r: (not r["passed"], -(r["metrics"].get("volume_ratio") or 0), r["code"]))
    matched = [r for r in rows if r["passed"]]
    return {
        "meta": {
            "trade_date": trade_date,
            "generated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
            "criteria": criteria,
            "criteria_text": CRITERIA_TEXT,
            "total_limit_up": len(rows),
            "matched_count": len(matched),
            "missed_data_count": sum(1 for r in rows if not r.get("bars_count")),
            "note": "纯规则筛选，仅用于信息收集与复盘研究，不构成投资建议。价格区间与5年高点均按涨停日前20个交易日/近5年前复权日线计算；日均价优先成交额/成交量，备用源用(高+低+收)/3近似。",
        },
        "matched": matched,
        "rows": rows,
    }


def write_pattern_csv(report: dict[str, Any], path: str | Path) -> None:
    """写出筛选明细 CSV（包含全部涨停股的通过/未通过原因）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = report.get("rows") or []
    fields = [
        "code", "name", "high_days", "boards", "primary_board", "passed",
        "first_limit_up_in_month", "volume_ratio_2x", "price_fluctuation_within_10pct", "five_year_high_3x",
        "volume_ratio", "month_avg_price_fluctuation_pct", "month_avg_price", "five_year_high",
        "five_year_high_multiple", "data_source", "failed_checks",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            m = r.get("metrics") or {}
            ch = r.get("checks") or {}
            writer.writerow(
                {
                    "code": r.get("code"),
                    "name": r.get("name"),
                    "high_days": r.get("high_days"),
                    "boards": r.get("boards"),
                    "primary_board": r.get("primary_board") or "",
                    "passed": "是" if r.get("passed") else "否",
                    "first_limit_up_in_month": "是" if ch.get("first_limit_up_in_month") else "否",
                    "volume_ratio_2x": "是" if ch.get("volume_ratio_2x") else "否",
                    "price_fluctuation_within_10pct": "是" if ch.get("price_fluctuation_within_10pct") else "否",
                    "five_year_high_3x": "是" if ch.get("five_year_high_3x") else "否",
                    "volume_ratio": m.get("volume_ratio"),
                    "month_avg_price_fluctuation_pct": m.get("month_avg_price_fluctuation_pct"),
                    "month_avg_price": m.get("month_avg_price"),
                    "five_year_high": m.get("five_year_high"),
                    "five_year_high_multiple": m.get("five_year_high_multiple"),
                    "data_source": r.get("data_source") or "",
                    "failed_checks": "；".join(r.get("failed_checks") or []),
                }
            )
