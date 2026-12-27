#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""近10年市盈率估值通道低位板块筛选（与估值页“估值通道”口径一致）。

口径：
- 数据源：site/valuation/board_valuation/<code>.json 的同花顺问财板块指数每日 PE(TTM) 序列；
- 取最近10年窗口（以该板块序列最新日期为终点，向前10个自然年）；
- 最低市盈率估值线 = 10年窗口 PE 的 20% 分位带（与估值页估值通道的 20/35/50/65/80 分位带一致）；
- 当前估值 = 序列最新一个交易日的 PE(TTM)；
- 筛选“当前PE 低于或非常接近最低估值线”的板块：当前PE/最低线 ≤ 1 + tolerance；
- 按 当前PE/最低线 由低到高排序，取前 top_n 个。
"""
from __future__ import annotations

import bisect
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CN_TZ = timezone(timedelta(hours=8))
LOW_LINE_PERCENTILE = 20.0
DEFAULT_TOLERANCE_PCT = 5.0
DEFAULT_TOP_N = 5
MIN_POINTS_IN_WINDOW = 60
FRESH_DAYS = 15


def quantile(sorted_values: list[float], q: float) -> float | None:
    """线性插值分位数（与估值页估值通道 quant 函数一致）。"""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (len(sorted_values) - 1) * q / 100.0
    i = int(idx)
    f = idx - i
    lo = float(sorted_values[i])
    hi = float(sorted_values[min(i + 1, len(sorted_values) - 1)])
    return lo * (1.0 - f) + hi * f


def _parse_pe_points(payload: dict[str, Any]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for row in payload.get("points") or []:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            date_s, pe = str(row[0] or "")[:10], row[1]
        elif isinstance(row, dict):
            date_s, pe = str(row.get("date") or "")[:10], row.get("pe_ttm")
        else:
            continue
        if not date_s:
            continue
        try:
            pev = float(pe)
        except (TypeError, ValueError):
            continue
        if pev > 0:
            out.append((date_s, pev))
    out.sort(key=lambda x: x[0])
    return out


def _years_between(start: str, end: str) -> float:
    try:
        d1 = datetime.strptime(start, "%Y-%m-%d").date()
        d2 = datetime.strptime(end, "%Y-%m-%d").date()
        return round((d2 - d1).days / 365.25, 1)
    except ValueError:
        return 0.0


def _ten_year_start(end_date: str) -> str:
    d = datetime.strptime(end_date, "%Y-%m-%d").date()
    try:
        return d.replace(year=d.year - 10).isoformat()
    except ValueError:
        return d.replace(year=d.year - 10, day=28).isoformat()


def analyze_board(payload: dict[str, Any], tolerance_pct: float = DEFAULT_TOLERANCE_PCT) -> dict[str, Any] | None:
    """计算单个板块的10年PE估值通道指标；数据不足返回 None。"""
    pe_points = _parse_pe_points(payload)
    if len(pe_points) < MIN_POINTS_IN_WINDOW:
        return None
    latest_date, current_pe = pe_points[-1]
    start_date = _ten_year_start(latest_date)
    window = [pe for d, pe in pe_points if d >= start_date]
    if len(window) < MIN_POINTS_IN_WINDOW:
        return None
    vals = sorted(window)
    low_line = quantile(vals, LOW_LINE_PERCENTILE)
    if not low_line or low_line <= 0:
        return None
    ratio = current_pe / low_line
    deviation_pct = (ratio - 1.0) * 100.0
    percentile_rank = bisect.bisect_left(vals, current_pe) / len(vals) * 100.0
    return {
        "code": str(payload.get("code") or "").zfill(6) if payload.get("code") else "",
        "name": payload.get("name") or "",
        "category": payload.get("category") or "",
        "current_pe": round(current_pe, 2),
        "low_line_pe": round(low_line, 2),
        "low_line_percentile": LOW_LINE_PERCENTILE,
        "ratio": round(ratio, 3),
        "deviation_pct": round(deviation_pct, 2),
        "discount_pct": round((1.0 - ratio) * 100.0, 2),
        "percentile_rank_pct": round(percentile_rank, 2),
        "series_start": pe_points[0][0],
        "window_start": start_date,
        "latest_date": latest_date,
        "coverage_years": _years_between(pe_points[0][0], latest_date),
        "points_in_window": len(window),
        "within_tolerance": ratio <= 1.0 + tolerance_pct / 100.0,
    }


def build_low_valuation_report(
    valuation_dir: str | Path,
    *,
    top_n: int = DEFAULT_TOP_N,
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
    fresh_days: int = FRESH_DAYS,
) -> dict[str, Any]:
    """扫描估值目录下的 board_valuation 序列，输出低位板块 Top N 报告。"""
    valuation_dir = Path(valuation_dir)
    series_dir = valuation_dir / "board_valuation"
    meta: dict[str, Any] = {}
    meta_path = valuation_dir / "valuation.json"
    if meta_path.exists():
        try:
            meta = (json.loads(meta_path.read_text(encoding="utf-8")) or {}).get("meta") or {}
        except (OSError, ValueError):
            meta = {}
    data_date = str(meta.get("data_date") or "")
    try:
        ref_date = datetime.strptime(data_date, "%Y-%m-%d").date() if data_date else None
    except ValueError:
        ref_date = None

    rows: list[dict[str, Any]] = []
    scanned = 0
    for path in sorted(series_dir.glob("*.json")):
        scanned += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        row = analyze_board(payload, tolerance_pct=tolerance_pct)
        if row:
            rows.append(row)

    # 过滤过期序列（以 valuation.json 的 data_date 为基准；缺失时用全部序列最新日期）
    if ref_date is None and rows:
        try:
            ref_date = max(datetime.strptime(r["latest_date"], "%Y-%m-%d").date() for r in rows)
        except ValueError:
            ref_date = None
    freshness_cutoff = (ref_date - timedelta(days=fresh_days)).isoformat() if ref_date else ""
    fresh_rows = [r for r in rows if not freshness_cutoff or r["latest_date"] >= freshness_cutoff]
    qualified = [r for r in fresh_rows if r["within_tolerance"]]
    qualified.sort(key=lambda r: (r["ratio"], r["percentile_rank_pct"], r["name"]))
    top = []
    for i, r in enumerate(qualified[:top_n], start=1):
        item = dict(r)
        item["rank"] = i
        item["status"] = "低于最低估值线" if r["ratio"] <= 1.0 else "非常接近最低估值线"
        top.append(item)

    latest_dates = sorted({r["latest_date"] for r in fresh_rows})
    return {
        "meta": {
            "generated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
            "valuation_data_date": data_date or (str(ref_date) if ref_date else ""),
            "latest_series_date": latest_dates[-1] if latest_dates else "",
            "rule": (
                f"同花顺问财板块指数最近10年每日PE(TTM)序列；最低市盈率估值线=10年窗口{int(LOW_LINE_PERCENTILE)}%分位带（估值页估值通道最低一档）；"
                f"当前PE/最低线≤1+{tolerance_pct:g}%视为低于或非常接近；按当前PE/最低线升序取前{top_n}个。"
            ),
            "low_line_percentile": LOW_LINE_PERCENTILE,
            "tolerance_pct": tolerance_pct,
            "top_n": top_n,
            "boards_scanned": scanned,
            "boards_analyzed": len(rows),
            "boards_fresh": len(fresh_rows),
            "qualified_count": len(qualified),
            "note": "仅基于同花顺问财历史每日估值序列做规则筛选，仅用于信息汇总，不构成投资建议。",
        },
        "top": top,
    }
