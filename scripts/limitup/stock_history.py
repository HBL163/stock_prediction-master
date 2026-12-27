#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""个股最近 N 个交易日涨跌数据（东方财富日线接口，仅用于复盘研究展示）。"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests

EASTMONEY_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def secid_for_code(code: str) -> str:
    """A 股代码 → 东方财富 secid：沪市 1.xxxxxx，深市/北交所 0.xxxxxx。"""
    c = str(code or "").strip().zfill(6)
    if c.startswith(("6", "9")):
        return f"1.{c}"
    return f"0.{c}"


def parse_kline_text(line: str) -> dict[str, Any] | None:
    """解析东方财富 kline 字符串：日期,开,收,高,低,量,额,振幅,涨跌幅,涨跌额,换手率。"""
    parts = str(line or "").split(",")
    if len(parts) < 9:
        return None
    try:
        return {
            "date": parts[0],
            "open": float(parts[1]),
            "close": float(parts[2]),
            "high": float(parts[3]),
            "low": float(parts[4]),
            "change_pct": float(parts[8]),
            "turnover_pct": float(parts[10]) if len(parts) > 10 else None,
        }
    except (TypeError, ValueError):
        return None


def summarize_klines(lines: list[str], days: int = 5) -> dict[str, Any] | None:
    """把 kline 列表截取最近 days 个交易日并计算区间涨跌。"""
    rows = [r for r in (parse_kline_text(x) for x in lines or []) if r]
    if not rows:
        return None
    rows = rows[-days:]
    factor = 1.0
    for r in rows:
        factor *= 1.0 + r["change_pct"] / 100.0
    daily = [{"date": r["date"], "close": r["close"], "change_pct": r["change_pct"]} for r in rows]
    return {
        "days": len(rows),
        "daily": daily,
        "total_pct": round((factor - 1.0) * 100.0, 2),
        "up_days": sum(1 for r in rows if r["change_pct"] > 0),
        "down_days": sum(1 for r in rows if r["change_pct"] < 0),
        "max_daily_pct": round(max(r["change_pct"] for r in rows), 2),
        "min_daily_pct": round(min(r["change_pct"] for r in rows), 2),
    }


def summarize_price_points(points: list[dict[str, Any]], days: int = 5) -> dict[str, Any] | None:
    """用含 date/close 的日线点计算最近 days 个交易日涨跌（用于腾讯/新浪备用源）。"""
    pts = [p for p in points or [] if p.get("date") and p.get("close") is not None]
    pts.sort(key=lambda x: x["date"])
    if len(pts) < 2:
        return None
    rows = []
    prev_close = None
    for p in pts:
        close = float(p["close"])
        if prev_close and prev_close > 0:
            chg = (close / prev_close - 1.0) * 100.0
            rows.append({"date": p["date"], "close": close, "change_pct": round(chg, 2)})
        prev_close = close
    rows = rows[-days:]
    if not rows:
        return None
    factor = 1.0
    for r in rows:
        factor *= 1.0 + r["change_pct"] / 100.0
    return {
        "days": len(rows),
        "daily": rows,
        "total_pct": round((factor - 1.0) * 100.0, 2),
        "up_days": sum(1 for r in rows if r["change_pct"] > 0),
        "down_days": sum(1 for r in rows if r["change_pct"] < 0),
        "max_daily_pct": round(max(r["change_pct"] for r in rows), 2),
        "min_daily_pct": round(min(r["change_pct"] for r in rows), 2),
    }


def _market_prefix(code: str) -> str:
    c = str(code or "").strip().zfill(6)
    if c.startswith(("4", "8", "92")):
        return "bj"
    if c.startswith(("6", "9")):
        return "sh"
    return "sz"


def fetch_tencent_history(code: str, days: int = 5, timeout: float = 10.0) -> dict[str, Any] | None:
    """腾讯行情日线备用源：最近 days 个交易日涨跌。"""
    c = str(code or "").strip().zfill(6)
    symbol = f"{_market_prefix(c)}{c}"
    try:
        resp = requests.get(
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
            params={"param": f"{symbol},day,,,{max(days + 1, 7)},qfq"},
            headers={"User-Agent": UA, "Referer": "https://gu.qq.com/"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        data = (resp.json() or {}).get("data") or {}
        node = data.get(symbol) or {}
        raw = node.get("qfqday") or node.get("day") or []
        pts = []
        for row in raw:
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                pts.append({"date": str(row[0]), "close": float(row[2])})
        summary = summarize_price_points(pts, days=days)
        if summary:
            summary["code"] = c
            summary["source"] = "tencent"
        return summary
    except Exception:  # noqa: BLE001
        return None


def fetch_sina_history(code: str, days: int = 5, timeout: float = 10.0) -> dict[str, Any] | None:
    """新浪日线备用源。"""
    c = str(code or "").strip().zfill(6)
    symbol = f"{_market_prefix(c)}{c}"
    try:
        resp = requests.get(
            "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
            params={"symbol": symbol, "scale": "240", "ma": "no", "datalen": str(max(days + 1, 7))},
            headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        raw = resp.json() if resp.content else []
        pts = [{"date": str(x.get("day")), "close": float(x.get("close"))} for x in raw or [] if isinstance(x, dict)]
        summary = summarize_price_points(pts, days=days)
        if summary:
            summary["code"] = c
            summary["source"] = "sina"
        return summary
    except Exception:  # noqa: BLE001
        return None


def fetch_recent_history(code: str, days: int = 5, timeout: float = 10.0, retries: int = 2) -> dict[str, Any] | None:
    """获取个股最近 days 个交易日涨跌；失败返回 None，不编造数据。"""
    params = {
        "secid": secid_for_code(code),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": 101,
        "fqt": 1,
        "end": "20500101",
        "lmt": max(days + 2, 7),
    }
    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                EASTMONEY_KLINE_URL,
                params=params,
                headers={"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"},
                timeout=timeout,
            )
            if resp.status_code == 200:
                data = (resp.json() or {}).get("data") or {}
                summary = summarize_klines(data.get("klines") or [], days=days)
                if summary:
                    summary["name"] = data.get("name") or ""
                    summary["code"] = str(code).zfill(6)
                    return summary
        except Exception:  # noqa: BLE001
            pass
        if attempt < retries:
            time.sleep(0.5 + attempt * 0.5)
    # 东方财富失败时依次回退腾讯、新浪日线
    for fallback in (fetch_tencent_history, fetch_sina_history):
        try:
            summary = fallback(code, days=days, timeout=timeout)
        except Exception:  # noqa: BLE001
            summary = None
        if summary:
            summary.setdefault("name", "")
            return summary
    return None


def fetch_many_histories(codes: list[str], days: int = 5, workers: int = 6) -> dict[str, dict[str, Any] | None]:
    unique = list(dict.fromkeys(str(c).zfill(6) for c in codes if c))
    out: dict[str, dict[str, Any] | None] = {c: None for c in unique}
    if not unique:
        return out
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(unique)))) as pool:
        futures = {pool.submit(fetch_recent_history, c, days): c for c in unique}
        for fut in as_completed(futures):
            c = futures[fut]
            try:
                out[c] = fut.result()
            except Exception:  # noqa: BLE001
                out[c] = None
    return out
