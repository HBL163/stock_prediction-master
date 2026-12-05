#!/usr/bin/env python3
"""采集同花顺行业、概念板块目录；不混入其他厂商分类。"""
from __future__ import annotations
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "valuation" / "board_universe.json"
TZ = ZoneInfo("Asia/Shanghai")


def _pick_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        for column in frame.columns:
            if str(column).strip().lower() == candidate.lower():
                return str(column)
    for candidate in candidates:
        for column in frame.columns:
            if candidate in str(column):
                return str(column)
    return None


def _clean(value: object) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"nan", "none", "null"} else value


def _collect_one(function_name: str, category: str,
                 name_candidates: tuple[str, ...],
                 code_candidates: tuple[str, ...]) -> list[dict[str, str]]:
    function = getattr(ak, function_name, None)
    if function is None:
        raise RuntimeError(f"当前 AKShare 缺少 {function_name}，请升级 akshare")
    last_error = None
    for attempt in range(3):
        try:
            frame = function()
            if frame is None or frame.empty:
                raise RuntimeError(f"{function_name} 返回空目录")
            name_col = _pick_column(frame, name_candidates)
            code_col = _pick_column(frame, code_candidates)
            if not name_col or not code_col:
                raise RuntimeError(f"{function_name} 字段变化：{list(frame.columns)}")
            rows, seen = [], set()
            for _, row in frame.iterrows():
                name, code = _clean(row[name_col]), _clean(row[code_col])
                if not name or not code or code in seen:
                    continue
                seen.add(code)
                rows.append({"category": category, "name": name, "code": code,
                             "source": "同花顺", "source_function": function_name})
            if not rows:
                raise RuntimeError(f"{function_name} 未解析出有效板块")
            return rows
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"{function_name} 连续失败：{last_error}") from last_error


def main() -> int:
    boards = []
    boards.extend(_collect_one("stock_board_industry_name_ths", "行业板块",
        ("name", "行业名称", "板块名称", "名称"),
        ("code", "行业代码", "板块代码", "代码")))
    boards.extend(_collect_one("stock_board_concept_name_ths", "概念板块",
        ("name", "概念名称", "板块名称", "名称"),
        ("code", "概念代码", "板块代码", "代码")))
    counts = {}
    for board in boards:
        counts[board["category"]] = counts.get(board["category"], 0) + 1
    result = {"meta": {
        "generated_at": datetime.now(TZ).isoformat(),
        "source": "同花顺",
        "source_policy": "仅同花顺分类；禁止跨平台补数或同名合并",
        "total": len(boards), "counts_by_category": counts,
        "coverage": {"industry": counts.get("行业板块", 0) > 0,
                     "concept": counts.get("概念板块", 0) > 0,
                     "market_index_catalog": False},
        "limitations": [
            "当前仅纳入已验证的同花顺行业、概念目录。",
            "市场指数目录暂不混入新浪、申万或中证数据，待找到可验证的同花顺免费来源后接入。",
            "目录成功不代表历史行情、估值或资金流字段均可免费获取。"
        ]}, "boards": boards}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["meta"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[同花顺板块目录采集失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
