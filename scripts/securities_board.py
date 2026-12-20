#!/usr/bin/env python3
"""单独采集/计算同花顺“证券”行业板块的估值与成分股详情。

仅访问同花顺公开页面与接口：
- 板块成分股：同花顺板块详情页（单板块，仅 3 页，远低于访问验证阈值）
- 成分股行情：同花顺 realhead 行情接口
- 财务指标：同花顺 F10 主要指标接口
输出 data/securities_board.json 与 site/valuation/securities_board.json。
"""
from __future__ import annotations

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "valuation"))
import collect_valuation as cv  # noqa: E402
import ths_data as ths  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
BOARD_NAME = "证券"
BOARD_CATEGORY = "行业板块"
OUT_FILES = [ROOT / "data" / "securities_board.json", ROOT / "site" / "valuation" / "securities_board.json"]
CATALOG = ROOT / "site" / "valuation" / "board_universe.json"


def _median(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 2) if values else None


def _num(value) -> float | None:
    try:
        x = float(value)
        return x if x == x else None
    except Exception:
        return None


def load_board() -> dict:
    catalog = json.loads(CATALOG.read_text("utf-8"))
    for board in catalog.get("boards", []):
        if board.get("category") == BOARD_CATEGORY and board.get("name") == BOARD_NAME:
            return board
    raise RuntimeError(f"同花顺板块目录中找不到 {BOARD_CATEGORY}/{BOARD_NAME}")


def main() -> int:
    now = datetime.now(TZ)
    board = load_board()
    print(f"[证券板块] 板块代码 {board['code']}，开始抓取同花顺成分股...", flush=True)
    constituents = ths.fetch_board_constituents("industry", board["name"], board["code"])
    print(f"[证券板块] 成分股 {len(constituents)} 只", flush=True)

    # 并发获取同花顺 realhead 行情
    quotes: dict[str, dict] = {}
    quote_errors: list[str] = []

    def _quote(code: str):
        return code, ths.fetch_quote(code, retries=6)

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {executor.submit(_quote, item["code"]): item["code"] for item in constituents}
        for future in as_completed(future_map):
            code = future_map[future]
            try:
                code, quote = future.result()
                quotes[code] = quote
            except Exception as exc:
                quote_errors.append(f"{code}: {type(exc).__name__}: {exc}")
    print(f"[证券板块] 行情获取 {len(quotes)}/{len(constituents)}，失败 {len(quote_errors)}", flush=True)

    # 并发获取同花顺 F10 财务指标
    target_report_date = cv.latest_report_date(now)
    target_iso = cv._iso_date(target_report_date)
    snaps: dict[str, dict | None] = {}
    finance_errors: list[str] = []

    def _finance(code: str):
        reports = ths.fetch_financial_reports(code)
        eligible = [r for r in reports if r.get("date", "") <= target_iso]
        chosen = eligible[-1] if eligible else reports[-1]
        return code, {
            "report_date": chosen.get("date"),
            "report_name": chosen.get("report_name"),
            "revenue": chosen.get("revenue"),
            "revenue_yoy_pct": chosen.get("revenue_yoy_pct"),
            "net_profit": chosen.get("net_profit"),
            "net_profit_yoy_pct": chosen.get("net_profit_yoy_pct"),
            "bvps": chosen.get("bvps"),
            "deducted_net_profit": chosen.get("deducted_net_profit"),
            "gross_margin_pct": chosen.get("gross_margin_pct"),
            "basic_eps": chosen.get("basic_eps"),
        }

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {executor.submit(_finance, item["code"]): item["code"] for item in constituents}
        for future in as_completed(future_map):
            code = future_map[future]
            try:
                code, snap = future.result()
                snaps[code] = snap
            except Exception as exc:
                finance_errors.append(f"{code}: {type(exc).__name__}: {exc}")
    print(f"[证券板块] 财务获取 {len(snaps)}/{len(constituents)}，失败 {len(finance_errors)}", flush=True)

    row, leader_entry = cv._build_row(
        board, constituents, quotes, snaps, now.isoformat()
    )
    row.setdefault("pe_percentile_5y", None)
    row.setdefault("pe_percentile_10y", None)
    row.setdefault("pb_percentile_5y", None)
    row.setdefault("pb_percentile_10y", None)
    row["divergence"] = "历史样本不足，暂不判断"

    stock_details = []
    for item in constituents:
        code = item["code"]
        q = quotes.get(code) or {}
        snap = snaps.get(code) or {}
        stock_details.append(
            {
                "code": code,
                "name": item.get("name") or code,
                "price": q.get("price"),
                "pe_dynamic": q.get("pe_dynamic"),
                "pb": q.get("pb"),
                "float_market_cap_100m": round(q["float_market_cap"] / 1e8, 2)
                if q.get("float_market_cap") is not None
                else None,
                "report_date": snap.get("report_date"),
                "report_name": snap.get("report_name"),
                "revenue_100m": round(snap["revenue"] / 1e8, 2)
                if snap.get("revenue") is not None
                else None,
                "revenue_yoy_pct": snap.get("revenue_yoy_pct"),
                "net_profit_100m": round(snap["net_profit"] / 1e8, 2)
                if snap.get("net_profit") is not None
                else None,
                "net_profit_yoy_pct": snap.get("net_profit_yoy_pct"),
                "bvps": snap.get("bvps"),
                "deducted_net_profit": snap.get("deducted_net_profit"),
                "gross_margin_pct": snap.get("gross_margin_pct"),
            }
        )

    payload = {
        "meta": {
            "board": board["name"],
            "code": board["code"],
            "category": board["category"],
            "data_date": now.strftime("%Y-%m-%d"),
            "generated_at": now.isoformat(),
            "source": "同花顺",
            "source_policy": "全部数据与板块名称来自同花顺",
            "earnings_report_period": target_report_date,
            "constituents_updated_at": now.isoformat(),
            "quote_errors": quote_errors,
            "finance_errors": finance_errors,
        },
        "summary": {
            k: row.get(k)
            for k in (
                "collection_status",
                "constituents",
                "pe_dynamic_median",
                "pb_median",
                "profit_yoy_median_pct",
                "revenue_yoy_median_pct",
                "pe_coverage",
                "pb_coverage",
                "earnings_coverage",
                "sector_revenue_100m",
                "sector_net_profit_100m",
                "revenue_financial_coverage",
                "profit_financial_coverage",
                "valuation_method",
                "source",
                "divergence",
            )
        },
        "leaders_by_financial": row.get("leader_stocks", []),
        "leaders_by_float_market_cap": leader_entry.get("leaders", []),
        "constituents": sorted(
            stock_details,
            key=lambda x: (x.get("float_market_cap_100m") is not None, x.get("float_market_cap_100m") or 0),
            reverse=True,
        ),
    }
    for path in OUT_FILES:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")

    # 同步更新主估值表中的证券板块行，便于主页面直接展示该板块详情。
    main_valuation_path = ROOT / "site" / "valuation" / "valuation.json"
    if main_valuation_path.exists():
        try:
            main_data = json.loads(main_valuation_path.read_text("utf-8"))
            if isinstance(main_data, dict) and isinstance(main_data.get("rows"), list):
                merged_row = dict(row)
                merged_row["pe_percentile_5y"] = None
                merged_row["pe_percentile_10y"] = None
                merged_row["pb_percentile_5y"] = None
                merged_row["pb_percentile_10y"] = None
                replaced = False
                for idx, existing in enumerate(main_data["rows"]):
                    if (
                        existing.get("category") == board["category"]
                        and existing.get("name") == board["name"]
                    ):
                        main_data["rows"][idx] = merged_row
                        replaced = True
                        break
                if not replaced:
                    main_data["rows"].append(merged_row)
                main_valuation_path.write_text(
                    json.dumps(main_data, ensure_ascii=False, indent=2), "utf-8"
                )
                print(f"[证券板块] 已同步更新 {main_valuation_path}", flush=True)
        except Exception as exc:
            print(f"[证券板块] 同步主估值表失败（不影响独立输出）: {type(exc).__name__}: {exc}", flush=True)

    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# trigger: standalone securities board action rerun
