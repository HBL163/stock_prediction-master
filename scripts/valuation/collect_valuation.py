#!/usr/bin/env python3
"""A股全行业估值监控（同花顺单一数据源）。

- 板块名称、代码：site/valuation/board_universe.json（由 collect_board_universe.py 从同花顺采集）
- 成分股、现价、市盈率、流通市值：同花顺板块详情页
- 每股净资产、营收、净利润及同比：同花顺 F10 主要指标接口（带本地缓存，避免每日重复请求）
- PB：成分股现价 ÷ 同花顺最新报告期每股净资产（等价于 MRQ 市净率）
- 5年/10年分位：本工作流每日留存的同花顺真实估值快照，样本不足时留空，不伪造历史
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ths_data as ths  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "data" / "valuation_history_ths.json"
FIN_CACHE = ROOT / "data" / "ths_financial_cache.json"
BOARD_LEADERS_CACHE = ROOT / "data" / "ths_board_leaders.json"
OUT = ROOT / "site" / "valuation"
OUT.mkdir(parents=True, exist_ok=True)
HISTORY.parent.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

TZ = ZoneInfo("Asia/Shanghai")
MIN_PERCENTILE_OBSERVATIONS = 20
FIN_CACHE_SAVE_EVERY = 200
MAX_WORKERS = max(1, int(os.environ.get("THS_MAX_WORKERS", "8")))


def num(value):
    return ths.ths_num(value)


def latest_report_date(now=None):
    """保守选择最近一期已披露的定期报告期。"""
    now = now or datetime.now(TZ)
    if now.month >= 11:
        return f"{now.year}0930"
    if now.month >= 8:
        return f"{now.year}0630"
    if now.month >= 5:
        return f"{now.year}0331"
    return f"{now.year - 1}1231"


def _iso_date(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception as exc:
        warnings.warn(f"读取 {path} 失败，使用默认值: {type(exc).__name__}: {exc}")
        return default


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    tmp.replace(path)


def load_catalog() -> list[dict]:
    """只读取同花顺板块目录；不存在时明确失败，不混入其他厂商板块。"""
    path = OUT / "board_universe.json"
    if not path.exists():
        raise RuntimeError("缺少同花顺板块目录 site/valuation/board_universe.json，请先运行 collect_board_universe.py")
    catalog = json.loads(path.read_text("utf-8"))
    boards = [
        b
        for b in catalog.get("boards", [])
        if b.get("source") == "同花顺"
        and b.get("category") in ("行业板块", "概念板块")
        and str(b.get("name", "")).strip()
        and str(b.get("code", "")).strip()
    ]
    if not boards:
        raise RuntimeError("同花顺板块目录为空或缺少有效板块，拒绝生成空估值表")
    return boards


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=TZ)
    except Exception:
        return None


def _needs_refresh(entry: dict | None, target_report_date: str, now: datetime) -> bool:
    if not entry:
        return True
    report_date = str(entry.get("report_date") or "")
    if not entry.get("history"):
        return True
    if report_date and report_date.replace("-", "") >= target_report_date:
        return False
    updated = _parse_iso(entry.get("updated_at"))
    if updated is None:
        return True
    # 新报告期尚未披露时不要每天重复抓取；3 天后再检查是否有公司补发报告。
    return (now - updated) > timedelta(days=3)


def get_financial_snapshot(
    code: str,
    target_report_date: str,
    cache: dict,
    now: datetime,
    errors: list[str],
) -> dict | None:
    """读取/刷新个股同花顺财务快照，返回期别不晚于目标报告期的最近一期。"""
    stocks = cache.setdefault("stocks", {})
    entry = stocks.get(code)
    if entry and not _needs_refresh(entry, target_report_date, now):
        return entry
    try:
        reports = ths.fetch_financial_reports(code)
        target_iso = _iso_date(target_report_date)
        eligible = [r for r in reports if r.get("date", "") <= target_iso]
        chosen = eligible[-1] if eligible else reports[-1]
        entry = {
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
            "history": ths.build_leader_points(reports, max_periods=12),
            "source": "同花顺F10主要指标",
            "updated_at": now.isoformat(),
        }
        stocks[code] = entry
        return entry
    except ths.ThsCircuitOpenError:
        raise
    except Exception as exc:  # 单只股票失败不影响整表，保留缓存中的旧值（若有）
        errors.append(f"{code}: {type(exc).__name__}: {exc}")
        return entry


def _median(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 2) if values else None


def _safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _build_row(
    board: dict,
    constituents: list[dict],
    reports_by_code: dict[str, dict | None],
) -> tuple[dict, dict]:
    """由成分股与财务快照生成板块估值行，同时返回龙头股缓存条目。"""
    kind = "industry" if board["category"] == "行业板块" else "concept"
    label = board["category"]
    now_date = datetime.now(TZ).strftime("%Y-%m-%d")

    pe_vals: list[float] = []
    pb_vals: list[float] = []
    profit_vals: list[float] = []
    revenue_vals: list[float] = []
    financials: list[dict] = []

    for item in constituents:
        code = item["code"]
        pe = _safe_float(item.get("pe"))
        price = _safe_float(item.get("price"))
        snap = reports_by_code.get(code)
        bvps = _safe_float(snap.get("bvps")) if snap else None
        pb = price / bvps if price and bvps and price > 0 and bvps > 0 else None
        if pe is not None and pe > 0:
            pe_vals.append(pe)
        if pb is not None and pb > 0:
            pb_vals.append(pb)
        if snap:
            if snap.get("net_profit_yoy_pct") is not None:
                profit_vals.append(float(snap["net_profit_yoy_pct"]))
            if snap.get("revenue_yoy_pct") is not None:
                revenue_vals.append(float(snap["revenue_yoy_pct"]))
            rev = _safe_float(snap.get("revenue"))
            profit = _safe_float(snap.get("net_profit"))
            if rev is not None or profit is not None:
                financials.append(
                    {
                        "code": code,
                        "name": item.get("name") or code,
                        "revenue": rev,
                        "net_profit": profit,
                    }
                )

    revenue_total = sum(x["revenue"] for x in financials if x["revenue"] is not None)
    profit_total = sum(x["net_profit"] for x in financials if x["net_profit"] is not None)
    revenue_coverage = sum(x["revenue"] is not None for x in financials)
    profit_coverage = sum(x["net_profit"] is not None for x in financials)
    by_revenue = sorted(
        (x for x in financials if x["revenue"] is not None),
        key=lambda x: x["revenue"],
        reverse=True,
    )[:5]
    by_profit = sorted(
        (x for x in financials if x["net_profit"] is not None),
        key=lambda x: x["net_profit"],
        reverse=True,
    )[:5]
    leaders = {x["code"]: dict(x) for x in by_revenue}
    leaders.update({x["code"]: dict(x) for x in by_profit})
    revenue_codes = {z["code"] for z in by_revenue}
    profit_codes = {z["code"] for z in by_profit}
    leader_stocks = []
    for x in leaders.values():
        leader_stocks.append(
            {
                "code": x["code"],
                "name": x["name"],
                "revenue_100m": round(x["revenue"] / 1e8, 2) if x["revenue"] is not None else None,
                "revenue_share_pct": round(x["revenue"] / revenue_total * 100, 2)
                if x["revenue"] is not None and revenue_total
                else None,
                "net_profit_100m": round(x["net_profit"] / 1e8, 2)
                if x["net_profit"] is not None
                else None,
                "net_profit_share_pct": round(x["net_profit"] / profit_total * 100, 2)
                if x["net_profit"] is not None and profit_total > 0
                else None,
                "leader_reason": (
                    "营收前5+净利润前5"
                    if x["code"] in revenue_codes and x["code"] in profit_codes
                    else "营收前5"
                    if x["code"] in revenue_codes
                    else "净利润前5"
                ),
            }
        )
    leader_stocks.sort(
        key=lambda x: (x["revenue_100m"] is not None, x["revenue_100m"] or 0), reverse=True
    )

    row = {
        "date": now_date,
        "type": kind,
        "category": label,
        "name": board["name"],
        "code": board.get("code", ""),
        "collection_status": "success",
        "constituents": len(constituents),
        "source": "同花顺",
        "valuation_method": (
            "同花顺板块成分股页面（现价、市盈率、流通市值）；"
            "PE 取页面“市盈率”列中位数；PB 按同花顺最新报告期每股净资产计算（现价÷每股净资产）后取中位数"
        ),
        "pe_dynamic_median": _median(pe_vals),
        "pb_median": _median(pb_vals),
        "profit_yoy_median_pct": _median(profit_vals),
        "revenue_yoy_median_pct": _median(revenue_vals),
        "earnings_coverage": len(profit_vals),
        "pe_coverage": len(pe_vals),
        "pb_coverage": len(pb_vals),
        "sector_revenue_100m": round(revenue_total / 1e8, 2) if revenue_coverage else None,
        "sector_net_profit_100m": round(profit_total / 1e8, 2) if profit_coverage else None,
        "revenue_financial_coverage": revenue_coverage,
        "profit_financial_coverage": profit_coverage,
        "leader_stocks": leader_stocks,
    }

    top_mcap = sorted(
        (r for r in constituents if (r.get("float_market_cap") or 0) > 0),
        key=lambda r: r["float_market_cap"],
        reverse=True,
    )[:5]
    leader_entry = {
        "leaders": [
            {
                "code": r["code"],
                "name": r.get("name") or r["code"],
                "float_market_cap_100m": round(r["float_market_cap"] / 1e8, 2),
                "selection_basis": "同花顺板块成分股当前流通市值前5名",
            }
            for r in top_mcap
        ]
    }
    return row, leader_entry


def _failed_row(board: dict, kind: str, label: str, name: str, now: datetime, message: str) -> dict:
    return {
        "date": now.strftime("%Y-%m-%d"),
        "type": kind,
        "category": label,
        "name": name,
        "code": board.get("code", ""),
        "constituents": None,
        "source": "待补采/接口失败",
        "valuation_method": "本轮未取得同花顺成分股或估值数据；不填充虚假值",
        "pe_dynamic_median": None,
        "pb_median": None,
        "profit_yoy_median_pct": None,
        "revenue_yoy_median_pct": None,
        "earnings_coverage": 0,
        "pe_coverage": 0,
        "pb_coverage": 0,
        "sector_revenue_100m": None,
        "sector_net_profit_100m": None,
        "revenue_financial_coverage": 0,
        "profit_financial_coverage": 0,
        "leader_stocks": [],
        "collection_status": "failed",
        "collection_error": message,
    }


def collect():
    now = datetime.now(TZ)
    target_report_date = latest_report_date(now)
    catalog = load_catalog()
    fin_cache = load_json(FIN_CACHE, {"stocks": {}})
    if "stocks" not in fin_cache or not isinstance(fin_cache.get("stocks"), dict):
        fin_cache = {"stocks": {}}
    rows: list[dict] = []
    errors: list[str] = []
    finance_errors: list[str] = []
    leaders_map: dict[str, dict] = {}

    # 第一阶段：并发抓取各板块同花顺成分股页面（全局限速由 ths_data 统一控制）。
    fetched_boards: dict[int, tuple[list[dict] | None, str | None]] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {}
        for idx, board in enumerate(catalog):
            kind = "industry" if board["category"] == "行业板块" else "concept"
            future = executor.submit(ths.fetch_board_constituents, kind, board["name"], board["code"])
            future_map[future] = idx
        done = 0
        for future in as_completed(future_map):
            idx = future_map[future]
            done += 1
            try:
                constituents = future.result()
                fetched_boards[idx] = (constituents, None)
            except ths.ThsCircuitOpenError:
                for pending in future_map:
                    pending.cancel()
                raise
            except Exception as exc:
                fetched_boards[idx] = (None, f"{type(exc).__name__}: {exc}")
            if done % 50 == 0 or done == len(catalog):
                print(f"[成分股] {done}/{len(catalog)} 个板块已抓取", flush=True)

    # 第一轮失败的板块再做一次串行重试（例如 cookie 过期、偶发超时）。
    retry_indices = [idx for idx, (_cons, err) in fetched_boards.items() if err is not None]
    if retry_indices:
        print(f"[成分股] 重试 {len(retry_indices)} 个失败板块", flush=True)
        for idx in retry_indices:
            board = catalog[idx]
            kind = "industry" if board["category"] == "行业板块" else "concept"
            try:
                fetched_boards[idx] = (ths.fetch_board_constituents(kind, board["name"], board["code"]), None)
                print(f"[成分股重试成功] {board['category']}/{board['name']}", flush=True)
            except ths.ThsCircuitOpenError:
                raise
            except Exception as exc:
                fetched_boards[idx] = (None, f"{type(exc).__name__}: {exc}")

    # 第二阶段：汇总全部成分股代码，并发刷新/读取同花顺 F10 财务快照。
    unique_codes: list[str] = []
    seen_codes: set[str] = set()
    for idx in range(len(catalog)):
        constituents, _err = fetched_boards.get(idx, (None, "板块未抓取"))
        if not constituents:
            continue
        for item in constituents:
            code = item["code"]
            if code not in seen_codes:
                seen_codes.add(code)
                unique_codes.append(code)

    snaps: dict[str, dict | None] = {}
    fetched_since_save = 0
    if unique_codes:
        def _ensure(code: str):
            before = fin_cache["stocks"].get(code, {}).get("updated_at")
            snap = get_financial_snapshot(code, target_report_date, fin_cache, now, finance_errors)
            after = fin_cache["stocks"].get(code, {}).get("updated_at")
            return code, snap, bool(after and after != before)

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_map = {executor.submit(_ensure, code): code for code in unique_codes}
            done = 0
            for future in as_completed(future_map):
                done += 1
                try:
                    code, snap, fetched = future.result()
                except ths.ThsCircuitOpenError:
                    for pending in future_map:
                        pending.cancel()
                    save_json(FIN_CACHE, fin_cache)
                    raise
                except Exception as exc:
                    code = future_map[future]
                    finance_errors.append(f"{code}: {type(exc).__name__}: {exc}")
                    snap = fin_cache["stocks"].get(code)
                    fetched = False
                snaps[code] = snap
                if fetched:
                    fetched_since_save += 1
                if fetched_since_save >= FIN_CACHE_SAVE_EVERY:
                    save_json(FIN_CACHE, fin_cache)
                    fetched_since_save = 0
                if done % 200 == 0 or done == len(unique_codes):
                    print(f"[财务] {done}/{len(unique_codes)} 只股票已检查", flush=True)

    save_json(FIN_CACHE, fin_cache)

    # 第三阶段：汇总各板块估值行与龙头股缓存。
    for idx, board in enumerate(catalog):
        kind = "industry" if board["category"] == "行业板块" else "concept"
        label = board["category"]
        name = board["name"]
        constituents, err = fetched_boards.get(idx, (None, "板块未抓取"))
        if err is not None or not constituents:
            message = err or "板块成分股为空"
            errors.append(f"{label}/{name}: {message}")
            rows.append(_failed_row(board, kind, label, name, now, message))
            continue
        reports_by_code = {item["code"]: snaps.get(item["code"]) for item in constituents}
        try:
            row, leader_entry = _build_row(board, constituents, reports_by_code)
            rows.append(row)
            leaders_map[f"{label}:{name}"] = leader_entry
            print(
                f"[估值] {idx + 1}/{len(catalog)} {label}/{name} "
                f"成分{len(constituents)} PE={row['pe_dynamic_median']} PB={row['pb_median']}",
                flush=True,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            errors.append(f"{label}/{name}: {message}")
            rows.append(_failed_row(board, kind, label, name, now, message))

    save_json(FIN_CACHE, fin_cache)
    return rows, errors, finance_errors, target_report_date, leaders_map

def compute_percentile(
    value: float | None,
    points: list[dict],
    metric: str,
    years: int,
    today: str,
) -> float | None:
    """按本工作流积累的同花顺日度快照计算历史分位。"""
    if value is None:
        return None
    cutoff = f"{int(today[:4]) - years:04d}-{today[5:]}"
    samples = []
    for point in points:
        date = str(point.get("date", ""))
        v = _safe_float(point.get(metric))
        if date >= cutoff and v is not None and v > 0:
            samples.append(v)
    if len(samples) < MIN_PERCENTILE_OBSERVATIONS:
        return None
    return round(100 * sum(x <= value for x in samples) / len(samples), 1)


def main():
    rows, errors, finance_errors, report_date, leaders_map = collect()
    if not rows:
        print(
            json.dumps(
                {
                    "status": "aborted_no_data",
                    "reason": "同花顺板块估值均未采集成功；保留仓库中上一份有效报告，不发布空表。",
                    "errors_count": len(errors),
                    "errors": errors[:20],
                },
                ensure_ascii=False,
            )
        )
        sys.exit(2)

    today = datetime.now(TZ).strftime("%Y-%m-%d")
    history = load_json(HISTORY, {})
    if not isinstance(history, dict):
        history = {}
    cutoff_10y = f"{int(today[:4]) - 10:04d}-{today[5:]}"

    for row in rows:
        key = f'{row["type"]}:{row["name"]}'
        points = history.setdefault(key, [])
        if row.get("collection_status") == "success":
            snapshot = {
                k: row.get(k)
                for k in (
                    "date",
                    "pe_dynamic_median",
                    "pb_median",
                    "profit_yoy_median_pct",
                    "revenue_yoy_median_pct",
                )
            }
            existing = next((p for p in points if p.get("date") == today), None)
            if existing is not None:
                existing.update(snapshot)
            else:
                points.append(snapshot)
        points[:] = [p for p in points if str(p.get("date", "")) >= cutoff_10y]
        # 本工作流每日积累的同花顺真实估值快照；样本不足时留空。
        row["pe_percentile_5y"] = compute_percentile(
            row["pe_dynamic_median"], points, "pe_dynamic_median", 5, today
        )
        row["pe_percentile_10y"] = compute_percentile(
            row["pe_dynamic_median"], points, "pe_dynamic_median", 10, today
        )
        row["pb_percentile_5y"] = compute_percentile(
            row["pb_median"], points, "pb_median", 5, today
        )
        row["pb_percentile_10y"] = compute_percentile(
            row["pb_median"], points, "pb_median", 10, today
        )
        p5 = row["pe_percentile_5y"] if row["pe_percentile_5y"] is not None else row["pb_percentile_5y"]
        profit = row["profit_yoy_median_pct"]
        if p5 is not None and p5 <= 20 and profit is not None and profit < 0:
            row["divergence"] = "低估值但盈利同比为负：警惕价值陷阱"
        elif p5 is not None and p5 >= 80 and profit is not None and profit < 0:
            row["divergence"] = "高估值且盈利同比为负：估值/盈利双重压力"
        elif p5 is not None and p5 <= 30 and profit is not None and profit > 0:
            row["divergence"] = "估值偏低且盈利增长：重点观察"
        elif p5 is not None and profit is not None:
            row["divergence"] = "估值与盈利信号暂未触发"
        else:
            row["divergence"] = "历史样本或盈利数据不足，暂不判断"

    save_json(HISTORY, history)
    save_json(
        BOARD_LEADERS_CACHE,
        {
            "meta": {
                "generated_at": datetime.now(TZ).isoformat(),
                "source": "同花顺",
                "selection": "同花顺行业/概念板块成分股按当前流通市值排序前5名；当前快照不代表历史时点成分。",
            },
            "boards": leaders_map,
        },
    )

    meta = {
        "generated_at": datetime.now(ZoneInfo("UTC")).isoformat(),
        "data_date": today,
        "earnings_report_period": report_date,
        "rows": len(rows),
        "errors_count": len(errors),
        "financial_errors_count": len(finance_errors),
        "universe": {
            "industry_discovered": sum(1 for x in rows if x.get("type") == "industry"),
            "concept_discovered": sum(1 for x in rows if x.get("type") == "concept"),
            "success": sum(1 for x in rows if x.get("collection_status") == "success"),
            "failed_or_pending": sum(1 for x in rows if x.get("collection_status") != "success"),
            "coverage_pct": round(
                100 * sum(1 for x in rows if x.get("collection_status") == "success") / len(rows), 1
            )
            if rows
            else 0,
        },
        "history_note": (
            "5年/10年分位基于本工作流每日留存的同花顺真实估值快照"
            "（data/valuation_history_ths.json）；有效样本不足20个时显示为空，不伪造历史。"
        ),
        "errors": errors[:80],
        "financial_errors": finance_errors[:80],
        "source_policy": "全部数据与板块名称均来自同花顺，不混用东方财富/腾讯/申万口径。",
        "source": (
            "同花顺：板块目录、板块成分股页面（现价/市盈率/流通市值）、F10主要指标接口（营收、净利润、同比、每股净资产）；"
            "PB=现价÷最新报告期每股净资产；分位来自本工作流积累的同花顺日度快照。"
        ),
    }
    (OUT / "valuation.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), "utf-8"
    )
    (OUT / "valuation.csv").write_text(pd.DataFrame(rows).to_csv(index=False), "utf-8-sig")
    build_html(meta, rows)
    print(json.dumps(meta, ensure_ascii=False))


def build_html(meta, rows):
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    esc = lambda s: str(s or "—").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    body = "".join(
        "<tr><td>" + esc(r["category"]) + "</td><td>" + esc(r["name"]) + "</td><td>" + esc(r["source"])
        + "</td><td>" + esc(r["valuation_method"]) + "</td><td>" + esc(r["pe_dynamic_median"])
        + "</td><td>" + esc(r["pe_percentile_5y"]) + "</td><td>" + esc(r["pe_percentile_10y"])
        + "</td><td>" + esc(r["pb_median"]) + "</td><td>" + esc(r["pb_percentile_5y"])
        + "</td><td>" + esc(r["pb_percentile_10y"]) + "</td><td>" + esc(r["profit_yoy_median_pct"])
        + "</td><td>" + esc(r["revenue_yoy_median_pct"]) + "</td><td>" + esc(r["divergence"])
        + "</td></tr>"
        for r in rows
    )
    html = (
        """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A股全行业估值监控（同花顺）</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#131e30;--line:#26354b;--muted:#9aabc1;--txt:#e8eef7;--green:#49c99a;--red:#ff7777}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:28px 20px}h1{font-size:28px;margin:0}p,.muted{color:var(--muted)}.wrap{overflow:auto;border:1px solid var(--line);border-radius:12px}table{border-collapse:collapse;width:100%;min-width:1200px;background:var(--panel)}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#1a2940}.warning{border-left:3px solid #e0a84f;padding:12px;background:#211e19;border-radius:6px;margin:14px 0}
</style></head><body><main><h1>A股全行业估值监控（同花顺数据源）</h1>
<div class="warning"><b>数据口径说明：</b>全部板块名称与数据来自同花顺；PE 为成分股页面“市盈率”列中位数，PB 由成分股现价÷同花顺最新报告期每股净资产计算后取中位数；分位来自本工作流每日留存的同花顺真实估值快照，样本不足时显示“—”。</div>
<div class="wrap"><table><thead><tr><th>分类</th><th>板块</th><th>数据来源</th><th>估值口径</th><th>动态PE中位数</th><th>PE 5年分位</th><th>PE 10年分位</th><th>PB中位数</th><th>PB 5年分位</th><th>PB 10年分位</th><th>净利润同比中位数%</th><th>营收同比中位数%</th><th>估值/盈利信号</th></tr></thead><tbody id="rows">"""
        + body
        + """</tbody></table></div>
<p class="muted">数据生成时间："""
        + esc(meta["generated_at"])
        + """ · 数据来源："""
        + esc(meta["source"])
        + """</p><p><a href="valuation.csv">下载CSV</a> · <a href="valuation.json">查看JSON</a></p></main></body></html>"""
    )
    # Dashboard HTML is maintained as a standalone frontend; collectors only refresh JSON/CSV data.
    if not (OUT / "index.html").exists():
        (OUT / "index.html").write_text(html, "utf-8")


if __name__ == "__main__":
    main()
