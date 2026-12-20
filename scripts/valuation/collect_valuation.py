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
import time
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
CONSTITUENTS_CACHE = ROOT / "data" / "ths_board_constituents.json"
OFFICIAL_CACHE = ROOT / "data" / "ths_iwencai_valuation_cache.json"
OUT = ROOT / "site" / "valuation"
DETAIL_DIR = OUT / "boards"
INDEX_DIR = OUT / "board_index"
SERIES_DIR = OUT / "board_valuation"
STOCKS_FILE = OUT / "stocks.json"
OUT.mkdir(parents=True, exist_ok=True)
HISTORY.parent.mkdir(parents=True, exist_ok=True)
FIN_SCHEMA_VERSION = 2
warnings.filterwarnings("ignore")

TZ = ZoneInfo("Asia/Shanghai")
MIN_PERCENTILE_OBSERVATIONS = 20
FIN_CACHE_SAVE_EVERY = 200
MAX_WORKERS = max(1, int(os.environ.get("THS_MAX_WORKERS", "8")))
QUOTE_WORKERS = max(1, int(os.environ.get("THS_QUOTE_WORKERS", "4")))
BOARD_CACHE_TTL_DAYS = int(os.environ.get("THS_BOARD_CACHE_TTL_DAYS", "14"))
INDUSTRY_REFRESH_LIMIT = max(0, int(os.environ.get("THS_INDUSTRY_REFRESH_LIMIT", "45")))
CONCEPT_REFRESH_LIMIT = max(0, int(os.environ.get("THS_CONCEPT_REFRESH_LIMIT", "400")))
BATCH_WAIT_SECONDS = max(1, int(os.environ.get("THS_BATCH_WAIT_SECONDS", "300")))
MAX_WAIT_SECONDS = max(0, int(os.environ.get("THS_MAX_WAIT_SECONDS", "14400")))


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
    # 旧缓存（归母净利润口径）升级到扣非净利润口径时统一刷新一次
    if int(entry.get("schema_version") or 0) < FIN_SCHEMA_VERSION:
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
            "schema_version": FIN_SCHEMA_VERSION,
            "report_date": chosen.get("date"),
            "report_name": chosen.get("report_name"),
            "revenue": chosen.get("revenue"),
            "revenue_yoy_pct": chosen.get("revenue_yoy_pct"),
            # 净利润与同比统一为扣非净利润口径
            "net_profit": chosen.get("net_profit"),
            "net_profit_yoy_pct": chosen.get("net_profit_yoy_pct"),
            "deducted_net_profit": chosen.get("deducted_net_profit"),
            "deducted_net_profit_yoy_pct": chosen.get("deducted_net_profit_yoy_pct"),
            "parent_net_profit": chosen.get("parent_net_profit"),
            "parent_net_profit_yoy_pct": chosen.get("parent_net_profit_yoy_pct"),
            "bvps": chosen.get("bvps"),
            "gross_margin_pct": chosen.get("gross_margin_pct"),
            "net_margin_pct": chosen.get("net_margin_pct"),
            "basic_eps": chosen.get("basic_eps"),
            "history": ths.build_leader_points(reports, max_periods=12),
            "source": "同花顺F10主要指标（扣非净利润口径）",
            "updated_at": now.isoformat(),
        }
        stocks[code] = entry
        return entry
    except (ths.ThsCircuitOpenError, ths.ThsCaptchaError):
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


def _board_kind(board: dict) -> str:
    return "industry" if board["category"] == "行业板块" else "concept"


def _board_key(board: dict) -> str:
    return f'{board["category"]}:{board["name"]}'


def _normalize_constituents(raw) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip().zfill(6)
        if not code or code == "000000" or code in seen:
            continue
        seen.add(code)
        out.append({"code": code, "name": str(item.get("name") or code)})
    return out


def _valid_cache_entry(entry: dict | None, board: dict) -> bool:
    return bool(
        isinstance(entry, dict)
        and str(entry.get("code") or "") == str(board.get("code") or "")
        and entry.get("constituents")
    )


def _select_refresh_boards(catalog: list[dict], cache: dict, now: datetime) -> tuple[list[dict], list[dict]]:
    industry: list[tuple] = []
    concept: list[tuple] = []
    boards_cache = cache.setdefault("boards", {})
    for idx, board in enumerate(catalog):
        entry = boards_cache.get(_board_key(board))
        if _valid_cache_entry(entry, board):
            updated = _parse_iso(entry.get("updated_at"))
            if updated is not None and (now - updated) <= timedelta(days=BOARD_CACHE_TTL_DAYS):
                continue
            priority = 1
            ts = updated.timestamp() if updated else 0.0
        else:
            priority = 0
            ts = 0.0
        item = (priority, ts, idx, board)
        if board["category"] == "行业板块":
            industry.append(item)
        else:
            concept.append(item)
    industry.sort(key=lambda x: (x[0], x[1], x[2]))
    concept.sort(key=lambda x: (x[0], x[1], x[2]))
    return (
        [x[3] for x in industry[:INDUSTRY_REFRESH_LIMIT]],
        [x[3] for x in concept[:CONCEPT_REFRESH_LIMIT]],
    )


def _refresh_constituents(
    boards: list[dict],
    label: str,
    cache: dict,
    now: datetime,
    errors: list[str],
) -> tuple[int, bool]:
    """有限刷新指定板块的同花顺成分股名单；遇到访问验证立即停止，不重试不绕过。

    返回 ``(成功刷新数量, 是否遇到同花顺访问验证)``。
    """
    if not boards:
        return 0, False
    boards_cache = cache.setdefault("boards", {})
    refreshed = 0
    captcha_hit = False

    def _fetch(board: dict):
        return board, ths.fetch_board_constituents(_board_kind(board), board["name"], board["code"])

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {executor.submit(_fetch, board): board for board in boards}
        done = 0
        for future in as_completed(future_map):
            board = future_map[future]
            full_name = f'{board["category"]}/{board["name"]}'
            done += 1
            try:
                board, rows = future.result()
                key = _board_key(board)
                boards_cache[key] = {
                    "category": board["category"],
                    "name": board["name"],
                    "code": board["code"],
                    "updated_at": now.isoformat(),
                    "constituents": _normalize_constituents(rows),
                }
                refreshed += 1
                print(
                    f"[成分股刷新] {label} {done}/{len(boards)} {full_name} 成分{len(rows)}",
                    flush=True,
                )
            except ths.ThsCaptchaError as exc:
                captcha_hit = True
                errors.append(f"{full_name}: 同花顺访问验证，已停止刷新: {exc}")
                print(
                    f"[同花顺访问验证] {full_name}: {exc}；立即停止本轮{label}详情页刷新，不重试、不绕过",
                    flush=True,
                )
                for pending in future_map:
                    pending.cancel()
                break
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                errors.append(f"{full_name}: {message}")
                print(f"[成分股刷新失败] {full_name}: {message}", flush=True)
            if done % 20 == 0:
                save_json(CONSTITUENTS_CACHE, cache)
    save_json(CONSTITUENTS_CACHE, cache)
    return refreshed, captcha_hit


def _build_row(
    board: dict,
    constituents: list[dict],
    quotes: dict[str, dict],
    reports_by_code: dict[str, dict | None],
    constituents_updated_at: str | None,
) -> tuple[dict, dict]:
    """由成分股名单、同花顺实时行情与财务快照生成板块估值行。"""
    kind = _board_kind(board)
    label = board["category"]
    now_date = datetime.now(TZ).strftime("%Y-%m-%d")

    pe_vals: list[float] = []
    pb_vals: list[float] = []
    profit_vals: list[float] = []
    revenue_vals: list[float] = []
    financials: list[dict] = []

    for item in constituents:
        code = item["code"]
        quote = quotes.get(code) or {}
        pe = _safe_float(quote.get("pe_dynamic"))
        pb = _safe_float(quote.get("pb"))
        if pe is not None and pe > 0:
            pe_vals.append(pe)
        if pb is not None and pb > 0:
            pb_vals.append(pb)
        snap = reports_by_code.get(code)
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
        "constituents_updated_at": constituents_updated_at,
        "source": "同花顺",
        "valuation_method": (
            "同花顺板块成分股名单（板块详情页缓存）；同花顺实时行情接口取现价、涨跌幅、动态市盈率、市净率、流通市值；"
            "PE、PB 取成分股中位数；净利润及同比为扣非净利润口径"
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
        (
            item
            for item in constituents
            if _safe_float((quotes.get(item["code"]) or {}).get("float_market_cap"))
            and float((quotes.get(item["code"]) or {})["float_market_cap"]) > 0
        ),
        key=lambda item: float(quotes[item["code"]]["float_market_cap"]),
        reverse=True,
    )[:5]
    leader_entry = {
        "leaders": [
            {
                "code": item["code"],
                "name": item.get("name") or item["code"],
                "float_market_cap_100m": round(float(quotes[item["code"]]["float_market_cap"]) / 1e8, 2),
                "selection_basis": "同花顺板块成分股当前流通市值前5名",
            }
            for item in top_mcap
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
    errors: list[str] = []
    finance_errors: list[str] = []
    quote_errors: list[str] = []

    # 第一阶段：按缓存与刷新配额，有限刷新同花顺板块成分股名单（避免触发访问验证）。
    # 若仍有板块缺少有效成分股名单，等待一段时间后继续补采，全部拿到后才进入下一步；
    # 达到最大等待时间仍未补全则失败退出（保存缓存进度），绝不发布残缺数据。
    cache = load_json(CONSTITUENTS_CACHE, {"boards": {}})
    if not isinstance(cache, dict) or not isinstance(cache.get("boards"), dict):
        cache = {"boards": {}}
    refreshed_boards = 0
    waited_seconds = 0
    batch_number = 0
    wait_round = 0
    while True:
        batch_now = datetime.now(TZ)
        industry_todo, concept_todo = _select_refresh_boards(catalog, cache, batch_now)
        batch_refreshed = 0
        captcha_hit = False
        if industry_todo or concept_todo:
            batch_number += 1
            print(
                f"[成分股缓存] 第 {batch_number} 批待刷新：行业 {len(industry_todo)} 个"
                f"（每日上限 {INDUSTRY_REFRESH_LIMIT}），概念 {len(concept_todo)} 个（每日上限 {CONCEPT_REFRESH_LIMIT}）",
                flush=True,
            )
        if industry_todo:
            got, hit = _refresh_constituents(industry_todo, "行业板块", cache, batch_now, errors)
            batch_refreshed += got
            captcha_hit = captcha_hit or hit
        if concept_todo:
            got, hit = _refresh_constituents(concept_todo, "概念板块", cache, batch_now, errors)
            batch_refreshed += got
            captcha_hit = captcha_hit or hit
        refreshed_boards += batch_refreshed

        missing_boards = []
        for board in catalog:
            entry = cache.get("boards", {}).get(_board_key(board))
            if not _valid_cache_entry(entry, board) or not _normalize_constituents(entry.get("constituents")):
                missing_boards.append(board)
        if not missing_boards:
            break
        if waited_seconds >= MAX_WAIT_SECONDS:
            save_json(CONSTITUENTS_CACHE, cache)
            raise RuntimeError(
                f"仍有 {len(missing_boards)} 个板块未取得同花顺成分股名单"
                f"（已等待 {waited_seconds}s，达到 THS_MAX_WAIT_SECONDS={MAX_WAIT_SECONDS}）；"
                "已保存缓存进度，下一轮运行会继续补采，本轮不发布残缺数据。"
            )
        if not captcha_hit and batch_refreshed > 0:
            # 本批正常推进：无需等待，直接继续下一批（只在触发访问验证或完全无进展时退避等待）
            save_json(CONSTITUENTS_CACHE, cache)
            continue
        wait_round += 1
        factor = 2 ** min(max(wait_round - 1, 0), 3)
        wait_this = min(BATCH_WAIT_SECONDS * max(1, factor), 1800)
        wait_this = min(wait_this, MAX_WAIT_SECONDS - waited_seconds)
        names = "、".join(b["name"] for b in missing_boards[:8])
        more = " 等" if len(missing_boards) > 8 else ""
        print(
            f"[等待重试] 仍有 {len(missing_boards)} 个板块缺少成分股名单（{names}{more}）；"
            f"等待 {wait_this}s 后继续，累计等待 {waited_seconds + wait_this}s",
            flush=True,
        )
        save_json(CONSTITUENTS_CACHE, cache)
        time.sleep(wait_this)
        waited_seconds += wait_this

    usable: dict[int, dict] = {}
    missing_indices: list[int] = []
    for idx, board in enumerate(catalog):
        entry = cache.get("boards", {}).get(_board_key(board))
        if _valid_cache_entry(entry, board):
            entry["constituents"] = _normalize_constituents(entry.get("constituents"))
            usable[idx] = entry
        else:
            missing_indices.append(idx)

    cache["meta"] = {
        "generated_at": datetime.now(TZ).isoformat(),
        "source": "同花顺",
        "boards_count": len(usable),
        "note": (
            "板块成分股名单缓存；按 TTL 轮换刷新，单轮行业板块刷新上限 "
            f"{INDUSTRY_REFRESH_LIMIT}，遇到同花顺访问验证立即停止并等待后重试，不绕过验证。"
        ),
    }
    save_json(CONSTITUENTS_CACHE, cache)

    # 第二阶段：用同花顺实时行情接口刷新所有成分股的价格/PE/PB/流通市值。
    all_codes: list[str] = []
    seen_codes: set[str] = set()
    for idx in range(len(catalog)):
        entry = usable.get(idx)
        if not entry:
            continue
        for item in entry["constituents"]:
            code = item["code"]
            if code not in seen_codes:
                seen_codes.add(code)
                all_codes.append(code)

    quotes: dict[str, dict] = {}
    if all_codes:
        def _fetch_quote(code: str):
            return code, ths.fetch_quote(code)

        captcha_exc: Exception | None = None
        with ThreadPoolExecutor(max_workers=QUOTE_WORKERS) as executor:
            future_map = {executor.submit(_fetch_quote, code): code for code in all_codes}
            done = 0
            for future in as_completed(future_map):
                done += 1
                code = future_map[future]
                try:
                    code, quote = future.result()
                    quotes[code] = quote
                except ths.ThsCaptchaError as exc:
                    captcha_exc = exc
                    for pending in future_map:
                        pending.cancel()
                    break
                except Exception as exc:
                    quote_errors.append(f"{code}: {type(exc).__name__}: {exc}")
                if done % 200 == 0 or done == len(all_codes):
                    print(f"[行情] {done}/{len(all_codes)} 只股票已获取", flush=True)
        if captcha_exc is not None:
            print(f"[同花顺行情访问验证] {captcha_exc}；中止本轮，保留上一份有效报告", flush=True)
            raise captcha_exc

    # 第三阶段：并发刷新/读取同花顺 F10 财务快照（带缓存）。
    fin_cache = load_json(FIN_CACHE, {"stocks": {}})
    if "stocks" not in fin_cache or not isinstance(fin_cache.get("stocks"), dict):
        fin_cache = {"stocks": {}}
    snaps: dict[str, dict | None] = {}
    fetched_since_save = 0
    if all_codes:
        def _ensure(code: str):
            before = fin_cache["stocks"].get(code, {}).get("updated_at")
            snap = get_financial_snapshot(code, target_report_date, fin_cache, now, finance_errors)
            after = fin_cache["stocks"].get(code, {}).get("updated_at")
            return code, snap, bool(after and after != before)

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_map = {executor.submit(_ensure, code): code for code in all_codes}
            done = 0
            for future in as_completed(future_map):
                done += 1
                code = future_map[future]
                try:
                    code, snap, fetched = future.result()
                except (ths.ThsCircuitOpenError, ths.ThsCaptchaError):
                    for pending in future_map:
                        pending.cancel()
                    save_json(FIN_CACHE, fin_cache)
                    raise
                except Exception as exc:
                    finance_errors.append(f"{code}: {type(exc).__name__}: {exc}")
                    snap = fin_cache["stocks"].get(code)
                    fetched = False
                snaps[code] = snap
                if fetched:
                    fetched_since_save += 1
                if fetched_since_save >= FIN_CACHE_SAVE_EVERY:
                    save_json(FIN_CACHE, fin_cache)
                    fetched_since_save = 0
                if done % 200 == 0 or done == len(all_codes):
                    print(f"[财务] {done}/{len(all_codes)} 只股票已检查", flush=True)
    save_json(FIN_CACHE, fin_cache)

    # 第四阶段：汇总各板块估值行与龙头股缓存。
    rows: list[dict] = []
    leaders_map: dict[str, dict] = {}
    for idx, board in enumerate(catalog):
        kind = _board_kind(board)
        label = board["category"]
        name = board["name"]
        entry = usable.get(idx)
        if entry is None:
            message = "同花顺板块成分股名单缓存缺失（受同花顺访问验证与刷新配额限制，后续运行自动补采）"
            errors.append(f"{label}/{name}: {message}")
            rows.append(_failed_row(board, kind, label, name, now, message))
            continue
        constituents = entry["constituents"]
        reports_by_code = {item["code"]: snaps.get(item["code"]) for item in constituents}
        try:
            row, leader_entry = _build_row(
                board, constituents, quotes, reports_by_code, entry.get("updated_at")
            )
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

    stats = {
        "refreshed_boards": refreshed_boards,
        "waited_seconds": waited_seconds,
        "missing_boards": len(missing_indices),
        "quotes_total": len(all_codes),
        "quotes_ok": len(quotes),
        "quote_errors_count": len(quote_errors),
    }
    context = {
        "usable": usable,
        "snaps": snaps,
        "quotes": quotes,
    }
    return rows, errors, finance_errors, quote_errors, target_report_date, leaders_map, stats, context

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
    return round(100 * sum(x < value for x in samples) / len(samples), 1)


def _official_payload_for(board: dict, entry: dict | None) -> dict | None:
    """合并官方问财分位与历史序列推导分位，生成板块详情里的估值分位面板数据。"""
    if not isinstance(entry, dict):
        return None
    official = dict(entry.get("official_valuation") or {})
    derived = dict(entry.get("derived_valuation") or {})
    if not official and not derived:
        return None
    payload: dict = {}
    if official:
        payload.update(official)
    payload.setdefault("index_code", f'{board["code"]}.TI')
    payload.setdefault("index_name", board["name"])
    pct_keys = (
        "pe_percentile_3y_pct", "pe_percentile_5y_pct", "pe_percentile_10y_pct",
        "pb_percentile_3y_pct", "pb_percentile_5y_pct", "pb_percentile_10y_pct",
    )
    if derived:
        for key in ("date", "pe_ttm", "pb", *pct_keys):
            if payload.get(key) is None and derived.get(key) is not None:
                payload[key] = derived[key]
        if official:
            payload["derived_source"] = derived.get("source")
            base_note = official.get("note") or "同花顺问财官方指数口径分位。"
            payload["note"] = (
                base_note
                + "；部分窗口由同花顺问财历史每日估值序列按官方“严格小于当前值样本占比”口径补算。"
            )
        else:
            payload["source"] = derived.get("source")
            payload["note"] = (
                "基于同花顺问财历史每日 PE/PB 序列，按同花顺官方“严格小于当前值样本占比”"
                "口径计算近3/5/10年分位。"
            )
    has_value = any(
        payload.get(k) is not None
        for k in (*pct_keys, "pe_percentile_default_pct", "pb_percentile_default_pct", "pe_ttm", "pb")
    )
    return payload if has_value else None


def _apply_official_to_row(row: dict, official: dict | None) -> None:
    if not official:
        return
    mapping = (
        ("pe_percentile_5y", "pe_percentile_5y_pct"),
        ("pe_percentile_10y", "pe_percentile_10y_pct"),
        ("pb_percentile_5y", "pb_percentile_5y_pct"),
        ("pb_percentile_10y", "pb_percentile_10y_pct"),
    )
    for row_key, official_key in mapping:
        value = official.get(official_key)
        if value is not None:
            row[row_key] = value
    row["pe_percentile_3y"] = official.get("pe_percentile_3y_pct")
    row["pb_percentile_3y"] = official.get("pb_percentile_3y_pct")
    row["pe_percentile_default"] = official.get("pe_percentile_default_pct")
    row["pb_percentile_default"] = official.get("pb_percentile_default_pct")
    row["percentile_source"] = official.get("source") or "同花顺问财"


def _refresh_divergence(row: dict) -> None:
    p5 = row.get("pe_percentile_5y")
    if p5 is None:
        p5 = row.get("pe_percentile_default")
    if p5 is None and row.get("pb_percentile_5y") is not None:
        p5 = row["pb_percentile_5y"]
    profit = row.get("profit_yoy_median_pct")
    if p5 is None or profit is None:
        row["divergence"] = "历史样本或盈利数据不足，暂不判断"
    elif p5 <= 20 and profit < 0:
        row["divergence"] = "低估值但盈利同比为负：警惕价值陷阱"
    elif p5 >= 80 and profit < 0:
        row["divergence"] = "高估值且盈利同比为负：估值/盈利双重压力"
    elif p5 <= 30 and profit > 0:
        row["divergence"] = "估值偏低且盈利增长：重点观察"
    else:
        row["divergence"] = "估值与盈利信号暂未触发"


def _build_stock_details(context: dict) -> dict[str, dict]:
    """汇总全部板块涉及的去重成分股行情与财务明细（供个股表共享，避免重复存储）。"""
    stocks: dict[str, dict] = {}
    usable = context.get("usable") or {}
    snaps = context.get("snaps") or {}
    quotes = context.get("quotes") or {}
    for entry in usable.values():
        for item in entry.get("constituents", []):
            code = str(item.get("code") or "").zfill(6)
            if not code or code in stocks:
                continue
            q = quotes.get(code) or {}
            snap = snaps.get(code) or {}
            stocks[code] = {
                "code": code,
                "name": q.get("name") or item.get("name") or code,
                "price": q.get("price"),
                "change_pct": q.get("change_pct"),
                "pe_dynamic": q.get("pe_dynamic"),
                "pb": q.get("pb"),
                "float_market_cap_100m": round(q["float_market_cap"] / 1e8, 2)
                if q.get("float_market_cap") is not None
                else None,
                "total_market_cap_100m": round(q["total_market_cap"] / 1e8, 2)
                if q.get("total_market_cap") is not None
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
                "deducted_net_profit_100m": round(snap["deducted_net_profit"] / 1e8, 2)
                if snap.get("deducted_net_profit") is not None
                else None,
                "deducted_net_profit_yoy_pct": snap.get("deducted_net_profit_yoy_pct"),
                "parent_net_profit_100m": round(snap["parent_net_profit"] / 1e8, 2)
                if snap.get("parent_net_profit") is not None
                else None,
                "parent_net_profit_yoy_pct": snap.get("parent_net_profit_yoy_pct"),
                "bvps": snap.get("bvps"),
                "basic_eps": snap.get("basic_eps"),
                "gross_margin_pct": snap.get("gross_margin_pct"),
                "net_margin_pct": snap.get("net_margin_pct"),
            }
    return stocks


def _dump_stocks_file(stocks: dict[str, dict], now: datetime) -> None:
    """写出共享个股明细文件（每只股票一行，便于 Git 增量）。"""
    lines = ["{", f'"meta": {json.dumps({"generated_at": now.isoformat(), "source": "同花顺", "count": len(stocks), "note": "全部板块成分股去重后的同花顺实时行情与 F10 财务指标（扣非净利润口径）。"}, ensure_ascii=False)},']
    lines.append('"stocks": {')
    codes = sorted(stocks)
    for idx, code in enumerate(codes):
        comma = "," if idx < len(codes) - 1 else ""
        lines.append(f'"{code}": {json.dumps(stocks[code], ensure_ascii=False, separators=(",", ":"))}{comma}')
    lines.append("}")
    lines.append("}")
    tmp = STOCKS_FILE.with_suffix(".json.tmp")
    tmp.write_text("\n".join(lines) + "\n", "utf-8")
    tmp.replace(STOCKS_FILE)


def _write_board_details(
    catalog: list[dict],
    rows: list[dict],
    context: dict,
    leaders_map: dict,
    official_cache: dict,
    history: dict,
    report_date: str,
    now: datetime,
    previous_securities: dict,
) -> tuple[int, dict[str, dict]]:
    """为每个同花顺行业/概念板块输出与证券板块同结构的详情 JSON。"""
    DETAIL_DIR.mkdir(parents=True, exist_ok=True)
    row_by_key = {f'{r.get("category")}:{r.get("name")}': r for r in rows}
    official_boards = official_cache.get("boards", {}) if isinstance(official_cache, dict) else {}
    usable = context.get("usable") or {}
    today = now.strftime("%Y-%m-%d")
    written = 0
    written_payloads: dict[str, dict] = {}
    for idx, board in enumerate(catalog):
        key = f'{board["category"]}:{board["name"]}'
        row = row_by_key.get(key)
        if not row:
            continue
        code = str(board["code"])
        entry = usable.get(idx) or {}
        constituents = entry.get("constituents") or []
        constituent_codes = [str(item["code"]).zfill(6) for item in constituents if item.get("code")]
        cache_entry = official_boards.get(code) if isinstance(official_boards, dict) else None
        official_payload = _official_payload_for(board, cache_entry)
        local_points = history.get(f'{row["type"]}:{row["name"]}', [])
        series_cache = cache_entry if isinstance(cache_entry, dict) else {}
        has_series = (SERIES_DIR / f"{code}.json").exists()
        leaders_entry = leaders_map.get(key, {})
        detail = {
            "meta": {
                "board": board["name"],
                "code": code,
                "category": board["category"],
                "data_date": today,
                "generated_at": now.isoformat(),
                "source": "同花顺",
                "source_policy": "全部数据与板块名称来自同花顺",
                "earnings_report_period": report_date,
                "constituents_updated_at": entry.get("updated_at"),
                "net_profit_basis": "扣非净利润（扣除非经常性损益后的归母净利润）",
                "gross_margin_note": "同花顺F10销售毛利率；金融企业财报无营业成本，未披露时为—",
                "pe_history_observations": len(local_points),
                "pe_history_first_date": local_points[0]["date"] if local_points else None,
                "pe_history_last_date": local_points[-1]["date"] if local_points else None,
                "min_percentile_observations": MIN_PERCENTILE_OBSERVATIONS,
                "valuation_history_points": series_cache.get("series_points") or 0,
                "valuation_history_start": series_cache.get("series_start"),
                "valuation_history_end": series_cache.get("series_end"),
                "index_history_file": f"board_index/{code}.json",
                "valuation_history_file": f"board_valuation/{code}.json" if has_series else None,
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
                    "pe_percentile_3y",
                    "pe_percentile_5y",
                    "pe_percentile_10y",
                    "pb_percentile_3y",
                    "pb_percentile_5y",
                    "pb_percentile_10y",
                    "pe_percentile_default",
                    "pb_percentile_default",
                    "percentile_source",
                    "valuation_method",
                    "source",
                    "divergence",
                    "collection_error",
                )
            },
            "leaders_by_financial": row.get("leader_stocks", []),
            "leaders_by_float_market_cap": leaders_entry.get("leaders", []),
            "constituents": constituent_codes,
            "ths_official_valuation": official_payload,
            "reference_valuation": previous_securities.get("reference_valuation") if code == "881157" else None,
        }
        path = DETAIL_DIR / f"{code}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(detail, ensure_ascii=False, separators=(",", ":")), "utf-8")
        tmp.replace(path)
        written += 1
        written_payloads[code] = detail
    return written, written_payloads


def _write_securities_compat(
    detail: dict | None,
    stocks: dict[str, dict],
    now: datetime,
) -> None:
    """保持旧版 securities_board.json 结构可用（由新详情+共享个股表展开）。"""
    if not detail:
        return
    meta = detail.get("meta", {})
    code = str(meta.get("code") or "881157")
    expanded = []
    for code_item in detail.get("constituents", []):
        stock = stocks.get(code_item)
        if not stock:
            continue
        expanded.append(
            {
                "code": code_item,
                "name": stock.get("name"),
                "price": stock.get("price"),
                "change_pct": stock.get("change_pct"),
                "pe_dynamic": stock.get("pe_dynamic"),
                "pb": stock.get("pb"),
                "float_market_cap_100m": stock.get("float_market_cap_100m"),
                "report_date": stock.get("report_date"),
                "report_name": stock.get("report_name"),
                "revenue_100m": stock.get("revenue_100m"),
                "revenue_yoy_pct": stock.get("revenue_yoy_pct"),
                "net_profit_100m": stock.get("net_profit_100m"),
                "net_profit_yoy_pct": stock.get("net_profit_yoy_pct"),
                "parent_net_profit_100m": stock.get("parent_net_profit_100m"),
                "parent_net_profit_yoy_pct": stock.get("parent_net_profit_yoy_pct"),
                "deducted_net_profit": stock.get("deducted_net_profit_100m"),
                "deducted_net_profit_100m": stock.get("deducted_net_profit_100m"),
                "bvps": stock.get("bvps"),
                "gross_margin_pct": stock.get("gross_margin_pct"),
                "net_margin_pct": stock.get("net_margin_pct"),
            }
        )
    expanded.sort(
        key=lambda x: (x.get("float_market_cap_100m") is not None, x.get("float_market_cap_100m") or 0),
        reverse=True,
    )
    index_points: list[dict] = []
    index_path = INDEX_DIR / f"{code}.json"
    if index_path.exists():
        try:
            payload = json.loads(index_path.read_text("utf-8"))
            for item in payload.get("points") or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    date, close = item[0], item[1]
                    index_points.append(
                        {
                            "date": date,
                            "name": meta.get("board"),
                            "index_code": code,
                            "index_close": close,
                            "pe_ttm": None,
                            "pb": None,
                            "level": meta.get("category"),
                            "frequency": "daily",
                            "source": "同花顺",
                        }
                    )
        except Exception:
            pass
    compat = {
        "meta": meta,
        "summary": detail.get("summary", {}),
        "leaders_by_financial": detail.get("leaders_by_financial", []),
        "leaders_by_float_market_cap": detail.get("leaders_by_float_market_cap", []),
        "index_history": index_points[-90:],
        "ths_official_valuation": detail.get("ths_official_valuation"),
        "reference_valuation": detail.get("reference_valuation"),
        "constituents": expanded,
    }
    for path in (OUT / "securities_board.json", ROOT / "data" / "securities_board.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(compat, ensure_ascii=False, indent=2), "utf-8")


def main():
    rows, errors, finance_errors, quote_errors, report_date, leaders_map, stats, context = collect()
    if not rows or not any(r.get("collection_status") == "success" for r in rows):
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

    now = datetime.now(TZ)
    today = now.strftime("%Y-%m-%d")
    history = load_json(HISTORY, {})
    if not isinstance(history, dict):
        history = {}
    cutoff_10y = f"{int(today[:4]) - 10:04d}-{today[5:]}"
    official_cache = load_json(OFFICIAL_CACHE, {"boards": {}})
    if not isinstance(official_cache, dict) or not isinstance(official_cache.get("boards"), dict):
        official_cache = {"boards": {}}
    official_boards = official_cache["boards"]
    catalog = load_catalog()
    catalog_by_key = {f'{b["category"]}:{b["name"]}': b for b in catalog}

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
        # 优先使用同花顺问财官方分位/历史序列推导分位
        board = catalog_by_key.get(f'{row.get("category")}:{row.get("name")}')
        code = str(row.get("code") or (board or {}).get("code") or "")
        cache_entry = official_boards.get(code) if code else None
        official_payload = _official_payload_for(board or {"code": code, "name": row.get("name")}, cache_entry)
        _apply_official_to_row(row, official_payload)
        _refresh_divergence(row)
        row["_official_payload"] = official_payload  # 仅内存使用，写出前移除

    # 先构建详情数据（需使用 row 中的 official payload），再移除内部字段
    previous_securities = load_json(OUT / "securities_board.json", {})
    stocks = _build_stock_details(context)
    detail_count, detail_payloads = _write_board_details(
        catalog, rows, context, leaders_map, official_cache, history, report_date, now,
        previous_securities if isinstance(previous_securities, dict) else {},
    )
    for row in rows:
        row.pop("_official_payload", None)
    _dump_stocks_file(stocks, now)
    _write_securities_compat(detail_payloads.get("881157"), stocks, now)
    print(f"[估值] 已写出 {detail_count} 个板块详情与 {len(stocks)} 只去重成分股明细", flush=True)

    save_json(HISTORY, history)
    # 发布同花顺每日估值快照给前端图表使用（PE/PB/分位随每日运行逐步积累）。
    published_history = {
        "meta": {
            "generated_at": datetime.now(ZoneInfo("UTC")).isoformat(),
            "source": "同花顺",
            "note": "本工作流每日留存的同花顺板块估值快照；10年每日估值序列见 board_valuation/<code>.json。",
        },
        "boards": {},
    }
    type_labels = {"industry": "行业板块", "concept": "概念板块"}
    for hist_key, points in history.items():
        if ":" not in hist_key:
            continue
        hist_type, hist_name = hist_key.split(":", 1)
        category = type_labels.get(hist_type, hist_type)
        clean_points = []
        for point in points:
            pe = point.get("pe_dynamic_median")
            pb = point.get("pb_median")
            if pe is None and pb is None:
                continue
            clean_points.append(
                {
                    "date": point.get("date"),
                    "pe_ttm": pe,
                    "pb": pb,
                    "profit_yoy_median_pct": point.get("profit_yoy_median_pct"),
                    "revenue_yoy_median_pct": point.get("revenue_yoy_median_pct"),
                }
            )
        if clean_points:
            published_history["boards"][f"{category}:{hist_name}"] = clean_points
    (OUT / "valuation_history.json").write_text(
        json.dumps(published_history, ensure_ascii=False), "utf-8"
    )
    save_json(
        BOARD_LEADERS_CACHE,
        {
            "meta": {
                "generated_at": now.isoformat(),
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
        "quote_errors_count": len(quote_errors),
        "collection_stats": stats,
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
        "detail_files": detail_count,
        "index_boards_count": len(list(INDEX_DIR.glob("*.json"))),
        "valuation_history_boards": len([p for p in SERIES_DIR.glob("*.json") if p.stat().st_size > 200]) if SERIES_DIR.exists() else 0,
        "stocks_count": len(stocks),
        "official_cache": official_cache.get("meta", {}),
        "history_note": (
            "分位优先使用同花顺问财官方指数分位；缺失时使用同花顺问财近10年每日估值序列按官方"
            "“严格小于当前值样本占比”口径计算；再缺失时使用本工作流每日留存快照（样本不足20个时留空）。"
        ),
        "errors": errors[:80],
        "financial_errors": finance_errors[:80],
        "quote_errors": quote_errors[:80],
        "source_policy": "全部数据与板块名称均来自同花顺，不混用东方财富/腾讯/申万口径。",
        "source": (
            "同花顺：板块目录、板块成分股名单（板块详情页缓存，按配额轮换刷新）、实时行情接口（现价/涨跌幅/动态PE/PB/流通市值）、"
            "F10主要指标接口（营收、扣非净利润及同比、毛利率、销售净利率、每股净资产）；"
            "估值分位与历史序列来自同花顺问财 OpenAPI，或由本工作流每日快照积累。"
        ),
    }
    (OUT / "valuation.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), "utf-8"
    )
    (OUT / "valuation.csv").write_text(pd.DataFrame(rows).to_csv(index=False), "utf-8-sig")
    build_html(meta, rows)
    print(json.dumps({k: meta[k] for k in ("data_date", "rows", "detail_files", "stocks_count", "universe")}, ensure_ascii=False))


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
<div class="warning"><b>数据口径说明：</b>全部板块名称与数据来自同花顺；板块成分股名单来自同花顺板块详情页缓存，每日通过同花顺实时行情接口刷新成分股现价、动态PE、PB与流通市值，PE/PB取成分股中位数；分位来自本工作流每日留存的同花顺真实估值快照，样本不足时显示“—”。</div>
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
