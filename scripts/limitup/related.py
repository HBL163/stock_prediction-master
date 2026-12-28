#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""强相关板块与同板块未涨停观察池（规则筛选，纯函数便于测试）。

数据来源：
- 涨停股及其原因标签：同花顺涨停池（由 limit_up.py 解析）；
- 板块目录、成分股、估值与指数：仓库内同花顺估值快照
  （site/valuation/board_universe.json、data/ths_board_constituents.json、
  site/valuation/valuation.json、site/valuation/board_index/）；
- 板块内个股当日行情：同花顺板块详情页（按涨跌幅排序，由采集脚本抓取，
  抓取失败时回退到 site/valuation/stocks.json 的缓存行情）。

本模块只做信息整理与规则排序，不做预测，不构成投资建议。
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

# 与涨停题材无关的“泛/交易属性”板块，不纳入强相关板块
NOISE_BOARDS = {
    "融资融券",
    "深股通",
    "沪股通",
    "专精特新",
    "MSCI中国",
    "标普道琼斯A股",
    "富时罗素概念",
    "转债标的",
}

# 少量透明的同义映射：涨停原因标签与同花顺板块名用词不同但含义对应
KEYWORD_BOARD_ALIASES = {
    "AI安全": ["数据安全", "网络安全"],
    "抗量子密码": ["量子科技"],
    "量子安全": ["量子科技"],
    "智算云": ["东数西算(算力)"],
    "智能算力": ["东数西算(算力)"],
    "数字人民币": ["数字货币"],
}

MIN_FLOAT_MARKET_CAP = 3_000_000_000.0  # 观察池最小流通市值：30 亿元
DEFAULT_RELATED_TOP = 10
DEFAULT_CANDIDATE_TOP = 20
LIVE_TOP_PAGES = 3  # 每个强相关板块抓取板块详情页前 3 页（30 只，按涨跌幅排序）

BOARD_CSV_COLUMNS = [
    "板块", "分类", "代码", "关联评分", "原因命中涨停数", "原因关键词", "板块内涨停数",
    "成分股数", "涨停占比(%)", "PE中位数", "PE 5年分位", "PB中位数", "PB 5年分位",
    "净利同比中位数(%)", "估值日期", "指数最新日期", "指数涨跌幅(%)", "涨停股", "领涨未涨停",
]
CANDIDATE_CSV_COLUMNS = [
    "排名", "代码", "名称", "当日涨幅(%)", "换手率(%)", "流通市值(亿)", "PE", "PB",
    "净利同比(%)", "最强相关板块", "板块内涨停数", "行情来源",
]


def _strip_suffix(name: str) -> str:
    return re.sub(r"(概念股|概念|板块)$", "", str(name or "").strip())


def keyword_match_boards(keyword: str, board_names: Iterable[str]) -> list[str]:
    """把同花顺涨停原因关键词匹配到同花顺板块名称。

    规则（透明可核验）：
    - 关键词与板块名完全相同；
    - 去掉关键词末尾“概念/板块/概念股”后，仍与板块名存在包含关系；
    - 忽略 NOISE_BOARDS 中的交易属性类板块。
    """
    kw = str(keyword or "").strip()
    if len(kw) < 2:
        return []
    variants = {kw}
    stripped = _strip_suffix(kw)
    if len(stripped) >= 2:
        variants.add(stripped)
    aliases = set(KEYWORD_BOARD_ALIASES.get(kw, [])) | set(KEYWORD_BOARD_ALIASES.get(stripped, []))
    matches: list[str] = []
    for name in board_names:
        if not name or name in NOISE_BOARDS:
            continue
        if name in aliases or any(
            v == name or (len(v) >= 2 and len(name) >= 2 and (v in name or name in v))
            for v in variants
        ):
            matches.append(name)
    return matches


def find_related_boards(
    stocks: list[dict[str, Any]],
    board_catalog: list[dict[str, Any]],
    constituents_by_key: dict[str, dict[str, Any]],
    top_n: int = DEFAULT_RELATED_TOP,
) -> list[dict[str, Any]]:
    """识别与当日涨停股强相关的板块并打分。

    评分 = 2 × 原因命中涨停股数 + 板块内涨停股数（成分股名单来自估值缓存）。
    入选条件：原因命中 ≥ 1 只，或板块内涨停 ≥ 2 只；剔除 NOISE_BOARDS。
    """
    limitup_by_code = {s["code"]: s for s in stocks}

    name_to_boards: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in board_catalog or []:
        name = str(b.get("name") or "").strip()
        if name and name not in NOISE_BOARDS:
            name_to_boards[name].append(b)
    board_names = list(name_to_boards)

    records: dict[str, dict[str, Any]] = {}

    def ensure(category: str, name: str, code: str) -> dict[str, Any]:
        key = f"{category}:{name}"
        if key not in records:
            records[key] = {
                "key": key,
                "category": category,
                "name": name,
                "code": code,
                "reason_stocks": {},
                "matched_keywords": set(),
                "member_limitup": [],
                "board_size": 0,
            }
        elif code and not records[key]["code"]:
            records[key]["code"] = code
        return records[key]

    kw_cache: dict[str, list[str]] = {}
    kw_stock_count: dict[str, int] = defaultdict(int)
    for stock in stocks:
        for kw in stock.get("reasons") or []:
            kw_stock_count[kw] += 1
            if kw not in kw_cache:
                kw_cache[kw] = keyword_match_boards(kw, board_names)
            for bname in kw_cache[kw]:
                for b in name_to_boards[bname]:
                    rec = ensure(str(b.get("category") or ""), bname, str(b.get("code") or ""))
                    rec["reason_stocks"][stock["code"]] = stock.get("name") or ""
                    rec["matched_keywords"].add(kw)

    for key, entry in (constituents_by_key or {}).items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or key.split(":", 1)[-1]).strip()
        if not name or name in NOISE_BOARDS:
            continue
        category = str(entry.get("category") or key.split(":", 1)[0]).strip()
        members = entry.get("constituents") or []
        rec = ensure(category, name, str(entry.get("code") or ""))
        rec["board_size"] = len(members)
        hits = []
        for item in members:
            if isinstance(item, dict) and item.get("code") in limitup_by_code:
                s = limitup_by_code[item["code"]]
                hits.append(
                    {
                        "code": s["code"],
                        "name": s["name"],
                        "high_days": s.get("high_days") or "",
                    }
                )
        rec["member_limitup"] = hits

    related: list[dict[str, Any]] = []
    for rec in records.values():
        reason_score = len(rec["reason_stocks"])
        member_count = len(rec["member_limitup"])
        if reason_score == 0 and member_count < 2:
            continue
        board_size = int(rec["board_size"] or 0)
        keywords = sorted(
            rec["matched_keywords"],
            key=lambda k: (-kw_stock_count.get(k, 0), k),
        )
        related.append(
            {
                "key": rec["key"],
                "code": rec["code"],
                "name": rec["name"],
                "category": rec["category"],
                "score": 2 * reason_score + member_count,
                "reason_score": reason_score,
                "matched_keywords": keywords,
                "reason_matched_stocks": [
                    {"code": c, "name": n} for c, n in rec["reason_stocks"].items()
                ],
                "member_limitup_count": member_count,
                "member_limitup_stocks": rec["member_limitup"],
                "constituents_count": board_size,
                "limitup_ratio_pct": round(member_count / board_size * 100, 2) if board_size else None,
            }
        )
    related.sort(
        key=lambda r: (
            -r["score"],
            -r["reason_score"],
            -r["member_limitup_count"],
            r["name"],
        )
    )
    return related[:top_n]


VALUATION_FIELDS = (
    "pe_dynamic_median",
    "pb_median",
    "pe_percentile_3y",
    "pe_percentile_5y",
    "pe_percentile_10y",
    "pb_percentile_3y",
    "pb_percentile_5y",
    "pb_percentile_10y",
    "profit_yoy_median_pct",
    "revenue_yoy_median_pct",
    "percentile_source",
    "divergence",
)


def enrich_related_boards(
    related: list[dict[str, Any]],
    valuation_rows: list[dict[str, Any]],
    index_loader: Any,
) -> list[dict[str, Any]]:
    """为强相关板块补充估值快照、龙头股与板块指数信息（缺失留空，不补造）。"""
    valuation_by_key: dict[str, dict[str, Any]] = {}
    for row in valuation_rows or []:
        if not isinstance(row, dict):
            continue
        valuation_by_key[f'{row.get("category")}:{row.get("name")}'] = row
        if row.get("code"):
            valuation_by_key.setdefault(f'code:{row.get("code")}', row)

    for board in related:
        row = valuation_by_key.get(board["key"]) or valuation_by_key.get(f'code:{board.get("code")}')
        board["valuation"] = None
        if row:
            val = {k: row.get(k) for k in VALUATION_FIELDS}
            val["date"] = row.get("date")
            board["valuation"] = val
            board["leaders"] = [
                {"code": x.get("code"), "name": x.get("name")}
                for x in (row.get("leader_stocks") or [])[:5]
                if isinstance(x, dict) and x.get("name")
            ]
        else:
            board["leaders"] = []
        index_payload = None
        try:
            if index_loader is not None and board.get("code"):
                index_payload = index_loader(board["code"])
        except Exception:
            index_payload = None
        if isinstance(index_payload, dict) and index_payload.get("latest_date"):
            board["index"] = {
                "latest_date": index_payload.get("latest_date"),
                "latest_close": index_payload.get("latest_close"),
                "prev_date": index_payload.get("prev_date"),
                "change_pct": index_payload.get("change_pct"),
            }
        else:
            board["index"] = None
    return related


def build_board_gainers(
    rows_by_board: dict[str, list[dict[str, Any]]],
    related: list[dict[str, Any]],
    limitup_codes: set[str],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """给每个强相关板块附上“当日涨幅居前且未涨停”的前 top_n 只个股。"""
    for board in related:
        rows = rows_by_board.get(board["key"]) or []
        gainers = []
        for row in rows:
            code = str(row.get("code") or "").zfill(6)
            name = str(row.get("name") or "").strip()
            if not code or code in limitup_codes:
                continue
            if "ST" in name.upper() or "退" in name:
                continue
            chg = row.get("change_pct")
            if chg is None or chg <= 0:
                continue
            cap = row.get("float_market_cap")
            gainers.append(
                {
                    "code": code,
                    "name": name,
                    "price": row.get("price"),
                    "change_pct": chg,
                    "turnover_pct": row.get("turnover_pct"),
                    "float_market_cap_100m": round(cap / 1e8, 2) if cap is not None else None,
                    "pe": row.get("pe"),
                }
            )
        gainers.sort(key=lambda x: (-x["change_pct"], x["code"]))
        board["top_gainers"] = gainers[:top_n]
    return related


def build_candidates(
    rows_by_board: dict[str, list[dict[str, Any]]],
    related: list[dict[str, Any]],
    limitup_codes: set[str],
    stocks_meta: dict[str, Any] | None = None,
    stocks_data: dict[str, dict[str, Any]] | None = None,
    top_n: int = DEFAULT_CANDIDATE_TOP,
    min_float_market_cap: float = MIN_FLOAT_MARKET_CAP,
) -> list[dict[str, Any]]:
    """从强相关板块的涨幅居前个股中筛选未涨停观察池（规则排序，非预测）。"""
    stocks_data = stocks_data or {}
    candidates: dict[str, dict[str, Any]] = {}
    for board in related:
        rows = rows_by_board.get(board["key"]) or []
        for row in rows:
            code = str(row.get("code") or "").zfill(6)
            name = str(row.get("name") or "").strip()
            if not code or code in limitup_codes:
                continue
            if "ST" in name.upper() or "退" in name:
                continue
            chg = row.get("change_pct")
            if chg is None or chg <= 0:
                continue
            meta = stocks_data.get(code) or {}
            if not name:
                name = str(meta.get("name") or "").strip()
            cap = row.get("float_market_cap")
            if cap is None and meta.get("float_market_cap_100m") is not None:
                cap = float(meta["float_market_cap_100m"]) * 1e8
            if cap is not None and cap < min_float_market_cap:
                continue
            if code not in candidates:
                candidates[code] = {
                    "code": code,
                    "name": name,
                    "price": row.get("price") if row.get("price") is not None else meta.get("price"),
                    "change_pct": chg,
                    "turnover_pct": row.get("turnover_pct"),
                    "float_market_cap_100m": (
                        round(cap / 1e8, 2) if cap is not None else meta.get("float_market_cap_100m")
                    ),
                    "pe": row.get("pe") if row.get("pe") is not None else meta.get("pe_dynamic"),
                    "pb": meta.get("pb"),
                    "net_profit_yoy_pct": meta.get("net_profit_yoy_pct"),
                    "revenue_yoy_pct": meta.get("revenue_yoy_pct"),
                    "quote_source": row.get("_source") or "ths_board_detail_page",
                    "boards": [],
                }
            cand = candidates[code]
            if not any(b["key"] == board["key"] for b in cand["boards"]):
                cand["boards"].append(
                    {
                        "key": board["key"],
                        "name": board["name"],
                        "category": board["category"],
                        "score": board["score"],
                        "member_limitup_count": board["member_limitup_count"],
                        "reason_score": board["reason_score"],
                    }
                )

    pool: list[dict[str, Any]] = []
    for cand in candidates.values():
        cand["boards"].sort(key=lambda b: (-b["score"], b["name"]))
        cand["board_score_sum"] = sum(b["score"] for b in cand["boards"])
        primary = cand["boards"][0]
        cand["primary_board"] = primary["name"]
        cand["board_limitup_count"] = primary["member_limitup_count"]
        cand["note"] = (
            f"隶属强相关板块：{'、'.join(b['name'] for b in cand['boards'][:3])}"
            f"（主线板块涨停 {primary['member_limitup_count']} 只），当日上涨但未涨停、涨幅居前"
        )
        pool.append(cand)
    pool.sort(key=lambda c: (-c["board_score_sum"], -c["change_pct"], c["code"]))
    for i, cand in enumerate(pool[:top_n], start=1):
        cand["rank"] = i
    return pool[:top_n]


def build_industry_map(constituents_by_key: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """股票代码 → 同花顺所属行业板块（用于没有命中强相关板块时的兜底）。"""
    mapping: dict[str, dict[str, Any]] = {}
    for key, entry in (constituents_by_key or {}).items():
        if not isinstance(entry, dict) or entry.get("category") != "行业板块":
            continue
        name = str(entry.get("name") or key.split(":", 1)[-1]).strip()
        code = str(entry.get("code") or "").strip()
        if not name:
            continue
        for item in entry.get("constituents") or []:
            if isinstance(item, dict) and item.get("code"):
                mapping[str(item["code"]).zfill(6)] = {
                    "board": name,
                    "code": code,
                    "category": "行业板块",
                }
    return mapping


def assign_stock_primary_boards(
    stocks: list[dict[str, Any]],
    related: list[dict[str, Any]],
    industry_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """给每只涨停股只保留一个“最强相关板块”（原因命中优先，其次板块内涨停数）。"""
    result: dict[str, dict[str, Any] | None] = {}
    for stock in stocks:
        code = stock["code"]
        reasons = stock.get("reasons") or []
        best: dict[str, Any] | None = None
        best_rank: tuple[int, int, int] | None = None
        for b in related:
            matched_kws = [
                kw for kw in reasons
                if b["name"] in keyword_match_boards(kw, [b["name"]])
            ]
            via_reason = bool(matched_kws)
            via_member = any(x.get("code") == code for x in b.get("member_limitup_stocks") or [])
            if not via_reason and not via_member:
                continue
            rank = (b["score"] + (100 if via_reason else 0), b["reason_score"], b["member_limitup_count"])
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = {
                    "board": b["name"],
                    "code": b["code"],
                    "category": b["category"],
                    "score": b["score"],
                    "via": "涨停原因" if via_reason else "板块成分",
                    "matched_keywords": matched_kws,
                }
        if best is None and industry_map:
            industry = industry_map.get(code)
            if industry:
                best = {
                    "board": industry["board"],
                    "code": industry.get("code") or "",
                    "category": "行业板块",
                    "score": 0,
                    "via": "所属行业",
                    "matched_keywords": [],
                }
        result[code] = best
    return result


def build_related_report(
    stocks: list[dict[str, Any]],
    trade_date: str | None,
    board_catalog: list[dict[str, Any]],
    constituents_by_key: dict[str, dict[str, Any]],
    valuation_rows: list[dict[str, Any]],
    stocks_meta: dict[str, Any] | None,
    stocks_data: dict[str, dict[str, Any]] | None,
    rows_by_board: dict[str, list[dict[str, Any]]],
    index_loader: Any = None,
    live_status: str = "live",
    live_note: str = "",
    top_n: int = DEFAULT_RELATED_TOP,
    candidate_top_n: int = DEFAULT_CANDIDATE_TOP,
) -> dict[str, Any]:
    """组装 related.json 内容：强相关板块 + 板块涨幅居前 + 未涨停观察池。"""
    cn_tz = timezone(timedelta(hours=8))
    limitup_codes = {s["code"] for s in stocks}
    related = find_related_boards(stocks, board_catalog, constituents_by_key, top_n=top_n)
    enrich_related_boards(related, valuation_rows, index_loader)
    build_board_gainers(rows_by_board, related, limitup_codes, top_n=5)
    candidates = build_candidates(
        rows_by_board,
        related,
        limitup_codes,
        stocks_meta=stocks_meta,
        stocks_data=stocks_data,
        top_n=candidate_top_n,
    )
    stock_primary_boards = assign_stock_primary_boards(
        stocks, related, build_industry_map(constituents_by_key)
    )
    return {
        "meta": {
            "trade_date": trade_date,
            "generated_at": datetime.now(cn_tz).isoformat(timespec="seconds"),
            "source": "同花顺涨停池 + 同花顺板块目录/成分股/估值快照/板块详情页",
            "live_status": live_status,
            "live_note": live_note,
            "stocks_meta_generated_at": (stocks_meta or {}).get("generated_at"),
            "valuation_data_date": (stocks_meta or {}).get("valuation_data_date"),
            "note": (
                "强相关板块由涨停原因关键词匹配同花顺板块名 + 板块内涨停股数量综合打分；"
                "观察池为强相关板块中当日上涨且未涨停、涨幅居前的个股（剔除 ST、流通市值 < 30 亿）。"
                "全部为规则筛选的信息汇总，不是预测，不构成投资建议。"
            ),
        },
        "boards": related,
        "stock_primary_boards": stock_primary_boards,
        "candidates": candidates,
    }


def _boards_from_high_days(text: str) -> int:
    raw = str(text or "")
    if "首板" in raw:
        return 1
    m = re.search(r"(\d+)\s*板", raw)
    return int(m.group(1)) if m else 0


def select_board_related_stocks(board: dict[str, Any], limit: int = 5, max_limitup: int = 3) -> list[dict[str, Any]]:
    """给每个强相关板块选出最相关标的：涨停原因命中板块关键词的涨停股优先，其余取涨停龙头/跟风 + 涨幅居前未涨停股。"""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    member_by_code = {
        str(x.get("code") or "").zfill(6): x
        for x in board.get("member_limitup_stocks") or []
        if isinstance(x, dict) and x.get("code")
    }
    leaders: list[dict[str, Any]] = []
    leader_codes: set[str] = set()
    for item in board.get("reason_matched_stocks") or []:
        code = str(item.get("code") or "").zfill(6) if item.get("code") else ""
        if not code or code in leader_codes:
            continue
        leader_codes.add(code)
        member = member_by_code.get(code) or {}
        leaders.append(
            {
                "code": code,
                "name": item.get("name") or member.get("name") or "",
                "high_days": member.get("high_days") or "",
                "seal_to_cap_pct": member.get("seal_to_cap_pct"),
            }
        )
    rest = sorted(
        (x for x in board.get("member_limitup_stocks") or []
         if isinstance(x, dict) and str(x.get("code") or "").zfill(6) not in leader_codes),
        key=lambda x: (-_boards_from_high_days(x.get("high_days")), -(x.get("seal_to_cap_pct") or 0), x.get("code") or ""),
    )
    leaders.extend(rest)
    for item in leaders[:max_limitup]:
        code = str(item.get("code") or "").zfill(6)
        if not code or code in seen:
            continue
        seen.add(code)
        out.append(
            {
                "code": code,
                "name": item.get("name") or "",
                "role": "涨停龙头" if not out else "涨停跟风",
                "high_days": item.get("high_days") or "",
                "today_change": None,
            }
        )
    for gi, item in enumerate(board.get("top_gainers") or []):
        if len(out) >= limit:
            break
        code = str(item.get("code") or "").zfill(6)
        if not code or code in seen:
            continue
        seen.add(code)
        out.append(
            {
                "code": code,
                "name": item.get("name") or "",
                "role": "涨幅居前未涨停",
                "high_days": "",
                "today_change": item.get("change_pct"),
            }
        )
    return out[:limit]


def attach_related_stock_history(
    related_report: dict[str, Any],
    fetcher: Any,
    days: int = 5,
    limit: int = 5,
) -> dict[str, Any]:
    """给每个强相关板块附上最相关标的 + 最近 days 个交易日涨跌（fetcher(codes) -> dict）。"""
    boards = related_report.get("boards") or []
    picks_by_board: dict[str, list[dict[str, Any]]] = {}
    codes: list[str] = []
    for b in boards:
        picks = select_board_related_stocks(b, limit=limit)
        picks_by_board[b["key"]] = picks
        for p in picks:
            if p["code"] not in codes:
                codes.append(p["code"])
    histories = fetcher(codes) if codes else {}
    for b in boards:
        rows = []
        for p in picks_by_board.get(b["key"], []):
            hist = histories.get(p["code"])
            item = dict(p)
            item["five_day"] = hist
            if hist and hist.get("daily"):
                item["today_change"] = hist["daily"][-1].get("change_pct")
            rows.append(item)
        b["related_stocks"] = rows
    related_report.setdefault("meta", {})["related_stock_history_days"] = days
    return related_report


def write_related_boards_csv(boards: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(BOARD_CSV_COLUMNS)
        for b in boards:
            val = b.get("valuation") or {}
            idx = b.get("index") or {}
            writer.writerow(
                [
                    b["name"],
                    b["category"],
                    b["code"],
                    b["score"],
                    b["reason_score"],
                    "+".join(b.get("matched_keywords") or []),
                    b["member_limitup_count"],
                    b["constituents_count"],
                    "" if b.get("limitup_ratio_pct") is None else f"{b['limitup_ratio_pct']:.2f}",
                    "" if val.get("pe_dynamic_median") is None else f"{val['pe_dynamic_median']:.2f}",
                    "" if val.get("pe_percentile_5y") is None else f"{val['pe_percentile_5y']:.2f}",
                    "" if val.get("pb_median") is None else f"{val['pb_median']:.2f}",
                    "" if val.get("pb_percentile_5y") is None else f"{val['pb_percentile_5y']:.2f}",
                    "" if val.get("profit_yoy_median_pct") is None else f"{val['profit_yoy_median_pct']:.2f}",
                    val.get("date") or "",
                    idx.get("latest_date") or "",
                    "" if idx.get("change_pct") is None else f"{idx['change_pct']:.2f}",
                    "、".join(s["name"] for s in b.get("member_limitup_stocks") or []),
                    "、".join(s["name"] for s in b.get("top_gainers") or []),
                ]
            )


def write_candidates_csv(candidates: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CANDIDATE_CSV_COLUMNS)
        for c in candidates:
            writer.writerow(
                [
                    c["rank"],
                    c["code"],
                    c["name"],
                    "" if c.get("change_pct") is None else f"{c['change_pct']:.2f}",
                    "" if c.get("turnover_pct") is None else f"{c['turnover_pct']:.2f}",
                    "" if c.get("float_market_cap_100m") is None else f"{c['float_market_cap_100m']:.2f}",
                    "" if c.get("pe") is None else f"{c['pe']:.2f}",
                    "" if c.get("pb") is None else f"{c['pb']:.2f}",
                    "" if c.get("net_profit_yoy_pct") is None else f"{c['net_profit_yoy_pct']:.2f}",
                    c.get("primary_board") or "",
                    c.get("board_limitup_count", ""),
                    c.get("quote_source") or "",
                ]
            )
