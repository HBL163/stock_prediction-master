#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上一交易日涨停池解析与涨停逻辑汇总（纯函数，便于单元测试）。

字段来自同花顺涨停池公开接口。本模块只做结构化整理与规则汇总，
不做任何预测，也不构成投资建议。
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

CN_TZ = timezone(timedelta(hours=8))

CSV_COLUMNS = [
    "代码", "名称", "最新价", "涨跌幅(%)", "换手率(%)", "流通市值(元)",
    "封单额(元)", "封单/流通市值(%)", "首次封板时间", "最后封板时间",
    "开板次数", "涨停类型", "连板", "涨停原因", "最强相关板块",
]

HISTORY_KEEP_DAYS = 60


def _num(value: Any) -> float | None:
    """解析接口数值字段，缺失/异常返回 None，不补 0。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        x = float(value)
        return x if x == x else None
    text = str(value).strip().replace(",", "").replace("%", "")
    if text in ("", "--", "-", "—", "None", "nan", "NaN"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_high_days(high_days: str) -> int:
    """把同花顺“几天几板”文本解析为板数：首板→1，2天2板→2，5天4板→4。"""
    text = str(high_days or "").strip()
    if not text:
        return 0
    if "首板" in text:
        return 1
    m = re.search(r"(\d+)\s*板", text)
    if m:
        return int(m.group(1))
    return 0


def split_reasons(reason: Any) -> list[str]:
    """拆分同花顺涨停原因标签（以 + 连接），去重并保持原顺序。"""
    text = str(reason or "").strip()
    if text in ("", "--", "-", "—", "无"):
        return []
    parts = [p.strip() for p in re.split(r"[+＋]", text)]
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        if not part or part in seen:
            continue
        seen.add(part)
        out.append(part)
    return out


def _cn_time(value: Any) -> str:
    """把同花顺时间字段转换为北京时间 HH:MM:SS（兼容时间戳与时间文本）。"""
    if value in (None, "", 0, "0"):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", text):
        parts = text.split(":")
        return f"{int(parts[0]):02d}:{int(parts[1]):02d}:{int(parts[2]) if len(parts) > 2 else 0:02d}"
    try:
        ts = int(float(text))
    except (TypeError, ValueError):
        return text
    if ts <= 0:
        return ""
    return datetime.fromtimestamp(ts, CN_TZ).strftime("%H:%M:%S")


def _cn_date(value: Any) -> str | None:
    """从同花顺时间戳字段提取北京时间的交易日期（YYYY-MM-DD）。"""
    if value in (None, "", 0, "0"):
        return None
    try:
        ts = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    if ts <= 0:
        return None
    return datetime.fromtimestamp(ts, CN_TZ).strftime("%Y-%m-%d")


def parse_pool_rows(info: Iterable[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """把同花顺涨停池原始记录解析为统一结构。

    返回 ``(trade_date, stocks)``；``trade_date`` 由首次封板时间戳推断，
    若接口只返回时间文本则为 ``None``。
    """
    stocks: list[dict[str, Any]] = []
    trade_date: str | None = None
    for raw in info or []:
        if not isinstance(raw, dict):
            continue
        code = re.sub(r"\D", "", str(raw.get("code") or ""))
        if not code:
            continue
        code = code.zfill(6)
        if trade_date is None:
            trade_date = _cn_date(raw.get("first_limit_up_time"))
        reason = str(raw.get("reason_type") or "").strip()
        seal_amount = _num(raw.get("order_amount"))
        float_market_cap = _num(raw.get("currency_value"))
        seal_to_cap_pct = None
        if seal_amount is not None and float_market_cap and float_market_cap > 0:
            seal_to_cap_pct = round(seal_amount / float_market_cap * 100, 2)
        open_raw = raw.get("open_num")
        try:
            open_times = int(open_raw) if open_raw not in (None, "") else 0
        except (TypeError, ValueError):
            open_times = 0
        high_days = str(raw.get("high_days") or "").strip()
        stocks.append(
            {
                "code": code,
                "name": str(raw.get("name") or "").strip(),
                "price": _num(raw.get("latest")),
                "change_pct": _num(raw.get("change_rate")),
                "turnover_rate": _num(raw.get("turnover_rate")),
                "float_market_cap": float_market_cap,
                "seal_amount": seal_amount,
                "seal_to_cap_pct": seal_to_cap_pct,
                "first_limit_up_time": _cn_time(raw.get("first_limit_up_time")),
                "last_limit_up_time": _cn_time(raw.get("last_limit_up_time")),
                "open_times": open_times,
                "limit_up_type": str(raw.get("limit_up_type") or "").strip(),
                "high_days": high_days,
                "boards": parse_high_days(high_days),
                "reason": reason,
                "reasons": split_reasons(reason),
                "is_new": bool(raw.get("is_new")),
            }
        )
    stocks.sort(key=lambda s: (-(s["boards"] or 0), -(s["seal_amount"] or 0), s["code"]))
    return trade_date, stocks


def fmt_amount(value: float | None) -> str:
    """金额格式化为亿/万，缺失返回 —。"""
    if value is None:
        return "—"
    if abs(value) >= 1e8:
        return f"{value / 1e8:.2f}亿"
    if abs(value) >= 1e4:
        return f"{value / 1e4:.0f}万"
    return f"{value:.0f}"


def fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}%"


def _compact_stock(stock: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": stock["code"],
        "name": stock["name"],
        "high_days": stock["high_days"],
        "boards": stock["boards"],
        "limit_up_type": stock["limit_up_type"],
        "seal_amount": stock["seal_amount"],
        "seal_to_cap_pct": stock["seal_to_cap_pct"],
        "reason": stock["reason"],
    }


def analyze_limit_up(
    stocks: list[dict[str, Any]],
    trade_date: str | None,
    prev_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """基于涨停名单生成规则化的涨停逻辑汇总（不含预测）。"""
    total = len(stocks)
    first_boards = [s for s in stocks if s["boards"] == 1]
    multi_boards = [s for s in stocks if s["boards"] >= 2]
    max_board = max((s["boards"] or 0 for s in stocks), default=0)
    highest_stocks = [s for s in stocks if (s["boards"] or 0) == max_board and max_board >= 2]

    # 连板梯队：按板数从高到低
    ladder_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in stocks:
        if (s["boards"] or 0) >= 1:
            ladder_groups[s["boards"]].append(s)
    ladder = []
    for height in sorted(ladder_groups, reverse=True):
        members = sorted(ladder_groups[height], key=lambda s: (-(s["seal_amount"] or 0), s["code"]))
        ladder.append(
            {
                "height": height,
                "label": "首板" if height == 1 else f"{height}板",
                "count": len(members),
                "stocks": [
                    {
                        "code": s["code"],
                        "name": s["name"],
                        "high_days": s["high_days"],
                        "reason": s["reason"],
                    }
                    for s in members
                ],
            }
        )

    # 涨停原因（同花顺 reason_type 标签）统计：按“+”拆分后精确计数
    theme_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in stocks:
        for keyword in s["reasons"]:
            theme_members[keyword].append(s)
    themes = []
    for keyword, members in theme_members.items():
        themes.append(
            {
                "keyword": keyword,
                "count": len(members),
                "seal_amount_sum": sum((s["seal_amount"] or 0.0) for s in members),
                "stocks": [
                    {"code": s["code"], "name": s["name"], "high_days": s["high_days"]}
                    for s in sorted(members, key=lambda x: (-(x["boards"] or 0), x["code"]))
                ],
            }
        )
    themes.sort(key=lambda t: (-t["count"], -t["seal_amount_sum"], t["keyword"]))
    main_themes = [t for t in themes if t["count"] >= 2]

    # 封板强度：封单额、封单额/流通市值
    top_seal_amount = sorted(
        (s for s in stocks if s["seal_amount"] is not None),
        key=lambda s: (-s["seal_amount"], s["code"]),
    )[:10]
    top_seal_ratio = sorted(
        (s for s in stocks if s["seal_to_cap_pct"] is not None),
        key=lambda s: (-s["seal_to_cap_pct"], s["code"]),
    )[:10]
    type_counts = Counter(s["limit_up_type"] for s in stocks if s["limit_up_type"])
    yizi_count = type_counts.get("一字板", 0)
    early_seal = [s for s in stocks if s["first_limit_up_time"] and s["first_limit_up_time"] <= "10:00:00"]
    reopened = [s for s in stocks if (s["open_times"] or 0) > 0]
    seal_amount_total = sum((s["seal_amount"] or 0.0) for s in stocks)

    comparison = None
    if prev_summary and prev_summary.get("trade_date") and isinstance(prev_summary.get("total"), int):
        prev_total = prev_summary["total"]
        delta = total - prev_total
        comparison = {
            "prev_trade_date": prev_summary["trade_date"],
            "prev_total": prev_total,
            "delta": delta,
        }

    # 规则摘要（只陈述可核验的事实）
    summary: list[str] = []
    if total == 0:
        summary.append(f"{trade_date or '最新交易日'} 同花顺涨停池无涨停个股。")
    else:
        head = (
            f"{trade_date or '最新交易日'} 同花顺涨停池共 {total} 只个股涨停："
            f"首板 {len(first_boards)} 只，连板 {len(multi_boards)} 只"
        )
        if highest_stocks:
            names = "、".join(s["name"] for s in highest_stocks[:8])
            more = "等" if len(highest_stocks) > 8 else ""
            head += f"，最高 {max_board} 板（{names}{more}）"
        summary.append(head + "。")

        if main_themes:
            theme_text = "、".join(f"{t['keyword']}（{t['count']}只）" for t in main_themes[:6])
            summary.append(f"出现 2 只及以上的涨停原因关键词：{theme_text}。")
        elif themes:
            summary.append(f"涨停原因较分散：共 {len(themes)} 个关键词，均只出现 1 次，详见题材统计。")

        if top_seal_amount:
            top = top_seal_amount[0]
            summary.append(f"封单额最高：{top['name']}（{fmt_amount(top['seal_amount'])}）。")
        if top_seal_ratio:
            top = top_seal_ratio[0]
            summary.append(f"封单额/流通市值最高：{top['name']}（{fmt_pct(top['seal_to_cap_pct'])}）。")

        type_text = "、".join(f"{k} {v} 只" for k, v in type_counts.most_common())
        if type_text:
            summary.append(
                f"涨停类型：{type_text}；10:00 前首次封板 {len(early_seal)} 只；"
                f"盘中开板后回封（开板次数>0）{len(reopened)} 只。"
            )
        if comparison:
            delta = comparison["delta"]
            if delta > 0:
                change = f"增加 {delta} 只"
            elif delta < 0:
                change = f"减少 {-delta} 只"
            else:
                change = "持平"
            summary.append(
                f"与上一交易日（{comparison['prev_trade_date']}，{comparison['prev_total']} 只）相比，"
                f"涨停家数{change}。"
            )
    summary.append("以上为同花顺公开涨停原因标签与盘口字段的规则汇总，不含预测，不构成投资建议。")

    return {
        "meta": {
            "trade_date": trade_date,
            "source": "同花顺涨停池公开接口",
            "generated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
            "note": "涨停原因来自同花顺公开标签（reason_type），按“+”拆分后精确统计；本页只做信息收集与规则汇总，不含预测，不构成投资建议。",
        },
        "stats": {
            "total": total,
            "first_board": len(first_boards),
            "multi_board": len(multi_boards),
            "max_board": max_board,
            "limit_up_type_counts": dict(type_counts),
            "yizi_count": yizi_count,
            "early_seal_count": len(early_seal),
            "reopened_count": len(reopened),
            "seal_amount_total": seal_amount_total,
            "theme_count": len(themes),
            "main_theme_count": len(main_themes),
            "comparison": comparison,
        },
        "summary": summary,
        "themes": themes,
        "ladder": ladder,
        "top_seal_amount": [_compact_stock(s) for s in top_seal_amount],
        "top_seal_ratio": [_compact_stock(s) for s in top_seal_ratio],
        "stocks": stocks,
    }


def compact_day_summary(report: dict[str, Any]) -> dict[str, Any]:
    """用于历史文件（data/limitup_history.json）的单日精简摘要。"""
    stats = report["stats"]
    return {
        "trade_date": report["meta"]["trade_date"],
        "generated_at": report["meta"]["generated_at"],
        "total": stats["total"],
        "first_board": stats["first_board"],
        "multi_board": stats["multi_board"],
        "max_board": stats["max_board"],
        "top_themes": [
            {"keyword": t["keyword"], "count": t["count"]} for t in report["themes"][:10]
        ],
        "stocks": [
            {
                "code": s["code"],
                "name": s["name"],
                "high_days": s["high_days"],
                "reason": s["reason"],
            }
            for s in report["stocks"]
        ],
    }


def load_history(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"meta": {"source": "同花顺涨停池公开接口", "keep_days": HISTORY_KEEP_DAYS}, "days": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"meta": {"source": "同花顺涨停池公开接口", "keep_days": HISTORY_KEEP_DAYS}, "days": {}}
    if not isinstance(data, dict) or not isinstance(data.get("days"), dict):
        return {"meta": {"source": "同花顺涨停池公开接口", "keep_days": HISTORY_KEEP_DAYS}, "days": {}}
    data.setdefault("meta", {})["source"] = "同花顺涨停池公开接口"
    data["meta"]["keep_days"] = HISTORY_KEEP_DAYS
    return data


def previous_day_summary(history: dict[str, Any], trade_date: str | None) -> dict[str, Any] | None:
    """取严格早于 trade_date 的最近一个交易日摘要。"""
    days = history.get("days") or {}
    candidates = sorted(d for d in days if not trade_date or d < trade_date)
    if not candidates:
        return None
    return days[candidates[-1]]


def update_history(history: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    trade_date = report["meta"]["trade_date"]
    if not trade_date:
        return history
    days = history.setdefault("days", {})
    days[trade_date] = compact_day_summary(report)
    keep = sorted(days)[-HISTORY_KEEP_DAYS:]
    history["days"] = {d: days[d] for d in keep}
    return history


FULL_HISTORY_KEEP_DAYS = 130
FULL_HISTORY_STOCK_FIELDS = (
    "code", "name", "high_days", "boards", "limit_up_type", "first_limit_up_time",
    "last_limit_up_time", "open_times", "change_pct", "turnover_rate",
    "float_market_cap", "seal_amount", "seal_to_cap_pct", "reason", "reasons",
)


def upsert_full_history(
    history: dict[str, Any] | None,
    report: dict[str, Any],
    keep_days: int = FULL_HISTORY_KEEP_DAYS,
) -> dict[str, Any]:
    """把当日涨停池合并进历史全量快照（data/limitup_history_full.json），供题材活跃度统计使用。

    历史全量快照此前只靠手动回填，导致最新交易日的涨停股（如当日命中题材关键词的涨停股）
    不会进入 limitup_activity.month_hits；每日运行时在这里补齐，并裁剪为最近 keep_days 个交易日。
    """
    payload = dict(history) if isinstance(history, dict) else {}
    days = dict(payload.get("days") or {}) if isinstance(payload.get("days"), dict) else {}
    trade_date = str((report.get("meta") or {}).get("trade_date") or "")
    if not trade_date:
        return payload
    day_stocks = []
    for s in report.get("stocks") or []:
        if not isinstance(s, dict) or not s.get("code"):
            continue
        rec = {k: s.get(k) for k in FULL_HISTORY_STOCK_FIELDS}
        if not rec.get("reasons"):
            rec["reasons"] = split_reasons(s.get("reason"))
        day_stocks.append(rec)
    days[trade_date] = {
        "trade_date": trade_date,
        "stocks": day_stocks,
        "stats": report.get("stats") or {},
    }
    ordered = sorted(days)
    if keep_days and len(ordered) > keep_days:
        ordered = ordered[-keep_days:]
    payload["days"] = {d: days[d] for d in ordered}
    meta = dict(payload.get("meta") or {})
    meta["end_date"] = trade_date.replace("-", "")
    meta["collected_days"] = len(ordered)
    payload["meta"] = meta
    return payload


def write_csv(
    stocks: list[dict[str, Any]],
    path: Path,
    primary_boards: dict[str, str] | None = None,
) -> None:
    primary_boards = primary_boards or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for s in stocks:
            writer.writerow(
                [
                    s["code"],
                    s["name"],
                    "" if s["price"] is None else f"{s['price']:.2f}",
                    "" if s["change_pct"] is None else f"{s['change_pct']:.2f}",
                    "" if s["turnover_rate"] is None else f"{s['turnover_rate']:.2f}",
                    "" if s["float_market_cap"] is None else f"{s['float_market_cap']:.0f}",
                    "" if s["seal_amount"] is None else f"{s['seal_amount']:.0f}",
                    "" if s["seal_to_cap_pct"] is None else f"{s['seal_to_cap_pct']:.2f}",
                    s["first_limit_up_time"],
                    s["last_limit_up_time"],
                    s["open_times"],
                    s["limit_up_type"],
                    s["high_days"],
                    s["reason"],
                    primary_boards.get(s["code"], ""),
                ]
            )


def build_markdown(report: dict[str, Any], max_themes: int = 20) -> str:
    """生成 Markdown 版涨停复盘（用于命令行输出）。"""
    meta = report["meta"]
    stats = report["stats"]
    lines = [f"# {meta.get('trade_date') or '最新交易日'} 涨停复盘", ""]
    lines += ["## 涨停逻辑摘要", ""]
    lines += [f"- {line}" for line in report["summary"]]
    lines += [
        "",
        "## 涨停原因 / 题材统计",
        "",
        "| 关键词 | 涨停家数 | 相关个股 |",
        "| --- | ---: | --- |",
    ]
    for t in report["themes"][:max_themes]:
        names = "、".join(x["name"] for x in t["stocks"][:8])
        if len(t["stocks"]) > 8:
            names += " 等"
        lines.append(f"| {t['keyword']} | {t['count']} | {names} |")
    if stats["theme_count"] > max_themes:
        lines.append(f"| …（共 {stats['theme_count']} 个关键词） | | |")

    lines += ["", "## 连板梯队", "", "| 高度 | 家数 | 个股 |", "| --- | ---: | --- |"]
    for level in report["ladder"]:
        names = "、".join(
            f"{x['name']}（{x['high_days']}）" for x in level["stocks"]
        )
        lines.append(f"| {level['label']} | {level['count']} | {names} |")

    lines += [
        "",
        "## 涨停名单",
        "",
        "| 代码 | 名称 | 连板 | 涨停类型 | 首次封板 | 开板次数 | 封单额 | 封单/流通市值 | 换手率 | 涨停原因 |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in report["stocks"]:
        lines.append(
            "| {code} | {name} | {high_days} | {limit_up_type} | {first} | {open_times} | {seal} | {ratio} | {turnover} | {reason} |".format(
                code=s["code"],
                name=s["name"],
                high_days=s["high_days"],
                limit_up_type=s["limit_up_type"] or "—",
                first=s["first_limit_up_time"] or "—",
                open_times=s["open_times"],
                seal=fmt_amount(s["seal_amount"]),
                ratio=fmt_pct(s["seal_to_cap_pct"]),
                turnover=fmt_pct(s["turnover_rate"]),
                reason=s["reason"] or "—",
            )
        )
    lines += ["", f"> {meta['note']}", ""]
    return "\n".join(lines)


def write_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
