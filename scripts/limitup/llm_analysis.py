#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""涨停复盘 LLM 深度分析与每日复盘记忆（OpenAI 兼容接口）。

- 通过环境变量配置：LLM_API_KEY（必需，未配置时安全跳过）、LLM_API_BASE
  （默认 DeepSeek https://api.deepseek.com/v1，可换成任意 OpenAI 兼容服务）、LLM_MODEL
  （默认 deepseek-chat）、LLM_TIMEOUT（默认 90 秒）。
- 输出 JSON：市场概览、涨停原因解读、强相关板块分析、观察池推荐（只能从规则
  候选池中选，防止编造股票）、复盘与经验。
- 每日结果写入 data/limitup_ai_history.json，并在下一交易日自动核对前一日观察
  名单是否涨停、主线题材是否延续，把反馈写入下一次提示词，形成可核验的复盘记忆
  （不是训练模型权重）。

本模块输出为信息整理与研究参考，不构成投资建议。
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from global_news import (  # noqa: E402
    enrich_theme_activity_with_report,
    flatten_macro_for_prompt,
    flatten_news_for_prompt,
    theme_activity_index,
    theme_timeline_summary,
    verification_summary,
)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme_knowledge import match_knowledge  # noqa: E402

CN_TZ = timezone(timedelta(hours=8))
DEFAULT_API_BASE = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
HISTORY_KEEP_DAYS = 60
PROMPT_VERSION = 26
THS_NEWS_URL = "https://news.10jqka.com.cn/tapp/news/push/stock/"
NEWS_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def load_json(path: Path, default: Any) -> Any:
    if not path or not Path(path).exists():
        return default
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _close_truncated_json(snippet: str) -> str:
    """尝试补齐被 max_tokens 截断的 JSON（补引号与括号）。"""
    stack: list[str] = []
    in_str = False
    escape = False
    for ch in snippet:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()
    fixed = snippet
    if in_str:
        if escape:
            fixed = fixed[:-1]
        fixed += '"'
    fixed = fixed.rstrip().rstrip(",")
    for opener in reversed(stack):
        fixed += "}" if opener == "{" else "]"
    return fixed


def _repair_truncated_json(snippet: str) -> dict[str, Any] | None:
    """修复被 max_tokens 截断的 JSON：优先在最后一个完整成员处截断再补齐括号。"""
    commas: list[int] = []
    in_str = False
    escape = False
    for i, ch in enumerate(snippet):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == ",":
            commas.append(i)
    attempts = [snippet] + [snippet[:i] for i in reversed(commas[-120:])]
    for part in attempts:
        cand = _close_truncated_json(part)
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def extract_json(text: str) -> dict[str, Any] | None:
    """从 LLM 文本回复中提取 JSON 对象（兼容 ```json 代码块与截断修复）。"""
    if not text:
        return None
    cleaned = str(text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        return None
    end = cleaned.rfind("}")
    candidates = []
    if end > start:
        candidates.append(cleaned[start : end + 1])
    for cand in candidates:
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return _repair_truncated_json(cleaned[start:])


def _as_text(value: Any, max_len: int = 1200) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = "；".join(str(x) for x in value if x not in (None, ""))
    return str(value).strip()[:max_len]


def _as_str_list(value: Any, max_items: int = 8, max_len: int = 200) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for item in value:
        text = _as_text(item, max_len)
        if text:
            out.append(text)
        if len(out) >= max_items:
            break
    return out


def _val(v: Any) -> Any:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    return _as_text(v, 40)


_ACTIVITY_UNLIMITED_RE = re.compile(r"未涨停|涨幅居前")


def match_theme_activity(theme: str, theme_activity: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """把 LLM 输出的题材名匹配到主题材活跃记录（按最长命中词匹配，忽略“储能（压缩空气储能）”这类括注）。"""
    text = str(theme or "").strip()
    if not text or not theme_activity:
        return None
    best = None
    best_score = 0
    for act in theme_activity:
        if not isinstance(act, dict):
            continue
        tokens = [str(t) for t in ([act.get("keyword")] + list(act.get("group") or [])) if isinstance(t, str)]
        score = 0
        for tok in tokens:
            if len(tok) < 2:
                continue
            if tok in text or (len(text) >= 2 and text in tok):
                score = max(score, len(tok))
        if score > best_score:
            best_score = score
            best = act
    return best if best_score >= 2 else None


def _activity_hit_for_date(date_text: Any, hits_by_date: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """按日期（兼容 YYYY-MM-DD 与 MM-DD）查找该题材当日的实际涨停记录。"""
    raw = str(date_text or "").strip()
    day = raw[:10]
    if day in hits_by_date:
        return hits_by_date[day]
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})$", raw)
    if m:
        suffix = f"-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
        for key, hit in hits_by_date.items():
            if key.endswith(suffix):
                return hit
    return None


def _same_day(date_text: Any, day: str) -> bool:
    text = str(date_text or "").strip()
    if not day or not text:
        return False
    if text[:10] == day:
        return True
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})$", text)
    return bool(m and day.endswith(f"-{int(m.group(1)):02d}-{int(m.group(2)):02d}"))


def sanitize_analysis(
    data: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    related_boards: list[dict[str, Any]],
    extra_stocks: list[dict[str, Any]] | None = None,
    theme_activity: list[dict[str, Any]] | None = None,
    trade_date: str | None = None,
) -> dict[str, Any]:
    """校验并裁剪 LLM 输出：观察池只能来自规则候选池，板块只能来自强相关板块，产业链个股只能来自给定标的。

    theme_activity 提供了每个题材每日的实际涨停股明细时，news_chain 各日期与题材 stocks
    会按该日期真实涨停股强制回填，避免把当日/其他日期的涨停股套到历史日期上。
    """
    data = data if isinstance(data, dict) else {}
    candidate_by_code = {str(c.get("code")): c for c in candidates or []}
    board_names = {str(b.get("name")) for b in related_boards or []}
    allowed_names = {str(x.get("code")).zfill(6): str(x.get("name") or "") for x in extra_stocks or [] if x.get("code")}
    for b in related_boards or []:
        for x in (b.get("related_stocks") or []) + (b.get("member_limitup_stocks") or []) + (b.get("top_gainers") or []):
            if isinstance(x, dict) and x.get("code"):
                allowed_names.setdefault(str(x["code"]).zfill(6), str(x.get("name") or ""))
    for x in candidates or []:
        if isinstance(x, dict) and x.get("code"):
            allowed_names.setdefault(str(x["code"]).zfill(6), str(x.get("name") or ""))
    allowed_name_to_code = {}
    for c, n in allowed_names.items():
        if n:
            allowed_name_to_code.setdefault(n, c)

    def _fmt_stock(x: Any) -> dict[str, Any] | None:
        if not isinstance(x, dict):
            return None
        code = re.sub(r"\D", "", str(x.get("code") or ""))
        code = code.zfill(6) if code else ""
        name = _as_text(x.get("name"), 40)
        if not code and name in allowed_name_to_code:
            code = allowed_name_to_code[name]
        if not code or code not in allowed_names:
            return None
        return {
            "code": code,
            "name": name or allowed_names.get(code) or "",
            "role": _as_text(x.get("role"), 30),
            "note": _as_text(x.get("note"), 300),
        }

    latest_date = str(trade_date or "")[:10]
    logic_items = []
    for item in data.get("limit_up_logic") or []:
        if not isinstance(item, dict):
            continue
        theme = _as_text(item.get("theme"), 80)
        activity = match_theme_activity(theme, theme_activity)
        hits_by_date: dict[str, dict[str, Any]] = {}
        if activity:
            for h in activity.get("month_hits") or []:
                if isinstance(h, dict) and h.get("date"):
                    hits_by_date[str(h.get("date"))[:10]] = h
        raw_news_chain = [nc for nc in (item.get("news_chain") or []) if isinstance(nc, dict)]
        if not latest_date:
            full_dates = [
                str(nc.get("date") or "")[:10]
                for nc in raw_news_chain
                if re.match(r"^\d{4}-\d{2}-\d{2}", str(nc.get("date") or ""))
            ]
            if full_dates:
                latest_date = max(full_dates)
            elif hits_by_date:
                latest_date = max(hits_by_date)
        news_chain = []
        for nc in raw_news_chain:
            date_text = _as_text(nc.get("date"), 30)
            llm_stocks = [s for s in (_fmt_stock(x) for x in (nc.get("stocks") or [])) if s]
            stocks = llm_stocks
            if activity is not None:
                hit = _activity_hit_for_date(date_text, hits_by_date)
                details = []
                if hit:
                    raw_details = hit.get("stock_details") or hit.get("stocks") or []
                    for d in raw_details:
                        if isinstance(d, dict) and d.get("name"):
                            details.append(d)
                        elif isinstance(d, str) and d:
                            details.append({"name": d, "code": allowed_name_to_code.get(d, "")})
                is_latest = _same_day(date_text, latest_date)
                if details:
                    llm_by_code = {s["code"]: s for s in llm_stocks}
                    llm_by_name = {s["name"]: s for s in llm_stocks if s.get("name")}
                    enforced = []
                    for idx, d in enumerate(details[:6]):
                        code = re.sub(r"\D", "", str(d.get("code") or ""))
                        code = code.zfill(6) if code else ""
                        name = _as_text(d.get("name"), 40)
                        prev = llm_by_code.get(code) or llm_by_name.get(name)
                        role = ""
                        note = ""
                        if prev:
                            if prev.get("role") and not _ACTIVITY_UNLIMITED_RE.search(prev["role"]):
                                role = prev["role"]
                            note = prev.get("note") or ""
                        if not role:
                            role = "涨停龙头" if idx == 0 else "涨停跟风"
                        enforced.append({"code": code, "name": name, "role": role, "note": note})
                    if is_latest:
                        enforced_codes = {s["code"] for s in enforced}
                        for s in llm_stocks:
                            if _ACTIVITY_UNLIMITED_RE.search(s.get("role") or "") and s["code"] not in enforced_codes:
                                enforced.append(s)
                    stocks = enforced
                elif not is_latest:
                    # 该题材当天没有实际涨停记录：不要把其他日期的涨停股套到这一条
                    stocks = []
            news_chain.append(
                {
                    "date": date_text,
                    "event": _as_text(nc.get("event") or nc.get("title"), 300),
                    "source": _as_text(nc.get("source"), 50),
                    "role": _as_text(nc.get("role"), 30),
                    "market_reaction": _as_text(nc.get("market_reaction"), 300),
                    "is_peak": bool(nc.get("is_peak")) or "最强" in str(nc.get("role") or ""),
                    "chain_impact": _as_text(nc.get("chain_impact"), 300),
                    "stocks": stocks[:8],
                }
            )
        news_chain = news_chain[:12]
        industry_chain = [
            {
                "segment": _as_text(seg.get("segment"), 30),
                "description": _as_text(seg.get("description"), 500),
                "catalyst_dates": _as_str_list(seg.get("catalyst_dates"), max_items=8, max_len=80),
                "stocks": [s for s in (_fmt_stock(x) for x in (seg.get("stocks") or [])) if s][:8],
            }
            for seg in (item.get("industry_chain") or [])
            if isinstance(seg, dict)
        ][:5]
        if not theme and not news_chain and not industry_chain:
            continue
        raw_stocks = _as_str_list(item.get("stocks"), max_items=12, max_len=40)
        theme_stocks = raw_stocks
        if activity is not None:
            today_hit = hits_by_date.get(latest_date) if latest_date else None
            today_names = [
                str(d.get("name"))
                for d in ((today_hit or {}).get("stocks") or [])
                if isinstance(d, dict) and d.get("name")
            ]
            kept = [n for n in raw_stocks if n in allowed_name_to_code and n not in today_names]
            if today_names:
                theme_stocks = (today_names + kept)[:12]
            else:
                theme_stocks = kept or raw_stocks
        logic_items.append(
            {
                "theme": theme,
                "stocks": theme_stocks,
                "fermentation_start": _as_text(item.get("fermentation_start"), 400),
                "activity_level": _as_text(item.get("activity_level"), 30),
                "fermentation_active": bool(item.get("fermentation_active")) if item.get("fermentation_active") is not None else None,
                "news_chain": news_chain,
                "industry_chain": industry_chain,
            }
        )
        if len(logic_items) >= 8:
            break

    sector_items = []
    for item in data.get("sector_analysis") or []:
        if not isinstance(item, dict):
            continue
        board = _as_text(item.get("board"), 80)
        if board_names and board not in board_names:
            continue
        analysis = _as_text(item.get("analysis"), 1200)
        if not analysis:
            continue
        sector_items.append(
            {
                "board": board,
                "analysis": analysis,
                "related_stocks_5d": _as_text(item.get("related_stocks_5d"), 1200),
            }
        )
        if len(sector_items) >= 8:
            break

    watchlist = []
    seen: set[str] = set()
    dropped = 0
    for item in data.get("watchlist") or []:
        if not isinstance(item, dict):
            continue
        code = re.sub(r"\D", "", str(item.get("code") or ""))
        code = code.zfill(6) if code else ""
        if code not in candidate_by_code:
            dropped += 1
            continue
        if code in seen:
            continue
        seen.add(code)
        cand = candidate_by_code[code]
        board_text = _as_text(item.get("board"), 60)
        valid_boards = [b.get("name") for b in cand.get("boards") or []]
        if valid_boards and board_text not in valid_boards:
            board_text = cand.get("primary_board") or valid_boards[0]
        watchlist.append(
            {
                "code": code,
                "name": cand.get("name") or _as_text(item.get("name"), 40),
                "board": board_text or cand.get("primary_board") or "",
                "logic": _as_text(item.get("logic"), 500),
                "trigger": _as_text(item.get("trigger"), 300),
                "change_pct": cand.get("change_pct"),
                "turnover_pct": cand.get("turnover_pct"),
                "float_market_cap_100m": cand.get("float_market_cap_100m"),
                "pe": cand.get("pe"),
                "pb": cand.get("pb"),
            }
        )
        if len(watchlist) >= 8:
            break

    return {
        "market_overview": _as_text(data.get("market_overview"), 1500),
        "macro_summary": _as_text(data.get("macro_summary"), 1000),
        "limit_up_logic": logic_items,
        "sector_analysis": sector_items,
        "watchlist": watchlist,
        "review": _as_text(data.get("review"), 1000),
        "lesson": _as_text(data.get("lesson"), 400),
        "dropped_watchlist_codes": dropped,
    }


def build_feedback(
    ai_history: dict[str, Any],
    limitup_history: dict[str, Any],
    trade_date: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    """更新上一交易日 AI 观察名单的次日验证，并汇总近期涨停晋级率与题材延续性。"""
    now = datetime.now(CN_TZ).isoformat(timespec="seconds")
    days = ai_history.setdefault("days", {})
    today_codes = {s["code"] for s in report.get("stocks") or []}
    today_theme_counts = {t["keyword"]: t["count"] for t in report.get("themes") or []}

    prev_dates = sorted(d for d in days if d < trade_date)
    if prev_dates:
        prev_date = prev_dates[-1]
        prev = days[prev_date]
        watch = prev.get("watchlist") or []
        hits = [w for w in watch if w.get("code") in today_codes]
        themes_prev = prev.get("top_themes") or []
        continued = [
            {
                "keyword": t.get("keyword"),
                "prev_count": t.get("count"),
                "today_count": today_theme_counts.get(t.get("keyword"), 0),
            }
            for t in themes_prev
            if today_theme_counts.get(t.get("keyword"), 0) > 0
        ]
        prev["evaluation"] = {
            "next_trade_date": trade_date,
            "watchlist_size": len(watch),
            "hit_count": len(hits),
            "hit_rate": round(len(hits) / len(watch), 4) if watch else None,
            "hits": [{"code": w.get("code"), "name": w.get("name")} for w in hits],
            "theme_continuation": continued[:8],
            "evaluated_at": now,
        }

    # 涨停晋级率：相邻两个交易日涨停名单的交集 / 前一日涨停数
    hist_days = limitup_history.get("days") or {}
    dates = sorted(d for d in hist_days if d <= trade_date)
    promotions = []
    for prev, cur in zip(dates, dates[1:]):
        pstocks = hist_days[prev].get("stocks") or []
        cstocks = hist_days[cur].get("stocks") or []
        pset = {s.get("code"): s.get("name") for s in pstocks if isinstance(s, dict) and s.get("code")}
        cset = {s.get("code") for s in cstocks if isinstance(s, dict) and s.get("code")}
        if not pset:
            continue
        promoted = [c for c in pset if c in cset]
        promotions.append(
            {
                "prev_date": prev,
                "date": cur,
                "prev_total": len(pset),
                "promoted_count": len(promoted),
                "promotion_rate_pct": round(len(promoted) / len(pset) * 100, 1),
                "promoted": [{"code": c, "name": pset[c]} for c in promoted[:20]],
            }
        )
    reviews = []
    for d in sorted(days)[-5:]:
        entry = days[d]
        if entry.get("evaluation"):
            reviews.append(
                {
                    "trade_date": d,
                    "model": entry.get("model"),
                    "evaluation": entry["evaluation"],
                    "lesson": entry.get("lesson") or "",
                }
            )
    previous_lesson = ""
    if prev_dates:
        previous_lesson = days[prev_dates[-1]].get("lesson") or ""
    return {
        "promotions": promotions[-5:],
        "ai_watchlist_reviews": reviews,
        "previous_lesson": previous_lesson,
    }


def fetch_theme_news(
    keywords: list[str],
    stock_names: list[str],
    max_items: int = 15,
    pages: int = 4,
    timeout: float = 12,
) -> list[dict[str, Any]]:
    """抓取同花顺公开新闻快讯，按题材关键词/涨停股名过滤标题，供 LLM 参考。"""
    needles = []
    for value in list(keywords or []) + list(stock_names or []):
        text = str(value or "").strip()
        stripped = re.sub(r"(概念股|概念|板块)$", "", text)
        for v in (text, stripped):
            if len(v) >= 2 and v not in needles:
                needles.append(v)
    if not needles:
        return []
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in range(1, max(1, pages) + 1):
        try:
            resp = requests.get(
                THS_NEWS_URL,
                params={"page": page, "tag": "", "track": "website"},
                headers={"User-Agent": NEWS_UA, "Referer": "https://news.10jqka.com.cn/"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                break
            payload = resp.json()
            items = (((payload or {}).get("data") or {}).get("list")) or []
        except Exception:
            break
        if not items:
            break
        for raw in items:
            if not isinstance(raw, dict):
                continue
            title = str(raw.get("title") or raw.get("name") or "").strip()
            summary = str(raw.get("summary") or raw.get("digest") or "").strip()
            text = f"{title} {summary}"
            if not title or not any(n in text for n in needles):
                continue
            key = title[:80]
            if key in seen:
                continue
            seen.add(key)
            rtime = raw.get("rtime") or raw.get("ctime") or raw.get("time")
            if rtime is not None and str(rtime).isdigit() and len(str(rtime)) >= 9:
                try:
                    rtime = datetime.fromtimestamp(int(str(rtime)[:10]), CN_TZ).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    rtime = str(rtime)
            found.append(
                {
                    "time": str(rtime)[:40] if rtime is not None else "",
                    "title": title[:180],
                    "summary": summary[:220],
                    "url": str(raw.get("url") or raw.get("link") or "")[:300],
                    "source": "同花顺公开新闻",
                }
            )
            if len(found) >= max_items:
                return found
    return found


def build_messages(
    trade_date: str,
    report: dict[str, Any],
    related_report: dict[str, Any],
    feedback: dict[str, Any],
    news: list[dict[str, Any]],
    verification: list[dict[str, Any]] | None = None,
    macro_headlines: list[dict[str, Any]] | None = None,
    theme_timelines: list[dict[str, Any]] | None = None,
    theme_knowledge: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """把当日涨停/板块/候选/历史反馈/新闻压缩为 LLM 提示词。"""
    stats = report.get("stats") or {}
    primary_map = related_report.get("stock_primary_boards") or {}
    all_stocks = sorted(
        report.get("stocks") or [],
        key=lambda s: (-(s.get("boards") or 0), -(s.get("seal_amount") or 0), s.get("code") or ""),
    )
    stocks_fact = [
        {
            "code": s["code"],
            "name": s["name"],
            "high_days": s.get("high_days"),
            "type": s.get("limit_up_type"),
            "first": s.get("first_limit_up_time"),
            "seal_amount_yi": round((s.get("seal_amount") or 0) / 1e8, 2) if s.get("seal_amount") is not None else None,
            "seal_cap_pct": s.get("seal_to_cap_pct"),
            "open_times": s.get("open_times"),
            "turnover_rate": s.get("turnover_rate"),
            "reason": s.get("reason"),
            "board": (primary_map.get(s["code"]) or {}).get("board"),
        }
        for s in all_stocks[:30]
    ]
    if len(all_stocks) > 30:
        stocks_fact.append({"_note": f"其余 {len(all_stocks) - 30} 只未列出，统计数字已含全部涨停股"})
    themes_fact = [
        {
            "keyword": t["keyword"],
            "count": t["count"],
            "stocks": [x.get("name") for x in (t.get("stocks") or [])[:8]],
        }
        for t in (report.get("themes") or [])[:12]
    ]
    boards_fact = []
    for b in (related_report.get("boards") or [])[:8]:
        rel_stocks = []
        for rs in b.get("related_stocks") or []:
            hist = rs.get("five_day") or {}
            rel_stocks.append(
                {
                    "code": rs.get("code"),
                    "name": rs.get("name"),
                    "role": rs.get("role"),
                    "high_days": rs.get("high_days") or "",
                    "today_change": rs.get("today_change"),
                    "five_day_daily": [
                        {"date": d.get("date"), "chg": d.get("change_pct")}
                        for d in (hist.get("daily") or [])
                    ],
                    "five_day_total_pct": hist.get("total_pct"),
                    "up_days": hist.get("up_days"),
                    "down_days": hist.get("down_days"),
                }
            )
        boards_fact.append(
            {
                "name": b.get("name") or "",
                "category": b.get("category") or "",
                "score": b.get("score", 0),
                "reason_score": b.get("reason_score", 0),
                "matched_keywords": b.get("matched_keywords"),
                "member_limitup_count": b.get("member_limitup_count", 0),
                "member_limitup_stocks": [x.get("name") for x in (b.get("member_limitup_stocks") or [])[:8]],
                "constituents_count": b.get("constituents_count"),
                "index": {
                    "latest_date": (b.get("index") or {}).get("latest_date"),
                    "change_pct": (b.get("index") or {}).get("change_pct"),
                },
                "top_gainers_not_limitup": [
                    {"name": x.get("name"), "change_pct": x.get("change_pct")}
                    for x in (b.get("top_gainers") or [])[:5]
                ],
                "related_stocks": rel_stocks,
            }
        )
    candidates_fact = [
        {
            "rank": c.get("rank"),
            "code": c.get("code"),
            "name": c.get("name"),
            "change_pct": c.get("change_pct"),
            "turnover_pct": c.get("turnover_pct"),
            "float_market_cap_100m": c.get("float_market_cap_100m"),
            "strongest_board": c.get("primary_board"),
        }
        for c in (related_report.get("candidates") or [])[:12]
    ]
    # 必须覆盖的题材分组：以「每只涨停股的最强相关板块」为依据，保证每只涨停股的板块都被分析到
    timeline_groups = [
        [str(x) for x in (tl.get("group") or []) if x]
        for tl in (theme_timelines or [])
    ]

    def _group_for_name(name: str) -> list[str]:
        tokens = {name}
        best = []
        for grp in timeline_groups:
            if any(tok == g or tok in g or g in tok for tok in tokens for g in grp if len(g) >= 2 and len(tok) >= 2):
                if len(grp) > len(best):
                    best = grp
        return best or [name]

    primary_map = related_report.get("stock_primary_boards") or {}
    sector_stats: dict[str, dict[str, Any]] = {}
    for s in report.get("stocks") or []:
        info = primary_map.get(s.get("code")) or {}
        bname = str(info.get("board") or "").strip()
        if not bname:
            continue
        rec = sector_stats.setdefault(bname, {"board": bname, "stock_count": 0, "stocks": [], "via": info.get("via")})
        rec["stock_count"] += 1
        rec["stocks"].append(s.get("name") or s.get("code"))
    sectors_sorted = sorted(sector_stats.values(), key=lambda x: (-x["stock_count"], x["board"]))[:10]
    must_cover: list[list[str]] = []
    seen_groups: set[tuple[str, ...]] = set()
    for rec in sectors_sorted:
        grp = _group_for_name(rec["board"])
        key = tuple(sorted(grp))
        if key in seen_groups:
            continue
        seen_groups.add(key)
        must_cover.append(grp)
    if not must_cover:
        for b in (related_report.get("boards") or [])[:6]:
            grp = _group_for_name(str(b.get("name") or ""))
            key = tuple(sorted(grp))
            if key not in seen_groups:
                seen_groups.add(key)
                must_cover.append(grp)
    must_cover_sectors = sectors_sorted
    facts = {
        "trade_date": trade_date,
        "must_cover_sectors": must_cover_sectors,
        "must_cover_theme_groups": must_cover,
        "stats": {
            "total": stats.get("total"),
            "first_board": stats.get("first_board"),
            "multi_board": stats.get("multi_board"),
            "max_board": stats.get("max_board"),
            "limit_up_type_counts": stats.get("limit_up_type_counts"),
            "early_seal_count": stats.get("early_seal_count"),
            "reopened_count": stats.get("reopened_count"),
            "comparison": stats.get("comparison"),
        },
        "limit_up_stocks": stocks_fact,
        "reason_keyword_stats": themes_fact,
        "strong_related_boards": boards_fact,
        "watchlist_candidates": candidates_fact,
        "history_feedback": {
            "promotions": [
                {k: p.get(k) for k in ("date", "prev_date", "prev_total", "promoted_count", "promotion_rate_pct")}
                for p in (feedback or {}).get("promotions", [])[-3:]
            ],
            "previous_lesson": (feedback or {}).get("previous_lesson"),
            "ai_watchlist_reviews": [
                {
                    "trade_date": r.get("trade_date"),
                    "watchlist_size": (r.get("evaluation") or {}).get("watchlist_size"),
                    "hit_count": (r.get("evaluation") or {}).get("hit_count"),
                }
                for r in (feedback or {}).get("ai_watchlist_reviews", [])[-2:]
            ],
        },
        "theme_news_verification": verification or [],
        "news_headlines": news,
        "macro_headlines": macro_headlines or [],
        "theme_timelines": theme_timelines or [],
        "theme_knowledge": theme_knowledge or [],
    }
    system = (
        "你是A股涨停复盘的垂直研究助手。分析流程固定为：涨停股 → 最强相关板块 → 最近一轮发酵时间轴（新闻链）→ 产业链（上游/中游/下游 + 最强相关标的）。必须遵守：\n"
        "1. 只能依据用户输入的数据归纳，不得编造数据、涨幅、新闻、政策或股票代码；没有数据支撑时写“数据未提供/待核实”。\n"
        "2. 初始涨停名单与原因标签来自同花顺；news_headlines 与 theme_timelines 仅用于整理发酵时间轴/新闻链；不要输出 logic、chain_analysis、sector_performance、related_stocks、fermentation_stages、strongest_fermentation_point、core_catalyst、strongest_catalyst、catalysts、us_market_linkage、evidence_status 等多余字段。\n"
        "3. 每条 limit_up_logic 只输出以下字段：theme、stocks、fermentation_active、activity_level、fermentation_start、news_chain、industry_chain。\n"
        "3.4 当 theme_timelines 显示题材最近有发酵（fermentation_active=true / activity_level=活跃发酵或零星发酵）时，必须整理两条链："
        "① news_chain：按时间顺序整理**近一个月完整的「发酵时间轴/新闻链」**（最多 10 条），必须覆盖 theme_timelines.timeline 与 theme_knowledge.key_catalysts 中的关键日期事件（如 11-27 起点、11-30、12-01、12-02、12-03 高潮等），"
        "每条 {date, event: 催化新闻/事件（最强发酵点条目前加“★最强发酵点：”）, source, role: 起点/首次发酵/发酵/★最强发酵点/延续/最新（最强发酵点 role 写“★最强发酵点”且 is_peak=true）, market_reaction: 当日A股市场表现（涨停N只/最高M板/代表涨停股、龙头连板高度/封单/换手/首封时间等涨停逻辑、板块指数涨跌及涨幅居前未涨停股，引用 month_hits、strongest_point、strong_related_boards 等输入数据，不得编造，无数据写“市场数据未提供”）, is_peak: true/false, chain_impact: 该事件影响的产业链环节（上游/中游/下游）及传导逻辑, stocks: [{code, name, role: 涨停龙头/涨停跟风/涨幅居前未涨停等, note: 仅最新一条和★最强发酵点标的写最近5个交易日涨跌（5日累计涨跌、阳线/阴线天数、关键日期走势、相对板块强弱），引用 strong_related_boards.related_stocks，不得编造}] 相关标的}，"
        "必须把发酵阶段、涨停逻辑、产业链分析、整体板块涨跌情况、最相关标的最近5个交易日涨跌全部整合进时间轴：每条时间轴记录同时写明事件催化、当日市场表现与龙头特征、产业链传导逻辑；相关标的的5日涨跌表现写入最新一条（必要时加★最强发酵点条）的 stocks[].note，最新条目覆盖核心相关标的 3-5 只，其余条目 stocks 只写 code/name/role、不写 note；板块指数涨跌与指数弱个股强等整体结论写入最新一条或对应日期条目的 market_reaction（不再单独输出阶段/逻辑/板块涨跌/最相关标的5日涨跌等字段）；"
        "**每条 event 必须具体写出发酵的新闻催化内容**：从 theme_timelines.timeline（或 theme_knowledge.key_catalysts）中该日期前后（±1天）的新闻里选取最相关 1-2 条，写明“媒体/机构：具体事件或政策要点”（如报道了什么攻击事件、哪家机构发布什么报告/政策、哪些科技巨头呼吁什么），source 写对应媒体名；"
        "禁止用“XX概念启动/板块发酵/再度活跃/走强/掀涨停潮”等空泛概括代替新闻，也不要把涨停股名单当作 event（涨停名单放 market_reaction）；"
        "若该日期在 theme_timelines.timeline 中确实没有对应新闻，event 写“无明确新闻催化（仅涨停数据异动）”，source 写“同花顺涨停数据”；"
        "来源只能是 theme_timelines.timeline 或 theme_knowledge.key_catalysts，不得编造日期或新闻；"
        "② industry_chain：列出【上游、中游、下游】3 个环节，每环节 {segment, description, catalyst_dates: 该环节对应的关键催化日期/事件（引用 news_chain）, stocks: [{code,name,role}]}，"
        "让产业链也沿着发酵时间链路展示：每个环节标注它在时间轴的哪些日期被催化、对应哪些最强相关标的；"
        "stocks 只能使用输入中出现的涨停股、strong_related_boards.related_stocks/top_gainers 或 watchlist_candidates 里的代码/名称，不得虚构代码；"
        "**每条 news_chain 的 stocks 必须与该日期实际涨停股一致**：历史日期只能写 theme_timelines.limitup_activity.month_hits 中同日期记录的股票（即该日期该题材真实涨停的股票），"
        "严禁把当日 trade_date 的涨停股、strong_related_boards.related_stocks 或当日连板龙头套用到历史日期（例如 11-30 条目只能写 month_hits 里 11-30 记录的股票）；"
        "某日期在 month_hits 中没有涨停记录时 stocks 写空数组；最新一条（trade_date）的股票同样以 month_hits 中 trade_date 当日记录为准，可额外加入 strong_related_boards.related_stocks 中 role=涨幅居前未涨停 的股票；"
        "limit_up_logic[].stocks 必须是当日（trade_date）该题材实际涨停股：优先使用该题材 month_hits 中 trade_date 当日记录的股票（不得漏掉涨停原因命中该题材关键词的涨停股），当日无记录时再从 must_cover_sectors / strong_related_boards 中该题材的 member_limitup_stocks 选取；"
        "若近期无明显发酵（activity_level=近期无明显发酵）则 news_chain 写空数组、industry_chain 仍按可获得数据整理并注明待核实。"
        "3.5 每个题材**只需梳理最近一轮发酵**（theme_timelines.timeline 与 limitup_activity.month_hits 已按最近一轮过滤，latest_round.start_date/end_date 为这一轮的起止日期，最多允许间隔7天的断点合并）："
        "month_hits 每条的 stocks 就是该日期该题材实际涨停股名单，写 news_chain 时按日期照抄对应 stocks，不得替换成其他日期的涨停股；"
        "fermentation_start、news_chain 都必须落在这一轮内，不要混入更早的旧轮次；"
        "theme_timelines.latest_round 给出这一轮的起止、活跃日期与涨停数。"
        "fermentation_start 必须写近一个月发酵起点（使用 timeline 最早日期或 limitup_activity.month_first_date，并注明触发事件；若有更早历史可补充“历史更早 X 已出现”，其中 X 只能用 limitup_activity.first_date），禁止编造日期；"
        "注意同一产业链/同义关键词（如抗量子密码/后量子密码/量子安全/量子科技，网络安全/AI安全/数据安全）需合并分析（theme_timelines.limitup_activity.group 已给出同组关键词与合并后的近月活跃日期）。"
        "最强发酵点直接写在发酵时间轴对应条目上（不要单独输出其他字段）：该条 role 写“★最强发酵点”、is_peak=true，event 以“★最强发酵点：日期（涨停N只/最高M板，附近新闻：...）”开头，market_reaction 写明当日涨停家数为近月峰值、多源新闻集中报道、情绪与资金共振等依据；"
        "只能依据 theme_timelines 数据归纳，数据不足写“数据未提供/待核实”，不得编造历史。\n"
        "3.6 如果输入提供了 theme_knowledge（研究知识库，含产业链分层、政策期限、研究公司名单），必须结合它补充 industry_chain（产业链环节与相关标的），"
        "但必须标注为“研究资料/背景知识”，不得写成已中标、已获订单或已形成收入。\n"
        "4. 不要输出任何风险提示字段；不要分析板块基本面（PE/PB、净利同比、估值分位、估值+盈利背离一律不写）。\n"
        "5. 分析以「每只涨停股的最强相关板块」为起点（must_cover_sectors 列出当日所有涨停股的最强相关板块及对应涨停股，股票表里 board 字段也是该股最强相关板块）；"
        "limit_up_logic 必须覆盖 must_cover_theme_groups 中的全部分组（同组同义词合并写一条，例如 量子科技/抗量子密码/后量子密码 合并，网络安全/AI安全/数据安全 合并；不得遗漏任何分组），不要输出多余的组；"
        "sector_analysis 可省略（最多 2 条）；watchlist 最多 5 只，只能从 watchlist_candidates 中选代码，不写风险字段。\n"
        "6. 输出精炼以防截断：must_cover_sectors 中 stock_count≤1 的小板块用精简模式（news_chain最多4条、market_reaction ≤60字、stocks 仅最新条目2只且 note≤35字、industry_chain 每环节 stocks 最多2只）；"
        "market_overview 100-150字；news_chain 最多 8 条（每条 event ≤50字、market_reaction ≤70字、chain_impact ≤35字；stocks 每条最多2只，仅最新一条最多4只且 note ≤40字）；"
        "industry_chain 每环节 description ≤80字、stocks 最多 3 只；watchlist logic ≤50字、trigger ≤30字；macro_summary 100-150字；review 60-100字；lesson ≤50字。\n"
        "7. 只输出一个 JSON 对象，不要输出 Markdown 或额外文字。\n"
        "JSON 结构：{\n"
        '  "market_overview": "当日涨停情绪与结构概述",\n'
        '  "limit_up_logic": [{"theme": "主线名", "stocks": ["涨停股名称"], '
        '"fermentation_active": true, "activity_level": "活跃发酵/零星发酵/近期无明显发酵", '
        '"fermentation_start": "近一个月发酵起点 + 触发事件（可注明历史更早日期）", '
        '"news_chain": [{"date": "日期", "event": "具体催化新闻（媒体/机构：事件或政策要点；最强发酵点条目前加★最强发酵点：）", "source": "来源媒体", "role": "起点/首次发酵/发酵/★最强发酵点/延续/最新", "market_reaction": "当日市场表现（涨停N只/最高M板/代表股、龙头连板/封单/换手、板块指数涨跌与领涨未涨停股）", "is_peak": true, "chain_impact": "影响的上/中/下游环节与传导逻辑", "stocks": [{"code": "代码", "name": "名称", "role": "涨停龙头/涨停跟风/涨幅居前未涨停", "note": "最近5个交易日涨跌：5日累计、阳线数、关键日走势、相对强弱"}]}], '
        '"industry_chain": [{"segment": "上游/中游/下游", "description": "环节说明", "catalyst_dates": ["关键催化日期/事件"], "stocks": [{"code": "代码", "name": "名称", "role": "龙头/跟风/未涨停"}]}]}],\n'
        '  "sector_analysis": [{"board": "强相关板块名", "analysis": "板块整体分析", "related_stocks_5d": "最相关标的5日涨跌汇总"}],\n'
        '  "watchlist": [{"code": "候选代码", "name": "名称", "board": "所属强相关板块", "logic": "入选逻辑", "trigger": "后续观察条件"}],\n'
        '  "macro_summary": "最近24小时中国国务院/央行/财政部/证监会等部门与美股政治/经济/科技/产业最相关新闻对今日涨停题材的影响（只基于 macro_headlines）",\n'
        '  "review": "对 history_feedback 的复盘",\n'
        '  "lesson": "可供下一交易日使用的简短经验"\n'
        "}"
    )
    user = (
        f"请基于以下 {trade_date} 涨停复盘数据完成分析并输出 JSON：\n"
        + json.dumps(facts, ensure_ascii=False)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def call_llm(messages: list[dict[str, str]], env: dict[str, str] | None = None) -> dict[str, Any]:
    """调用 OpenAI 兼容的 chat completions 接口；未配置密钥时安全跳过。"""
    env = env if env is not None else os.environ
    api_key = (env.get("LLM_API_KEY") or "").strip()
    base = (env.get("LLM_API_BASE") or "").strip() or DEFAULT_API_BASE
    model = (env.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL
    if base.endswith("/chat/completions"):
        url = base
    else:
        url = base.rstrip("/") + "/chat/completions"
    if not api_key:
        return {
            "ok": False,
            "skipped": True,
            "error": "未配置 LLM_API_KEY，已跳过 LLM 分析",
            "model": model,
            "endpoint": url,
            "content": "",
        }
    try:
        timeout = float(env.get("LLM_TIMEOUT") or "90")
    except ValueError:
        timeout = 90.0
    try:
        max_tokens = int(env.get("LLM_MAX_TOKENS") or "8192")
    except ValueError:
        max_tokens = 8192
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.25,
        "max_tokens": max(600, min(max_tokens, 8192)),
        "stream": False,
    }
    if str(env.get("LLM_JSON_MODE", "1")) != "0":
        payload["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code in (400, 422) and "response_format" in resp.text:
            payload.pop("response_format", None)
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            body = resp.text[:300].replace("\n", " ")
            return {
                "ok": False,
                "skipped": False,
                "error": f"LLM 接口 HTTP {resp.status_code}: {body}",
                "model": model,
                "endpoint": url,
                "content": "",
            }
        try:
            data = resp.json()
        except ValueError:
            body = resp.text[:200].replace("\n", " ")
            return {
                "ok": False,
                "skipped": False,
                "error": f"LLM 接口返回非 JSON（HTTP {resp.status_code}）: {body}",
                "model": model,
                "endpoint": url,
                "content": "",
            }
        choice = (data.get("choices") or [{}])[0] if isinstance(data, dict) else {}
        content = ((choice.get("message") or {}).get("content")) if isinstance(choice, dict) else ""
        finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        if not content:
            return {
                "ok": False,
                "skipped": False,
                "error": "LLM 返回内容为空",
                "model": model,
                "endpoint": url,
                "content": "",
            }
        return {
            "ok": True,
            "skipped": False,
            "error": None,
            "model": model,
            "endpoint": url,
            "content": str(content),
            "finish_reason": finish_reason,
            "content_length": len(str(content)),
        }
    except Exception as exc:  # noqa: BLE001 - 外部接口失败不应阻断页面发布
        return {
            "ok": False,
            "skipped": False,
            "error": f"LLM 请求失败: {type(exc).__name__}: {exc}",
            "model": model,
            "endpoint": url,
            "content": "",
        }


def run_ai_analysis(
    trade_date: str,
    report: dict[str, Any],
    related_report: dict[str, Any],
    history_path: Path,
    limitup_history_path: Path,
    output_path: Path,
    env: dict[str, str] | None = None,
    fetch_news: bool = True,
    global_news: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行每日 LLM 分析、更新复盘记忆并写出 ai_analysis.json。"""
    env = env if env is not None else os.environ
    history_path = Path(history_path)
    limitup_history_path = Path(limitup_history_path)
    output_path = Path(output_path)
    ai_history = load_json(history_path, {"meta": {"note": "每日涨停复盘 LLM 分析与次日验证记忆"}, "days": {}})
    if not isinstance(ai_history, dict) or not isinstance(ai_history.get("days"), dict):
        ai_history = {"meta": {"note": "每日涨停复盘 LLM 分析与次日验证记忆"}, "days": {}}
    limitup_history = load_json(limitup_history_path, {"days": {}})
    if not isinstance(limitup_history, dict):
        limitup_history = {"days": {}}

    feedback = build_feedback(ai_history, limitup_history, trade_date, report)

    news: list[dict[str, Any]] = []
    verification: list[dict[str, Any]] = []
    macro_headlines: list[dict[str, Any]] = []
    theme_timelines: list[dict[str, Any]] = []
    theme_activity: list[dict[str, Any]] = []
    knowledge_keywords = [s.get("reason") for s in report.get("stocks") or []] + [
        t.get("keyword") for t in report.get("themes") or []
    ] + [x for b in related_report.get("boards") or [] for x in ([b.get("name")] + list(b.get("matched_keywords") or []))]
    matched_knowledge = match_knowledge([k for k in knowledge_keywords if k])
    if global_news is not None:
        news = flatten_news_for_prompt(global_news, max_items=24)
        verification = verification_summary(global_news)
        macro_headlines = flatten_macro_for_prompt(global_news, per_category=2)
        theme_timelines = theme_timeline_summary(global_news, max_events=18)
        theme_activity = enrich_theme_activity_with_report(theme_activity_index(global_news), report, trade_date)
    elif fetch_news and str(env.get("LLM_FETCH_NEWS", "1")) != "0":
        top_keywords = [t["keyword"] for t in (report.get("themes") or [])[:10]]
        names = [s["name"] for s in (report.get("stocks") or [])[:12]]
        news = fetch_theme_news(top_keywords, names, max_items=10)

    # 同一交易日已有成功分析时直接复用，避免重复调用消耗 token
    if str(env.get("LLM_FORCE", "0")) != "1":
        existing = load_json(output_path, None)
        if (
            isinstance(existing, dict)
            and (existing.get("meta") or {}).get("trade_date") == trade_date
            and (existing.get("meta") or {}).get("status") == "ok"
            and (existing.get("meta") or {}).get("prompt_version") == PROMPT_VERSION
            and existing.get("analysis")
        ):
            existing["feedback"] = feedback
            existing.setdefault("meta", {})["reused_existing"] = True
            save_json(output_path, existing)
            day = ai_history.setdefault("days", {}).setdefault(trade_date, {})
            if not day.get("watchlist") and existing["analysis"].get("watchlist"):
                day.update(
                    {
                        "trade_date": trade_date,
                        "model": existing["meta"].get("model"),
                        "generated_at": existing["meta"].get("generated_at"),
                        "top_themes": [
                            {"keyword": t["keyword"], "count": t["count"]}
                            for t in (report.get("themes") or [])[:8]
                        ],
                        "watchlist": [
                            {"code": w["code"], "name": w["name"], "board": w.get("board") or ""}
                            for w in existing["analysis"].get("watchlist") or []
                        ],
                        "lesson": existing["analysis"].get("lesson") or "",
                    }
                )
            save_json(history_path, ai_history)
            return existing

    messages = build_messages(trade_date, report, related_report, feedback, news,
                              verification=verification, macro_headlines=macro_headlines,
                              theme_timelines=theme_timelines, theme_knowledge=matched_knowledge)
    llm = call_llm(messages, env)
    now = datetime.now(CN_TZ).isoformat(timespec="seconds")
    status = "ok"
    error = None
    analysis = None
    if llm["ok"]:
        parsed = extract_json(llm.get("content") or "")
        if parsed is None:
            status = "error"
            fr = llm.get("finish_reason")
            suffix = f"（finish_reason={fr}，输出长度 {llm.get('content_length')}）" if fr or llm.get("content_length") else ""
            error = "LLM 返回内容无法解析为 JSON" + suffix
        else:
            analysis = sanitize_analysis(
                parsed,
                related_report.get("candidates") or [],
                related_report.get("boards") or [],
                extra_stocks=report.get("stocks") or [],
                theme_activity=theme_activity,
                trade_date=trade_date,
            )
    elif llm.get("skipped"):
        status = "skipped"
        error = llm.get("error")
    else:
        status = "error"
        error = llm.get("error")

    result = {
        "meta": {
            "trade_date": trade_date,
            "generated_at": now,
            "status": status,
            "error": error,
            "model": llm.get("model"),
            "endpoint": llm.get("endpoint"),
            "prompt_version": PROMPT_VERSION,
            "news_count": len(news),
            "verification_count": len(verification),
            "note": (
                "LLM 分析仅基于当日同花顺涨停池、强相关板块估值快照、规则候选池、公开新闻标题与历史复盘反馈整理，"
                "不是预测，不构成投资建议。"
            ),
        },
        "analysis": analysis,
        "feedback": feedback,
    }
    save_json(output_path, result)

    if status == "ok" and analysis is not None:
        days = ai_history.setdefault("days", {})
        days[trade_date] = {
            "trade_date": trade_date,
            "model": llm.get("model"),
            "generated_at": now,
            "top_themes": [
                {"keyword": t["keyword"], "count": t["count"]}
                for t in (report.get("themes") or [])[:8]
            ],
            "watchlist": [
                {"code": w["code"], "name": w["name"], "board": w.get("board") or ""}
                for w in analysis.get("watchlist") or []
            ],
            "lesson": analysis.get("lesson") or "",
        }
    # 历史记录保留最近 HISTORY_KEEP_DAYS 个交易日
    days = ai_history.get("days") or {}
    keep = sorted(days)[-HISTORY_KEEP_DAYS:]
    ai_history["days"] = {d: days[d] for d in keep}
    save_json(history_path, ai_history)
    return result
