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
    flatten_macro_for_prompt,
    flatten_news_for_prompt,
    verification_summary,
)

CN_TZ = timezone(timedelta(hours=8))
DEFAULT_API_BASE = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
HISTORY_KEEP_DAYS = 60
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
        fixed += '"'
    fixed = fixed.rstrip().rstrip(",")
    for opener in reversed(stack):
        fixed += "}" if opener == "{" else "]"
    return fixed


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
    candidates.append(_close_truncated_json(cleaned[start:]))
    for cand in candidates:
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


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


def sanitize_analysis(
    data: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    related_boards: list[dict[str, Any]],
) -> dict[str, Any]:
    """校验并裁剪 LLM 输出：观察池只能来自规则候选池，板块只能来自强相关板块。"""
    data = data if isinstance(data, dict) else {}
    candidate_by_code = {str(c.get("code")): c for c in candidates or []}
    board_names = {str(b.get("name")) for b in related_boards or []}

    logic_items = []
    for item in data.get("limit_up_logic") or []:
        if not isinstance(item, dict):
            continue
        theme = _as_text(item.get("theme"), 80)
        logic = _as_text(item.get("logic"), 800)
        if not theme and not logic:
            continue
        logic_items.append(
            {
                "theme": theme,
                "stocks": _as_str_list(item.get("stocks"), max_items=12, max_len=40),
                "logic": logic,
                "catalysts": _as_str_list(item.get("catalysts"), max_items=5, max_len=260),
                "evidence_status": _as_text(item.get("evidence_status"), 60),
                "sustainability": _as_text(item.get("sustainability"), 30),
                "risk": _as_text(item.get("risk"), 300),
            }
        )
        if len(logic_items) >= 12:
            break

    sector_items = []
    for item in data.get("sector_analysis") or []:
        if not isinstance(item, dict):
            continue
        board = _as_text(item.get("board"), 80)
        if board_names and board not in board_names:
            continue
        analysis = _as_text(item.get("analysis"), 800)
        if not analysis:
            continue
        sector_items.append(
            {
                "board": board,
                "analysis": analysis,
                "valuation_note": _as_text(item.get("valuation_note"), 300),
                "focus": _as_text(item.get("focus"), 300),
            }
        )
        if len(sector_items) >= 10:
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
                "risk": _as_text(item.get("risk"), 300),
                "change_pct": cand.get("change_pct"),
                "turnover_pct": cand.get("turnover_pct"),
                "float_market_cap_100m": cand.get("float_market_cap_100m"),
                "pe": cand.get("pe"),
                "pb": cand.get("pb"),
            }
        )
        if len(watchlist) >= 10:
            break

    return {
        "market_overview": _as_text(data.get("market_overview"), 1200),
        "macro_summary": _as_text(data.get("macro_summary"), 400),
        "limit_up_logic": logic_items,
        "sector_analysis": sector_items,
        "watchlist": watchlist,
        "review": _as_text(data.get("review"), 1000),
        "lesson": _as_text(data.get("lesson"), 500),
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
            "seal_cap_pct": s.get("seal_to_cap_pct"),
            "reason": s.get("reason"),
            "board": (primary_map.get(s["code"]) or {}).get("board"),
        }
        for s in all_stocks[:25]
    ]
    if len(all_stocks) > 25:
        stocks_fact.append({"_note": f"其余 {len(all_stocks) - 25} 只未列出，统计数字已含全部涨停股"})
    themes_fact = [
        {
            "keyword": t["keyword"],
            "count": t["count"],
            "stocks": [x.get("name") for x in (t.get("stocks") or [])[:6]],
        }
        for t in (report.get("themes") or [])[:10]
    ]
    boards_fact = []
    for b in (related_report.get("boards") or [])[:6]:
        val = b.get("valuation") or {}
        boards_fact.append(
            {
                "name": b.get("name") or "",
                "category": b.get("category") or "",
                "score": b.get("score", 0),
                "reason_score": b.get("reason_score", 0),
                "matched_keywords": b.get("matched_keywords"),
                "member_limitup_count": b.get("member_limitup_count", 0),
                "member_limitup_stocks": [x.get("name") for x in (b.get("member_limitup_stocks") or [])[:6]],
                "constituents_count": b.get("constituents_count"),
                "valuation": {
                    k: val.get(k)
                    for k in (
                        "pe_dynamic_median", "pb_median", "pe_percentile_5y", "pb_percentile_5y",
                        "profit_yoy_median_pct", "divergence", "date",
                    )
                },
                "top_gainers_not_limitup": [
                    {"name": x.get("name"), "change_pct": x.get("change_pct")}
                    for x in (b.get("top_gainers") or [])[:3]
                ],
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
            "pe": c.get("pe"),
            "pb": c.get("pb"),
            "net_profit_yoy_pct": c.get("net_profit_yoy_pct"),
            "strongest_board": c.get("primary_board"),
        }
        for c in (related_report.get("candidates") or [])[:12]
    ]
    facts = {
        "trade_date": trade_date,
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
    }
    system = (
        "你是A股涨停复盘的资料整理与研究助手。必须遵守：\n"
        "1. 只能依据用户输入的数据归纳，不得编造数据、涨幅、新闻或政策；没有数据支撑时写“数据未提供/待核实”。\n"
        "2. 初始涨停名单与原因标签来自同花顺，但你必须对照 theme_news_verification 与 news_headlines（全球多源新闻：Google News 中英文、同花顺公开新闻、新浪财经）逐题材核实原因："
        "在 evidence_status 中标注“多源公开信息提及/有公开信息提及/仅同花顺标签（未检索到公开信息）”，catalysts 必须引用 news_headlines 中的新闻标题、来源与时间；没有新闻支撑就写“仅同花顺标签，待核实”，不得臆造催化剂。\n"
        "3. 观察名单只能从 watchlist_candidates 中选择代码，不得虚构代码；最多选 8 只。\n"
        "4. sector_analysis 的 board 必须来自 strong_related_boards 的名称。\n"
        "5. 所有结论都是研究参考，不做收益承诺，不构成投资建议；要写明风险与后续观察条件。\n"
        "6. 输出必须精简以节省 token：market_overview 120-200字；limit_up_logic 最多 4 条（每条 logic ≤120字、catalysts ≤2 条、risk ≤40字）；sector_analysis 最多 4 条；watchlist 最多 5 只（logic ≤60字、trigger/risk 各 ≤30字）；review ≤120字；lesson ≤60字。\n"
        "7. 只输出一个 JSON 对象，不要输出 Markdown 或额外文字。\n"
        "JSON 结构：{\n"
        '  "market_overview": "当日涨停情绪与结构概述（150-300字）",\n'
        '  "limit_up_logic": [{"theme": "题材/主线名", "stocks": ["涨停股名称"], "logic": "为什么这些股票同属该逻辑（结合原因标签、连板结构、封单、多源新闻核实结果）", "catalysts": ["催化因素（必须引用 news_headlines 的标题+来源+时间；没有就写仅同花顺标签待核实）"], "evidence_status": "多源公开信息提及/有公开信息提及/仅同花顺标签（未检索到公开信息）", "sustainability": "高/中/低", "risk": "风险点"}],\n'
        '  "sector_analysis": [{"board": "强相关板块名", "analysis": "板块情况与涨停联动分析", "valuation_note": "结合PE/PB分位与盈利同比的估值说明", "focus": "后续跟踪要点"}],\n'
        '  "watchlist": [{"code": "候选代码", "name": "名称", "board": "所属强相关板块", "logic": "入选逻辑（仅基于给定数据）", "trigger": "后续观察条件", "risk": "风险"}],\n'
        '  "macro_summary": "美国科技/经济/政治、中国官方会议/部门政策与国际媒体涉华要闻对今日涨停题材的潜在影响（≤150字，仅基于 macro_headlines 标题，不得编造）",\n'
        '  "review": "对 history_feedback 中上一交易日观察名单命中情况、涨停晋级率、题材延续性的复盘",\n'
        '  "lesson": "可供下一交易日复盘使用的一条简短经验（只基于本次数据能验证的规律）"\n'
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
        max_tokens = int(env.get("LLM_MAX_TOKENS") or "2200")
    except ValueError:
        max_tokens = 2200
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.25,
        "max_tokens": max(500, min(max_tokens, 4000)),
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
        content = (
            (((data.get("choices") or [{}])[0]).get("message") or {}).get("content")
            if isinstance(data, dict)
            else ""
        )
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
    if global_news is not None:
        news = flatten_news_for_prompt(global_news, max_items=10)
        verification = verification_summary(global_news)
        macro_headlines = flatten_macro_for_prompt(global_news, per_category=2)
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
                              verification=verification, macro_headlines=macro_headlines)
    llm = call_llm(messages, env)
    now = datetime.now(CN_TZ).isoformat(timespec="seconds")
    status = "ok"
    error = None
    analysis = None
    if llm["ok"]:
        parsed = extract_json(llm.get("content") or "")
        if parsed is None:
            status = "error"
            error = "LLM 返回内容无法解析为 JSON"
        else:
            analysis = sanitize_analysis(
                parsed,
                related_report.get("candidates") or [],
                related_report.get("boards") or [],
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
