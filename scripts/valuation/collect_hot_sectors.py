#!/usr/bin/env python3
"""抓取每日大涨板块，生成初步原因分析与最相关的 5 个标的。

数据来源：
- 板块当日涨跌幅：同花顺板块指数日线（board_index/<code>.json 最后两个交易日收盘点位）
- 成分股涨跌幅/估值：同花顺 realhead 行情（stocks.json）
- 原因线索：同花顺问财新闻搜索（news-search skill，受额度预算限制）；
  额度不可用时回退到同花顺公开新闻接口，按板块名称/领涨股名称匹配标题摘要
- 非交易日：使用每日板块指数中最新的共同交易日作为 trade_date

输出：``site/valuation/hot_sectors.json``（含最近 60 个交易日历史）
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import iwencai_data as iw  # noqa: E402
import ths_data as ths  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
SITE = ROOT / "site" / "valuation"
CATALOG = SITE / "board_universe.json"
INDEX_DIR = SITE / "board_index"
DETAIL_DIR = SITE / "boards"
STOCKS_FILE = SITE / "stocks.json"
OUT_FILE = SITE / "hot_sectors.json"
VALUATION_CACHE = ROOT / "data" / "ths_iwencai_valuation_cache.json"
TOP_N = max(1, int(os.environ.get("HOT_TOP_N", "10")))
HISTORY_DAYS = max(1, int(os.environ.get("HOT_HISTORY_DAYS", "60")))
NEWS_BUDGET = max(0, int(os.environ.get("IWENCAI_NEWS_MAX_CALLS", "10")))
THS_NEWS_FEED_URL = "https://news.10jqka.com.cn/tapp/news/push/stock/"


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:
        return default


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)


def load_index_summaries() -> tuple[list[dict], str | None]:
    """读取每个板块指数文件的最新两个交易日，确定最近共同交易日。"""
    summaries: list[dict] = []
    if not INDEX_DIR.exists():
        return summaries, None
    for path in sorted(INDEX_DIR.glob("*.json")):
        payload = load_json(path, {})
        points = payload.get("points") if isinstance(payload, dict) else None
        if not isinstance(points, list) or len(points) < 2:
            continue
        # 兼容 [date, close] 与对象格式
        pairs = []
        for item in points:
            try:
                if isinstance(item, (list, tuple)):
                    date, close = item[0], float(item[1])
                else:
                    date, close = item.get("date"), float(item.get("close"))
                if isinstance(date, str) and len(date) == 10 and close > 0:
                    pairs.append((date, close))
            except Exception:
                continue
        if len(pairs) < 2:
            continue
        pairs.sort(key=lambda x: x[0])
        (prev_date, prev_close), (latest_date, latest_close) = pairs[-2], pairs[-1]
        change_pct = round((latest_close - prev_close) / prev_close * 100, 2) if prev_close else None
        summaries.append(
            {
                "code": payload.get("code") or path.stem,
                "name": payload.get("name"),
                "category": payload.get("category"),
                "latest_date": latest_date,
                "latest_close": round(latest_close, 4),
                "prev_date": prev_date,
                "prev_close": round(prev_close, 4),
                "change_pct": change_pct,
            }
        )
    if not summaries:
        return summaries, None
    counts = Counter(x["latest_date"] for x in summaries)
    max_count = max(counts.values())
    # 取出现在大多数板块上的最新日期；非交易日自然落在最近一个交易日
    trade_date = max(d for d, c in counts.items() if c >= max(1, int(max_count * 0.5)))
    return summaries, trade_date


def _text_of(item: dict) -> str:
    return " ".join(str(item.get(k) or "") for k in ("title", "summary", "digest", "content"))


def _normalize_news_item(item: dict, source: str) -> dict | None:
    if not isinstance(item, dict):
        return None
    title = str(item.get("title") or item.get("name") or "").strip()
    if not title:
        return None
    summary = str(item.get("summary") or item.get("digest") or item.get("content") or "").strip()
    url = str(item.get("url") or item.get("link") or item.get("shareUrl") or "").strip()
    publish_time = item.get("publish_time") or item.get("publishTime") or item.get("time") or item.get("date") or item.get("ctime") or item.get("rtime")
    if publish_time is not None and str(publish_time).isdigit() and len(str(publish_time)) >= 9:
        try:
            publish_time = datetime.fromtimestamp(int(str(publish_time)[:10]), TZ).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass
    return {
        "title": title[:180],
        "summary": summary[:320],
        "url": url,
        "publish_time": str(publish_time)[:40] if publish_time is not None else None,
        "source": source,
    }


def _extract_news_list(payload: Any) -> list[dict]:
    """从问财资讯搜索响应中尽量稳健地提取记录列表。"""
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("data", "result", "results", "list", "items", "news"):
        if key in payload:
            val = payload[key]
            found = _extract_news_list(val)
            if found:
                return found
    # 有些响应把列表放在更深一层的字典里
    for val in payload.values():
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    return []


class NewsCollector:
    """问财新闻搜索（优先）+ 同花顺公开新闻推送（回退）。"""

    def __init__(self) -> None:
        quota_exhausted_today = False
        cache = load_json(VALUATION_CACHE, {})
        meta = cache.get("meta", {}) if isinstance(cache, dict) else {}
        today = datetime.now(TZ).strftime("%Y-%m-%d")
        if meta.get("quota_exhausted") and str(meta.get("updated_at") or "").startswith(today):
            quota_exhausted_today = True
        self.client = iw.IwencaiClient(max_calls=NEWS_BUDGET)
        if quota_exhausted_today:
            self.client.quota_exhausted = True
            self.client.disabled_reason = "估值脚本已记录今日问财额度耗尽，改用同花顺公开新闻"
        self._feed: list[dict] | None = None
        self.used_wencai = 0

    def _load_feed(self) -> list[dict]:
        if self._feed is not None:
            return self._feed
        items: list[dict] = []
        for page in range(1, min(21, max(1, int(os.environ.get("THS_NEWS_FEED_PAGES", "20"))) + 1)):
            try:
                resp = requests.get(
                    THS_NEWS_FEED_URL,
                    params={"page": page, "tag": "", "track": "website"},
                    headers={"User-Agent": ths.THS_UA, "Referer": "https://news.10jqka.com.cn/"},
                    timeout=15,
                )
                if resp.status_code != 200:
                    break
                data = resp.json()
                lst = (((data or {}).get("data") or {}).get("list")) or []
                if not lst:
                    break
                for raw in lst:
                    norm = _normalize_news_item(raw, "同花顺新闻")
                    if norm:
                        norm["_search_text"] = _text_of(raw)
                        items.append(norm)
            except Exception:
                break
        self._feed = items
        return items

    def search(self, board_name: str) -> tuple[list[dict], str]:
        """返回 (新闻列表, 来源说明)。"""
        if NEWS_BUDGET > 0 and self.client.available:
            try:
                resp = self.client.search_news(
                    f"{board_name} 板块 大涨 原因 最新消息", size=5, channel="news", skill_id=iw.NEWS_SKILL
                )
                self.used_wencai += 1
                raw_items = _extract_news_list(resp)
                news = []
                for raw in raw_items[:5]:
                    norm = _normalize_news_item(raw, "同花顺问财新闻搜索")
                    if norm:
                        norm["_search_text"] = _text_of(raw)
                        news.append(norm)
                if news:
                    return news, "同花顺问财新闻搜索"
            except iw.IwencaiQuotaError as exc:
                print(f"[大涨板块] 问财新闻额度耗尽: {exc}", flush=True)
            except iw.IwencaiError as exc:
                print(f"[大涨板块] 问财新闻搜索不可用: {exc}", flush=True)
        # 回退：同花顺公开新闻推送，按板块名/领涨股名称过滤
        feed = self._load_feed()
        return feed, "同花顺公开新闻"

    def match_news(self, board_name: str, stocks: list[dict]) -> tuple[list[dict], str]:
        raw_news, source = self.search(board_name)
        if source == "同花顺问财新闻搜索":
            cleaned = []
            for item in raw_news:
                x = {k: v for k, v in item.items() if not k.startswith("_")}
                cleaned.append(x)
            return cleaned, source
        # 公开新闻需要关键词过滤（板块名、去掉常见后缀/括号后的主题词、领涨股名称）
        needles = []

        def add_needle(value: str) -> None:
            text = str(value or "").strip()
            if len(text) >= 2 and text not in needles:
                needles.append(text)

        add_needle(board_name)
        base_name = re.sub(r"[（(].*?[)）]", "", board_name).strip()
        add_needle(base_name)
        for suffix in ("概念股", "概念", "板块", "行业", "指数", "自贸区", "自贸港"):
            if base_name.endswith(suffix) and len(base_name) > len(suffix) + 1:
                add_needle(base_name[: -len(suffix)])
        for part in re.findall(r"[（(](.*?)[)）]", board_name):
            add_needle(part)
        for token in re.split(r"[及与和、/]", base_name):
            add_needle(token)
        if not base_name.endswith(("概念", "概念股", "板块", "行业", "指数")) and len(base_name) >= 4:
            add_needle(base_name[:2])
            add_needle(base_name[-2:])
        for s in stocks[:5]:
            name = str(s.get("name") or "").strip()
            if len(name) >= 2:
                add_needle(name)
        needles = [n for n in needles if len(n) >= 2]
        matched = []
        seen = set()
        for item in raw_news:
            text = item.get("_search_text") or _text_of(item)
            if any(n and n in text for n in needles):
                key = item.get("title")
                if key in seen:
                    continue
                seen.add(key)
                matched.append({k: v for k, v in item.items() if not k.startswith("_")})
            if len(matched) >= 5:
                break
        return matched, source


def _reason_summary(board_name: str, category: str, change_pct: float, news: list[dict], top_stocks: list[dict]) -> tuple[str, str]:
    leader_parts = []
    for s in top_stocks[:3]:
        cp = s.get("change_pct")
        cp_text = f"({cp:+.2f}%)" if cp is not None else ""
        leader_parts.append(f'{s["name"]}{cp_text}')
    leaders_text = "、".join(leader_parts)
    if news:
        titles = "；".join(n["title"].rstrip("。") for n in news[:2])
        reason_type = "新闻/公告催化"
        summary = f"消息面线索：{titles}。板块内 {leaders_text} 领涨，初步判断与该消息面催化及资金聚焦相关。"
    else:
        reason_type = "资金/题材驱动（待核实）"
        summary = (
            f"公开消息面暂未检索到明确单一催化，{category}“{board_name}”当日涨幅 {change_pct:+.2f}%，"
            f"板块内 {leaders_text} 领涨；初步判断为资金/题材驱动，建议结合同花顺公告与新闻进一步核实。"
        )
    return summary, reason_type


def build_hot_items(trade_date: str) -> list[dict]:
    summaries, _ = load_index_summaries()
    eligible = [
        x for x in summaries
        if x.get("latest_date") == trade_date and x.get("change_pct") is not None
    ]
    positive = [x for x in eligible if (x.get("change_pct") or 0) > 0]
    ranked = sorted(positive or eligible, key=lambda x: x.get("change_pct") or -999, reverse=True)[:TOP_N]
    stocks_payload = load_json(STOCKS_FILE, {})
    stocks_map = stocks_payload.get("stocks", {}) if isinstance(stocks_payload, dict) else {}
    news_collector = NewsCollector()
    items: list[dict] = []
    for summary in ranked:
        code = str(summary["code"])
        detail = load_json(DETAIL_DIR / f"{code}.json", {})
        leader_codes_cap = {x.get("code") for x in detail.get("leaders_by_float_market_cap", [])}
        leader_codes_fin = {x.get("code") for x in detail.get("leaders_by_financial", [])}
        constituent_codes = detail.get("constituents") or []
        stocks: list[dict] = []
        for c in constituent_codes:
            s = stocks_map.get(str(c))
            if s:
                stocks.append(s)
        # 先按涨幅粗选领涨股用于公开新闻关键词匹配
        prelim = sorted(
            stocks,
            key=lambda s: (Number(s.get("change_pct"), -999), s.get("float_market_cap_100m") or 0),
            reverse=True,
        )[:5]
        news, news_source = news_collector.match_news(summary.get("name") or "", prelim)
        news_text = " ".join(_text_of(n) for n in news)

        scored: list[dict] = []
        for s in stocks:
            s_code = str(s.get("code") or "")
            name = str(s.get("name") or s_code)
            change = Number(s.get("change_pct"), -999)
            if change <= -900:
                change = 0.0
            mention = bool(len(name) >= 2 and name in news_text)
            leader = s_code in leader_codes_cap or s_code in leader_codes_fin
            cap = Number(s.get("float_market_cap_100m"), 0) or 0
            cap_bonus = min(1.5, math.log10(cap + 1) / 3.0) if cap > 0 else 0.0
            score = change + (8.0 if mention else 0.0) + (3.0 if leader else 0.0) + cap_bonus
            reasons = []
            if mention:
                reasons.append("新闻提及")
            if change >= 5:
                reasons.append("板块内涨幅居前")
            elif change > 0:
                reasons.append("板块内上涨")
            if leader:
                reasons.append("板块龙头")
            if not reasons:
                reasons.append("板块成分股")
            scored.append(
                {
                    "code": s_code,
                    "name": name,
                    "price": s.get("price"),
                    "change_pct": round(change, 2),
                    "pe_dynamic": s.get("pe_dynamic"),
                    "pb": s.get("pb"),
                    "float_market_cap_100m": s.get("float_market_cap_100m"),
                    "relevance_score": round(score, 2),
                    "relevance_reason": "、".join(reasons),
                }
            )
        scored.sort(key=lambda x: (x["relevance_score"], x.get("change_pct") or 0), reverse=True)
        top_stocks = scored[:5]
        reason_summary, reason_type = _reason_summary(
            summary.get("name") or code,
            summary.get("category") or "",
            summary.get("change_pct") or 0.0,
            news,
            top_stocks,
        )
        items.append(
            {
                "trade_date": trade_date,
                "category": summary.get("category"),
                "name": summary.get("name"),
                "code": code,
                "change_pct": summary.get("change_pct"),
                "close": summary.get("latest_close"),
                "prev_close": summary.get("prev_close"),
                "reason_type": reason_type,
                "reason_summary": reason_summary,
                "news_source": news_source if news else "未检索到公开消息面线索",
                "news": news[:5],
                "top_stocks": top_stocks,
                "constituents_count": len(stocks),
            }
        )
        print(
            f"[大涨板块] {summary.get('category')}/{summary.get('name')} {summary.get('change_pct'):+.2f}% "
            f"新闻 {len(news)} 条，相关标的 {len(top_stocks)} 只",
            flush=True,
        )
    return items


def Number(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if v == v else default
    except Exception:
        return default


def main() -> int:
    now = datetime.now(TZ)
    summaries, trade_date = load_index_summaries()
    if not summaries or not trade_date:
        print("[大涨板块] 缺少板块指数日线数据，跳过", flush=True)
        save_json(
            OUT_FILE,
            {
                "meta": {
                    "generated_at": now.isoformat(),
                    "trade_date": None,
                    "source": "同花顺",
                    "note": "尚无板块指数日线数据，待下一轮工作流生成。",
                },
                "latest": None,
                "history": [],
            },
        )
        return 0
    print(
        f"[大涨板块] 共 {len(summaries)} 个板块有指数日线，最近交易日 {trade_date}（非交易日自动沿用最近交易日）",
        flush=True,
    )
    items = build_hot_items(trade_date)
    existing = load_json(OUT_FILE, {})
    history: list[dict] = []
    if isinstance(existing, dict) and isinstance(existing.get("history"), list):
        history = [x for x in existing["history"] if isinstance(x, dict) and x.get("trade_date")]
    entry = {"trade_date": trade_date, "items": items}
    history = [x for x in history if x.get("trade_date") != trade_date]
    history.append(entry)
    history.sort(key=lambda x: str(x.get("trade_date")))
    history = history[-HISTORY_DAYS:]
    payload = {
        "meta": {
            "generated_at": now.isoformat(),
            "trade_date": trade_date,
            "source": "同花顺",
            "generated_from": "同花顺板块指数日线、同花顺 realhead 行情、同花顺 F10、同花顺问财/公开新闻",
            "top_n": TOP_N,
            "note": (
                "每日按板块指数日涨跌幅选出涨幅居前的行业/概念板块；若当前不是交易日，"
                "trade_date 自动取最近共同交易日。原因为基于公开新闻标题与板块内领涨股的初步分析，"
                "不构成投资建议；相关标的按涨幅、消息提及与龙头属性综合排序。"
            ),
            "top_boards": len(items),
        },
        "latest": entry,
        "history": history,
    }
    save_json(OUT_FILE, payload)
    print(
        json.dumps(
            {
                "trade_date": trade_date,
                "top_boards": [
                    {"name": x["name"], "category": x["category"], "change_pct": x["change_pct"]}
                    for x in items[:5]
                ],
                "history_days": len(history),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
