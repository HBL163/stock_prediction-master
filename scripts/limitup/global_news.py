#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全球多源新闻线索采集与涨停原因核实。

初始涨停名单与同花顺原因标签来自同花顺涨停池；核实原因时不再只看同花顺，
而是同时检索：
- Google News RSS（中文简体 + 英文，覆盖全球媒体）
- 同花顺公开新闻快讯
- 新浪财经滚动新闻
按题材关键词（含英文对照）与当日涨停股名称过滤、去重，输出每条线索的来源、
时间、链接与「是否有公开信息提及」的核实状态，供页面展示、LLM 提示词与
垂直模型特征使用。仅做信息收集与交叉核实，不构成投资建议。
"""
from __future__ import annotations

import html
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote

import requests

CN_TZ = timezone(timedelta(hours=8))
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
GOOGLE_RSS = "https://news.google.com/rss/search"
THS_NEWS_URL = "https://news.10jqka.com.cn/tapp/news/push/stock/"
SINA_ROLL_URL = "https://feed.mix.sina.com.cn/api/roll/get"

# 常见涨停题材的中英文对照，用于检索全球英文媒体
THEME_EN_ALIASES = {
    "AI安全": "AI security",
    "网络安全": "cybersecurity China",
    "信息安全": "information security China",
    "数据安全": "data security China",
    "数据确权": "data rights China",
    "抗量子密码": "post-quantum cryptography",
    "量子安全": "quantum security",
    "量子科技": "quantum technology China",
    "固态电池": "solid-state battery China",
    "固态电池材料": "solid-state battery materials",
    "固态电池装备": "solid-state battery equipment",
    "钠离子储能": "sodium-ion energy storage",
    "钠离子电池": "sodium-ion battery",
    "熔盐储能": "molten salt energy storage",
    "储能": "energy storage China",
    "机器人概念": "humanoid robot China",
    "机器人": "robotics China",
    "人形机器人": "humanoid robot",
    "稀土永磁": "rare earth permanent magnet China",
    "稀土": "rare earth China",
    "央企": "China state-owned enterprise",
    "央企背景": "China state-owned enterprise",
    "国企改革": "China SOE reform",
    "并购重组": "China M&A restructuring",
    "股权转让": "China equity transfer",
    "低空经济": "low-altitude economy China",
    "数字货币": "digital yuan e-CNY",
    "数字人民币": "digital yuan e-CNY",
    "华为概念": "Huawei",
    "华为合作": "Huawei cooperation",
    "信创": "China IT localization",
    "信创政务": "China government IT localization",
    "半导体": "semiconductor China",
    "半导体供应链": "semiconductor supply chain",
    "光刻机": "lithography machine China",
    "光刻机保税维修": "lithography equipment",
    "算力": "AI computing power China",
    "智算云": "AI computing cloud China",
    "东数西算": "China computing network",
    "数据中心": "data center China",
    "人工智能": "artificial intelligence China",
    "AI应用": "AI application China",
    "军工": "China defense military",
    "核电": "nuclear power China",
    "水电": "hydropower China",
    "电力": "China power grid",
    "汽车零部件": "auto parts China",
    "新能源汽车": "China EV",
    "锂电池": "lithium battery China",
    "磷酸铁锂": "LFP battery",
    "大消费": "China consumer",
    "食品": "China food",
    "预制菜": "premade food China",
    "电商": "China e-commerce",
    "传媒": "China media",
    "游戏": "China gaming",
    "创新药": "China innovative drug",
    "医药": "China pharma",
    "光伏": "solar China",
    "风电": "wind power China",
    "氢能源": "hydrogen energy China",
    "碳中和": "carbon neutrality China",
    "物流": "China logistics",
    "贸易": "China trade",
    "造纸": "paper China",
    "化工": "chemical China",
    "钢铁": "steel China",
    "煤炭": "coal China",
    "石油": "oil China",
    "银行": "China bank",
    "券商": "China brokerage",
}


def _now_iso() -> str:
    return datetime.now(CN_TZ).isoformat(timespec="seconds")


def _strip_suffix(name: str) -> str:
    return re.sub(r"(概念股|概念|板块)$", "", str(name or "").strip())


def _clean_text(text: Any) -> str:
    s = html.unescape(str(text or ""))
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _fmt_from_struct_time(dt: datetime | None) -> str:
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(CN_TZ).strftime("%Y-%m-%d %H:%M")


def _fmt_unix(value: Any) -> str:
    try:
        ts = int(float(str(value)))
    except (TypeError, ValueError):
        return str(value or "")[:40]
    if ts <= 0:
        return ""
    return datetime.fromtimestamp(ts, CN_TZ).strftime("%Y-%m-%d %H:%M")


def parse_google_rss(xml_text: str | bytes, language: str, max_items: int = 8) -> list[dict[str, Any]]:
    """解析 Google News RSS，返回统一结构的新闻条目。"""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    items: list[dict[str, Any]] = []
    for node in root.findall(".//item"):
        title = _clean_text(node.findtext("title"))
        if not title:
            continue
        link = (node.findtext("link") or "").strip()
        pub = (node.findtext("pubDate") or "").strip()
        time_text = ""
        if pub:
            try:
                time_text = _fmt_from_struct_time(parsedate_to_datetime(pub))
            except (TypeError, ValueError):
                time_text = pub[:40]
        source = _clean_text(node.findtext("source")) or "Google News"
        summary = _clean_text(node.findtext("description"))[:220]
        items.append(
            {
                "title": title[:200],
                "summary": summary,
                "url": link[:400],
                "time": time_text,
                "source": source,
                "publisher": source,
                "channel": "Google News",
                "language": language,
            }
        )
        if len(items) >= max_items:
            break
    return items


def parse_ths_feed_json(payload: Any) -> list[dict[str, Any]]:
    """解析同花顺公开新闻快讯列表。"""
    lst = (((payload or {}).get("data") or {}).get("list")) if isinstance(payload, dict) else []
    out = []
    for raw in lst or []:
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title"))
        if not title:
            continue
        out.append(
            {
                "title": title[:200],
                "summary": _clean_text(raw.get("digest"))[:220],
                "url": str(raw.get("url") or "")[:400],
                "time": _fmt_unix(raw.get("rtime") or raw.get("ctime")),
                "source": "同花顺新闻",
                "publisher": "同花顺",
                "channel": "同花顺公开新闻",
                "language": "zh-CN",
            }
        )
    return out


def parse_sina_feed_json(payload: Any) -> list[dict[str, Any]]:
    """解析新浪财经滚动新闻接口。"""
    data = ((payload or {}).get("result") or {}).get("data") if isinstance(payload, dict) else []
    out = []
    for raw in data or []:
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title"))
        if not title:
            continue
        out.append(
            {
                "title": title[:200],
                "summary": _clean_text(raw.get("intro"))[:220],
                "url": str(raw.get("url") or raw.get("wapurl") or "")[:400],
                "time": _fmt_unix(raw.get("ctime")),
                "source": str(raw.get("media_name") or "新浪财经")[:40],
                "publisher": str(raw.get("media_name") or "新浪财经")[:40],
                "channel": "新浪财经",
                "language": "zh-CN",
            }
        )
    return out


def _google_query(keyword: str, hl: str, gl: str, ceid: str, language: str, max_items: int, timeout: float,
                  session: requests.Session | None = None) -> tuple[list[dict[str, Any]], str | None]:
    url = (
        GOOGLE_RSS
        + "?q=" + quote(keyword)
        + "&hl=" + quote(hl) + "&gl=" + quote(gl) + "&ceid=" + quote(ceid)
    )
    try:
        getter = session.get if session is not None else requests.get
        resp = getter(
            url,
            headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return [], f"Google News HTTP {resp.status_code}（{language}）"
        return parse_google_rss(resp.content, language, max_items=max_items), None
    except Exception as exc:  # noqa: BLE001 - 单一来源失败不影响其他来源
        return [], f"Google News 请求失败（{language}）: {type(exc).__name__}: {exc}"


def _fetch_ths_feed(pages: int, timeout: float, session: requests.Session | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    items, errors = [], []
    getter = session.get if session is not None else requests.get
    for page in range(1, pages + 1):
        try:
            resp = getter(
                THS_NEWS_URL,
                params={"page": page, "tag": "", "track": "website"},
                headers={"User-Agent": UA, "Referer": "https://news.10jqka.com.cn/"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                errors.append(f"同花顺新闻 HTTP {resp.status_code}")
                break
            rows = parse_ths_feed_json(resp.json())
            if not rows:
                break
            items.extend(rows)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"同花顺新闻请求失败: {type(exc).__name__}: {exc}")
            break
    return items, errors


def _fetch_sina_feed(pages: int, timeout: float, session: requests.Session | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    items, errors = [], []
    getter = session.get if session is not None else requests.get
    for page in range(1, pages + 1):
        try:
            resp = getter(
                SINA_ROLL_URL,
                params={"pageid": 153, "lid": 2516, "num": 50, "page": page},
                headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                errors.append(f"新浪财经 HTTP {resp.status_code}")
                break
            rows = parse_sina_feed_json(resp.json())
            if not rows:
                break
            items.extend(rows)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"新浪财经请求失败: {type(exc).__name__}: {exc}")
            break
    return items, errors


def build_query_plan(
    report: dict[str, Any],
    related_report: dict[str, Any],
    max_themes: int = 6,
    max_stocks: int = 5,
) -> dict[str, Any]:
    """从当日涨停原因与强相关板块生成需要核实的题材/个股查询清单。"""
    theme_records: list[tuple[str, int]] = []
    seen: set[str] = set()
    for t in report.get("themes") or []:
        kw = str(t.get("keyword") or "").strip()
        if not kw or kw in seen:
            continue
        seen.add(kw)
        theme_records.append((kw, int(t.get("count") or 0)))
        if len(theme_records) >= max_themes:
            break
    for b in (related_report or {}).get("boards") or []:
        name = str(b.get("name") or "").strip()
        if not name:
            continue
        base = _strip_suffix(name)
        if name in seen or base in seen:
            continue
        seen.add(name)
        theme_records.append((name, int(b.get("member_limitup_count") or 1)))
        if len(theme_records) >= max_themes + 4:
            break

    themes = []
    for kw, count in theme_records:
        base = _strip_suffix(kw)
        en = THEME_EN_ALIASES.get(kw) or THEME_EN_ALIASES.get(base)
        themes.append(
            {
                "keyword": kw,
                "count": count,
                "zh_query": f"{base} 涨停 原因" if len(base) <= 8 else base,
                "en_query": en,
            }
        )

    stocks_sorted = sorted(
        report.get("stocks") or [],
        key=lambda s: (-(s.get("boards") or 0), -(s.get("seal_amount") or 0), s.get("code") or ""),
    )
    stocks = [
        {
            "code": s.get("code"),
            "name": s.get("name"),
            "zh_query": f"{s.get('name')} 涨停 原因",
            "en_query": None,
        }
        for s in stocks_sorted[:max_stocks]
    ]
    return {"themes": themes, "stocks": stocks}


def _needles(keyword: str, extra_names: list[str] | None = None) -> list[str]:
    needles = []
    for value in [keyword, _strip_suffix(keyword)] + list(extra_names or []):
        text = str(value or "").strip()
        if len(text) >= 2 and text not in needles:
            needles.append(text)
    return needles


def _match_domestic(items: list[dict[str, Any]], needles: list[str], max_items: int = 6) -> list[dict[str, Any]]:
    out = []
    for item in items:
        text = f"{item.get('title') or ''} {item.get('summary') or ''}"
        if any(n in text for n in needles):
            out.append(item)
            if len(out) >= max_items:
                break
    return out


def _dedupe_items(items: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for item in items:
        key = re.sub(r"[\s\W_]+", "", str(item.get("title") or "")).lower()[:60]
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _status_for(items: list[dict[str, Any]], channels: set[str]) -> str:
    if not items:
        return "仅同花顺标签（未检索到公开信息）"
    if len(channels) >= 2:
        return "多源公开信息提及"
    return "有公开信息提及"


def collect_global_news(
    trade_date: str,
    report: dict[str, Any],
    related_report: dict[str, Any],
    *,
    max_themes: int = 6,
    max_stocks: int = 5,
    timeout: float = 12.0,
    google_limit: int = 6,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """采集全球与多源新闻并核实涨停原因（同花顺为初始来源，多源交叉核实）。"""
    env = env if env is not None else os.environ
    plan = build_query_plan(report, related_report, max_themes=max_themes, max_stocks=max_stocks)
    errors: list[str] = []
    session = requests.Session()
    if env.get("HTTP_PROXY") or env.get("HTTPS_PROXY"):
        session.trust_env = True
    # 国内公开新闻源各抓一次，供所有题材/个股过滤复用
    ths_items, ths_err = _fetch_ths_feed(int(env.get("NEWS_THS_PAGES", "4") or 4), timeout, session)
    sina_items, sina_err = _fetch_sina_feed(int(env.get("NEWS_SINA_PAGES", "3") or 3), timeout, session)
    errors.extend(ths_err + sina_err)
    domestic_items = ths_items + sina_items

    reason_stock_names: dict[str, list[str]] = {}
    for s in report.get("stocks") or []:
        for kw in s.get("reasons") or []:
            reason_stock_names.setdefault(kw, []).append(s.get("name") or "")

    google_failed = False

    def google(query: str, hl: str, gl: str, ceid: str, language: str) -> list[dict[str, Any]]:
        nonlocal google_failed
        if google_failed:
            return []
        rows, err = _google_query(query, hl, gl, ceid, language, google_limit, timeout, session)
        if err:
            if "请求失败" in err or "timed out" in err.lower():
                google_failed = True
            errors.append(err)
        return rows

    theme_results = []
    for theme in plan["themes"]:
        kw = theme["keyword"]
        needles = _needles(kw, reason_stock_names.get(kw, []))
        items: list[dict[str, Any]] = []
        items.extend(google(theme["zh_query"], "zh-CN", "CN", "CN:zh-Hans", "zh-CN"))
        if theme.get("en_query"):
            items.extend(google(theme["en_query"], "en-US", "US", "US:en", "en"))
        items.extend(_match_domestic(domestic_items, needles, max_items=6))
        deduped = _dedupe_items(items, limit=12)
        channels = {i.get("channel") for i in deduped}
        theme_results.append(
            {
                "keyword": kw,
                "count": theme.get("count"),
                "queries": {"zh": theme["zh_query"], "en": theme.get("en_query")},
                "status": _status_for(deduped, channels),
                "item_count": len(deduped),
                "sources": sorted({str(i.get("source") or "") for i in deduped if i.get("source")})[:10],
                "channels": sorted(c for c in channels if c),
                "items": deduped,
            }
        )

    stock_results = []
    for stock in plan["stocks"]:
        name = stock.get("name") or ""
        if not name:
            continue
        needles = _needles(name)
        items = []
        items.extend(google(stock["zh_query"], "zh-CN", "CN", "CN:zh-Hans", "zh-CN"))
        items.extend(_match_domestic(domestic_items, needles, max_items=4))
        deduped = _dedupe_items(items, limit=8)
        channels = {i.get("channel") for i in deduped}
        stock_results.append(
            {
                "code": stock.get("code"),
                "name": name,
                "query": stock["zh_query"],
                "status": _status_for(deduped, channels),
                "item_count": len(deduped),
                "sources": sorted({str(i.get("source") or "") for i in deduped if i.get("source")})[:8],
                "channels": sorted(c for c in channels if c),
                "items": deduped,
            }
        )

    # 全局市场新闻（不限定题材，用于捕捉宏观/全球背景）
    global_items = _dedupe_items(ths_items[:15] + sina_items[:15], limit=20)
    return {
        "meta": {
            "trade_date": trade_date,
            "generated_at": _now_iso(),
            "initial_source": "同花顺涨停池（涨停名单与原因标签）",
            "verification_sources": [
                "Google News RSS（中文简体 zh-CN、英文 en-US，覆盖全球媒体）",
                "同花顺公开新闻快讯",
                "新浪财经滚动新闻",
            ],
            "source_errors": errors[:10],
            "note": (
                "同花顺提供初始涨停名单与原因标签；原因核实通过 Google News / 同花顺公开新闻 / 新浪财经多源检索，"
                "仅表示是否存在公开信息提及，不代表已证实因果关系，不构成投资建议。"
            ),
        },
        "themes": theme_results,
        "stocks": stock_results,
        "global_headlines": global_items[:15],
    }


def flatten_news_for_prompt(global_news: dict[str, Any] | None, max_items: int = 30) -> list[dict[str, Any]]:
    """把全球新闻报告压平成给 LLM 的新闻列表（带题材标签）。"""
    if not isinstance(global_news, dict):
        return []
    out = []
    for t in global_news.get("themes") or []:
        for item in t.get("items") or []:
            out.append(
                {
                    "theme": t.get("keyword"),
                    "title": item.get("title"),
                    "source": item.get("source"),
                    "time": item.get("time"),
                    "url": item.get("url"),
                    "channel": item.get("channel"),
                    "language": item.get("language"),
                    "summary": item.get("summary"),
                }
            )
            if len(out) >= max_items:
                return out
    for s in global_news.get("stocks") or []:
        for item in s.get("items") or []:
            out.append(
                {
                    "theme": f"个股:{s.get('name')}",
                    "title": item.get("title"),
                    "source": item.get("source"),
                    "time": item.get("time"),
                    "url": item.get("url"),
                    "channel": item.get("channel"),
                    "language": item.get("language"),
                    "summary": item.get("summary"),
                }
            )
            if len(out) >= max_items:
                return out
    return out


def verification_summary(global_news: dict[str, Any] | None) -> list[dict[str, Any]]:
    """各题材公开信息核实状态摘要（供 LLM 提示词使用）。"""
    if not isinstance(global_news, dict):
        return []
    return [
        {
            "theme": t.get("keyword"),
            "status": t.get("status"),
            "item_count": t.get("item_count"),
            "sources": t.get("sources"),
        }
        for t in global_news.get("themes") or []
    ]
