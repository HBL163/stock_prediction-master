#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""每日重大新闻 AI 摘要与总结（基于 global_news.json 的近24小时宏观/政策/国际新闻）。

输出 news_digest.json：
- overall_summary：近24小时重大新闻总体总结
- china_summary：中国政策/部门要闻总结
- us_summary：美国政治/经济/科技/产业与国际新闻总结
- key_news：重点新闻逐条摘要与对A股/板块影响（id 必须来自输入新闻，防止编造链接）
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from llm_analysis import call_llm, extract_json, load_json, save_json
from global_news import is_company_announcement, is_market_policy_news, is_policy_news, NON_MARKET_RE

CN_TZ = timezone(timedelta(hours=8))
DIGEST_PROMPT_VERSION = 6
MAX_INPUT_ITEMS = 36
MAX_KEY_NEWS = 10
ROUNDUP_RE = re.compile(r"周末要闻|要闻汇总|要闻回顾|一周要闻|本周要闻|早间要闻|午间要闻|晚间要闻|财经晚报|盘前必读|盘后复盘|市场周报|周度回顾")
GENERIC_NEWS_RE = re.compile(
    r"答记者问|答问|有关情况|例行(?:新闻)?发布会|新闻发布会实录|发布会实录|会议实录|"
    r"专家|分析师|解读|述评|评论|社论|时评|点评|前瞻|展望|预期|传闻|回应|访谈|调研|座谈|会见|会议预告"
)
CHINA_POLICY_DEPTS = {"国务院/政治局", "央行/货币政策", "财政部/财政政策", "证监会/资本市场", "发改委/工信部/商务部", "经济数据/宏观"}


def _clean_text(text: Any, limit: int = 200) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:limit]


def _strip_source_suffix(text: str, source: str) -> str:
    text = text.strip()
    src = str(source or "").strip()
    if src:
        for sep in (" - ", " – ", " — ", " "):
            suffix = sep + src
            if text.endswith(suffix):
                return text[: -len(suffix)].strip()
        if text.endswith(src):
            return text[: -len(src)].strip()
    return text


def _clean_summary(item: dict[str, Any]) -> str:
    """清理新闻摘要：去掉与标题重复的 Google News 拼接头。"""
    title = _clean_text(item.get("title"), 200)
    summary = _clean_text(item.get("summary"), 240)
    if not summary:
        return ""
    src = str(item.get("source") or "").strip()
    summary = _strip_source_suffix(summary, src)
    title_core = _strip_source_suffix(title, src)
    if title_core and (summary == title_core or (summary.startswith(title_core) and len(summary) <= len(title_core) + 6)):
        return ""
    return summary


def collect_digest_items(global_news: dict[str, Any] | None) -> list[dict[str, Any]]:
    """从 macro_24h 中挑选去重后的新闻条目（保留原文元数据与 id）。"""
    if not isinstance(global_news, dict):
        return []
    macro = global_news.get("macro_24h") or {}
    raw_items: list[dict[str, Any]] = []

    def add(item: Any) -> None:
        if not isinstance(item, dict) or not item.get("title"):
            return
        title = str(item.get("title") or "")
        # 过滤“周末要闻/要闻汇总/回顾”类旧闻盘点
        if ROUNDUP_RE.search(title):
            return
        # 过滤例行答记者问/发布会通报/专家解读/会议会见等笼统、无具体政策的新闻
        if GENERIC_NEWS_RE.search(title):
            return
        # 过滤公司回购/分红/业绩等公告类快讯
        if is_company_announcement(item):
            return
        # 过滤体育/文娱/社会活动等与资本市场无关的新闻
        if NON_MARKET_RE.search(title):
            return
        cat = str(item.get("category") or "")
        dept = str(item.get("dept") or "")
        lang = str(item.get("language") or "")
        # 中国侧只保留与宏观经济/资本市场/产业相关的政府政策要闻
        if cat == "中国政府政策" and not is_market_policy_news(item):
            return
        if lang.startswith("zh") and cat not in ("中国政府政策", "美国/国际主流媒体", "美股") and not dept:
            if not is_market_policy_news(item):
                return
        if cat == "其他媒体":
            return
        raw_items.append(item)

    for it in macro.get("top_stock_relevant") or []:
        add(it)
    for label in ("china", "us"):
        groups = macro.get(label) or {}
        if isinstance(groups, dict):
            for cat_name, cat_items in groups.items():
                if label == "china" and cat_name not in CHINA_POLICY_DEPTS:
                    continue
                for it in (cat_items or [])[:2]:
                    add(it)
    if not raw_items:
        for it in global_news.get("global_headlines") or []:
            add(it)

    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for it in raw_items:
        title = _clean_text(it.get("title"), 200)
        key = _clean_text(it.get("url"), 300) or re.sub(r"\W+", "", title.lower())
        if not key or key in seen:
            continue
        seen.add(key)
        items.append(
            {
                "id": len(items),
                "time": _clean_text(it.get("time"), 20),
                "source": _clean_text(it.get("source") or it.get("publisher"), 40),
                "title": title,
                "summary": _clean_summary(it),
                "category": _clean_text(it.get("category"), 30),
                "dept": _clean_text(it.get("dept"), 30),
                "url": _clean_text(it.get("url"), 500),
                "relevance_score": it.get("relevance_score"),
                "matched_keywords": it.get("matched_keywords") or [],
            }
        )
        if len(items) >= MAX_INPUT_ITEMS:
            break
    return items


def build_digest_messages(trade_date: str, items: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = (
        "你是A股复盘新闻简报助手。请只依据输入的新闻条目整理近24小时重大新闻摘要与总结，不得编造新闻、数据、政策或链接。\n"
        "要求：\n"
        "1. overall_summary：150-220字，概括近24小时最重要的国内外重大新闻（中国政府政策/部门会议、美国政治/经济/科技/产业、国际局势），并点明对A股主线/涨停题材的潜在影响方向；\n"
        f"2. key_news：挑选 0-{MAX_KEY_NEWS} 条有明确具体政策内容的新闻（宁缺毋滥，没有就少选，不要为了凑数选空话新闻），每条必须引用输入中的 id（不得编造），格式 {{id, summary, beneficiary_sectors, negative_sectors, impact_reason}}："
        "只选具体政策/措施/数据类新闻：必须有新发布的政策文件、具体措施、资金规模、数字目标、明确时间表或实质性监管动作，且必须与A股/资本市场/宏观经济/产业直接相关；"
        "禁止选择例行答记者问、调查进展通报、发布会表态、专家解读/分析、会议会见、传闻预期等笼统新闻（例如“商务部就对美两起贸易壁垒调查有关情况答记者问”这类无具体新政策的通报不要选）；"
        "体育、文化、娱乐、教育、社会活动等与股票市场无关的新闻一律不要选（例如足球工作会议、文体活动等）；无法说清受益/利空板块及传导逻辑的新闻不要选；"
        "summary 必须摘取该新闻的具体政策/核心内容（2-3句话、60-140字，写清涉及部门/主体、政策文件或会议、具体措施、数据或时间节点；禁止只写“释放信号/政策预期升温/将谋划更多政策”等空话；输入信息不足时只写已知事实，不得编造数字或细节）；"
        "beneficiary_sectors 给出该新闻真正利好的A股板块名称数组（0-5个，常见同花顺行业/概念板块名；必须基于传导逻辑判断，没有明确受益板块就写空数组 []，严禁把新闻中提到的板块直接当利好）；"
        "negative_sectors 给出该新闻明确利空/压制的A股板块名称数组（0-5个；如补贴退坡、需求下滑、监管收紧、加税/限制/调查等，必须放入这里而不是 beneficiary_sectors；没有则写 []）；"
        "例如“家电补贴退坡、家电家具零售额下降”应把家电、家居用品放入 negative_sectors，绝不能把家电放进 beneficiary_sectors；"
        "impact_reason 说明影响逻辑（30-100字）：政策/事件→业务需求/成本/估值变化→哪些板块受益或承压；方向必须与 beneficiary_sectors/negative_sectors 一致，不确定写“影响待观察”；\n"
        "3. 不要选择“周末要闻/要闻汇总/回顾”类旧闻盘点；语言简洁明确，区分事实与影响；不要输出风险提示字段；只输出一个 JSON 对象，不要输出 Markdown。\n"
        "JSON 结构：{\"overall_summary\": \"...\", "
        "\"key_news\": [{\"id\": 0, \"summary\": \"具体政策/核心内容\", \"beneficiary_sectors\": [\"利好板块\"], \"negative_sectors\": [\"利空板块\"], \"impact_reason\": \"影响逻辑/为什么利好或利空\"}]}"
    )
    payload_items = [
        {
            "id": it["id"],
            "time": it.get("time"),
            "source": it.get("source"),
            "dept": it.get("dept"),
            "category": it.get("category"),
            "title": it.get("title"),
            "summary": it.get("summary"),
            "relevance_score": it.get("relevance_score"),
            "matched_keywords": it.get("matched_keywords"),
        }
        for it in items
    ]
    user = (
        f"请基于以下 {trade_date} 近24小时新闻条目输出摘要与总结 JSON：\n"
        + json.dumps(payload_items, ensure_ascii=False)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def sanitize_digest(data: dict[str, Any] | None, items: list[dict[str, Any]]) -> dict[str, Any]:
    data = data if isinstance(data, dict) else {}
    by_id = {int(it["id"]): it for it in items}
    key_news = []
    seen: set[int] = set()
    for entry in data.get("key_news") or []:
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry.get("id"))
        except (TypeError, ValueError):
            continue
        if idx not in by_id or idx in seen:
            continue
        seen.add(idx)
        src = by_id[idx]

        def parse_sectors(raw: Any) -> list[str]:
            if isinstance(raw, str):
                raw = re.split(r"[、,，;；/|]+", raw)
            out: list[str] = []
            for sec in raw or []:
                name = _clean_text(sec, 24)
                if name and name not in out:
                    out.append(name)
                if len(out) >= 5:
                    break
            return out

        neg_sectors = parse_sectors(entry.get("negative_sectors"))
        pos_sectors = [x for x in parse_sectors(entry.get("beneficiary_sectors")) if x not in neg_sectors]
        key_news.append(
            {
                "id": idx,
                "title": src.get("title") or "",
                "summary": _clean_text(entry.get("summary"), 300),
                "beneficiary_sectors": pos_sectors,
                "negative_sectors": neg_sectors,
                "impact_reason": _clean_text(
                    entry.get("impact_reason") or entry.get("benefit_reason") or entry.get("impact"), 240
                ),
                "time": src.get("time") or "",
                "source": src.get("source") or "",
                "dept": src.get("dept") or "",
                "category": src.get("category") or "",
                "url": src.get("url") or "",
            }
        )
        if len(key_news) >= MAX_KEY_NEWS:
            break
    return {
        "overall_summary": _clean_text(data.get("overall_summary"), 500),
        "key_news": key_news,
    }


def build_fallback_digest(items: list[dict[str, Any]], macro_summary: str = "", error: str = "") -> dict[str, Any]:
    """LLM 不可用时的规则兜底：用已有摘要或标题填充，保证页面不是只有链接。"""
    key_news = []
    for it in items[:MAX_KEY_NEWS]:
        summary = it.get("summary") or ""
        if not summary:
            kw = "、".join(str(k) for k in (it.get("matched_keywords") or [])[:4])
            summary = f"{it.get('title') or ''}。（该来源仅提供标题，未提供正文摘要" + (f"；命中关键词：{kw}" if kw else "") + "）"
        key_news.append(
            {
                "id": it.get("id"),
                "title": it.get("title") or "",
                "summary": summary[:300],
                "beneficiary_sectors": [],
                "negative_sectors": [],
                "impact_reason": "",
                "time": it.get("time") or "",
                "source": it.get("source") or "",
                "dept": it.get("dept") or "",
                "category": it.get("category") or "",
                "url": it.get("url") or "",
            }
        )
    overall = _clean_text(macro_summary, 500) or f"近24小时共采集 {len(items)} 条宏观/政策/国际新闻（LLM 摘要暂不可用，以下展示原始摘要）。"
    return {
        "overall_summary": overall,
        "key_news": key_news,
    }


def _digest_key(items: list[dict[str, Any]], trade_date: str) -> str:
    sig = {
        "date": trade_date,
        "version": DIGEST_PROMPT_VERSION,
        "items": [(it.get("id"), it.get("title"), it.get("time"), it.get("url")) for it in items],
    }
    return hashlib.sha1(json.dumps(sig, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def run_news_digest(
    trade_date: str,
    global_news: dict[str, Any] | None,
    output_path: Path,
    env: dict[str, str] | None = None,
    macro_summary: str = "",
) -> dict[str, Any]:
    """生成/复用近24小时重大新闻摘要与总结，写 news_digest.json。"""
    env = env if env is not None else os.environ
    output_path = Path(output_path)
    items = collect_digest_items(global_news)
    now = datetime.now(CN_TZ).isoformat(timespec="seconds")
    key = _digest_key(items, trade_date)
    meta_base = {
        "trade_date": trade_date,
        "generated_at": now,
        "prompt_version": DIGEST_PROMPT_VERSION,
        "cache_key": key,
        "item_count": len(items),
    }
    if not items:
        result = {
            "meta": {**meta_base, "status": "empty", "error": "近24小时无可摘要新闻", "model": None, "note": "未配置新闻或新闻源暂不可用"},
            **build_fallback_digest([]),
        }
        save_json(output_path, result)
        return result

    if str(env.get("LLM_FORCE", "0")) != "1":
        existing = load_json(output_path, None)
        if (
            isinstance(existing, dict)
            and (existing.get("meta") or {}).get("cache_key") == key
            and (existing.get("meta") or {}).get("status") == "ok"
            and existing.get("overall_summary")
        ):
            existing["meta"]["reused_existing"] = True
            save_json(output_path, existing)
            return existing

    messages = build_digest_messages(trade_date, items)
    digest_env = dict(env)
    digest_env.setdefault("LLM_MAX_TOKENS", "2600")
    llm = call_llm(messages, digest_env)
    status = "ok"
    error = None
    if llm.get("ok"):
        parsed = extract_json(llm.get("content") or "")
        if parsed is None:
            status = "error"
            error = "新闻摘要 LLM 返回内容无法解析为 JSON"
            if llm.get("finish_reason") or llm.get("content_length"):
                error += f"（finish_reason={llm.get('finish_reason')}，输出长度 {llm.get('content_length')}）"
        else:
            cleaned = sanitize_digest(parsed, items)
            if not cleaned["overall_summary"] and not cleaned["key_news"]:
                status = "error"
                error = "新闻摘要 LLM 返回结构为空"
            else:
                result = {"meta": {**meta_base, "status": "ok", "error": None, "model": llm.get("model"), "note": "AI 根据近24小时多源新闻生成摘要与总结；仅为信息汇总，不构成投资建议。"}, **cleaned}
                save_json(output_path, result)
                return result
    elif llm.get("skipped"):
        status = "skipped"
        error = llm.get("error")
    else:
        status = "error"
        error = llm.get("error")

    fallback = build_fallback_digest(items, macro_summary=macro_summary, error=error or "")
    result = {
        "meta": {
            **meta_base,
            "status": status,
            "error": error,
            "model": llm.get("model"),
            "note": "LLM 摘要不可用，已回退为原始新闻摘要；仅为信息汇总，不构成投资建议。",
        },
        **fallback,
    }
    save_json(output_path, result)
    return result
