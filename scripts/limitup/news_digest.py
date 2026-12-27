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
from news_feedback import feedback_lessons as build_feedback_lessons

CN_TZ = timezone(timedelta(hours=8))
DIGEST_PROMPT_VERSION = 8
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


def build_digest_messages(trade_date: str, items: list[dict[str, Any]], feedback_lessons: list[str] | None = None) -> list[dict[str, str]]:
    system = (
        "你是资深A股宏观与政策研究员。请只依据输入的新闻条目，整理一份结构化的《全球重大政策与科技产业简报》，不得编造新闻、数据、政策、文件名称或链接。\n"
        "一、筛选原则（宁缺毋滥）：\n"
        "1. 只选有具体政策文件/会议部署/具体措施/资金规模/数字目标/明确时间表/实质监管动作，或重要科技产业进展的新闻，且必须与A股/资本市场/宏观经济/产业直接相关；\n"
        "2. 严禁选择：周末要闻/汇总/回顾类旧闻、公司回购分红业绩等公告、例行答记者问/发布会通报/调查进展说明、专家分析/解读/评论、体育/文娱/教育/社会活动、传闻预期等笼统新闻；\n"
        "3. 总条数 5-10 条，没有符合条件的内容可以少选；无法说清受益/利空板块及传导逻辑的不要选。\n"
        "二、输出内容：\n"
        "1. overall_summary：本期总体判断（180-280字），概括最重要的政策方向、全球科技产业变化及对A股主线/板块的潜在影响；\n"
        "2. sections：按主题分节（没有内容的节可省略），节标题只能从以下四类中选择："
        "“中国重大政策”“其他中国政策与数据进展”“美国及全球政策”“全球科技与产业进展”；每节含 title、summary（本节概述1-2句）、items；\n"
        "3. 每个 item 必须引用输入中的 id（不得编造，且同一条新闻只能使用一次），字段："
        "id、headline（政策/事件要点标题，如“七部门推出30项举措：民营经济从准入公平走向机会公平”）、"
        "document（政策文件/会议/机构名称，没有写空字符串）、department（发布或研究机构）、"
        "stage（正式通知/征求意见稿/会议部署/数据发布/总统备忘录/科研进展/其他）、"
        "date（发布时间或事件日期，引用输入时间写明年月日）、"
        "content（具体政策/核心内容，150-280字；用分号列点写清措施、数字、时间表、资金规模、实施期限等；"
        "只能基于输入事实合理概括，输入未披露的细节写“公开摘要未披露具体细则，待核实”，不得编造）、"
        "beneficiary_sectors（真正利好的A股板块名称数组，0-5个，用常见同花顺行业/概念板块名；必须基于传导逻辑，无则 []，严禁把新闻中提到的板块直接当利好）、"
        "negative_sectors（明确利空/压制的板块数组，0-5个；补贴退坡、需求下滑、监管收紧、加税/限制等必须放这里而不是利好；无则 []）、"
        "impact_reason（50-120字，说明为什么利好/利空这些板块：政策/事件→业务需求/成本/估值→板块，方向必须与两个板块数组一致）、"
        "watch（后续跟踪变量/待验证点，≤60字）；\n"
        "4. watchlist：从已选新闻提炼 0-8 条重点观察项，每项 {event, stage, variable}；\n"
        "5. 语言专业、具体、简洁，区分已知事实与判断；不要输出风险提示字段；只输出一个 JSON 对象，不要输出 Markdown。\n"
        "JSON 结构：{\"overall_summary\": \"...\", "
        "\"sections\": [{\"title\": \"中国重大政策\", \"summary\": \"本节概述\", \"items\": [{\"id\": 0, \"headline\": \"...\", "
        "\"document\": \"...\", \"department\": \"...\", \"stage\": \"...\", \"date\": \"...\", \"content\": \"...\", "
        "\"beneficiary_sectors\": [\"利好板块\"], \"negative_sectors\": [\"利空板块\"], \"impact_reason\": \"...\", \"watch\": \"...\"}]}], "
        "\"watchlist\": [{\"event\": \"...\", \"stage\": \"...\", \"variable\": \"...\"}]}"
    )
    if feedback_lessons:
        system += (
            "\n三、用户历史点评与偏好（来自之前发布内容的纠错，必须遵守，优先级高于默认规则）：\n"
            + "\n".join(f"- {x}" for x in feedback_lessons[:20])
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
        f"请基于以下 {trade_date} 近24小时新闻条目输出《全球重大政策与科技产业简报》JSON：\n"
        + json.dumps(payload_items, ensure_ascii=False)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_sectors(raw: Any) -> list[str]:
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


def sanitize_digest(data: dict[str, Any] | None, items: list[dict[str, Any]]) -> dict[str, Any]:
    data = data if isinstance(data, dict) else {}
    by_id = {int(it["id"]): it for it in items}
    seen_ids: set[int] = set()
    sections: list[dict[str, Any]] = []
    total_items = 0
    for sec in data.get("sections") or []:
        if not isinstance(sec, dict) or len(sections) >= 4:
            continue
        title = _clean_text(sec.get("title"), 40)
        sec_items: list[dict[str, Any]] = []
        for entry in sec.get("items") or []:
            if not isinstance(entry, dict) or len(sec_items) >= 6 or total_items >= MAX_KEY_NEWS:
                break
            try:
                idx = int(entry.get("id"))
            except (TypeError, ValueError):
                continue
            if idx not in by_id or idx in seen_ids:
                continue
            seen_ids.add(idx)
            src = by_id[idx]
            neg_sectors = _parse_sectors(entry.get("negative_sectors"))
            pos_sectors = [x for x in _parse_sectors(entry.get("beneficiary_sectors")) if x not in neg_sectors]
            sec_items.append(
                {
                    "id": idx,
                    "headline": _clean_text(entry.get("headline") or src.get("title"), 80),
                    "document": _clean_text(entry.get("document"), 100),
                    "department": _clean_text(entry.get("department") or src.get("dept") or src.get("source"), 60),
                    "stage": _clean_text(entry.get("stage"), 30),
                    "date": _clean_text(entry.get("date") or src.get("time"), 30),
                    "content": _clean_text(entry.get("content") or entry.get("summary"), 600),
                    "beneficiary_sectors": pos_sectors,
                    "negative_sectors": neg_sectors,
                    "impact_reason": _clean_text(entry.get("impact_reason") or entry.get("benefit_reason"), 300),
                    "watch": _clean_text(entry.get("watch"), 160),
                    "title": src.get("title") or "",
                    "time": src.get("time") or "",
                    "source": src.get("source") or "",
                    "dept": src.get("dept") or "",
                    "category": src.get("category") or "",
                    "url": src.get("url") or "",
                }
            )
            total_items += 1
        if sec_items:
            sections.append(
                {
                    "title": title or "重要政策与进展",
                    "summary": _clean_text(sec.get("summary"), 240),
                    "items": sec_items,
                }
            )
    watchlist = []
    for entry in data.get("watchlist") or []:
        if not isinstance(entry, dict) or len(watchlist) >= 8:
            continue
        event = _clean_text(entry.get("event"), 80)
        if not event:
            continue
        watchlist.append(
            {
                "event": event,
                "stage": _clean_text(entry.get("stage"), 30),
                "variable": _clean_text(entry.get("variable"), 100),
            }
        )
    return {
        "overall_summary": _clean_text(data.get("overall_summary"), 800),
        "sections": sections,
        "watchlist": watchlist,
    }


def build_fallback_digest(items: list[dict[str, Any]], macro_summary: str = "", error: str = "") -> dict[str, Any]:
    """LLM 不可用时的规则兜底：用已有摘要或标题填充，保证页面不是只有链接。"""
    sec_items = []
    for it in items[:MAX_KEY_NEWS]:
        content = it.get("summary") or ""
        if not content:
            kw = "、".join(str(k) for k in (it.get("matched_keywords") or [])[:4])
            content = f"{it.get('title') or ''}。（该来源仅提供标题，未提供正文摘要" + (f"；命中关键词：{kw}" if kw else "") + "）"
        sec_items.append(
            {
                "id": it.get("id"),
                "headline": it.get("title") or "",
                "document": "",
                "department": it.get("dept") or it.get("source") or "",
                "stage": "",
                "date": it.get("time") or "",
                "content": content[:600],
                "beneficiary_sectors": [],
                "negative_sectors": [],
                "impact_reason": "",
                "watch": "",
                "title": it.get("title") or "",
                "time": it.get("time") or "",
                "source": it.get("source") or "",
                "dept": it.get("dept") or "",
                "category": it.get("category") or "",
                "url": it.get("url") or "",
            }
        )
    overall = _clean_text(macro_summary, 800) or f"近24小时共采集 {len(items)} 条宏观/政策/国际新闻（LLM 摘要暂不可用，以下展示原始摘要）。"
    return {
        "overall_summary": overall,
        "sections": [{"title": "重点政策与要闻（规则摘要）", "summary": "LLM 摘要暂不可用，以下为原始新闻摘要。", "items": sec_items}] if sec_items else [],
        "watchlist": [],
    }


def _digest_key(items: list[dict[str, Any]], trade_date: str, feedback_lessons: list[str] | None = None) -> str:
    sig = {
        "date": trade_date,
        "version": DIGEST_PROMPT_VERSION,
        "items": [(it.get("id"), it.get("title"), it.get("time"), it.get("url")) for it in items],
        "feedback": list(feedback_lessons or []),
    }
    return hashlib.sha1(json.dumps(sig, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def append_news_sft_record(
    path: Path,
    *,
    trade_date: str,
    messages: list[dict[str, str]],
    result: dict[str, Any],
    feedback_lessons: list[str] | None = None,
) -> None:
    """把当天新闻简报的完整输入、输出与用户偏好写入 SFT JSONL（按 cache_key 去重）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = result.get("meta") or {}
    cache_key = str(meta.get("cache_key") or "")
    if not cache_key:
        return
    existing_keys: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("cache_key"):
                existing_keys.add(str(row.get("cache_key")))
    if cache_key in existing_keys:
        return
    completion = {
        "overall_summary": result.get("overall_summary") or "",
        "sections": result.get("sections") or [],
        "watchlist": result.get("watchlist") or [],
    }
    record = {
        "task": "news_brief",
        "trade_date": trade_date,
        "generated_at": meta.get("generated_at") or "",
        "model": meta.get("model") or "",
        "prompt_version": meta.get("prompt_version"),
        "cache_key": cache_key,
        "feedback_lessons": list(feedback_lessons or []),
        "messages": messages,
        "completion": json.dumps(completion, ensure_ascii=False),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_news_digest(
    trade_date: str,
    global_news: dict[str, Any] | None,
    output_path: Path,
    env: dict[str, str] | None = None,
    macro_summary: str = "",
    feedback_records: list[dict[str, Any]] | None = None,
    sft_path: Path | None = None,
) -> dict[str, Any]:
    """生成/复用近24小时重大新闻摘要与总结，写 news_digest.json；可选写入 SFT 数据集。"""
    env = env if env is not None else os.environ
    output_path = Path(output_path)
    items = collect_digest_items(global_news)
    now = datetime.now(CN_TZ).isoformat(timespec="seconds")
    lessons = build_feedback_lessons(feedback_records or [])
    key = _digest_key(items, trade_date, lessons)
    meta_base = {
        "trade_date": trade_date,
        "generated_at": now,
        "prompt_version": DIGEST_PROMPT_VERSION,
        "cache_key": key,
        "item_count": len(items),
        "feedback_count": len(feedback_records or []),
        "feedback_lessons": len(lessons),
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

    messages = build_digest_messages(trade_date, items, lessons)
    digest_env = dict(env)
    digest_env.setdefault("LLM_MAX_TOKENS", "6000")
    digest_env.setdefault("LLM_TIMEOUT", "120")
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
            has_items = any(sec.get("items") for sec in cleaned.get("sections") or [])
            if not cleaned["overall_summary"] and not has_items:
                status = "error"
                error = "新闻摘要 LLM 返回结构为空"
            else:
                result = {"meta": {**meta_base, "status": "ok", "error": None, "model": llm.get("model"), "note": "AI 根据近24小时多源新闻生成摘要与总结；仅为信息汇总，不构成投资建议。"}, **cleaned}
                if sft_path is not None:
                    append_news_sft_record(
                        Path(sft_path),
                        trade_date=trade_date,
                        messages=messages,
                        result=result,
                        feedback_lessons=lessons,
                    )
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
