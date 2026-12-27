#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读取用户对新闻简报的 GitHub Issue 点评，转为 LLM 偏好提示与训练数据。

反馈入口：页面新闻卡片上的「✍️ 点评/纠错」链接会打开带 news-feedback 标签的 GitHub Issue，
用户只需在「我的点评/修正」后填写内容（也可在 issue 里追加评论）。
本模块用 GITHUB_TOKEN 读取这些 issue 及评论，保存到 data/news_feedback.jsonl，
并生成可注入提示词的用户偏好摘要。
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

UA = "stock-prediction-news-feedback/1.0"
DEFAULT_REPO = "HBL163/stock_prediction-master"
FEEDBACK_MARKER = "我的点评/修正"


def _api_get(url: str, token: str, timeout: float = 15.0) -> Any:
    resp = requests.get(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": UA,
        },
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub API HTTP {resp.status_code}: {resp.text[:120]}")
    return resp.json()


def _extract_feedback_text(body: str) -> str:
    """提取 issue 正文里「我的点评/修正」标记后的内容。"""
    text = str(body or "")
    idx = text.find(FEEDBACK_MARKER)
    if idx >= 0:
        tail = text[idx + len(FEEDBACK_MARKER):]
        tail = tail.lstrip("：: \t")
        return tail.strip()
    return ""


def parse_issue(issue: dict[str, Any], comments: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """把 GitHub issue + 评论解析为结构化反馈记录。"""
    title = str(issue.get("title") or "")
    body = str(issue.get("body") or "")
    m = re.search(r"(\d{4}-\d{2}-\d{2})", title) or re.search(r"新闻日期[：:]\s*(\d{4}-\d{2}-\d{2})", body)
    date = m.group(1) if m else ""
    headline = ""
    if "|" in title:
        headline = title.split("|", 1)[1].strip()
    else:
        hm = re.search(r"新闻标题[：:]\s*(.+)", body)
        headline = hm.group(1).strip() if hm else title
    own = _extract_feedback_text(body)
    comment_texts = []
    for c in comments or []:
        cbody = str(c.get("body") or "").strip()
        if cbody:
            comment_texts.append(cbody)
    feedback = "\n".join(x for x in [own] + comment_texts if x).strip()
    # 去掉模板里的占位提示
    feedback = re.sub(r"^【[^】]*】\s*", "", feedback).strip()
    if feedback in ("", "（可写：删掉/保留/应列利好或利空板块/原因/其他要求）", "无", "None"):
        feedback = ""
    return {
        "issue_number": issue.get("number"),
        "date": date,
        "headline": headline[:120],
        "feedback": feedback[:800],
        "body_ai": {
            "beneficiary_sectors": _body_field(body, "AI利好板块"),
            "negative_sectors": _body_field(body, "AI利空板块"),
            "impact_reason": _body_field(body, "AI影响逻辑"),
        },
        "created_at": issue.get("created_at") or "",
        "updated_at": issue.get("updated_at") or "",
        "url": issue.get("html_url") or "",
        "comments": [
            {"body": str(c.get("body") or "")[:800], "created_at": c.get("created_at") or ""}
            for c in comments or []
            if str(c.get("body") or "").strip()
        ],
    }


def _body_field(body: str, label: str) -> str:
    m = re.search(rf"{re.escape(label)}[：:]\s*(.+)", str(body or ""))
    if not m:
        return ""
    val = m.group(1).strip()
    return "" if val in ("无", "—", "-", "None") else val[:200]


def fetch_github_feedback(
    env: dict[str, str] | None = None,
    *,
    token: str = "",
    repo: str = "",
    max_issues: int = 50,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """通过 GitHub API 读取带 news-feedback 标签的 issue 及其评论；失败返回空列表。"""
    import os

    env = env if env is not None else os.environ
    token = token or str(env.get("GITHUB_TOKEN") or env.get("GH_TOKEN") or "").strip()
    repo = repo or str(env.get("GITHUB_REPOSITORY") or DEFAULT_REPO).strip()
    if not token or not repo:
        return []
    try:
        url = f"https://api.github.com/repos/{repo}/issues?state=all&per_page={max_issues}&sort=created&direction=desc"
        issues = _api_get(url, token, timeout=timeout)
        if not isinstance(issues, list):
            return []
        out: list[dict[str, Any]] = []
        for issue in issues:
            if not isinstance(issue, dict) or issue.get("pull_request"):
                continue
            title = str(issue.get("title") or "")
            labels = {str(l.get("name") or "") for l in issue.get("labels") or [] if isinstance(l, dict)}
            if not (title.startswith("[新闻点评]") or "news-feedback" in labels):
                continue
            comments: list[dict[str, Any]] = []
            if int(issue.get("comments") or 0) > 0 and issue.get("number"):
                try:
                    comments = _api_get(
                        f"https://api.github.com/repos/{repo}/issues/{issue['number']}/comments?per_page=50",
                        token,
                        timeout=timeout,
                    )
                    if not isinstance(comments, list):
                        comments = []
                except Exception:  # noqa: BLE001 - 单条评论失败不影响整体
                    comments = []
            rec = parse_issue(issue, comments)
            if rec.get("feedback"):
                out.append(rec)
        return out
    except Exception:  # noqa: BLE001 - 读取反馈失败不阻断每日任务
        return []


def load_feedback_store(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def merge_feedback_store(path: str | Path, fetched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 issue_number 合并去重并写回 data/news_feedback.jsonl，返回全部记录。"""
    path = Path(path)
    existing = load_feedback_store(path)
    by_number: dict[Any, dict[str, Any]] = {}
    for rec in existing + list(fetched or []):
        num = rec.get("issue_number")
        key = num if num is not None else (rec.get("created_at"), rec.get("headline"))
        by_number[key] = rec
    merged = sorted(
        by_number.values(),
        key=lambda r: (str(r.get("date") or ""), str(r.get("created_at") or "")),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return merged


def feedback_lessons(records: list[dict[str, Any]] | None, limit: int = 20) -> list[str]:
    """把最近点评压缩为可注入 LLM 提示词的偏好规则/示例列表。"""
    out: list[str] = []
    items = [r for r in (records or []) if isinstance(r, dict) and r.get("feedback")]
    # 新反馈优先；limit 限制
    items.sort(key=lambda r: (str(r.get("date") or ""), str(r.get("created_at") or "")), reverse=True)
    for rec in items[:limit]:
        date = str(rec.get("date") or "")
        headline = str(rec.get("headline") or "").strip()
        fb = re.sub(r"\s+", " ", str(rec.get("feedback") or "")).strip()[:300]
        if not fb:
            continue
        prefix = f"{date} " if date else ""
        topic = f"《{headline[:40]}》" if headline else ""
        out.append(f"{prefix}{topic} 用户点评/纠错：{fb}")
    return out
