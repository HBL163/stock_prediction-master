#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""大模型催化真实性分析：给当日涨停池每只票做结构化催化评估。

完全可配置（OpenAI 兼容协议，不写死任何厂商）：
- LLM_API_KEY：必需，未配置时优雅降级（返回空，流水线照常跑规则特征）
- LLM_API_BASE：如通义千问 https://dashscope.aliyuncs.com/compatible-mode/v1
  Kimi https://api.moonshot.cn/v1、智谱 https://open.bigmodel.cn/api/paas/v4
- LLM_MODEL：如 qwen-plus / moonshot-v1-8k / glm-4-flash 等
- LLM_TIMEOUT：单请求超时秒数（默认 60）；LLM_CATALYST_BUDGET：总预算秒数（默认 600）

防未来泄漏：只使用 T 日及以前的新闻文本（按新闻时间过滤）。
成本控制：每批 10 只一次请求，温度 0，只输出 JSON；解析失败重试 1 次，
仍失败该批降级为规则默认值，单票/单批失败不影响其他票。
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import requests

ROOT = Path(__file__).resolve().parents[2]
CATALYST_TYPES = ("涨价", "业绩", "订单", "政策", "重组", "股权", "题材", "无明确催化")
BATCH_SIZE = 10

# 规则降级/中性填充值（训练样本无 LLM 特征时用同一组中性值）
NEUTRAL = {
    "llm_evidence_level": 1.5,
    "llm_business_relevance": 0.5,
    "llm_is_rumor": 0.0,
    "llm_expectation_gap": 0.0,
    "llm_persistence_score": 0.5,
    "llm_authenticity_score": 0.5,
    "llm_available": 0.0,
}

PROVIDER_HINTS = (
    "通义千问 LLM_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1 LLM_MODEL=qwen-plus；"
    "Kimi LLM_API_BASE=https://api.moonshot.cn/v1 LLM_MODEL=moonshot-v1-8k；"
    "智谱 LLM_API_BASE=https://open.bigmodel.cn/api/paas/v4 LLM_MODEL=glm-4-flash"
)


def llm_config(env: dict[str, str] | None = None) -> dict[str, str] | None:
    """读取 LLM 配置；缺任一项返回 None 并打印清晰提示（不写死厂商默认值）。"""
    env = env if env is not None else dict(os.environ)
    key = (env.get("LLM_API_KEY") or "").strip()
    base = (env.get("LLM_API_BASE") or "").strip().rstrip("/")
    model = (env.get("LLM_MODEL") or "").strip()
    missing = [n for n, v in (("LLM_API_KEY", key), ("LLM_API_BASE", base), ("LLM_MODEL", model)) if not v]
    if missing:
        print(f"[llm_catalyst] 未配置 {','.join(missing)}，跳过大模型催化分析，降级为规则特征。{PROVIDER_HINTS}")
        return None
    return {"key": key, "base": base, "model": model}


def _clamp(v: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


def normalize_item(raw: dict[str, Any]) -> dict[str, Any]:
    """把 LLM 返回的单票结果规范化/钳制到合法区间。"""
    ctype = str(raw.get("catalyst_type") or "题材").strip()
    if ctype not in CATALYST_TYPES:
        ctype = "题材"
    evidence = _clamp(raw.get("evidence_level"), 0, 3, 1.0)
    relevance = _clamp(raw.get("business_relevance"), 0, 1, 0.5)
    is_rumor = bool(raw.get("is_rumor"))
    gap = _clamp(raw.get("expectation_gap"), -1, 1, 0.0)
    persistence = _clamp(raw.get("persistence_score"), 0, 1, 0.5)
    # 真实性综合分：证据+相关度+持续性加权，传闻直接打折
    # 业绩/营收占比权重压低（用户2026-12-30）：relevance 仅15%，重证据与持续性
    authenticity = (evidence / 3 * 0.5 + relevance * 0.15 + persistence * 0.35)
    if is_rumor:
        authenticity *= 0.4
    return {
        "catalyst_type": ctype,
        "evidence_level": evidence,
        "business_relevance": relevance,
        "is_rumor": is_rumor,
        "expectation_gap": gap,
        "persistence_score": persistence,
        "authenticity_score": round(authenticity, 4),
        "reason": str(raw.get("reason") or "")[:120],
        "source": "llm",
    }


def to_features(item: dict[str, Any] | None) -> dict[str, float]:
    """LLM 结果 -> 数值特征；无结果时中性填充，llm_available=0 标注。"""
    if not item:
        return dict(NEUTRAL)
    return {
        "llm_evidence_level": float(item["evidence_level"]),
        "llm_business_relevance": float(item["business_relevance"]),
        "llm_is_rumor": 1.0 if item["is_rumor"] else 0.0,
        "llm_expectation_gap": float(item["expectation_gap"]),
        "llm_persistence_score": float(item["persistence_score"]),
        "llm_authenticity_score": float(item["authenticity_score"]),
        "llm_available": 1.0,
    }


def parse_llm_json(text: str) -> list[dict[str, Any]]:
    """从 LLM 输出中提取 JSON 数组（容忍 markdown 代码块与前后杂文）。"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.M)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("LLM 输出中无 JSON 数组")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, list):
        raise ValueError("LLM 输出不是数组")
    return [x for x in data if isinstance(x, dict)]


def collect_news_snippets(trade_date: str, news_path: Path | None = None) -> list[dict[str, str]]:
    """收集 T 日及以前的新闻标题/摘要（防未来泄漏：按时间字符串过滤）。"""
    path = news_path or ROOT / "site" / "limitup" / "global_news.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items: list[dict[str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("title"):
                t = str(node.get("time") or "")
                if not t or t[:10] <= trade_date:
                    items.append({"title": str(node["title"])[:100],
                                  "summary": str(node.get("summary") or "")[:100],
                                  "time": t, "source": str(node.get("source") or "")})
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    # 去重
    seen, out = set(), []
    for it in items:
        if it["title"] not in seen:
            seen.add(it["title"])
            out.append(it)
    return out


def _snippets_for(stock: dict[str, Any], news: list[dict[str, str]], limit: int = 3) -> list[str]:
    name = str(stock.get("name") or "")
    themes = [str(r) for r in (stock.get("reasons") or [])]
    hits = []
    for it in news:
        text = it["title"] + it["summary"]
        if (name and name in text) or any(t and t in text for t in themes):
            hits.append(f"[{it['time'][:16]} {it['source']}] {it['title']}")
        if len(hits) >= limit:
            break
    return hits


def build_prompt(batch: list[dict[str, Any]], news: list[dict[str, str]], trade_date: str) -> str:
    lines = [
        f"你是A股短线催化分析师。以下是{trade_date}涨停股票及涨停原因/相关新闻，"
        "逐只判断催化真实性。只输出JSON数组，不要解释。每个元素字段：",
        '{"code":"代码","catalyst_type":"涨价/业绩/订单/政策/重组/股权/题材/无明确催化",'
        '"evidence_level":0-3整数(3公司公告/2官方政策或权威媒体/1题材标签/0传闻),'
        '"business_relevance":0-1(催化与公司主营相关度,蹭热点接近0),'
        '"is_rumor":true/false,"expectation_gap":-1到1(超预期为正,利好出尽为负),'
        '"persistence_score":0-1(催化持续性),"reason":"一句话理由"}',
        "",
    ]
    for s in batch:
        reasons = "+".join(str(r) for r in (s.get("reasons") or [])) or "无"
        lines.append(f"- {s.get('code')} {s.get('name')} 连板{s.get('boards')} 涨停原因:{reasons}")
        for snip in _snippets_for(s, news):
            lines.append(f"  新闻:{snip}")
    return "\n".join(lines)


def _call_llm(config: dict[str, str], prompt: str, timeout: float) -> str:
    resp = requests.post(
        f"{config['base']}/chat/completions",
        headers={"Authorization": f"Bearer {config['key']}", "Content-Type": "application/json"},
        json={"model": config["model"], "temperature": 0,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def analyze_stocks(
    stocks: list[dict[str, Any]],
    trade_date: str,
    *,
    env: dict[str, str] | None = None,
    news: list[dict[str, str]] | None = None,
    caller: Callable[[dict[str, str], str, float], str] | None = None,
) -> dict[str, dict[str, Any]]:
    """批量分析当日涨停池，返回 {code: 规范化结果}；任何失败都降级不抛错。"""
    config = llm_config(env)
    if not config or not stocks:
        return {}
    env = env if env is not None else dict(os.environ)
    timeout = _clamp(env.get("LLM_TIMEOUT"), 5, 300, 60)
    budget = _clamp(env.get("LLM_CATALYST_BUDGET"), 30, 3600, 600)
    news = news if news is not None else collect_news_snippets(trade_date)
    call = caller or _call_llm
    results: dict[str, dict[str, Any]] = {}
    deadline = time.monotonic() + budget
    batches = [stocks[i:i + BATCH_SIZE] for i in range(0, len(stocks), BATCH_SIZE)]
    for idx, batch in enumerate(batches):
        if time.monotonic() > deadline:
            print(f"[llm_catalyst] 超出总预算{budget:.0f}s，剩余{len(batches) - idx}批降级为规则特征")
            break
        prompt = build_prompt(batch, news, trade_date)
        parsed: list[dict[str, Any]] | None = None
        for attempt in (1, 2):  # 解析/调用失败重试1次
            try:
                parsed = parse_llm_json(call(config, prompt, timeout))
                break
            except Exception as exc:  # noqa: BLE001 降级优先
                print(f"[llm_catalyst] 第{idx + 1}批第{attempt}次调用失败: {exc}")
        if not parsed:
            continue
        by_code = {str(x.get("code")): x for x in parsed}
        for s in batch:
            raw = by_code.get(str(s.get("code")))
            if raw:
                results[str(s.get("code"))] = normalize_item(raw)
    print(f"[llm_catalyst] 模型={config['model']} 批次={len(batches)} 成功分析={len(results)}/{len(stocks)}只")
    return results
