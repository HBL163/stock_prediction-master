#!/usr/bin/env python3
"""同花顺问财 OpenAPI 公共客户端（估值分位 / 历史估值序列 / 新闻公告检索）。

只使用环境变量 ``IWENCAI_API_KEY``，不读取本地密钥文件。
所有调用共享调用预算；当日额度耗尽（HTTP 401 或正文提示“次数已用完”）时
立即抛出 :class:`IwencaiQuotaError`，由上层停止本轮后续问财请求并改用缓存。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from typing import Any

import requests

IWENCAI_BASE_URL = "https://openapi.iwencai.com"
QUERY2DATA_URL = f"{IWENCAI_BASE_URL}/v1/query2data"
SEARCH_URL = f"{IWENCAI_BASE_URL}/v1/comprehensive/search"

DEFAULT_SKILL_VERSION = "1.0.0"
SECTOR_SKILL = "hithink-sector-selector"
INDUSTRY_SKILL = "hithink-industry-query"
NEWS_SKILL = "news-search"
ANNOUNCEMENT_SKILL = "announcement-search"

# SkillHub 上已安装的问财技能共享同一网关，但每个技能 ID 有独立额度；
# 历史估值序列查询按轮询均匀使用这些技能，避免单个技能额度提前耗尽。
SERIES_SKILLS = [
    "hithink-industry-query",
    "hithink-astock-selector",
    "hithink-finance-query",
    "hithink-market-query",
    "hithink-zhishu-query",
    "hithink-basicinfo-query",
    "hithink-business-query",
    "hithink-event-query",
    "hithink-insresearch-query",
    "hithink-macro-query",
    "hithink-management-query",
    "hithink-cb-selector",
    "hithink-etf-selector",
    "hithink-fund-query",
    "hithink-fund-selector",
    "hithink-fundcompany-selector",
    "hithink-fundmanager-selector",
    "hithink-futures-query",
    "hithink-futures-selector",
    "hithink-hkstock-selector",
    "hithink-usstock-selector",
    "hithink-sector-selector",
]


class IwencaiError(RuntimeError):
    """问财接口通用错误。"""


class IwencaiAuthError(IwencaiError):
    """API Key 缺失或无效。"""


class IwencaiQuotaError(IwencaiError):
    """当日调用额度已用完。"""


def clean_api_key(value: str | None) -> str:
    """清理复制 Secret 时可能带入的换行、空格、引号与 Bearer 前缀。"""
    text = str(value or "").strip()
    if text.lower().startswith("export "):
        text = text[7:].strip()
    if text.startswith("IWENCAI_API_KEY="):
        text = text.split("=", 1)[1]
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    text = text.strip().strip('"').strip("'")
    return re.sub(r"\s+", "", text)


def get_api_key() -> str | None:
    """从环境变量读取并清理问财 API Key。"""
    key = clean_api_key(os.environ.get("IWENCAI_API_KEY"))
    return key or None


class IwencaiClient:
    """带调用预算与配额错误识别的问财客户端。"""

    def __init__(self, max_calls: int | None = None, api_key: str | None = None) -> None:
        if max_calls is None:
            try:
                max_calls = int(os.environ.get("IWENCAI_MAX_CALLS", "70"))
            except ValueError:
                max_calls = 70
        self.max_calls = max(0, max_calls)
        self.calls = 0
        self.api_key = clean_api_key(api_key) if api_key else get_api_key()
        self.quota_exhausted = False
        self.disabled_reason: str | None = None
        self.skill_quota_exhausted: set[str] = set()
        self.skill_calls: dict[str, int] = {}
        self._skill_cursor = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key) and not self.quota_exhausted and self.calls < self.max_calls

    def _headers(self, skill_id: str, skill_version: str = DEFAULT_SKILL_VERSION) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Claw-Call-Type": "normal",
            "X-Claw-Skill-Id": skill_id,
            "X-Claw-Skill-Version": skill_version,
            "X-Claw-Plugin-Id": "none",
            "X-Claw-Plugin-Version": "none",
            "X-Claw-Trace-Id": secrets.token_hex(32),
        }

    def _post(self, url: str, payload: dict[str, Any], skill_id: str, timeout: float = 60) -> dict[str, Any]:
        if not self.api_key:
            self.disabled_reason = "未配置 IWENCAI_API_KEY"
            raise IwencaiAuthError(self.disabled_reason)
        if skill_id in self.skill_quota_exhausted:
            raise IwencaiQuotaError(f"{skill_id} 当日调用额度已用完")
        if self.calls >= self.max_calls:
            self.disabled_reason = f"达到本轮问财调用预算上限 {self.max_calls}"
            raise IwencaiError(self.disabled_reason)
        self.calls += 1
        self.skill_calls[skill_id] = self.skill_calls.get(skill_id, 0) + 1
        try:
            resp = requests.post(
                url,
                headers=self._headers(skill_id),
                json=payload,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise IwencaiError(f"问财请求失败: {type(exc).__name__}: {exc}") from exc
        body_text = resp.text or ""
        if resp.status_code in (401, 403) or "次数已用完" in body_text:
            if "次数已用完" in body_text or "额度" in body_text:
                self.skill_quota_exhausted.add(skill_id)
                self.disabled_reason = f"{skill_id} 问财当日调用额度已用完"
                raise IwencaiQuotaError(self.disabled_reason)
            self.disabled_reason = f"问财鉴权失败 HTTP {resp.status_code}"
            raise IwencaiAuthError(self.disabled_reason)
        resp.raise_for_status()
        try:
            data = resp.json()
        except Exception as exc:
            raise IwencaiError(f"问财响应非 JSON: {exc}") from exc
        if isinstance(data, dict) and data.get("status_code") not in (None, 0, "0"):
            msg = str(data.get("msg") or data.get("message") or "")
            if "次数" in msg or "额度" in msg:
                self.skill_quota_exhausted.add(skill_id)
                self.disabled_reason = f"{skill_id} 问财当日调用额度已用完"
                raise IwencaiQuotaError(self.disabled_reason)
        return data

    def query2data(
        self,
        query: str,
        *,
        skill_id: str = SECTOR_SKILL,
        skill_pool: list[str] | None = None,
        limit: int = 500,
        page: int = 1,
        timeout: float = 60,
    ) -> dict[str, Any]:
        """调用问财选板块/选股/行业查询接口；skill_pool 存在时在多个技能额度间轮询。"""
        payload = {
            "query": query,
            "page": str(page),
            "limit": str(limit),
            "is_cache": "1",
            "expand_index": "true",
        }
        if not skill_pool:
            try:
                return self._post(QUERY2DATA_URL, payload, skill_id, timeout=timeout)
            except IwencaiQuotaError:
                self.quota_exhausted = True
                raise
        pool = list(skill_pool)
        last_error: Exception | None = None
        n = len(pool)
        start = self._skill_cursor % n
        for offset in range(n):
            idx = (start + offset) % n
            sid = pool[idx]
            if sid in self.skill_quota_exhausted:
                continue
            try:
                data = self._post(QUERY2DATA_URL, payload, sid, timeout=timeout)
                self._skill_cursor = (idx + 1) % n
                return data
            except IwencaiQuotaError as exc:
                last_error = exc
                continue
        self.quota_exhausted = True
        if last_error is not None:
            raise last_error
        self.disabled_reason = "所有问财技能当日调用额度均已用完"
        raise IwencaiQuotaError(self.disabled_reason)

    def search_news(
        self,
        query: str,
        *,
        size: int = 5,
        channel: str = "news",
        skill_id: str = NEWS_SKILL,
        timeout: float = 30,
    ) -> dict[str, Any]:
        """调用同花顺问财资讯搜索接口（news / announcement 等频道）。"""
        payload = {
            "query": query,
            "channels": [channel],
            "app_id": "AIME_SKILL",
            "size": int(size),
        }
        try:
            return self._post(SEARCH_URL, payload, skill_id, timeout=timeout)
        except IwencaiQuotaError:
            self.quota_exhausted = True
            raise


def parse_key_date(key: str) -> str | None:
    """从 ``市盈率分位点[20261218]`` 这类字段名中提取 ISO 日期。"""
    m = re.search(r"\[(\d{8})\]", str(key or ""))
    if not m:
        return None
    raw = m.group(1)
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"


def board_code_from_row(row: dict[str, Any]) -> str | None:
    """从问财返回行中提取同花顺板块/指数代码（6 位数字）。"""
    for key in ("指数代码", "板块代码", "代码", "股票代码"):
        value = row.get(key)
        if value is None:
            continue
        m = re.search(r"(\d{6})", str(value))
        if m:
            return m.group(1)
    return None


def board_name_from_row(row: dict[str, Any]) -> str | None:
    """从问财返回行中提取板块/指数简称。"""
    for key in ("指数简称", "板块名称", "行业名称", "简称", "名称", "股票简称"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None
