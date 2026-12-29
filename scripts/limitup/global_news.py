#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全球多源新闻线索采集与涨停原因核实。

初始涨停名单与同花顺原因标签来自同花顺涨停池；核实原因时不再只看同花顺，
而是同时检索：
- Google News RSS（中文简体 + 英文，覆盖全球媒体）
- 同花顺公开新闻快讯
- 新浪财经滚动新闻
- 东方财富 7×24 快讯
- 财联社电报
- 华尔街见闻快讯
- 同花顺问财新闻搜索（配置 IWENCAI_API_KEY 时）
- 宏观/科技/政治：CNBC、纽约时报（科技/经济/政治）、BBC Business、The Verge、36氪、人民网 + Google News 主题检索
按题材关键词（含英文对照）与当日涨停股名称过滤、去重，输出每条线索的来源、
时间、链接与「是否有公开信息提及」的核实状态，供页面展示、LLM 提示词与
垂直模型特征使用。仅做信息收集与交叉核实，不构成投资建议。
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import requests

CN_TZ = timezone(timedelta(hours=8))
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
GOOGLE_RSS = "https://news.google.com/rss/search"
THS_NEWS_URL = "https://news.10jqka.com.cn/tapp/news/push/stock/"
SINA_ROLL_URL = "https://feed.mix.sina.com.cn/api/roll/get"
EASTMONEY_FAST_URL = "https://np-weblist.eastmoney.com/comm/web/getFastNewsList"
CLS_ROLL_URL = "https://www.cls.cn/v1/roll/get_roll_list"
WSCN_LIVES_URL = "https://api-one-wscn.awtmt.com/apiv1/content/lives"

# 美国总统/科技/经济/政治与中国要闻的固定 RSS 源
MACRO_RSS_FEEDS = [
    ("us_tech", "纽约时报科技", "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml", "en", 8),
    ("us_tech", "The Verge", "https://www.theverge.com/rss/index.xml", "en", 8),
    ("us_economy", "CNBC Top News", "https://www.cnbc.com/id/100003114/device/rss/rss.html", "en", 8),
    ("us_economy", "纽约时报经济", "https://rss.nytimes.com/services/xml/rss/nyt/Economy.xml", "en", 8),
    ("us_economy", "BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml", "en", 8),
    ("us_politics", "纽约时报政治", "https://rss.nytimes.com/services/xml/rss/nyt/Politics.xml", "en", 8),
    ("china", "36氪", "https://36kr.com/feed", "zh-CN", 8),
    ("china", "人民网时政", "http://www.people.com.cn/rss/politics.xml", "zh-CN", 8),
    ("intl_media", "BBC China", "http://feeds.bbci.co.uk/news/world/asia/china/rss.xml", "en", 8),
    ("intl_media", "South China Morning Post", "https://www.scmp.com/rss/4/feed", "en", 8),
    ("intl_media", "Nikkei Asia", "https://asia.nikkei.com/rss/feed/nar", "en", 8),
    ("intl_media", "Financial Times", "https://www.ft.com/?format=rss", "en", 8),
]
# Google News 主题检索（在 RSS 之外兜底/补充）
MACRO_GOOGLE_QUERIES = [
    ("us_tech", "US technology AI chips Big Tech", "en-US", "US", "US:en", "en"),
    ("us_economy", "US economy Federal Reserve inflation stocks", "en-US", "US", "US:en", "en"),
    ("us_politics", "US politics White House Congress policy", "en-US", "US", "US:en", "en"),
    ("china", "中国经济 科技 政策 重要新闻", "zh-CN", "CN", "CN:zh-Hans", "zh-CN"),
    ("china_policy", "国务院 常务会议 政治局会议 中央经济工作会议", "zh-CN", "CN", "CN:zh-Hans", "zh-CN"),
    ("china_policy", "site:gov.cn 国务院 政策 通知 意见", "zh-CN", "CN", "CN:zh-Hans", "zh-CN"),
    ("china_policy", "证监会 央行 发改委 工信部 财政部 政策 会议", "zh-CN", "CN", "CN:zh-Hans", "zh-CN"),
    ("china_policy", "新华网 国务院 会议 政策", "zh-CN", "CN", "CN:zh-Hans", "zh-CN"),
    ("intl_media", "China economy trade technology Reuters Bloomberg", "en-US", "US", "US:en", "en"),
    ("intl_media", "China policy geopolitics FT SCMP Nikkei", "en-US", "US", "US:en", "en"),
]
MACRO_CATEGORY_LABELS = {
    "us_tech": "美国科技",
    "us_economy": "美国经济",
    "us_politics": "美国政治",
    "china": "中国要闻",
    "china_policy": "中国官方/会议/政策",
    "intl_media": "国际媒体涉华",
}

# 催化来源分类与优先级：中国政府政策 > 美国/国际主流媒体 > 其他媒体
CATEGORY_GOV = "中国政府政策"
CATEGORY_US = "美国/国际主流媒体"
CATEGORY_OTHER = "其他媒体"
CATEGORY_PRIORITY = {CATEGORY_GOV: 0, CATEGORY_US: 1, CATEGORY_OTHER: 2}

# 公司公告类新闻（回购/分红/业绩等）与政府政策新闻识别
COMPANY_ANNOUNCE_RE = re.compile(
    r"回购|增持|减持|派现|现金红利|每10股|分红|送转|董事会|监事会|股东会|股东大会|"
    r"拟收购|拟出售|中标|签订合同|业绩预告|业绩快报|解禁|质押|问询函|停牌|复牌"
)
POLICY_NEWS_RE = re.compile(
    r"国务院|中共中央|政治局|中央经济工作会议|全国人大|政协|央行|人民银行|财政部|证监会|"
    r"金融监管总局|发改委|工信部|商务部|统计局|国资委|外汇局|海关总署|最高人民法院|"
    r"政策|通知|意见|办法|条例|规划|会议|税收|降准|降息|LPR|MLF|专项债|国债|监管|改革|十五五|十五五规划"
)


NON_MARKET_RE = re.compile(
    r"体育|足球|篮球|排球|乒乓球|羽毛球|网球|奥运|亚运|全运会|马拉松|演唱会|演艺|影视|电影|电视剧|"
    r"综艺|明星|饭圈|校园|教师|考试|招生|医院|疾控|景区|文物|非遗|宗教|慈善|公益|气候|天气"
)
MARKET_POLICY_RE = re.compile(
    r"经济|金融|资本市场|股市|A股|证券|银行|保险|基金|货币|财政|税收|税率|关税|债券|信贷|贷款|"
    r"利率|汇率|外汇|通胀|CPI|PPI|GDP|PMI|工业|制造业|产业链|供应链|芯片|半导体|集成电路|"
    r"人工智能|AI|算力|数据要素|数字经济|平台经济|能源|电力|煤炭|石油|天然气|新能源|光伏|风电|"
    r"储能|电池|汽车|房地产|楼市|基建|投资|消费|以旧换新|补贴|外贸|进出口|出口|进口|贸易|"
    r"上市公司|IPO|再融资|并购|重组|央行|财政部|证监会|发改委|工信部|商务部|统计局|国资委|"
    r"金融监管总局|外汇局|国务院常务会议|政治局会议|中央经济工作会议|十五五|专项债|国债|"
    r"降准|降息|LPR|MLF|新质生产力|科技|创新药"
)


def is_market_policy_news(item: dict[str, Any] | None) -> bool:
    """政府政策新闻需与宏观经济/资本市场/产业直接相关，过滤体育文娱等无关新闻。"""
    if not is_policy_news(item):
        return False
    if not isinstance(item, dict):
        return False
    title = str(item.get("title") or "")
    if NON_MARKET_RE.search(title):
        return False
    text = f"{title} {item.get('summary') or ''}"
    return bool(MARKET_POLICY_RE.search(text))


def is_company_announcement(item: dict[str, Any] | None) -> bool:
    """是否为上市公司回购/分红/业绩等公司公告类快讯。"""
    if not isinstance(item, dict):
        return False
    title = str(item.get("title") or "")
    if COMPANY_ANNOUNCE_RE.search(title):
        return True
    # “XX股份：拟以...” / “XX：关于...” 这类公司公告格式
    if re.match(r"^[\u4e00-\u9fa5A-Za-z0-9*]{2,12}[：:]\s*(拟|关于|公告|签订|收到)", title):
        if not re.search(r"国务院|央行|财政部|证监会|发改委|工信部|商务部|统计局|国资委", title):
            return True
    return False


def is_policy_news(item: dict[str, Any] | None) -> bool:
    """中国侧重大新闻仅保留政府政策/部门要闻，过滤公司公告等非政策快讯。"""
    if not isinstance(item, dict) or not item.get("title"):
        return False
    if is_company_announcement(item):
        return False
    text = f"{item.get('title') or ''} {item.get('summary') or ''}"
    return bool(POLICY_NEWS_RE.search(text))

# 同义/上下游密切相关的关键词组：统计历史涨停活跃与时间线时合并考虑
KEYWORD_GROUPS = {
    "抗量子密码": ["抗量子密码", "后量子密码", "量子安全", "量子科技", "量子计算"],
    "后量子密码": ["后量子密码", "抗量子密码", "量子安全", "量子科技", "量子计算"],
    "量子安全": ["量子安全", "抗量子密码", "后量子密码", "量子科技", "量子计算"],
    "量子科技": ["量子科技", "抗量子密码", "后量子密码", "量子安全", "量子计算"],
    "网络安全": ["网络安全", "信息安全", "AI安全", "数据安全", "信创"],
    "信息安全": ["信息安全", "网络安全", "AI安全", "数据安全", "信创"],
    "AI安全": ["AI安全", "网络安全", "数据安全", "信息安全"],
    "数据安全": ["数据安全", "网络安全", "AI安全", "信息安全"],
    "固态电池": ["固态电池", "钠离子电池", "锂电池", "电池"],
    "机器人概念": ["机器人概念", "机器人", "人形机器人"],
    "机器人": ["机器人", "机器人概念", "人形机器人"],
    "稀土永磁": ["稀土永磁", "稀土"],
}


def keyword_group(keyword: str) -> list[str]:
    kw = str(keyword or "").strip()
    group = KEYWORD_GROUPS.get(kw)
    if group:
        return group
    return [kw] if kw else []


_VARIANT_SUFFIX_RE = re.compile(
    r"(概念股|概念|板块|装备|材料|设备|技术|服务|系统|产品|产业|业务|项目|订单|合作|应用|芯片|器件|工程|方案|园区|基地|集团|壳体|模组|零部件|维修|制造|生产|研发)$"
)


def resolve_keyword_group(
    keyword: str,
    report: dict[str, Any] | None = None,
    related_report: dict[str, Any] | None = None,
) -> list[str]:
    """通用关键词组解析（对所有板块生效）：内置同义组 + 词根去后缀 + 强相关板块名称/命中关键词 + 当日其他题材词根共现。"""
    kw = str(keyword or "").strip()
    if not kw:
        return []
    group = list(dict.fromkeys([kw] + list(KEYWORD_GROUPS.get(kw) or [])))
    base = _strip_suffix(kw)
    root = _VARIANT_SUFFIX_RE.sub("", base).strip() or base
    pool = list(group)
    # 从强相关板块名称与已命中关键词扩展（以板块名或精确命中判断，避免“机器人电池”误扩到电池）
    for b in (related_report or {}).get("boards") or []:
        bname = str(b.get("name") or "").strip()
        matched = [str(k).strip() for k in (b.get("matched_keywords") or []) if str(k).strip()]
        hit = bool(bname) and (
            bname == base or (len(base) >= 2 and (base in bname or bname in base))
            or (root and len(root) >= 2 and (root in bname))
            or kw in matched or base in matched
        )
        if hit:
            pool.append(bname)
            for k in matched:
                if k == base or (root and len(root) >= 2 and root in k) or (len(k) >= 2 and (k in base or base in k)):
                    pool.append(k)
    # 从当日题材关键词共现（共享词根）
    for th in (report or {}).get("themes") or []:
        k = str(th.get("keyword") or "").strip()
        if not k:
            continue
        if (root and len(root) >= 2 and (root in k or k in root)) or (base and len(base) >= 2 and (base in k or k in base)):
            pool.append(k)
    out: list[str] = []
    for k in pool:
        k = str(k).strip()
        if k and k not in out and (len(k) >= 2 or k == kw):
            out.append(k)
    return out[:6]
GOV_SOURCE_KEYS = ("gov.cn", "中国政府网", "新华社", "新华网", "人民网", "央视", "经济日报", "证券时报", "上海证券报", "中国证券报")
GOV_POLICY_WORDS = ("国务院", "政治局", "中央经济工作会议", "证监会", "央行", "人民银行", "发改委", "工信部", "财政部",
                    "商务部", "国资委", "金融监管", "部委", "政策", "通知", "意见", "办法", "规划", "试点", "监管", "会议")
US_MAJOR_KEYS = ("cnbc", "new york times", "nytimes", "wall street journal", "wsj", "bloomberg", "reuters",
                 "financial times", "ft.com", "the verge", "techcrunch", "bbc", "associated press", "ap news",
                 "barron", "marketwatch", "nikkei", "scmp", "south china morning post", "washington post",
                 "politico", "axios", "cnn", "fortune", "forbes", "business insider", "insideevs")


# 来源分层权重：官方/通讯社/专业财经快讯 > 主流媒体 > 聚合与自媒体。
# 权重进入相关度打分与同事件聚类时的代表条目选择；黑名单来源只降权不硬删，
# 避免某类新闻只剩低质来源时整类为空（但排序会沉底）。
SOURCE_WEIGHT_TIERS: tuple[tuple[float, tuple[str, ...]], ...] = (
    (3.0, ("gov.cn", "中国政府网", "国务院", "证监会", "中国人民银行", "人民银行", "央行",
           "工信部", "工业和信息化部", "发改委", "国家发展改革委", "财政部官网", "商务部官网",
           "新华社", "新华网", "人民网", "央视", "reuters", "路透")),
    (2.5, ("财联社", "华尔街见闻", "证券时报", "上海证券报", "中国证券报", "经济日报",
           "bloomberg", "彭博", "financial times", "ft.com", "wall street journal", "wsj")),
    (2.0, ("cnbc", "new york times", "nytimes", "bbc", "nikkei", "scmp", "south china morning post",
           "associated press", "ap news", "politico", "axios", "the verge", "techcrunch",
           "东方财富", "同花顺新闻", "36氪", "第一财经", "财新", "界面新闻")),
    (1.0, ("新浪", "sina", "腾讯", "网易", "搜狐", "凤凰", "环球市场播报", "google news")),
    (0.2, ("facebook", "instagram", "tiktok", "youtube", "yahoo finance", "yahoo", "biggo",
           "msn.com", "aol.com", "investing.com", "seeking alpha", "motley fool", "globe and mail")),
)
DEFAULT_SOURCE_WEIGHT = 1.0
BLOCKED_SOURCE_KEYS = ("facebook", "instagram", "tiktok", "biggo")


def source_weight(item: dict[str, Any] | None) -> float:
    """按来源/渠道/URL 给新闻定权重（越大越权威），未知来源为 1.0。"""
    if not isinstance(item, dict):
        return DEFAULT_SOURCE_WEIGHT
    haystack = " ".join(
        str(item.get(k) or "") for k in ("source", "publisher", "channel", "url")
    ).lower()
    for weight, keys in SOURCE_WEIGHT_TIERS:
        if any(k.lower() in haystack for k in keys):
            return weight
    return DEFAULT_SOURCE_WEIGHT


def is_low_quality_source(item: dict[str, Any] | None) -> bool:
    """社交平台/内容农场类来源（Facebook、BigGo 等），相关度打分中额外降权。"""
    if not isinstance(item, dict):
        return False
    haystack = " ".join(str(item.get(k) or "") for k in ("source", "publisher", "channel")).lower()
    return any(k in haystack for k in BLOCKED_SOURCE_KEYS)


# 国家感知：外国政府部门的常规新闻（巴西财政部债务、法国财政部遭黑客、美国国债拍卖等）
# 与 A 股相关度低，不应靠“财政部/国债”等关键词堆叠排到前面；
# 但明确涉及中国/对华政策（关税、制裁、出口管制）或美联储货币政策的仍保留权重。
FOREIGN_COUNTRIES = (
    "巴西", "法国", "德国", "英国", "日本", "韩国", "印度", "俄罗斯", "加拿大", "澳大利亚",
    "意大利", "西班牙", "荷兰", "瑞士", "墨西哥", "阿根廷", "土耳其", "印尼", "印度尼西亚",
    "越南", "泰国", "马来西亚", "菲律宾", "新加坡", "南非", "沙特", "以色列", "乌克兰",
    "波兰", "瑞典", "挪威", "丹麦", "芬兰", "爱尔兰", "葡萄牙", "希腊", "埃及", "尼日利亚",
    "巴基斯坦", "孟加拉", "斯里兰卡", "智利", "秘鲁", "哥伦比亚", "委内瑞拉", "伊朗", "伊拉克",
)
FOREIGN_GOV_WORDS = ("财政部", "央行", "中央银行", "政府", "国债", "债务", "预算", "议会", "总统", "总理")
CHINA_RELEVANT_WORDS = (
    "中国", "对华", "中方", "A股", "人民币", "关税", "制裁", "出口管制", "实体清单",
    "中美", "中欧", "中日", "中韩", "稀土", "芯片禁令",
)
US_ROUTINE_RE = re.compile(r"美国(财政部|国债|政府).{0,12}(拍卖|发行|得标|投标|债务上限|停摆)|外国央行持有美国国债")
CHINA_DEPT_WORDS = ("证监会", "央行", "人民银行", "工信部", "工业和信息化部", "发改委", "国家发展改革委",
                    "财政部", "商务部", "国务院", "政治局", "国资委", "金融监管总局", "统计局", "海关总署")
INDUSTRY_WORDS = (
    "芯片", "半导体", "人工智能", "算力", "新能源", "光伏", "锂电", "电池", "汽车", "医药",
    "创新药", "军工", "稀土", "机器人", "低空经济", "数据要素", "数字经济", "信创", "网络安全",
    "量子", "核电", "电力", "储能", "房地产", "消费", "资本市场", "A股", "上市公司", "并购重组",
)


def is_foreign_routine_news(item: dict[str, Any] | None) -> bool:
    """外国政府常规新闻（与中国/A股无直接关系），相关度打分时降权。"""
    if not isinstance(item, dict):
        return False
    title = str(item.get("title") or "")
    if any(w in title for w in CHINA_RELEVANT_WORDS):
        return False
    if US_ROUTINE_RE.search(title):
        return True
    return any(c in title for c in FOREIGN_COUNTRIES) and any(w in title for w in FOREIGN_GOV_WORDS)


def has_china_dept_industry(item: dict[str, Any] | None) -> bool:
    """中国部委 + 产业/资本市场关键词同时出现（真政策催化），打分时加权。"""
    if not isinstance(item, dict):
        return False
    title = str(item.get("title") or "")
    if is_foreign_routine_news(item):
        return False
    # 与中国产业无关的外媒新闻丢弃：古巴/加拿大关税等无中国关联且非核心产业链
    if re.search(r"Cuba|古巴", title, re.IGNORECASE) and not re.search(r"中国|China|Chinese", title, re.IGNORECASE):
        return False
    if re.search(r"[A-Za-z]{4,}", title) and not re.search(r"中国|China|Chinese|Beijing|Taiwan|对华", title, re.IGNORECASE):
        core = {"半导体", "稀土/有色", "网络安全"}
        if not (set(ex.get("sectors") or []) & core):
            return False
    if re.search(r"stocks to watch|top ETF|in focus", title, re.IGNORECASE):
        return False
    return any(w in title for w in CHINA_DEPT_WORDS) and any(w in title for w in INDUSTRY_WORDS)


def classify_item(item: dict[str, Any]) -> str:
    """按来源与标题把新闻线索分为 中国政府政策 / 美国/国际主流媒体 / 其他媒体。"""
    source = str(item.get("source") or item.get("publisher") or "")
    title = str(item.get("title") or "")
    channel = str(item.get("channel") or "")
    if any(k in source or k in channel for k in GOV_SOURCE_KEYS) or "中国官方" in channel:
        return CATEGORY_GOV
    # 外国财政部/央行等常规新闻不算中国政府政策（如“巴西财政部预计债务…”）
    if not is_foreign_routine_news(item) and (
        "gov.cn" in str(item.get("url") or "")
        or any(w in title for w in GOV_POLICY_WORDS)
        and any(w in title for w in ("国务院", "中央", "证监会", "央行", "发改委", "工信部", "财政部", "商务部", "部委", "政治局"))
    ):
        return CATEGORY_GOV
    low = source.lower()
    if any(k in low for k in US_MAJOR_KEYS):
        return CATEGORY_US
    return CATEGORY_OTHER


def _item_date(item: dict[str, Any]):
    text = str(item.get("time") or "").strip()[:10]
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def within_window(item: dict[str, Any], start_date, end_date) -> bool:
    """只保留最近 2 天窗口内的消息（无法解析日期的剔除）。"""
    d = _item_date(item)
    return d is not None and start_date <= d <= end_date


def sort_items_by_priority(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for it in items:
        it.setdefault("category", classify_item(it))
        it.setdefault("source_weight", source_weight(it))
    return sorted(
        items,
        key=lambda x: (
            CATEGORY_PRIORITY.get(x.get("category"), 2),
            -float(x.get("source_weight") or DEFAULT_SOURCE_WEIGHT),
            _neg_time(x.get("time")),
        ),
    )


def _priority_time_key(x: dict[str, Any]):
    # 先按类别优先级，再按时间倒序（字符串时间降序用负数不可行，用反转技巧）
    return (CATEGORY_PRIORITY.get(x.get("category"), 2), _neg_time(x.get("time")))


def _neg_time(value: Any) -> str:
    # 生成按时间倒序的排序键：把日期数字取反无法直接做字符串；用 ord 取补
    s = str(value or "")
    return "".join(chr(0x10FFFF - ord(ch)) for ch in s)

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


def parse_rss_items(xml_text: str | bytes, language: str, max_items: int = 8, default_source: str = "") -> list[dict[str, Any]]:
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
        source = _clean_text(node.findtext("source")) or default_source or "Google News"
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


parse_google_rss = parse_rss_items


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
    query = keyword if "when:" in keyword else f"{keyword} when:2d"
    url = (
        GOOGLE_RSS
        + "?q=" + quote(query)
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


def parse_eastmoney_fast_json(payload: Any) -> list[dict[str, Any]]:
    """解析东方财富 7×24 快讯。"""
    lst = ((payload or {}).get("data") or {}).get("fastNewsList") if isinstance(payload, dict) else []
    out = []
    for raw in lst or []:
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title") or raw.get("summary"))
        if not title:
            continue
        code = str(raw.get("code") or "").strip()
        out.append({"title": title[:200], "summary": _clean_text(raw.get("summary"))[:220],
                    "url": f"https://finance.eastmoney.com/a/{code}.html" if code else "",
                    "time": str(raw.get("showTime") or "")[:19], "source": "东方财富",
                    "publisher": "东方财富", "channel": "东方财富7×24", "language": "zh-CN"})
    return out


def parse_cls_roll_json(payload: Any) -> list[dict[str, Any]]:
    """解析财联社电报。"""
    lst = ((payload or {}).get("data") or {}).get("roll_data") if isinstance(payload, dict) else []
    out = []
    for raw in lst or []:
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title") or raw.get("content") or raw.get("brief"))
        if not title:
            continue
        ident = str(raw.get("id") or "").strip()
        out.append({"title": title[:200], "summary": _clean_text(raw.get("content") or raw.get("brief"))[:220],
                    "url": f"https://www.cls.cn/detail/{ident}" if ident else "",
                    "time": _fmt_unix(raw.get("ctime")), "source": "财联社", "publisher": "财联社",
                    "channel": "财联社电报", "language": "zh-CN"})
    return out


def parse_wscn_lives_json(payload: Any) -> list[dict[str, Any]]:
    """解析华尔街见闻快讯。"""
    items = ((payload or {}).get("data") or {}).get("items") if isinstance(payload, dict) else []
    out = []
    for raw in items or []:
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title") or raw.get("content_text") or raw.get("content"))
        if not title:
            continue
        out.append({"title": title[:200], "summary": _clean_text(raw.get("content_text") or raw.get("content"))[:220],
                    "url": str(raw.get("uri") or "")[:400], "time": _fmt_unix(raw.get("display_time")),
                    "source": "华尔街见闻", "publisher": "华尔街见闻", "channel": "华尔街见闻", "language": "zh-CN"})
    return out


def _fetch_json_feed(url: str, params: dict[str, Any], headers: dict[str, str], timeout: float,
                     session: requests.Session | None, label: str, parser: Any) -> tuple[list[dict[str, Any]], list[str]]:
    getter = session.get if session is not None else requests.get
    try:
        resp = getter(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return [], [f"{label} HTTP {resp.status_code}"]
        return parser(resp.json()), []
    except Exception as exc:  # noqa: BLE001
        return [], [f"{label}请求失败: {type(exc).__name__}: {exc}"]


def _fetch_cls_feed(rn: int, timeout: float, session: requests.Session | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    params: dict[str, Any] = {"app": "CailianpressWeb", "category": "", "last_time": int(time.time()),
                              "os": "web", "refresh_type": "1", "rn": str(rn), "sv": "8.4.6"}
    params["sign"] = hashlib.md5(hashlib.sha1(urlencode(params).encode("utf-8")).hexdigest().encode("utf-8")).hexdigest()
    return _fetch_json_feed(CLS_ROLL_URL, params, {"User-Agent": UA, "Referer": "https://www.cls.cn/telegraph"},
                            timeout, session, "财联社", parse_cls_roll_json)


def _extract_iwencai_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("data", "result", "results", "list", "items", "news"):
        if key in payload:
            found = _extract_iwencai_list(payload[key])
            if found:
                return found
    for val in payload.values():
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    return []


def _normalize_iwencai_items(payload: Any) -> list[dict[str, Any]]:
    out = []
    for raw in _extract_iwencai_list(payload):
        title = _clean_text(raw.get("title") or raw.get("name"))
        if not title:
            continue
        t = raw.get("publish_time") or raw.get("publishTime") or raw.get("time") or raw.get("date") or raw.get("ctime") or raw.get("rtime")
        if t is not None and str(t).isdigit() and len(str(t)) >= 9:
            t = _fmt_unix(str(t)[:10])
        out.append({"title": title[:200], "summary": _clean_text(raw.get("summary") or raw.get("digest") or raw.get("content"))[:220],
                    "url": str(raw.get("url") or raw.get("link") or raw.get("shareUrl") or "")[:400],
                    "time": str(t or "")[:40], "source": str(raw.get("source") or raw.get("media") or "同花顺问财")[:40],
                    "publisher": str(raw.get("source") or raw.get("media") or "同花顺问财")[:40],
                    "channel": "同花顺问财新闻搜索", "language": "zh-CN"})
    return out


def _make_iwencai_client(env: dict[str, str]) -> Any:
    if not (env.get("IWENCAI_API_KEY") or "").strip():
        return None
    try:
        val_dir = str(Path(__file__).resolve().parents[1] / "valuation")
        if val_dir not in sys.path:
            sys.path.insert(0, val_dir)
        warnings.filterwarnings("ignore")
        import iwencai_data as iw  # noqa: E402
        client = iw.IwencaiClient(max_calls=int(env.get("NEWS_IWENCAI_CALLS", "6") or 6))
        return client if getattr(client, "available", False) else None
    except Exception:
        return None


def _fetch_rss_feed(url: str, language: str, max_items: int, default_source: str,
                    timeout: float, session: requests.Session | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    getter = session.get if session is not None else requests.get
    try:
        resp = getter(url, headers={"User-Agent": UA}, timeout=timeout)
        if resp.status_code != 200:
            return [], [f"{default_source} RSS HTTP {resp.status_code}"]
        return parse_rss_items(resp.content, language, max_items=max_items, default_source=default_source), []
    except Exception as exc:  # noqa: BLE001
        return [], [f"{default_source} RSS 请求失败: {type(exc).__name__}: {exc}"]


def flatten_macro_for_prompt(global_news: dict[str, Any] | None, per_category: int = 2) -> list[dict[str, Any]]:
    """把最近24小时重大新闻压平为提示词用的精简列表（优先与股市最相关 Top 新闻）。"""
    if not isinstance(global_news, dict):
        return []
    m24 = global_news.get("macro_24h")
    if isinstance(m24, dict):
        out = []
        for item in (m24.get("top_stock_relevant") or [])[:12]:
            out.append(
                {
                    "category": item.get("category"),
                    "title": item.get("title"),
                    "source": item.get("source"),
                    "time": item.get("time"),
                    "relevance_score": item.get("relevance_score"),
                    "matched_keywords": item.get("matched_keywords"),
                    "extracted": item.get("extracted"),
                }
            )
        return out
    macro = global_news.get("macro") or {}
    out = []
    for cat, label in MACRO_CATEGORY_LABELS.items():
        for item in (macro.get(cat) or [])[:per_category]:
            out.append({"category": label, "title": item.get("title"), "source": item.get("source"), "time": item.get("time")})
    return out


CN_DEPT_QUERIES = [
    ("国务院/政治局", "国务院 常务会议 政治局会议 中央经济工作会议 政策 when:1d"),
    ("央行/货币政策", "央行 人民银行 货币政策 降准 降息 LPR MLF 逆回购 人民币 when:1d"),
    ("财政部/财政政策", "财政部 专项债 国债 减税 退税 补贴 政府采购 政策 when:1d"),
    ("证监会/资本市场", "证监会 资本市场 A股 IPO 注册制 再融资 减持 回购 分红 政策 when:1d"),
    ("发改委/工信部/商务部", "发改委 工信部 商务部 产业政策 出口管制 规划 新质生产力 when:1d"),
    ("经济数据/宏观", "中国 GDP CPI PPI PMI 社融 进出口 消费 工业增加值 经济数据 when:1d"),
]
US_CATEGORY_QUERIES = [
    ("美国政治", "US politics White House Congress policy Trump when:1d", "en-US", "US", "US:en", "en"),
    ("美国经济", "US economy Federal Reserve inflation jobs GDP stocks when:1d", "en-US", "US", "US:en", "en"),
    ("美国科技", "US technology AI chips Big Tech semiconductors when:1d", "en-US", "US", "US:en", "en"),
    ("美国产业与市场", "US stocks market earnings tariffs industry supply chain when:1d", "en-US", "US", "US:en", "en"),
]
STOCK_RELEVANT_KEYWORDS = (
    "股市", "A股", "资本市场", "证监会", "IPO", "注册制", "再融资", "减持", "回购", "分红", "市值管理",
    "降准", "降息", "LPR", "MLF", "逆回购", "国债", "专项债", "财政", "减税", "退税", "补贴",
    "关税", "美联储", "Fed", "rate cut", "rate hike", "inflation", "CPI", "PPI", "PMI", "GDP", "社融",
    "非农", "就业", "消费", "地产", "房地产", "出口", "外贸", "汇率", "人民币", "芯片", "半导体",
    "AI", "人工智能", "算力", "新能源", "汽车", "医药", "军工", "能源", "黄金", "原油", "stimulus",
    "tariff", "semiconductor", "chip", "earnings", "buyback", "market", "stocks", "S&P", "Nasdaq",
    "Dow", "Treasury", "yield", "policy", "election", "sanctions", "export control",
)
CORE_POLICY_WORDS = (
    "国务院", "政治局", "央行", "人民银行", "财政部", "证监会", "发改委", "工信部", "商务部",
    "金融监管", "国资委", "中央", "政策", "会议", "规划", "意见", "通知", "办法",
)


def _parse_item_dt(item: dict[str, Any]):
    text = str(item.get("time") or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[: len(datetime.now().strftime(fmt))] if fmt == "%Y-%m-%d" else text[:19], fmt).replace(tzinfo=CN_TZ)
        except ValueError:
            continue
    return None


def within_datetime_window(item: dict[str, Any], start_dt: datetime, end_dt: datetime) -> bool:
    dt = _parse_item_dt(item)
    return dt is not None and start_dt <= dt <= end_dt


def score_stock_relevance(item: dict[str, Any]) -> tuple[int, list[str]]:
    """规则打分：新闻与股市/宏观政策的相关度。

    关键词命中 + 核心政策词 + 来源类别 + 来源权重，并做国家感知修正：
    外国政府常规新闻（巴西财政部债务、美国国债拍卖等）大幅降权，
    中国部委 + 产业关键词的真政策催化额外加权，低质来源（Facebook/BigGo）降权。
    """
    title = str(item.get("title") or "")
    text = f"{title} {item.get('summary') or ''}"
    low = text.lower()
    hits = []
    for kw in STOCK_RELEVANT_KEYWORDS:
        k = kw.lower()
        if (kw in text or k in low) and kw not in hits:
            hits.append(kw)
    score = len(hits) * 2
    foreign_routine = is_foreign_routine_news(item)
    if not foreign_routine and any(w in title for w in CORE_POLICY_WORDS):
        score += 4
    if item.get("category") in (CATEGORY_GOV, CATEGORY_US) and not foreign_routine:
        score += 2
    # 来源权重：官方/通讯社 +4，专业快讯 +3，主流媒体 +2，聚合 0，低质来源 -3 左右
    score += round((source_weight(item) - DEFAULT_SOURCE_WEIGHT) * 2)
    if has_china_dept_industry(item):
        score += 4
    if foreign_routine:
        score -= 10
    if is_low_quality_source(item):
        score -= 6
    return score, hits[:8]


def _title_ngrams(title: Any, n: int = 2) -> set[str]:
    text = re.sub(r"[\s\W_]+", "", str(title or "")).lower()
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def title_similarity(a: Any, b: Any) -> float:
    """标题字符 bigram Jaccard 相似度（0-1），用于同事件聚类。"""
    ga, gb = _title_ngrams(a), _title_ngrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def cluster_items(items: list[dict[str, Any]], threshold: float = 0.45, limit: int | None = None) -> list[dict[str, Any]]:
    """同事件聚类去重：标题相似的条目只保留一条代表，其余记入 related_sources。

    代表条目优先选来源权重高、相关度分数高、时间新的；被合并条目的
    来源/标题/链接保留在 related_sources 里，不丢信息。返回顺序按代表条目
    首次出现顺序，调用方可再按分数排序。
    """
    clusters: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        matched = None
        for cluster in clusters:
            if title_similarity(item.get("title"), cluster["rep"].get("title")) >= threshold:
                matched = cluster
                break
        entry = dict(item)
        entry.setdefault("source_weight", source_weight(entry))
        if matched is None:
            clusters.append({"rep": entry, "related": []})
            continue
        rep = matched["rep"]
        def rank(x: dict[str, Any]) -> tuple[float, float, str]:
            return (
                float(x.get("source_weight") or DEFAULT_SOURCE_WEIGHT),
                float(x.get("relevance_score") or 0),
                str(x.get("time") or ""),
            )
        if rank(entry) > rank(rep):
            matched["related"].append(rep)
            matched["rep"] = entry
        else:
            matched["related"].append(entry)
    out = []
    for cluster in clusters:
        rep = cluster["rep"]
        related = cluster["related"]
        if related:
            rep["related_sources"] = [
                {"source": r.get("source"), "title": r.get("title"), "url": r.get("url"), "time": r.get("time")}
                for r in related
            ]
            rep["cluster_size"] = len(related) + 1
        out.append(rep)
        if limit is not None and len(out) >= limit:
            break
    return out


# 中国政策一手源：部委官网新闻列表直连抓取（替代只靠 Google site:gov.cn 兜底）。
# 站点结构可能改版，解析失败只记 source_errors 并跳过，不影响其他来源；
# 可用环境变量 NEWS_GOV_DEPT=0 关闭，或 NEWS_GOV_DEPT_SOURCES 传 JSON 覆盖配置。
GOV_DEPT_SOURCES: list[dict[str, str]] = [
    {"dept": "证监会/资本市场", "name": "证监会官网", "url": "https://www.csrc.gov.cn/csrc/c100028/common_list.shtml"},
    {"dept": "央行/货币政策", "name": "中国人民银行官网", "url": "https://www.pbc.gov.cn/goutongjiaoliu/113456/113469/index.html"},
    # 工信部 xwdt/gxdt 为JS空壳页，xwfb 为服务端渲染列表
    {"dept": "发改委/工信部/商务部", "name": "工信部官网", "url": "https://www.miit.gov.cn/xwfb/index.html"},
    {"dept": "发改委/工信部/商务部", "name": "国家发展改革委官网", "url": "https://www.ndrc.gov.cn/xwdt/xwfb/"},
    {"dept": "财政部/财政政策", "name": "财政部官网", "url": "https://www.mof.gov.cn/zhengwuxinxi/caizhengxinwen/"},
    {"dept": "发改委/工信部/商务部", "name": "商务部官网", "url": "https://www.mofcom.gov.cn/xwfb/index.html"},
]
_GOV_LINK_RE = re.compile(
    r"<a\b[^>]*href=[\"'](?P<href>[^\"'#]+)[\"'][^>]*?(?:title=[\"'](?P<title_attr>[^\"']+)[\"'])?[^>]*>(?P<text>.*?)</a>",
    re.IGNORECASE | re.DOTALL,
)
_GOV_DATE_RE = re.compile(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?")


def parse_gov_list_html(
    html_text: str | bytes,
    *,
    source_name: str,
    dept: str,
    base_url: str,
    max_items: int = 15,
) -> list[dict[str, Any]]:
    """解析部委官网新闻列表页 HTML，提取标题/链接/日期（日期取链接附近文本，取不到留空）。

    只保留标题长度足够、看起来像新闻条目的链接，过滤导航/页脚类短链接。
    """
    if isinstance(html_text, bytes):
        text = html_text.decode("utf-8", errors="ignore")
    else:
        text = str(html_text or "")
    from urllib.parse import urljoin

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in _GOV_LINK_RE.finditer(text):
        title = _clean_text(m.group("title_attr") or m.group("text"))
        if len(title) < 8 or title in seen:
            continue
        if any(w in title for w in ("首页", "上一页", "下一页", "尾页", "网站地图", "联系我们", "版权所有")):
            continue
        href = (m.group("href") or "").strip()
        if href.startswith("javascript:") or href == "#":
            continue
        # 日期通常紧跟链接（如 <span>2026-12-29</span>）或紧贴链接之前；
        # 先查链接后 80 字符、再查链接前 40 字符，避免串到相邻条目的日期
        dm = _GOV_DATE_RE.search(text[m.end(): m.end() + 80]) or _GOV_DATE_RE.search(
            text[max(0, m.start() - 40): m.start()]
        )
        date_text = ""
        if dm:
            date_text = f"{dm.group(1)}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}"
        seen.add(title)
        out.append(
            {
                "title": title[:200],
                "summary": "",
                "url": urljoin(base_url, href)[:400],
                "time": date_text,
                "source": source_name,
                "publisher": source_name,
                "channel": "部委官网直连",
                "language": "zh-CN",
                "category": CATEGORY_GOV,
                "dept": dept,
                "source_weight": source_weight({"source": source_name, "channel": "部委官网直连"}),
            }
        )
        if len(out) >= max_items:
            break
    return out


def fetch_gov_dept_news(
    timeout: float,
    session: requests.Session | None = None,
    sources: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """直连抓取部委官网新闻列表；单站失败记 source_errors 后跳过，绝不抛异常。"""
    items: list[dict[str, Any]] = []
    errors: list[str] = []
    getter = session.get if session is not None else requests.get
    for src in sources if sources is not None else GOV_DEPT_SOURCES:
        name = str(src.get("name") or "部委官网")
        url = str(src.get("url") or "")
        if not url:
            continue
        try:
            resp = getter(url, headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"}, timeout=timeout)
            if resp.status_code != 200:
                errors.append(f"{name} HTTP {resp.status_code}")
                continue
            rows = parse_gov_list_html(
                resp.content, source_name=name, dept=str(src.get("dept") or ""), base_url=url
            )
            if not rows:
                errors.append(f"{name} 未解析到新闻条目（页面结构可能已改版）")
            items.extend(rows)
        except Exception as exc:  # noqa: BLE001 - 单站失败不影响整体
            errors.append(f"{name} 请求失败: {type(exc).__name__}: {exc}")
    return items, errors


# 覆盖率自检阈值：某类别条数低于阈值时写入 coverage_warnings，避免“政策类只有1条”还若无其事
COVERAGE_MIN_ITEMS = {"china_policy": 3, "china": 3, "us_tech": 3, "us_economy": 3, "us_politics": 3, "intl_media": 3}


def coverage_warnings(macro: dict[str, Any] | None, min_items: dict[str, int] | None = None) -> list[str]:
    """检查 macro 各类别条数，低于阈值生成告警文案。"""
    thresholds = min_items if min_items is not None else COVERAGE_MIN_ITEMS
    warnings_out: list[str] = []
    macro = macro if isinstance(macro, dict) else {}
    for cat, label in MACRO_CATEGORY_LABELS.items():
        threshold = thresholds.get(cat)
        if threshold is None:
            continue
        count = len(macro.get(cat) or [])
        if count < threshold:
            warnings_out.append(f"覆盖率告警：{label}（{cat}）仅 {count} 条，低于阈值 {threshold} 条，相关来源可能失效或被限流")
    return warnings_out



# ================= 信息提取层（规则版，不依赖外部LLM） =================
# 硬过滤原则（用户要求）：只保留对A股有重大影响的新闻——有实际政策动作
# （文件/公告/关税/制裁/补贴/监管决定）、重大技术突破、重大订单/业绩事件，
# 且能映射到A股板块；评论、回顾特稿、党建稿、表态喊话、无实质动作的会议
# 新闻、与中国产业无关的外媒新闻一律丢弃。宁缺毋滥，不凑数。

SECTOR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "网络安全": ("网络安全", "信息安全", "数据安全", "AI安全", "后量子密码", "抗量子", "密码", "cybersecurity", "post-quantum", "encryption"),
    "半导体": ("半导体", "芯片", "集成电路", "光刻", "晶圆", "semiconductor", "chip", "lithography", "AI芯片"),
    "算力/AI": ("人工智能", "算力", "大模型", "数据中心", "GPU", "artificial intelligence", "data center"),
    "机器人": ("机器人", "人形机器人", "减速器", "robot"),
    "新能源车": ("汽车", "新能源汽车", "电动汽车", "智能驾驶", "锂电池", "固态电池", "动力电池", "electric vehicle", "battery"),
    "光伏": ("光伏", "太阳能", "多晶硅", "solar", "photovoltaic"),
    "储能/电力": ("储能", "电力", "电网", "特高压", "核电", "风电", "energy storage", "power grid", "nuclear"),
    "稀土/有色": ("稀土", "钨", "钼", "铜价", "铝价", "黄金", "rare earth", "gold price"),
    "医药": ("创新药", "医药", "医保", "集采", "疫苗", "drug", "pharma", "FDA"),
    "军工": ("军工", "国防", "导弹", "战斗机", "军贸", "defense", "military"),
    "房地产": ("房地产", "楼市", "房贷", "保交房", "property", "housing"),
    "券商/资本市场": ("资本市场", "A股", "IPO", "注册制", "平准基金", "中央汇金", "券商", "再融资", "并购重组", "市值管理"),
    "银行/保险": ("银行", "保险", "存款准备金", "降准", "降息", "LPR", "信贷", "bank", "insurance"),
    "消费": ("消费", "以旧换新", "零售", "免税", "consumer", "retail"),
    "出口链": ("关税", "出口管制", "制裁", "实体清单", "贸易战", "tariff", "export control", "sanctions"),
    "低空经济": ("低空经济", "无人机", "eVTOL", "drone"),
    "化工/材料": ("化工", "电子布", "玻纤", "涨价", "chemical"),
    "煤炭/油气": ("煤炭", "原油", "天然气", "油价", "coal", "oil price", "natural gas"),
}

ACTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("关税制裁", r"关税|加征|制裁|出口管制|实体清单|禁令|封锁|tariff|sanction|export control|ban on"),
    ("政策出台", r"印发|发布.{0,24}(通知|意见|办法|方案|规划|公告|决定)|出台|施行|实施|生效|批准|核准|调整方案|试点|补贴|减税|退税|降准|降息|审议|立法|设立|组建|优化.{0,12}功能|reviewing.{0,40}law|legislature.{0,40}law|下调|上调.{0,6}(利率|税率|关税)"),
    ("监管", r"监管|处罚|立案|调查|问询|整改|叫停|暂停.{0,6}(IPO|发行)|退市|investigat|penalt|regulat"),
    ("技术突破", r"突破|首发|首次实现|量产|下线|发布.{0,10}(模型|芯片|产品)|breakthrough|launches|unveils"),
    ("订单", r"中标|订单|合同|签约|采购|供货|\border\b|\bcontract\b|\bwins\b"),
    ("业绩", r"业绩预告|净利润.{0,10}(增长|下降|扭亏)|营收.{0,10}(增长|下降)|earnings|revenue (rose|fell)"),
)

ISSUER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("国务院", r"国务院|政治局|中央经济工作会议"),
    ("央行", r"央行|人民银行|PBOC"),
    ("证监会", r"证监会|CSRC"),
    ("财政部", r"财政部|关税税则委员会"),
    ("工信部", r"工信部|工业和信息化部"),
    ("发改委", r"发改委|发展改革委"),
    ("商务部", r"商务部|MOFCOM"),
    ("美国政府", r"白宫|特朗普|Trump|White House|美国商务部|U\.S\. (Commerce|Treasury)|Congress|国会"),
    ("美联储", r"美联储|Federal Reserve|Fed\b"),
    ("公司公告", r"公告|中标|业绩预告"),
)

BULLISH_WORDS = ("利好", "支持", "补贴", "减税", "降准", "降息", "放宽", "扩产", "订单", "中标", "突破", "涨价", "回购", "增持", "扭亏", "增长", "批准", "核准", "试点", "stimulus", "rate cut", "breakthrough")
BEARISH_WORDS = ("利空", "关税", "制裁", "禁令", "处罚", "立案", "调查", "减持", "亏损", "下降", "叫停", "限制", "管制", "tariff", "sanction", "ban", "probe")
# 垃圾新闻：党建稿/评论/回顾特稿/表态喊话/无实质动作会议
JUNK_NEWS_RE = re.compile(
    r"党建|党组|党委|支部|学习贯彻|理论学习|主题教育|署名文章|学习与研究|监管局.{0,6}(推动|坚持|落地)|"
    r"传达学习|警示教育|座谈会|调研|考察|慰问|表彰|先进集体|"
    r"回顾|盘点|展望|milestones|look back|year in review|年度特稿|"
    r"表示将|强调要|指出要|希望|呼吁|警告称|warns|opinion|commentary",
    re.IGNORECASE,
)
STRONG_ACTION_RE = re.compile(r"印发|出台|生效|实施|批准|核准|加征|制裁|禁令|补贴|降准|降息|中标|量产|突破|处罚|立案")


def extract_news_info(item: dict[str, Any] | None) -> dict[str, Any]:
    """规则提取结构化信息：主体/动作/板块/方向/强度/新旧/要点。不依赖外部LLM。"""
    item = item if isinstance(item, dict) else {}
    title = str(item.get("title") or "")
    text = f"{title} {item.get('summary') or ''}"
    low = text.lower()
    issuer = "媒体报道"
    for name, pat in ISSUER_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            issuer = name
            break
    if issuer == "媒体报道" and item.get("source"):
        issuer = str(item.get("source"))
    action_type = "其他"
    for name, pat in ACTION_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            action_type = name
            break
    sectors = [sec for sec, kws in SECTOR_KEYWORDS.items()
               if any((kw in text) or (kw.lower() in low) for kw in kws)]
    if re.search(r"\bAI\b|A\.I\.", text) and "算力/AI" not in sectors:
        sectors.append("算力/AI")
    bull = sum(1 for w in BULLISH_WORDS if w in text or w.lower() in low)
    bear = sum(1 for w in BEARISH_WORDS if w in text or w.lower() in low)
    direction = "利好" if bull > bear else ("利空" if bear > bull else "中性")
    strength = 0
    if action_type != "其他":
        strength += 1
    if STRONG_ACTION_RE.search(text):
        strength += 1
    if issuer in ("国务院", "央行", "证监会", "财政部", "工信部", "发改委", "商务部", "美国政府", "美联储"):
        strength += 1
    if sectors and action_type != "其他":
        strength = max(strength, 2)
    strength = min(strength, 3)
    is_new = not bool(re.search(r"回顾|盘点|重申|再次|旧闻|look back|review", text, re.IGNORECASE))
    if int(item.get("cluster_size") or 1) > 1:
        is_new = False  # 多源重复报道同一事件，视为非首次
    summary = title.strip()[:80]
    return {"issuer": issuer, "action_type": action_type, "sectors": sectors,
            "direction": direction, "strength": strength, "is_new": is_new, "summary": summary}


def is_major_news(item: dict[str, Any] | None, extracted: dict[str, Any] | None = None) -> bool:
    """硬过滤：有实际动作+能映射板块+强度达标，且不是党建/评论/回顾/喊话类垃圾新闻。"""
    if not isinstance(item, dict) or not item.get("title"):
        return False
    title = str(item.get("title") or "")
    ex = extracted if isinstance(extracted, dict) else extract_news_info(item)
    if JUNK_NEWS_RE.search(title) and not STRONG_ACTION_RE.search(title):
        return False
    if is_foreign_routine_news(item):
        return False
    # 与中国产业无关的外媒新闻丢弃：古巴/加拿大关税等无中国关联且非核心产业链
    if re.search(r"Cuba|古巴", title, re.IGNORECASE) and not re.search(r"中国|China|Chinese", title, re.IGNORECASE):
        return False
    if re.search(r"[A-Za-z]{4,}", title) and not re.search(r"中国|China|Chinese|Beijing|Taiwan|对华", title, re.IGNORECASE):
        core = {"半导体", "稀土/有色", "网络安全"}
        if not (set(ex.get("sectors") or []) & core):
            return False
    if re.search(r"stocks to watch|top ETF|in focus", title, re.IGNORECASE):
        return False
    if ex.get("action_type") == "其他":
        return False
    if not ex.get("sectors"):
        return False
    return int(ex.get("strength") or 0) >= 2


def build_sector_digest(items: list[dict[str, Any]]) -> dict[str, Any]:
    """按板块汇总保留下来的重大新闻：利好/利空条数与最强事件。"""
    digest: dict[str, Any] = {}
    for it in items or []:
        ex = it.get("extracted") if isinstance(it.get("extracted"), dict) else extract_news_info(it)
        for sec in ex.get("sectors") or []:
            rec = digest.setdefault(sec, {"bullish": 0, "bearish": 0, "neutral": 0, "top": "", "top_strength": -1})
            key = {"利好": "bullish", "利空": "bearish"}.get(str(ex.get("direction")), "neutral")
            rec[key] += 1
            if int(ex.get("strength") or 0) > rec["top_strength"]:
                rec["top_strength"] = int(ex.get("strength") or 0)
                rec["top"] = str(it.get("title") or "")[:100]
    for rec in digest.values():
        rec.pop("top_strength", None)
    return dict(sorted(digest.items(), key=lambda kv: -(kv[1]["bullish"] + kv[1]["bearish"] + kv[1]["neutral"])))


def apply_extraction_filter(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """给每条新闻加 extracted 并硬过滤，返回 (保留条目, 丢弃数)。"""
    kept, dropped = [], 0
    for it in items or []:
        if not isinstance(it, dict):
            dropped += 1
            continue
        entry = dict(it)
        entry["extracted"] = extract_news_info(entry)
        if is_major_news(entry, entry["extracted"]):
            kept.append(entry)
        else:
            dropped += 1
    return kept, dropped


def collect_macro_24h(
    *,
    trade_date: str,
    domestic_items: list[dict[str, Any]],
    hours: int,
    timeout: float,
    google_fn: Any,
    session: requests.Session | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """搜集最近24小时中国各大部门（国务院/央行/财政部/证监会等）与美股政治经济科技产业新闻，并提取与股市最相关新闻。"""
    now_cn = datetime.now(CN_TZ)
    start_dt = now_cn - timedelta(hours=hours)
    end_dt = now_cn + timedelta(hours=1)

    def keep(item: dict[str, Any]) -> bool:
        return within_datetime_window(item, start_dt, end_dt)

    china: dict[str, list[dict[str, Any]]] = {label: [] for label, _ in CN_DEPT_QUERIES}
    us: dict[str, list[dict[str, Any]]] = {"美国政治": [], "美国经济": [], "美国科技": [], "美国产业与市场": [], "国际媒体": []}
    errors: list[str] = []

    # RSS 源（国内快讯只保留政府政策类，过滤公司回购/分红/业绩等公告；海外RSS照常）
    for it in domestic_items or []:
        if keep(it):
            r = dict(it)
            if not is_market_policy_news(r):
                continue
            r["category"] = CATEGORY_GOV
            china.setdefault("财经快讯/综合", [])
            china["财经快讯/综合"].append(r)
    for cat, name, url, lang, limit in MACRO_RSS_FEEDS:
        rows, err = _fetch_rss_feed(url, lang, limit, name, timeout, session)
        if err:
            errors.extend(err)
        rows = [dict(r, category=classify_item(r)) for r in rows if keep(r)]
        if cat == "us_tech":
            us["美国科技"].extend(rows)
        elif cat == "us_economy":
            us["美国经济"].extend(rows)
        elif cat == "us_politics":
            us["美国政治"].extend(rows)
        elif cat == "intl_media":
            us["国际媒体"].extend(rows)
        else:
            rows = [r for r in rows if is_market_policy_news(r)]
            rows = [dict(r, category=CATEGORY_GOV) for r in rows]
            china.setdefault("财经快讯/综合", [])
            china["财经快讯/综合"].extend(rows)

    # 中国部门 24h 查询（中文）：仅保留政府政策/部门要闻
    for label, query in CN_DEPT_QUERIES:
        rows = google_fn(query, "zh-CN", "CN", "CN:zh-Hans", "zh-CN", filter_fn=keep)
        for r in rows:
            r = dict(r)
            if not is_market_policy_news(r):
                continue
            r["category"] = CATEGORY_GOV
            r["dept"] = label
            china[label].append(r)
    # 中国政策一手源：部委官网直连（NEWS_GOV_DEPT=0 可关闭，NEWS_GOV_DEPT_SOURCES 可传 JSON 覆盖配置）
    env_map = env if env is not None else os.environ
    if str(env_map.get("NEWS_GOV_DEPT", "1")).strip() not in ("0", "false", "False"):
        gov_sources = None
        raw_sources = str(env_map.get("NEWS_GOV_DEPT_SOURCES") or "").strip()
        if raw_sources:
            try:
                parsed = json.loads(raw_sources)
                if isinstance(parsed, list):
                    gov_sources = [x for x in parsed if isinstance(x, dict)]
            except ValueError:
                errors.append("NEWS_GOV_DEPT_SOURCES 不是合法 JSON，已回退默认部委源配置")
        gov_items, gov_err = fetch_gov_dept_news(timeout, session, gov_sources)
        errors.extend(gov_err)
        for r in gov_items:
            # 官网列表常只有日期没有时刻：按日期落在窗口内即保留
            d = _item_date(r)
            if d is None or not (start_dt.date() <= d <= end_dt.date()):
                continue
            if NON_MARKET_RE.search(str(r.get("title") or "")) or is_company_announcement(r):
                continue
            label = str(r.get("dept") or "财经快讯/综合")
            china.setdefault(label, [])
            china[label].append(dict(r))
    # 美国 24h 查询（英文）
    for label, query, hl, gl, ceid, lang in US_CATEGORY_QUERIES:
        rows = google_fn(query, hl, gl, ceid, lang, filter_fn=keep)
        for r in rows:
            r = dict(r)
            r["category"] = r.get("category") or CATEGORY_US
            r["dept"] = label
            us[label].append(r)

    dropped_count = 0
    for bucket in (china, us):
        for key in list(bucket):
            items = _dedupe_items(bucket[key], limit=40)
            for it in items:
                sc, hits = score_stock_relevance(it)
                it["relevance_score"] = sc
                it["matched_keywords"] = hits
                it["source_weight"] = source_weight(it)
            # 同事件多源报道聚类为一条（保留最高权重来源，其余记 related_sources）
            items = cluster_items(items)
            # 硬过滤：只留有实际动作且能映射A股板块的重大新闻，宁缺毋滥不凑数
            items, dropped = apply_extraction_filter(items)
            dropped_count += dropped
            bucket[key] = sorted(
                items,
                key=lambda x: (-int((x.get("extracted") or {}).get("strength") or 0),
                               -int(x.get("relevance_score") or 0),
                               -float(x.get("source_weight") or 1.0), _neg_time(x.get("time"))),
            )[:10]

    all_items = []
    for label, items in china.items():
        for it in items:
            r = dict(it)
            r.setdefault("category", label)
            all_items.append(r)
    for label, items in us.items():
        for it in items:
            r = dict(it)
            r.setdefault("category", f"美股/{label}")
            all_items.append(r)
    top = _dedupe_items(all_items, limit=100)
    top_scored = []
    for it in top:
        sc, hits = score_stock_relevance(it)
        it["relevance_score"] = sc
        it["matched_keywords"] = hits
        it["source_weight"] = source_weight(it)
        top_scored.append(it)
    top_scored = cluster_items(top_scored)
    top_scored, top_dropped = apply_extraction_filter(top_scored)
    dropped_count += top_dropped
    top_scored.sort(key=lambda x: (-int((x.get("extracted") or {}).get("strength") or 0),
                                   -int(x.get("relevance_score") or 0),
                                   -float(x.get("source_weight") or 1.0), _neg_time(x.get("time"))))
    top_relevant = top_scored[:15]
    digest = build_sector_digest(top_relevant)

    return {
        "window": [start_dt.isoformat(timespec="seconds"), end_dt.isoformat(timespec="seconds")],
        "hours": hours,
        "china": china,
        "us": us,
        "top_stock_relevant": top_relevant,
        "digest": digest,
        "dropped_count": dropped_count,
        "filter_note": "硬过滤：仅保留有实际政策动作/重大技术突破/重大订单业绩且能映射A股板块的新闻；某类为空表示当天无重大新闻，不凑数。",
        "source_errors": errors[:10],
        "note": "最近24小时中国国务院/央行/财政部/证监会/发改委/工信部/商务部/经济数据与美股政治/经济/科技/产业新闻；按关键词与来源规则打分选出与股市最相关新闻，仅作信息汇总，不构成投资建议。",
    }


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


def fetch_theme_history(query: str, start_date, end_date, language: str = "zh-CN", max_items: int = 14,
                        timeout: float = 12.0, session: requests.Session | None = None) -> list[dict[str, Any]]:
    """抓取最近约 30 天的题材新闻时间线（用于分析新闻从何时开始发酵及阶段）。"""
    q = query if ("when:" in query or "after:" in query or "before:" in query) else f"{query} when:30d"
    if language == "en":
        rows, _err = _google_query(q, "en-US", "US", "US:en", "en", 25, timeout, session)
    else:
        rows, _err = _google_query(q, "zh-CN", "CN", "CN:zh-Hans", language, 25, timeout, session)
    kept = [r for r in rows if within_window(r, start_date, end_date)]
    kept = sorted(kept, key=lambda x: str(x.get("time") or ""))
    deduped = _dedupe_items(kept, limit=40)
    if len(deduped) <= max_items:
        return deduped
    return deduped[:5] + deduped[-(max_items - 5):]


def _split_reason(text: Any) -> list[str]:
    return [p.strip() for p in str(text or "").split("+") if p.strip()]


def _activity_stock_detail(stock: dict[str, Any]) -> dict[str, Any]:
    """题材活跃度里的单只涨停股明细（code/name/boards/high_days/reason）。"""
    code = re.sub(r"\D", "", str(stock.get("code") or ""))
    return {
        "code": code.zfill(6) if code else "",
        "name": str(stock.get("name") or ""),
        "boards": int(stock.get("boards") or 0),
        "high_days": str(stock.get("high_days") or ""),
        "reason": str(stock.get("reason") or ""),
        "seal_amount": stock.get("seal_amount") or 0,
    }


def _activity_detail_sort_key(item: dict[str, Any]) -> tuple[int, float, str]:
    return (-int(item.get("boards") or 0), -float(item.get("seal_amount") or 0), str(item.get("code") or ""))


def activity_day_hit(date: str, matched: list[dict[str, Any]], max_details: int = 6) -> dict[str, Any]:
    """构造单日题材活跃记录：count 为全部命中数，stocks/stock_details 取连板高度与封单靠前的 max_details 只。"""
    ordered = sorted(matched, key=_activity_detail_sort_key)
    details = [
        {k: m[k] for k in ("code", "name", "boards", "high_days", "reason")}
        for m in ordered[:max_details]
    ]
    return {
        "date": date,
        "count": len(matched),
        "stocks": [m["name"] for m in ordered[: max_details]],
        "stock_details": details,
        "max_board": max((int(m.get("boards") or 0) for m in matched), default=0),
    }


def limitup_activity(keyword: str, full_history: dict[str, Any] | None, trade_date: str, max_days: int = 20,
                     group: list[str] | None = None) -> dict[str, Any]:
    """从回填的历史涨停池里统计该题材关键词的涨停活跃日期（用于发酵阶段判断，另给出近30天窗口）。"""
    days = (full_history or {}).get("days") if isinstance(full_history, dict) else {}
    group = list(group) if group else keyword_group(keyword)
    group_set = set(group)
    try:
        td_date = datetime.strptime(trade_date, "%Y-%m-%d").date()
    except ValueError:
        td_date = datetime.now(CN_TZ).date()
    month_start = (td_date - timedelta(days=30)).strftime("%Y-%m-%d")
    hits = []
    for d in sorted(days or {}):
        if d > trade_date:
            continue
        matched = []
        for s in days[d].get("stocks") or []:
            reasons = s.get("reasons") or _split_reason(s.get("reason"))
            if group_set & set(reasons) or any(k in str(s.get("reason") or "") for k in group):
                matched.append(_activity_stock_detail(s))
        if matched:
            hits.append(activity_day_hit(d, matched))
    month_hits = [h for h in hits if h["date"] >= month_start]
    return {
        "group": group,
        "first_date": hits[0]["date"] if hits else None,
        "active_days": len(hits),
        "month_start": month_start,
        "month_first_date": month_hits[0]["date"] if month_hits else None,
        "active_days_month": len(month_hits),
        "month_hits": month_hits,
        "recent": hits[-max_days:],
    }


def theme_activity_index(global_news: dict[str, Any] | None) -> list[dict[str, Any]]:
    """从 global_news 提取「题材 → 每日实际涨停股明细」，供 LLM 输出后的逐日校验/回填。"""
    out = []
    for t in (global_news or {}).get("themes") or []:
        if not isinstance(t, dict):
            continue
        act = t.get("limitup_activity") or {}
        keyword = str(t.get("keyword") or "").strip()
        group = [str(x) for x in (act.get("group") or []) if x] or ([keyword] if keyword else [])
        hits = []
        for h in act.get("month_hits") or []:
            if not isinstance(h, dict) or not h.get("date"):
                continue
            details = [d for d in (h.get("stock_details") or []) if isinstance(d, dict) and d.get("name")]
            if not details:
                details = [{"name": n} for n in (h.get("stocks") or []) if n]
            hits.append(
                {
                    "date": str(h.get("date"))[:10],
                    "count": h.get("count"),
                    "max_board": h.get("max_board"),
                    "stocks": details,
                }
            )
        out.append({"keyword": keyword, "group": group, "month_hits": hits})
    return out


def enrich_theme_activity_with_report(
    theme_activity: list[dict[str, Any]] | None,
    report: dict[str, Any] | None,
    trade_date: str,
) -> list[dict[str, Any]]:
    """用当日涨停池补齐/校正各题材在 trade_date 的实际涨停股（涨停原因命中题材关键词）。"""
    out = [dict(x) for x in (theme_activity or [])]
    stocks = (report or {}).get("stocks") or []
    day = str(trade_date or "")[:10]
    if not day:
        return out
    for act in out:
        group = [str(g) for g in ([act.get("keyword")] + list(act.get("group") or [])) if g]
        group_set = set(group)
        matched = []
        for s in stocks:
            if not isinstance(s, dict):
                continue
            reasons = s.get("reasons") or _split_reason(s.get("reason"))
            if group_set & set(reasons) or any(k in str(s.get("reason") or "") for k in group):
                matched.append(_activity_stock_detail(s))
        if not matched:
            continue
        hit = activity_day_hit(day, matched)
        hit["stocks"] = hit["stock_details"]  # 与 theme_activity_index 的 month_hits[].stocks 结构保持一致
        hits = [h for h in (act.get("month_hits") or []) if isinstance(h, dict) and str(h.get("date"))[:10] != day]
        hits.append(hit)
        hits.sort(key=lambda h: str(h.get("date") or ""))
        act["month_hits"] = hits
    return out


def compute_latest_round(activity: dict[str, Any] | None, timeline: list[dict[str, Any]] | None, trade_date: str, gap_days: int = 7) -> dict[str, Any]:
    """只保留最近一轮发酵：以最新活跃/新闻日期为终点，向前合并间隔不超过 gap_days 天的日期。"""
    month_hits = (activity or {}).get("month_hits") or []
    dates = set()
    for h in month_hits:
        d = str(h.get("date") or "")[:10]
        if d:
            dates.add(d)
    for it in timeline or []:
        d = str(it.get("time") or "")[:10]
        if d:
            dates.add(d)
    if not dates:
        return {"start_date": None, "end_date": None, "gap_days": gap_days}
    ordered = sorted(dates)
    # 找到不晚于 trade_date 的最后一个日期作为最近一轮终点（新闻可包含 trade_date 之后至采集日）
    end_idx = len(ordered) - 1
    end_date = ordered[end_idx]
    start_idx = end_idx
    while start_idx > 0:
        cur = datetime.strptime(ordered[start_idx], "%Y-%m-%d").date()
        prev = datetime.strptime(ordered[start_idx - 1], "%Y-%m-%d").date()
        if (cur - prev).days > gap_days:
            break
        start_idx -= 1
    start_date = ordered[start_idx]
    try:
        td = datetime.strptime(trade_date, "%Y-%m-%d").date()
        if datetime.strptime(start_date, "%Y-%m-%d").date() > td:
            start_date = trade_date
    except ValueError:
        pass
    round_hits = [h for h in month_hits if str(h.get("date") or "")[:10] >= start_date]
    round_timeline = [it for it in (timeline or []) if str(it.get("time") or "")[:10] >= start_date]
    return {
        "start_date": start_date,
        "end_date": end_date,
        "gap_days": gap_days,
        "active_dates": sorted({str(h.get("date") or "")[:10] for h in round_hits if h.get("date")}),
        "limitup_days": len(round_hits),
        "total_limitup": sum(int(h.get("count") or 0) for h in round_hits),
        "news_count": len(round_timeline),
        "round_hits": round_hits,
        "round_timeline": round_timeline,
    }


def compute_strongest_point(month_hits: list[dict[str, Any]], timeline: list[dict[str, Any]]) -> dict[str, Any] | None:
    """从近一个月历史涨停活跃与新闻时间线中找出最强发酵点（涨停家数最多，其次新闻条数）。"""
    news_by_date: dict[str, list[dict[str, Any]]] = {}
    for it in timeline or []:
        d = str(it.get("time") or "")[:10]
        if d:
            news_by_date.setdefault(d, []).append(it)
    by_date: dict[str, dict[str, Any]] = {}
    for h in month_hits or []:
        d = str(h.get("date") or "")[:10]
        if not d:
            continue
        rec = by_date.setdefault(d, {"date": d, "limitup_count": 0, "stocks": [], "stock_details": [], "max_board": 0, "news_count": 0})
        rec["limitup_count"] = int(h.get("count") or 0)
        rec["stocks"] = h.get("stocks") or []
        rec["stock_details"] = h.get("stock_details") or []
        rec["max_board"] = int(h.get("max_board") or 0)
    for d, items in news_by_date.items():
        rec = by_date.setdefault(d, {"date": d, "limitup_count": 0, "stocks": [], "stock_details": [], "max_board": 0, "news_count": 0})
        rec["news_count"] = len(items)
    if not by_date:
        return None
    days = sorted(by_date.values(), key=lambda x: (-x["limitup_count"], -x["news_count"], -x["max_board"], x["date"]))
    best = dict(days[0])
    # 附上最强发酵点附近（±1 天）的新闻标题
    try:
        bd = datetime.strptime(best["date"], "%Y-%m-%d").date()
        near = [
            {"time": str(it.get("time") or "")[:16], "title": it.get("title"), "source": it.get("source"),
             "category": it.get("category") or classify_item(it)}
            for it in timeline or []
            if abs((datetime.strptime(str(it.get("time") or "")[:10], "%Y-%m-%d").date() - bd).days) <= 1
        ][:4]
    except Exception:  # noqa: BLE001
        near = []
    best["nearby_news"] = near
    best["reason"] = (
        f"{best['date']} 涨停 {best['limitup_count']} 只（最高 {best['max_board']} 板），"
        f"附近新闻 {best['news_count'] + len(near)} 条"
    )
    return best


def theme_timeline_summary(global_news: dict[str, Any] | None, max_events: int = 12) -> list[dict[str, Any]]:
    """给 LLM 的题材发酵时间线摘要：最早发酵日期、新闻时间线、历史涨停活跃记录。"""
    if not isinstance(global_news, dict):
        return []
    out = []
    for t in global_news.get("themes") or []:
        timeline = t.get("timeline") or []
        activity = t.get("limitup_activity") or {}
        summarized_activity = {k: v for k, v in activity.items() if k != "recent"}
        if isinstance(summarized_activity.get("month_hits"), list):
            # stock_details 留在 global_news.json 供输出后校验；提示词里仍用 compact 的 stocks 名称列表
            summarized_activity["month_hits"] = [
                {k: v for k, v in h.items() if k != "stock_details"}
                for h in summarized_activity["month_hits"]
                if isinstance(h, dict)
            ]
        strongest = t.get("strongest_point")
        if isinstance(strongest, dict):
            strongest = {k: v for k, v in strongest.items() if k != "stock_details"}
        out.append(
            {
                "theme": t.get("keyword"),
                "group": activity.get("group") or [t.get("keyword")],
                "first_mention": t.get("first_mention") or (timeline[0].get("time", "")[:10] if timeline else None),
                "timeline": [
                    {"date": str(it.get("time") or "")[:16], "title": it.get("title"), "source": it.get("source"),
                     "category": it.get("category") or classify_item(it)}
                    for it in timeline[:max_events]
                ],
                "limitup_activity": summarized_activity,
                "strongest_point": strongest,
                "latest_round": t.get("latest_round"),
                "fermentation_active": t.get("fermentation_active"),
                "activity_level": t.get("activity_level"),
            }
        )
    return out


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
    limitup_full_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """采集全球与多源新闻并核实涨停原因（同花顺为初始来源，多源交叉核实）。"""
    env = env if env is not None else os.environ
    plan = build_query_plan(report, related_report, max_themes=max_themes, max_stocks=max_stocks)
    errors: list[str] = []
    # 最近 2 天窗口：交易日及其前一日；若今天已晚于交易日（周末/补跑）则延伸到今天
    today_cn = datetime.now(CN_TZ).date()
    try:
        td = datetime.strptime(trade_date, "%Y-%m-%d").date()
    except ValueError:
        td = today_cn
    window_start = td - timedelta(days=1)
    window_end = today_cn if today_cn > td else td
    session = requests.Session()
    if env.get("HTTP_PROXY") or env.get("HTTPS_PROXY"):
        session.trust_env = True
    # 国内公开新闻源各抓一次，供所有题材/个股过滤复用
    def keep_recent(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if within_window(r, window_start, window_end)]

    ths_items, ths_err = _fetch_ths_feed(int(env.get("NEWS_THS_PAGES", "4") or 4), timeout, session)
    sina_items, sina_err = _fetch_sina_feed(int(env.get("NEWS_SINA_PAGES", "3") or 3), timeout, session)
    em_items, em_err = _fetch_json_feed(
        EASTMONEY_FAST_URL, {"client": "web", "biz": "web_724", "fastColumn": "102", "sortEnd": "",
                             "pageSize": 200, "req_trace": str(int(time.time() * 1000))},
        {"User-Agent": UA, "Referer": "https://kuaixun.eastmoney.com/7_24.html"}, timeout, session,
        "东方财富", parse_eastmoney_fast_json)
    cls_items, cls_err = _fetch_cls_feed(100, timeout, session)
    wscn_items, wscn_err = _fetch_json_feed(
        WSCN_LIVES_URL, {"channel": "global-channel", "limit": 100},
        {"User-Agent": UA, "Referer": "https://wallstreetcn.com/live/global"}, timeout, session,
        "华尔街见闻", parse_wscn_lives_json)
    errors.extend(ths_err + sina_err + em_err + cls_err + wscn_err)
    ths_items, sina_items = keep_recent(ths_items), keep_recent(sina_items)
    em_items, cls_items, wscn_items = keep_recent(em_items), keep_recent(cls_items), keep_recent(wscn_items)
    domestic_items = ths_items + sina_items + em_items + cls_items + wscn_items
    iw_client = _make_iwencai_client(env)

    reason_stock_names: dict[str, list[str]] = {}
    for s in report.get("stocks") or []:
        for kw in s.get("reasons") or []:
            reason_stock_names.setdefault(kw, []).append(s.get("name") or "")

    google_failed = False

    def google(query: str, hl: str, gl: str, ceid: str, language: str, filter_fn=None) -> list[dict[str, Any]]:
        nonlocal google_failed
        if google_failed:
            return []
        rows, err = _google_query(query, hl, gl, ceid, language, google_limit, timeout, session)
        if err:
            if "请求失败" in err or "timed out" in err.lower():
                google_failed = True
            errors.append(err)
        normalized = [dict(r, source=r.get("source") or r.get("publisher") or "") for r in rows]
        if filter_fn is not None:
            return [r for r in normalized if filter_fn(r)]
        return keep_recent(normalized)

    # 最近24小时重大新闻（中国各大部门政策/会议 + 美国政治/经济/科技/产业）
    try:
        macro_hours = int(env.get("NEWS_MACRO_HOURS", "24") or 24)
    except ValueError:
        macro_hours = 24
    macro_24h = collect_macro_24h(
        trade_date=trade_date,
        domestic_items=ths_items + sina_items + em_items + cls_items + wscn_items,
        hours=macro_hours,
        timeout=timeout,
        google_fn=google,
        session=session,
        env=env,
    )
    errors.extend(macro_24h.get("source_errors") or [])
    # 兼容旧字段 macro（供现有函数/模型使用）
    macro = {
        "us_tech": macro_24h["us"].get("美国科技", []),
        "us_economy": macro_24h["us"].get("美国经济", []),
        "us_politics": macro_24h["us"].get("美国政治", []),
        "china": macro_24h["china"].get("财经快讯/综合", []),
        "china_policy": (
            macro_24h["china"].get("国务院/政治局", [])
            + macro_24h["china"].get("央行/货币政策", [])
            + macro_24h["china"].get("财政部/财政政策", [])
            + macro_24h["china"].get("证监会/资本市场", [])
        )[:10],
        "intl_media": macro_24h["us"].get("国际媒体", []),
    }
    for cat in macro:
        macro[cat] = sort_items_by_priority(cluster_items(_dedupe_items(macro[cat], limit=20)))[:10]
    macro_coverage_warnings = coverage_warnings(macro)

    theme_results = []
    for theme_idx, theme in enumerate(plan["themes"]):
        kw = theme["keyword"]
        needles = _needles(kw, reason_stock_names.get(kw, []))
        items: list[dict[str, Any]] = []
        items.extend(google(theme["zh_query"], "zh-CN", "CN", "CN:zh-Hans", "zh-CN"))
        if theme.get("en_query"):
            items.extend(google(theme["en_query"], "en-US", "US", "US:en", "en"))
        items.extend(_match_domestic(domestic_items, needles, max_items=8))
        if iw_client is not None and getattr(iw_client, "available", False):
            try:
                resp = iw_client.search_news(f"{kw} 涨停 原因 最新消息", size=5, channel="news", skill_id="news-search")
                items.extend(_normalize_iwencai_items(resp))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"问财新闻搜索失败（{kw}）: {type(exc).__name__}: {exc}")
        deduped = sort_items_by_priority(_dedupe_items(items, limit=20))[:10]
        channels = {i.get("channel") for i in deduped}
        hist_start = window_start - timedelta(days=29)
        timeline = []
        base = _strip_suffix(kw)
        group = resolve_keyword_group(kw, report, related_report) or [base]
        if not google_failed:
            or_terms = " OR ".join(group[:4])
            mid_date = (td - timedelta(days=15)).strftime("%Y-%m-%d")
            queries = [
                f"({or_terms}) 最新消息 政策 涨停 原因",
                f"({or_terms}) 产业链 事件 发酵 催化",
                f"({or_terms}) after:{hist_start.strftime('%Y-%m-%d')} before:{mid_date}",
            ]
            en_alias = THEME_EN_ALIASES.get(kw) or THEME_EN_ALIASES.get(base)
            if en_alias:
                queries.append(f"{en_alias} news")
            try:
                from theme_knowledge import extra_queries_for  # noqa: E402
                queries.extend(extra_queries_for(group))
            except Exception:
                pass
            for qi, q in enumerate(queries):
                if google_failed:
                    break
                lang = "en" if (q and all(ord(ch) < 128 for ch in q)) else "zh-CN"
                rows = fetch_theme_history(q, hist_start, window_end, language=lang, timeout=timeout, session=session)
                timeline.extend(rows)
            timeline = _dedupe_items(sorted(timeline, key=lambda x: str(x.get("time") or "")), limit=48)
            for it in timeline:
                it.setdefault("category", classify_item(it))
        activity = limitup_activity(kw, limitup_full_history, trade_date, group=group)
        latest_round = compute_latest_round(activity, timeline, trade_date)
        round_start = latest_round.get("start_date")
        if round_start:
            timeline = [it for it in timeline if str(it.get("time") or "")[:10] >= round_start]
            activity["month_hits"] = [h for h in (activity.get("month_hits") or []) if str(h.get("date") or "")[:10] >= round_start]
        first_mention = round_start or None
        strongest_point = compute_strongest_point(activity.get("month_hits") or [], timeline)
        month_days = int(activity.get("active_days_month") or 0)
        fermentation_active = month_days >= 2 or len(timeline) >= 3
        activity_level = "活跃发酵" if month_days >= 2 else ("零星发酵" if month_days == 1 else "近期无明显发酵")
        theme_results.append(
            {
                "keyword": kw,
                "count": theme.get("count"),
                "queries": {"zh": theme["zh_query"], "en": theme.get("en_query")},
                "status": _status_for(deduped, channels),
                "item_count": len(deduped),
                "sources": sorted({str(i.get("source") or "") for i in deduped if i.get("source")})[:10],
                "channels": sorted(c for c in channels if c),
                "first_mention": first_mention,
                "timeline": timeline,
                "limitup_activity": activity,
                "strongest_point": strongest_point,
                "latest_round": {k: v for k, v in latest_round.items() if k not in ("round_hits", "round_timeline")},
                "fermentation_active": fermentation_active,
                "activity_level": activity_level,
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
        deduped = sort_items_by_priority(_dedupe_items(items, limit=12))[:8]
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
    global_items = _dedupe_items(ths_items[:10] + sina_items[:10] + em_items[:10] + cls_items[:10] + wscn_items[:10], limit=20)
    return {
        "meta": {
            "trade_date": trade_date,
            "generated_at": _now_iso(),
            "initial_source": "同花顺涨停池（涨停名单与原因标签）",
            "verification_sources": [
                "Google News RSS（中文简体 zh-CN、英文 en-US，覆盖全球媒体）",
                "宏观/科技/政治/中国要闻：CNBC / 纽约时报（科技、经济、政治）/ BBC Business / The Verge / 36氪 / 人民网 + Google News 主题检索",
                "中国官方/会议/政策：新华网时政 RSS + Google News 检索国务院常务会议/政治局会议/中央经济工作会议/gov.cn/证监会/央行/发改委/工信部/财政部",
                "国际媒体涉华：BBC China / South China Morning Post / Nikkei Asia / Financial Times + Google News 检索 Reuters/Bloomberg 等",
                "同花顺公开新闻快讯",
                "新浪财经滚动新闻",
                "东方财富 7×24 快讯",
                "财联社电报",
                "华尔街见闻快讯",
                "同花顺问财新闻搜索（配置 IWENCAI_API_KEY 时）",
            ],
            "source_errors": errors[:10],
            "coverage_warnings": macro_coverage_warnings,
            "news_dropped_count": macro_24h.get("dropped_count", 0),
            "news_filter": "硬过滤：仅重大新闻（实际政策动作/重大突破/重大订单业绩+板块映射），宁缺毋滥",
            "recent_window": [str(window_start), str(window_end)],
            "timeline_window": [str(window_start - timedelta(days=29)), str(window_end)],
            "note": (
                "同花顺提供初始涨停名单与原因标签；原因核实只保留最近 2 天窗口内的多源新闻（中国政府政策优先，其次美国/国际主流媒体），"
                "原因核实通过 Google News / 同花顺公开新闻 / 新浪财经 / 东方财富 / 财联社 / 华尔街见闻 / 问财多源检索，"
                "仅表示是否存在公开信息提及，不代表已证实因果关系，不构成投资建议。"
            ),
        },
        "macro": macro,
        "macro_24h": macro_24h,
        "digest": macro_24h.get("digest") or {},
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
