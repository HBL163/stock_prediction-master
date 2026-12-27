#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""题材研究知识库：为 LLM 深度复盘提供可复用的产业链、催化与待核实问题。

知识条目仅作为研究背景（注明来源/研究资料），不能当作当日新闻或已中标/已获订单事实。
"""
from __future__ import annotations

from typing import Any

THEME_KNOWLEDGE: list[dict[str, Any]] = [
    {
        "id": "pqc",
        "title": "后量子密码（PQC）/ 抗量子密码",
        "match_keywords": ["抗量子密码", "后量子密码", "量子安全", "量子科技", "量子计算", "PQC"],
        "summary": (
            "2026年12月初美国AI巨头、NSA、NIST接连释放密码安全预警并加速PQC迁移；逻辑从“防范未来量子计算机”"
            "转向“AI提升密码分析能力 + 国家安全政策 + 联邦迁移期限 → 现在就要盘点改造采购”。"
        ),
        "key_catalysts": [
            {"date": "2026-11-27", "event": "AI 密码分析突破传闻发酵，英国金融监管推进量子安全（研究资料）", "type": "传闻/监管"},
            {"date": "2026-11-30", "event": "Anthropic 公布四篇格密码学研究论文，涉及 PQC 标准背后的数学问题（研究资料）", "type": "技术催化"},
            {"date": "2026-12-01", "event": "独立密码学研究人员评估相关理论攻击，认为尚不足以实际攻破现行 NIST 标准（研究资料）", "type": "技术评估"},
            {"date": "2026-12-02", "event": "NSA 要求国家安全系统立即加速 PQC 迁移（研究资料，需核对原文）", "type": "国家安全"},
            {"date": "2026-12-03", "event": "NIST 明确要求加速迁移，并准备调整传统密码算法淘汰时间表；同时提到 AI 分析能力进步改变密码安全风险评估（研究资料，需核对原文）", "type": "政策/标准"},
            {"date": "2026-12-05", "event": "Anthropic 与 OpenAI 联合声明：AI 正在提升发现密码学底层数学弱点的能力（不等于 RSA 已被破解或量子计算机可破解现有加密）", "type": "技术催化"},
            {"date": "2026-12-26", "event": "USCC 呼吁国会要求联邦政府制定具有约束力的 PQC 迁移计划（政策向强制执行方向推进）", "type": "政策"},
        ],
        "policy_deadlines": [
            "EO 14412（2026-06-22）：高价值资产/重要系统密钥建立迁移 2030年底；数字签名迁移 2031年底；NIST试点迁移项目 2027年底",
            "NISTIR 8547（2026-10-27）：迁移路线图，明确传统密码淘汰与新标准替换路径",
        ],
        "narrative_shift": "旧逻辑：量子计算突破→传统加密可能被破解→PQC有需求；新逻辑：AI提升密码学分析能力+美国国家安全政策加速+联邦系统迁移期限→企业必须开始盘点、改造、采购。",
        "industry_chain": [
            {"segment": "第一层：密码算法与核心IP", "items": ["PQC算法实现", "密码芯片", "抗量子密码模块"]},
            {"segment": "第二层：密码软件与SDK", "items": ["PQC算法SDK", "密钥管理", "密码中间件", "PKI系统改造"]},
            {"segment": "第三层：密码设备", "items": ["服务器密码机", "VPN设备", "安全网关", "加密通信设备"]},
            {"segment": "第四层：存量系统改造", "items": ["银行", "政务", "电信运营商", "电力、能源、交通"]},
        ],
        "research_companies": [
            {"name": "吉大正元", "code": "003029", "focus": "PKI、数字认证、密码应用"},
            {"name": "信安世纪", "code": "688201", "focus": "密码产品、密码软件"},
            {"name": "三未信安", "code": "688489", "focus": "密码芯片、密码设备"},
            {"name": "格尔软件", "code": "603232", "focus": "PKI、身份认证、密码系统"},
            {"name": "电科网安", "code": "002268", "focus": "网络安全、密码应用"},
        ],
        "distinctions": "不要把量子通信、量子计算、后量子密码混为一谈，它们是不同技术路线。",
        "open_questions": [
            "美国PQC产业从2024标准发布到2026迁移加速，哪些公司已拿到真实商业订单/收入？",
            "A股公司相关业务是否形成收入、利润和订单（而不是概念正宗）？",
        ],
        "extra_queries": [
            "NIST PQC migration statement",
            "NSA post-quantum cryptography advisory",
            "USCC post-quantum cryptography Congress",
            "EO 14412 post-quantum",
            "NISTIR 8547 post-quantum roadmap",
        ],
        "note": "以上为用户整理的研究资料/背景知识（部分日期与原文需以官方公告为准），不代表相关公司已获得大规模订单，不构成投资建议。",
    },
]


def match_knowledge(keywords: list[str] | None) -> list[dict[str, Any]]:
    """按题材关键词/关键词组匹配知识库条目（任意别名命中即返回）。"""
    text_set = {str(k or "").strip() for k in (keywords or []) if str(k or "").strip()}
    if not text_set:
        return []
    out = []
    for entry in THEME_KNOWLEDGE:
        names = set(entry.get("match_keywords") or [])
        if text_set & names or any(n in k or k in n for n in names for k in text_set if len(n) >= 2 and len(k) >= 2):
            out.append(entry)
    return out


def extra_queries_for(keywords: list[str] | None) -> list[str]:
    queries: list[str] = []
    for entry in match_knowledge(keywords):
        for q in entry.get("extra_queries") or []:
            if q not in queries:
                queries.append(q)
    return queries
