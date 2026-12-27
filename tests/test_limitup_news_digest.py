"""每日重大新闻 AI 摘要与总结单元测试（不依赖外网）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "limitup"))

import news_digest as nd  # noqa: E402


def _global_news():
    return {
        "meta": {"trade_date": "2026-12-25"},
        "macro_24h": {
            "window": ["2026-12-26T16:00:00+08:00", "2026-12-27T16:00:00+08:00"],
            "hours": 24,
            "china": {
                "国务院/政治局": [
                    {"title": "财政部：研究完善新产业税收政策 - 财联社", "summary": "财政部：研究完善新产业税收政策 财联社",
                     "url": "https://example.com/a", "time": "2026-12-27 00:29", "source": "财联社", "dept": "国务院/政治局", "category": "中国政府政策"},
                    {"title": "周末要闻汇总：证监会将谋划增量政策 - 财联社电报", "summary": "周末要闻汇总 财联社电报",
                     "url": "https://example.com/b", "time": "2026-12-27 00:01", "source": "财联社电报", "dept": "国务院/政治局", "category": "中国政府政策"},
                ],
                "财经快讯/综合": [
                    {"title": "永泰能源：拟回购股份用于注销", "summary": "永泰能源公告，拟使用5000万元至1亿元回购股份用于注销。",
                     "url": "https://example.com/c", "time": "2026-12-27 09:00", "source": "同花顺新闻", "dept": "财经快讯/综合", "category": "其他媒体"},
                ],
            },
            "us": {
                "美国科技": [
                    {"title": "Beijing warns of supply chain disruption - Forbes", "summary": "Beijing warns of supply chain disruption Forbes",
                     "url": "https://example.com/d", "time": "2026-12-27 08:00", "source": "Forbes", "dept": "美国科技", "category": "美国/国际主流媒体"},
                ],
                "国际媒体": [
                    {"title": "Stocks seen as protection against downturns - FT", "summary": "Stocks seen as protection have soared as AI rally unwound.",
                     "url": "https://example.com/e", "time": "2026-12-27 07:00", "source": "Financial Times", "dept": "国际媒体", "category": "美国/国际主流媒体"},
                ],
            },
            "top_stock_relevant": [
                {"title": "财政部：研究完善新产业税收政策 - 财联社", "summary": "财政部：研究完善新产业税收政策 财联社",
                 "url": "https://example.com/a", "time": "2026-12-27 00:29", "source": "财联社", "dept": "国务院/政治局", "category": "中国政府政策",
                 "relevance_score": 10, "matched_keywords": ["财政"]},
                {"title": "永泰能源：拟回购股份用于注销", "summary": "永泰能源公告，拟使用5000万元至1亿元回购股份用于注销。",
                 "url": "https://example.com/c", "time": "2026-12-27 09:00", "source": "同花顺新闻", "dept": "财经快讯/综合", "category": "其他媒体",
                 "relevance_score": 6, "matched_keywords": ["回购"]},
                {"title": "商务部就对美两起贸易壁垒调查有关情况答记者问", "summary": "商务部答记者问。",
                 "url": "https://example.com/f", "time": "2026-12-27 17:00", "source": "东方财富", "dept": "发改委/工信部/商务部", "category": "中国政府政策",
                 "relevance_score": 9, "matched_keywords": ["贸易"]},
                {"title": "专家分析：明年“两新”政策将有进有退 持续优化", "summary": "专家分析两新政策。",
                 "url": "https://example.com/g", "time": "2026-12-27 14:30", "source": "同花顺新闻", "dept": "国务院/政治局", "category": "中国政府政策",
                 "relevance_score": 8, "matched_keywords": ["政策"]},
                {"title": "全国体育系统足球工作会议明确中国足球未来五大工作重点", "summary": "足球工作会议在重庆召开。",
                 "url": "https://example.com/h", "time": "2026-12-27 16:24", "source": "东方财富", "dept": "国务院/政治局", "category": "中国政府政策",
                 "relevance_score": 8, "matched_keywords": ["改革"]},
            ],
        },
    }


def test_collect_items_dedupes_and_cleans_summary():
    items = nd.collect_digest_items(_global_news())
    urls = [it["url"] for it in items]
    assert len(urls) == len(set(urls))
    assert [it["id"] for it in items] == list(range(len(items)))
    by_url = {it["url"]: it for it in items}
    # Google News 拼接式摘要与标题重复时清空，保留标题
    assert by_url["https://example.com/a"]["summary"] == ""
    assert by_url["https://example.com/a"]["title"].startswith("财政部")
    # 周末要闻/回顾类旧闻与非政策公司公告被过滤
    assert "https://example.com/b" not in by_url
    assert "https://example.com/c" not in by_url
    # 例行答记者问/笼统通报类新闻被过滤
    assert "https://example.com/f" not in by_url
    assert "https://example.com/g" not in by_url
    assert "https://example.com/h" not in by_url
    assert all("答记者问" not in it["title"] for it in items)
    assert all("专家" not in it["title"] for it in items)
    assert all("足球" not in it["title"] for it in items)
    assert all("周末要闻" not in it["title"] for it in items)
    # 美国/国际新闻保留，且有真实正文摘要
    assert "https://example.com/e" in by_url
    assert "AI rally" in by_url["https://example.com/e"]["summary"]


def test_sanitize_digest_filters_invalid_ids():
    items = nd.collect_digest_items(_global_news())
    raw = {
        "overall_summary": "总体总结：财政部税收政策与证监会增量政策，叠加美国供应链与AI链波动。",
        "china_summary": "中国政策方面，财政部研究新产业税收政策，证监会将谋划增量政策。",
        "us_summary": "美国方面，供应链扰动与AI交易降温值得关注。",
        "key_news": [
            {"id": 0, "summary": "财政部将深化财税体制改革并研究新产业、新业态税收政策。",
             "beneficiary_sectors": ["证券", "证券", "大金融"], "negative_sectors": [],
             "impact_reason": "政策预期提升交投活跃度，券商直接受益"},
            {"id": 999, "summary": "虚构新闻", "impact_reason": "无"},
            {"id": 0, "summary": "重复条目", "impact_reason": "无"},
            {"id": 2, "summary": "美股价值股跑赢成长股，AI行情回落。",
             "beneficiary_sectors": "出口链, 黄金", "negative_sectors": ["AI算力", "AI算力"],
             "impact_reason": "避险情绪升温，黄金配置需求上升"},
        ],
    }
    cleaned = nd.sanitize_digest(raw, items)
    assert cleaned["overall_summary"].startswith("总体总结")
    assert len(cleaned["key_news"]) == 2
    first = cleaned["key_news"][0]
    src = items[0]
    assert first["title"] == src["title"]
    assert first["url"] == src["url"]
    assert first["time"] == src["time"]
    assert first["source"] == src["source"]
    assert "财税" in first["summary"]
    assert first["beneficiary_sectors"] == ["证券", "大金融"]
    assert first["negative_sectors"] == []
    assert "券商直接受益" in first["impact_reason"]
    assert "china_summary" not in cleaned and "us_summary" not in cleaned
    assert cleaned["key_news"][1]["id"] == 2
    assert cleaned["key_news"][1]["beneficiary_sectors"] == ["出口链", "黄金"]
    assert cleaned["key_news"][1]["negative_sectors"] == ["AI算力"]
    assert "黄金配置" in cleaned["key_news"][1]["impact_reason"]


def test_run_news_digest_fallback_and_cache(tmp_path):
    out = tmp_path / "news_digest.json"
    res = nd.run_news_digest("2026-12-25", _global_news(), out, env={"LLM_API_KEY": ""}, macro_summary="宏观影响总结")
    assert res["meta"]["status"] == "skipped"
    assert "宏观影响总结" in res["overall_summary"]
    assert len(res["key_news"]) >= 1
    assert all(k["title"] and k["summary"] and isinstance(k["beneficiary_sectors"], list) and isinstance(k["negative_sectors"], list) for k in res["key_news"])
    assert out.exists()

    # 命中缓存时不调用 LLM
    items = nd.collect_digest_items(_global_news())
    key = nd._digest_key(items, "2026-12-25")
    cached = {
        "meta": {"trade_date": "2026-12-25", "status": "ok", "cache_key": key, "prompt_version": nd.DIGEST_PROMPT_VERSION},
        "overall_summary": "缓存中的总结",
        "china_summary": "中国总结",
        "us_summary": "美国总结",
        "key_news": [],
    }
    out.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
    res2 = nd.run_news_digest("2026-12-25", _global_news(), out, env={"LLM_API_KEY": ""})
    assert res2["meta"]["status"] == "ok"
    assert res2["overall_summary"] == "缓存中的总结"
    assert res2["meta"].get("reused_existing") is True


def test_company_announcements_excluded_from_policy_news():
    import global_news as gn

    assert gn.is_company_announcement({"title": "永泰能源：拟以5000万元至1亿元回购股份用于注销"})
    assert gn.is_company_announcement({"title": "重庆钢铁：拟以5亿元-10亿元回购公司A股股份"})
    assert gn.is_company_announcement({"title": "生益科技：2026年前三季度每10股派现金红利6元，合计拟派14.55亿元"})
    assert not gn.is_policy_news({"title": "永泰能源：拟以5000万元至1亿元回购股份用于注销"})
    assert not gn.is_policy_news({"title": "重庆钢铁：拟以5亿元-10亿元回购公司A股股份"})
    assert gn.is_policy_news({"title": "商务部：对美两起贸易壁垒调查已如期完成", "summary": ""})
    assert gn.is_policy_news({"title": "财政部：将持续深化财税体制改革", "summary": "研究完善新产业、新业态相关税收政策"})
    assert not gn.is_market_policy_news({"title": "全国体育系统足球工作会议明确中国足球未来五大工作重点", "summary": "足球工作会议召开"})
    assert gn.is_market_policy_news({"title": "财政部：将持续深化财税体制改革", "summary": "研究完善新产业、新业态相关税收政策"})
