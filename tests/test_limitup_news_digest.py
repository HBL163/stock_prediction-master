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
        "overall_summary": "总体判断：财政部税收政策与证监会增量政策，叠加美国供应链与AI链波动。",
        "sections": [
            {
                "title": "中国重大政策",
                "summary": "财政部释放新产业税收政策信号。",
                "items": [
                    {"id": 0, "headline": "财政部完善新产业税收政策", "document": "财税体制改革部署",
                     "department": "财政部", "stage": "正式通知", "date": "12月27日",
                     "content": "财政部将持续深化财税体制改革，并研究完善新产业、新业态相关税收政策。",
                     "beneficiary_sectors": ["证券", "证券", "大金融"], "negative_sectors": ["大金融"],
                     "impact_reason": "政策预期提升交投活跃度，券商直接受益", "watch": "关注政策落地细则"},
                    {"id": 999, "headline": "虚构新闻", "content": "无"},
                    {"id": 0, "headline": "重复条目", "content": "无"},
                ],
            },
            {
                "title": "全球科技与产业进展",
                "summary": "海外市场风格变化。",
                "items": [
                    {"id": 2, "headline": "美股价值股跑赢成长股", "department": "Financial Times",
                     "stage": "数据发布", "date": "12月27日", "content": "美股价值股跑赢成长股，AI行情回落。",
                     "beneficiary_sectors": "出口链, 黄金", "negative_sectors": "AI算力, AI算力",
                     "impact_reason": "避险情绪升温，黄金配置需求上升", "watch": "观察风格切换持续性"},
                ],
            },
        ],
        "watchlist": [
            {"event": "财政部新产业税收政策", "stage": "正式通知", "variable": "具体税收优惠细则"},
            {"event": "", "stage": "", "variable": ""},
        ],
    }
    cleaned = nd.sanitize_digest(raw, items)
    assert cleaned["overall_summary"].startswith("总体判断")
    assert len(cleaned["sections"]) == 2
    sec0 = cleaned["sections"][0]
    assert sec0["title"] == "中国重大政策"
    assert len(sec0["items"]) == 1
    first = sec0["items"][0]
    src = items[0]
    assert first["title"] == src["title"]
    assert first["url"] == src["url"]
    assert first["time"] == src["time"]
    assert first["source"] == src["source"]
    assert first["document"] == "财税体制改革部署"
    assert "财税" in first["content"]
    # 同一板块同时出现利好/利空时利空优先，从利好里剔除
    assert first["beneficiary_sectors"] == ["证券"]
    assert first["negative_sectors"] == ["大金融"]
    assert "券商直接受益" in first["impact_reason"]
    assert first["watch"] == "关注政策落地细则"
    sec1 = cleaned["sections"][1]
    item1 = sec1["items"][0]
    assert item1["id"] == 2
    assert item1["beneficiary_sectors"] == ["出口链", "黄金"]
    assert item1["negative_sectors"] == ["AI算力"]
    assert "黄金配置" in item1["impact_reason"]
    assert len(cleaned["watchlist"]) == 1
    assert cleaned["watchlist"][0]["event"] == "财政部新产业税收政策"
    assert "china_summary" not in cleaned and "us_summary" not in cleaned


def test_run_news_digest_fallback_and_cache(tmp_path):
    out = tmp_path / "news_digest.json"
    res = nd.run_news_digest("2026-12-25", _global_news(), out, env={"LLM_API_KEY": ""}, macro_summary="宏观影响总结")
    assert res["meta"]["status"] == "skipped"
    assert "宏观影响总结" in res["overall_summary"]
    assert len(res["sections"]) >= 1
    fb_items = res["sections"][0]["items"]
    assert len(fb_items) >= 1
    assert all(k["title"] and k["content"] and isinstance(k["beneficiary_sectors"], list) and isinstance(k["negative_sectors"], list) for k in fb_items)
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


def test_feedback_issue_parsing_and_lessons(tmp_path):
    import news_feedback as nf

    issue = {
        "number": 12,
        "title": "[新闻点评][不准确] 2026-12-27 | 专家分析：两新政策有进有退",
        "body": (
            "新闻日期：2026-12-27\n新闻标题：专家分析：两新政策有进有退\n原文：https://example.com/x\n"
            "AI利好板块：家电、家居用品\nAI利空板块：无\nAI影响逻辑：补贴退坡或压制需求\n\n"
            "我的点评/修正：家电补贴退坡是利空家电家居，不是利好；专家分析类新闻不要选。"
        ),
        "created_at": "2026-12-27T18:00:00Z",
        "updated_at": "2026-12-27T18:00:00Z",
        "html_url": "https://github.com/HBL163/stock_prediction-master/issues/12",
    }
    rec = nf.parse_issue(issue, [{"body": "以后不要选专家分析", "created_at": "2026-12-27T18:05:00Z"}])
    assert rec["date"] == "2026-12-27"
    assert rec["headline"].startswith("专家分析")
    assert "不是利好" in rec["feedback"]
    assert "以后不要选专家分析" in rec["feedback"]
    assert rec["body_ai"]["beneficiary_sectors"] == "家电、家居用品"
    store = tmp_path / "news_feedback.jsonl"
    merged = nf.merge_feedback_store(store, [rec])
    assert len(merged) == 1 and store.exists()
    # 同一 issue 再次写入不重复
    merged = nf.merge_feedback_store(store, [rec])
    assert len(merged) == 1
    lessons = nf.feedback_lessons(merged)
    assert lessons and "不是利好" in lessons[0]


def test_digest_feedback_injection_and_sft_record(tmp_path):
    items = nd.collect_digest_items(_global_news())
    msgs = nd.build_digest_messages("2026-12-25", items, ["2026-12-27 用户点评：不要选专家分析"])
    assert "不要选专家分析" in msgs[0]["content"]
    key1 = nd._digest_key(items, "2026-12-25", [])
    key2 = nd._digest_key(items, "2026-12-25", ["不要选专家分析"])
    assert key1 != key2
    sft = tmp_path / "news_sft.jsonl"
    result = {
        "meta": {"cache_key": "k1", "generated_at": "2026-12-27T18:00:00+08:00", "model": "deepseek-chat", "prompt_version": 8},
        "overall_summary": "总结",
        "sections": [{"title": "中国重大政策", "summary": "", "items": [{"id": 0, "headline": "x"}]}],
        "watchlist": [],
    }
    nd.append_news_sft_record(sft, trade_date="2026-12-25", messages=msgs, result=result, feedback_lessons=["不要选专家分析"])
    nd.append_news_sft_record(sft, trade_date="2026-12-25", messages=msgs, result=result, feedback_lessons=["不要选专家分析"])
    lines = sft.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["task"] == "news_brief"
    assert rec["cache_key"] == "k1"
    assert rec["feedback_lessons"] == ["不要选专家分析"]
    assert json.loads(rec["completion"])["overall_summary"] == "总结"

    # build_finetune_data 可读取 news_sft 并转为 chat 样本
    import build_finetune_data as bfd
    rows = bfd.load_news_sft_examples(sft)
    assert len(rows) == 1 and rows[0]["task"] == "news_brief"
    assert rows[0]["messages"][-1]["role"] == "assistant"
