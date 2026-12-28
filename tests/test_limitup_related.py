"""强相关板块、最强相关板块归属、LLM 分析裁剪与微信推送的单元测试（不依赖外网）。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMITUP_DIR = ROOT / "scripts" / "limitup"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


related_mod = _load("limitup_related_under_test", LIMITUP_DIR / "related.py")
llm_mod = _load("limitup_llm_under_test", LIMITUP_DIR / "llm_analysis.py")
notify_mod = _load("limitup_notify_under_test", LIMITUP_DIR / "notify_wechat.py")
sys.path.insert(0, str(LIMITUP_DIR))
import global_news as gn_mod  # noqa: E402

CATALOG = [
    {"category": "行业板块", "name": "电池", "code": "881281"},
    {"category": "概念板块", "name": "固态电池", "code": "308294"},
    {"category": "概念板块", "name": "数据安全", "code": "308801"},
    {"category": "概念板块", "name": "网络安全", "code": "300756"},
    {"category": "概念板块", "name": "融资融券", "code": "885338"},
]

STOCKS = [
    {"code": "300340", "name": "科恒股份", "high_days": "首板", "boards": 1, "reasons": ["固态电池装备", "稀土永磁"]},
    {"code": "002882", "name": "金龙羽", "high_days": "首板", "boards": 1, "reasons": ["固态电池", "电解质"]},
    {"code": "002439", "name": "启明星辰", "high_days": "首板", "boards": 1, "reasons": ["AI安全", "数据安全"]},
    {"code": "603138", "name": "海量数据", "high_days": "首板", "boards": 1, "reasons": ["数据安全"]},
]

CONSTITUENTS = {
    "行业板块:电池": {
        "category": "行业板块", "name": "电池", "code": "881281",
        "constituents": [
            {"code": "300340", "name": "科恒股份"}, {"code": "688499", "name": "利元亨"},
            {"code": "002882", "name": "金龙羽"}, {"code": "002580", "name": "圣阳股份"},
        ],
    },
    "概念板块:固态电池": {
        "category": "概念板块", "name": "固态电池", "code": "308294",
        "constituents": [
            {"code": "300340", "name": "科恒股份"}, {"code": "002882", "name": "金龙羽"},
            {"code": "688499", "name": "利元亨"}, {"code": "300750", "name": "宁德时代"},
        ],
    },
    "概念板块:数据安全": {
        "category": "概念板块", "name": "数据安全", "code": "308801",
        "constituents": [
            {"code": "002439", "name": "启明星辰"}, {"code": "603138", "name": "海量数据"},
            {"code": "300454", "name": "深信服"},
        ],
    },
    "概念板块:网络安全": {
        "category": "概念板块", "name": "网络安全", "code": "300756",
        "constituents": [{"code": "002439", "name": "启明星辰"}],
    },
    "概念板块:融资融券": {
        "category": "概念板块", "name": "融资融券", "code": "885338",
        "constituents": [{"code": "300340", "name": "科恒股份"}, {"code": "002882", "name": "金龙羽"}],
    },
}


def test_keyword_match_boards_exact_and_containment():
    names = [b["name"] for b in CATALOG]
    assert related_mod.keyword_match_boards("数据安全", names) == ["数据安全"]
    assert "固态电池" in related_mod.keyword_match_boards("固态电池材料", names)
    assert "电池" in related_mod.keyword_match_boards("消费电池", names)
    assert related_mod.keyword_match_boards("融资融券", names) == []
    assert related_mod.keyword_match_boards("AI安全", names) == ["数据安全", "网络安全"]
    assert related_mod.keyword_match_boards("", names) == []


def test_find_related_boards_scores_and_excludes_noise():
    boards = related_mod.find_related_boards(STOCKS, CATALOG, CONSTITUENTS, top_n=10)
    by_name = {b["name"]: b for b in boards}
    assert "融资融券" not in by_name
    # 网络安全经“AI安全”同义映射命中 1 只 + 1 只成分股涨停 → 评分 3
    assert by_name["网络安全"]["reason_score"] == 1
    assert by_name["网络安全"]["member_limitup_count"] == 1
    assert by_name["网络安全"]["score"] == 3
    assert by_name["固态电池"]["score"] == 6
    assert by_name["固态电池"]["reason_score"] == 2
    assert by_name["固态电池"]["member_limitup_count"] == 2
    assert by_name["固态电池"]["constituents_count"] == 4
    assert by_name["电池"]["score"] == 6
    assert by_name["数据安全"]["reason_score"] == 2
    assert by_name["数据安全"]["member_limitup_count"] == 2
    # 原因命中优先于成分命中
    assert [b["score"] for b in boards] == sorted([b["score"] for b in boards], reverse=True)


def test_assign_stock_primary_boards_returns_single_strongest():
    boards = related_mod.find_related_boards(STOCKS, CATALOG, CONSTITUENTS, top_n=10)
    primary = related_mod.assign_stock_primary_boards(STOCKS, boards)
    assert set(primary) == {"300340", "002882", "002439", "603138"}
    for info in primary.values():
        assert info is not None
        assert info["board"] in {b["name"] for b in boards}
        assert isinstance(info["board"], str)
    # 科恒股份命中“固态电池装备”→ 固态电池（原因命中优先）
    assert primary["300340"]["board"] == "固态电池"
    assert primary["300340"]["via"] == "涨停原因"
    assert "固态电池装备" in primary["300340"]["matched_keywords"]
    assert primary["002439"]["board"] == "数据安全"
    assert primary["603138"]["board"] == "数据安全"


def test_enrich_related_boards_and_candidates():
    boards = related_mod.find_related_boards(STOCKS, CATALOG, CONSTITUENTS, top_n=10)
    valuation_rows = [
        {
            "category": "概念板块", "name": "固态电池", "code": "308294", "date": "2026-12-24",
            "pe_dynamic_median": 27.9, "pb_median": 1.99, "pe_percentile_5y": 23.4,
            "pb_percentile_5y": 14.3, "profit_yoy_median_pct": 18.5, "divergence": "估值偏低且盈利增长",
            "leader_stocks": [{"code": "300750", "name": "宁德时代"}],
        },
    ]
    index_payload = {"latest_date": "2026-12-23", "latest_close": 1095.5, "prev_date": "2026-12-22", "change_pct": -2.48}
    related_mod.enrich_related_boards(boards, valuation_rows, lambda code: index_payload)
    solid = next(b for b in boards if b["name"] == "固态电池")
    assert solid["valuation"]["pe_dynamic_median"] == 27.9
    assert solid["index"]["change_pct"] == -2.48
    assert solid["leaders"] == [{"code": "300750", "name": "宁德时代"}]
    other = next(b for b in boards if b["name"] == "电池")
    assert other["valuation"] is None

    limitup_codes = {s["code"] for s in STOCKS}
    rows_by_board = {
        "行业板块:电池": [
            {"code": "688499", "name": "利元亨", "price": 39.55, "change_pct": 7.33, "turnover_pct": 9.72,
             "float_market_cap": 6.67e9, "pe": 92.97, "_source": "ths_board_detail_page"},
            {"code": "002580", "name": "圣阳股份", "price": 15.82, "change_pct": 5.68, "turnover_pct": 17.2,
             "float_market_cap": 7.16e9, "pe": 38.93, "_source": "ths_board_detail_page"},
            {"code": "300340", "name": "科恒股份", "price": 8.21, "change_pct": 20.03, "turnover_pct": 15.7,
             "float_market_cap": 2.24e9, "pe": None, "_source": "ths_board_detail_page"},
            {"code": "000001", "name": "*ST测试", "price": 3.0, "change_pct": 5.0, "turnover_pct": 3.0,
             "float_market_cap": 5.0e9, "pe": 10.0, "_source": "ths_board_detail_page"},
            {"code": "000002", "name": "小盘股", "price": 3.0, "change_pct": 4.0, "turnover_pct": 3.0,
             "float_market_cap": 1.0e9, "pe": 10.0, "_source": "ths_board_detail_page"},
            {"code": "000003", "name": "下跌股", "price": 3.0, "change_pct": -1.0, "turnover_pct": 3.0,
             "float_market_cap": 5.0e9, "pe": 10.0, "_source": "ths_board_detail_page"},
        ],
        "概念板块:固态电池": [
            {"code": "688499", "name": "利元亨", "price": 39.55, "change_pct": 7.33, "turnover_pct": 9.72,
             "float_market_cap": 6.67e9, "pe": 92.97, "_source": "ths_board_detail_page"},
            {"code": "300750", "name": "宁德时代", "price": 250.0, "change_pct": 3.0, "turnover_pct": 1.5,
             "float_market_cap": 1.0e12, "pe": 20.0, "_source": "ths_board_detail_page"},
        ],
    }
    related_mod.build_board_gainers(rows_by_board, boards, limitup_codes, top_n=5)
    solid = next(b for b in boards if b["name"] == "固态电池")
    assert [g["name"] for g in solid["top_gainers"]] == ["利元亨", "宁德时代"]

    stocks_data = {
        "688499": {"name": "利元亨", "pb": 2.53, "net_profit_yoy_pct": 54.0, "pe_dynamic": 90.0},
        "300750": {"name": "宁德时代", "pb": 4.0, "net_profit_yoy_pct": 20.0},
    }
    cands = related_mod.build_candidates(
        rows_by_board, boards, limitup_codes, stocks_data=stocks_data, top_n=10, min_float_market_cap=3e9
    )
    names = [c["name"] for c in cands]
    assert names[0] == "利元亨"
    assert "科恒股份" not in names and "*ST测试" not in names and "小盘股" not in names and "下跌股" not in names
    assert set(names) == {"利元亨", "圣阳股份", "宁德时代"}
    top = cands[0]
    assert top["rank"] == 1
    assert top["primary_board"] == "固态电池"
    assert top["pb"] == 2.53
    assert {b["name"] for b in top["boards"]} == {"电池", "固态电池"}


def test_extract_json_and_sanitize_analysis_filters_hallucinations():
    assert llm_mod.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm_mod.extract_json("不是 JSON") is None
    # 被 max_tokens 截断且停在字段中间/字符串中时，回退到最后一个完整成员并补齐括号
    assert llm_mod.extract_json('{"a": 1, "b": ') == {"a": 1}
    assert llm_mod.extract_json('{"a": 1, "b": [{"c": "trunc') == {"a": 1, "b": [{"c": "trunc"}]}
    assert llm_mod.extract_json('{"a": 1, "b": [{"c": "x", "d": 2}, {"e": ') == {"a": 1, "b": [{"c": "x", "d": 2}]}
    candidates = [
        {"code": "688499", "name": "利元亨", "primary_board": "固态电池", "boards": [{"name": "固态电池"}],
         "change_pct": 7.33, "turnover_pct": 9.72, "float_market_cap_100m": 66.73, "pe": 92.97, "pb": 2.53},
    ]
    boards = [{"name": "固态电池"}, {"name": "电池"}]
    raw = {
        "market_overview": "市场概览",
        "limit_up_logic": [{"theme": "固态电池", "stocks": ["科恒股份"], "logic": "逻辑", "catalysts": ["新闻"], "sustainability": "中", "risk": "风险"}],
        "sector_analysis": [
            {"board": "固态电池", "analysis": "板块分析", "valuation_note": "PE 分位偏低", "focus": "关注龙头"},
            {"board": "不存在的板块", "analysis": "应被过滤"},
        ],
        "watchlist": [
            {"code": "688499", "name": "利元亨", "board": "不存在的板块", "logic": "候选池内", "trigger": "放量", "risk": "追高风险"},
            {"code": "999999", "name": "虚构股票", "board": "固态电池", "logic": "编造", "trigger": "", "risk": ""},
        ],
        "review": "复盘",
        "lesson": "经验",
    }
    cleaned = llm_mod.sanitize_analysis(raw, candidates, boards)
    assert cleaned["market_overview"] == "市场概览"
    assert len(cleaned["sector_analysis"]) == 1
    assert cleaned["sector_analysis"][0]["board"] == "固态电池"
    assert len(cleaned["watchlist"]) == 1
    pick = cleaned["watchlist"][0]
    assert pick["code"] == "688499"
    assert pick["board"] == "固态电池"  # 非法板块被纠正为候选股最强相关板块
    assert pick["change_pct"] == 7.33
    assert cleaned["dropped_watchlist_codes"] == 1


def test_build_feedback_evaluates_previous_watchlist_and_promotions():
    ai_history = {
        "days": {
            "2026-12-24": {
                "watchlist": [{"code": "688499", "name": "利元亨"}, {"code": "000001", "name": "未命中"}],
                "top_themes": [{"keyword": "固态电池", "count": 3}, {"keyword": "旧题材", "count": 1}],
                "lesson": "只做主线",
            }
        }
    }
    limitup_history = {
        "days": {
            "2026-12-24": {"stocks": [{"code": "300340", "name": "科恒股份"}, {"code": "002882", "name": "金龙羽"}]},
            "2026-12-25": {
                "stocks": [
                    {"code": "002882", "name": "金龙羽"},
                    {"code": "688499", "name": "利元亨"},
                ]
            },
        }
    }
    report = {
        "stocks": [{"code": "688499", "name": "利元亨"}],
        "themes": [{"keyword": "固态电池", "count": 2}],
    }
    fb = llm_mod.build_feedback(ai_history, limitup_history, "2026-12-25", report)
    prev_eval = ai_history["days"]["2026-12-24"]["evaluation"]
    assert prev_eval["watchlist_size"] == 2
    assert prev_eval["hit_count"] == 1
    assert prev_eval["hit_rate"] == 0.5
    assert prev_eval["hits"] == [{"code": "688499", "name": "利元亨"}]
    assert prev_eval["theme_continuation"] == [{"keyword": "固态电池", "prev_count": 3, "today_count": 2}]
    assert fb["promotions"][0]["promoted_count"] == 1
    assert fb["promotions"][0]["promotion_rate_pct"] == 50.0
    assert fb["previous_lesson"] == "只做主线"
    assert fb["ai_watchlist_reviews"][0]["trade_date"] == "2026-12-24"


def test_call_llm_without_key_skips():
    res = llm_mod.call_llm([{"role": "user", "content": "hi"}], env={})
    assert res["ok"] is False and res["skipped"] is True
    assert "LLM_API_KEY" in res["error"]


def test_run_ai_analysis_skips_gracefully_and_writes_outputs(tmp_path):
    report = {
        "meta": {"trade_date": "2026-12-25"},
        "stats": {"total": 1},
        "stocks": [{"code": "688499", "name": "利元亨", "reasons": ["固态电池"], "reason": "固态电池"}],
        "themes": [{"keyword": "固态电池", "count": 1}],
    }
    related_report = {
        "boards": [{"name": "固态电池", "code": "308294", "category": "概念板块", "score": 3}],
        "stock_primary_boards": {"688499": {"board": "固态电池", "via": "涨停原因"}},
        "candidates": [{"code": "300750", "name": "宁德时代", "primary_board": "固态电池"}],
    }
    out = tmp_path / "ai_analysis.json"
    hist = tmp_path / "ai_history.json"
    lu_hist = tmp_path / "limitup_history.json"
    lu_hist.write_text(json.dumps({"days": {}}), encoding="utf-8")
    res = llm_mod.run_ai_analysis(
        "2026-12-25", report, related_report,
        history_path=hist, limitup_history_path=lu_hist, output_path=out,
        env={}, fetch_news=False,
    )
    assert res["meta"]["status"] == "skipped"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["meta"]["status"] == "skipped"
    assert saved["analysis"] is None
    assert hist.exists()


def test_wechat_message_and_payloads():
    report = {
        "meta": {"trade_date": "2026-12-25"},
        "stats": {"total": 24, "first_board": 16, "multi_board": 8, "max_board": 4,
                  "comparison": {"prev_trade_date": "2026-12-24", "prev_total": 62, "delta": -38}},
        "stocks": [{"code": "002212", "name": "天融信"}, {"code": "002101", "name": "广东鸿图"}],
        "themes": [{"keyword": "AI安全", "count": 3}, {"keyword": "网络安全", "count": 2}],
    }
    related = {
        "boards": [{"name": "固态电池", "score": 10, "member_limitup_count": 4}],
        "stock_primary_boards": {
            "002212": {"board": "网络安全", "via": "涨停原因"},
            "002101": {"board": "机器人概念", "via": "涨停原因"},
        },
        "candidates": [{"name": "宏工科技", "change_pct": 10.76, "primary_board": "固态电池"}],
    }
    ai = {"meta": {"status": "ok"}, "analysis": {"market_overview": "情绪回暖，主线集中在 AI 安全与固态电池。", "watchlist": []}}
    msg = notify_mod.build_message(report, related, ai)
    assert "涨停复盘 2026-12-25" in msg
    assert "涨停 24 只" in msg and "-38" in msg
    assert "强相关板块" in msg and "固态电池" in msg
    assert "天融信→网络安全" in msg
    assert "未涨停观察池 Top5" in msg and "宏工科技(10.76%" in msg
    assert "AI 摘要" in msg
    assert "不构成投资建议" in msg
    assert len(msg.encode("utf-8")) <= notify_mod.MAX_MESSAGE_BYTES
    assert notify_mod.build_wecom_payload(msg)["msgtype"] == "markdown"
    pp = notify_mod.build_pushplus_payload("tok", "标题", msg)
    assert pp["token"] == "tok" and pp["template"] == "markdown"
    sc = notify_mod.build_serverchan_payload("标题", msg)
    assert sc["title"] == "标题" and sc["desp"] == msg
    status, ok, detail = notify_mod.notify(msg, env={})
    assert status == "skipped" and ok is False and "跳过" in detail


def test_limitup_activity_returns_stock_details_and_real_max_board():
    full_history = {
        "days": {
            "2026-11-27": {"stocks": [
                {"code": "603757", "name": "大元泵业", "boards": 1, "high_days": "首板",
                 "reason": "液冷泵+储能液冷", "seal_amount": 5e6},
            ]},
            "2026-11-30": {"stocks": [
                {"code": "603757", "name": "大元泵业", "boards": 2, "high_days": "2天2板",
                 "reason": "液冷泵+算力服务+储能液冷", "seal_amount": 5e6},
                {"code": "002150", "name": "正泰电源", "boards": 1, "high_days": "首板",
                 "reason": "UPS电源+光伏逆变器+储能+员工持股", "seal_amount": 34e6},
                {"code": "002212", "name": "天融信", "boards": 5, "high_days": "9天5板",
                 "reason": "后量子密码+网络安全+AI安全", "seal_amount": 9e8},
            ]},
        }
    }
    activity = gn_mod.limitup_activity("储能", full_history, "2026-11-30", group=["储能", "压缩空气储能"])
    hit = next(h for h in activity["month_hits"] if h["date"] == "2026-11-30")
    assert hit["count"] == 2
    assert [d["name"] for d in hit["stock_details"]] == ["大元泵业", "正泰电源"]
    assert hit["stock_details"][0]["code"] == "603757"
    assert hit["max_board"] == 2
    assert "天融信" not in hit["stocks"]
    strongest = gn_mod.compute_strongest_point(activity["month_hits"], [])
    assert strongest["date"] == "2026-11-30" and strongest["max_board"] == 2
    assert [d["name"] for d in strongest["stock_details"]] == ["大元泵业", "正泰电源"]
    # 给 LLM 的摘要不携带 stock_details，保持提示词精简
    summary = gn_mod.theme_timeline_summary({"themes": [{
        "keyword": "储能", "timeline": [], "limitup_activity": activity,
        "strongest_point": strongest, "latest_round": {}, "fermentation_active": True, "activity_level": "活跃发酵",
    }]})
    assert "stock_details" not in summary[0]["limitup_activity"]["month_hits"][-1]
    assert "stock_details" not in summary[0]["strongest_point"]


def test_select_board_related_stocks_prioritizes_reason_matched():
    board = {
        "reason_matched_stocks": [{"code": "603169", "name": "兰石重装"}],
        "member_limitup_stocks": [
            {"code": "002212", "name": "天融信", "high_days": "9天5板"},
            {"code": "600868", "name": "梅雁吉祥", "high_days": "2天2板"},
            {"code": "603169", "name": "兰石重装", "high_days": "首板"},
        ],
        "top_gainers": [{"code": "300960", "name": "通业科技", "change_pct": 12.91}],
    }
    picks = related_mod.select_board_related_stocks(board, limit=3)
    assert [p["name"] for p in picks] == ["兰石重装", "天融信", "梅雁吉祥"]
    assert picks[0]["role"] == "涨停龙头" and picks[1]["role"] == "涨停跟风"
    assert picks[0]["high_days"] == "首板"


def test_sanitize_analysis_locks_daily_limitup_stocks_and_theme_stocks():
    report = {"stocks": [
        {"code": "603169", "name": "兰石重装", "boards": 1, "high_days": "首板", "seal_amount": 2.79e8,
         "reason": "核氢储+压缩空气储能+机器人+甘肃国资",
         "reasons": ["核氢储", "压缩空气储能", "机器人", "甘肃国资"]},
        {"code": "600868", "name": "梅雁吉祥", "boards": 2, "high_days": "2天2板", "seal_amount": 1e8,
         "reason": "锑银矿开采过审+水电+BPO", "reasons": ["锑银矿开采过审", "水电", "BPO"]},
    ]}
    themes = [{"keyword": "储能", "limitup_activity": {"group": ["储能", "压缩空气储能"], "month_hits": [
        {"date": "2026-11-30", "count": 5, "stocks": ["大元泵业", "正泰电源"], "stock_details": [
            {"code": "603757", "name": "大元泵业", "boards": 2, "high_days": "2天2板"},
            {"code": "002150", "name": "正泰电源", "boards": 1, "high_days": "首板"},
        ], "max_board": 2},
        {"date": "2026-12-25", "count": 1, "stocks": ["中化装备"],
         "stock_details": [{"code": "600579", "name": "中化装备", "boards": 2, "high_days": "2天2板"}],
         "max_board": 2},
    ]}}]
    activity = gn_mod.enrich_theme_activity_with_report(gn_mod.theme_activity_index({"themes": themes}), report, "2026-12-28")
    raw = {"limit_up_logic": [{
        "theme": "储能（压缩空气储能）",
        "stocks": ["梅雁吉祥", "通鼎互联"],
        "news_chain": [
            {"date": "2026-11-30", "role": "★最强发酵点", "is_peak": True, "stocks": [
                {"code": "600868", "name": "梅雁吉祥", "role": "涨停跟风", "note": ""},
                {"code": "002212", "name": "天融信", "role": "涨停龙头", "note": ""},
            ]},
            {"date": "2026-12-02", "role": "发酵", "stocks": [
                {"code": "600868", "name": "梅雁吉祥", "role": "涨停跟风"},
            ]},
            {"date": "2026-12-28", "role": "最新", "stocks": [
                {"code": "600868", "name": "梅雁吉祥", "role": "涨停跟风", "note": "5日+11%"},
                {"code": "300960", "name": "通业科技", "role": "涨幅居前未涨停", "note": "5日+21%"},
            ]},
        ],
    }]}
    boards = [{
        "name": "储能",
        "member_limitup_stocks": [
            {"code": "600868", "name": "梅雁吉祥", "high_days": "2天2板"},
            {"code": "603169", "name": "兰石重装", "high_days": "首板"},
        ],
        "top_gainers": [{"code": "300960", "name": "通业科技", "change_pct": 12.91}],
        "related_stocks": [],
    }]
    cleaned = llm_mod.sanitize_analysis(
        raw, [], boards, extra_stocks=report["stocks"], theme_activity=activity, trade_date="2026-12-28"
    )
    item = cleaned["limit_up_logic"][0]
    # 题材标签：当日实际涨停股（兰石重装）排在最前，不再漏掉
    assert item["stocks"][0] == "兰石重装" and "梅雁吉祥" in item["stocks"]
    chain = {c["date"]: c for c in item["news_chain"]}
    # 历史日期只能列当日实际涨停股，不能用当日的梅雁吉祥/天融信顶替
    assert [(s["name"], s["code"], s["role"]) for s in chain["2026-11-30"]["stocks"]] == [
        ("大元泵业", "603757", "涨停龙头"),
        ("正泰电源", "002150", "涨停跟风"),
    ]
    # 该日期没有涨停记录时清空，避免张冠李戴
    assert chain["2026-12-02"]["stocks"] == []
    # 最新一条：当日实际涨停股 + 允许保留“涨幅居前未涨停”及 5 日 note
    assert [s["name"] for s in chain["2026-12-28"]["stocks"]] == ["兰石重装", "通业科技"]
    assert chain["2026-12-28"]["stocks"][1]["role"] == "涨幅居前未涨停"
    assert chain["2026-12-28"]["stocks"][1]["note"] == "5日+21%"


def test_run_ai_analysis_enforces_daily_stocks_from_global_news(tmp_path, monkeypatch):
    report = {
        "meta": {"trade_date": "2026-12-28"},
        "stats": {"total": 2},
        "stocks": [
            {"code": "603169", "name": "兰石重装", "boards": 1, "high_days": "首板", "reason": "压缩空气储能+机器人",
             "reasons": ["压缩空气储能", "机器人"], "seal_amount": 2.79e8},
            {"code": "600868", "name": "梅雁吉祥", "boards": 2, "high_days": "2天2板", "reason": "水电+BPO",
             "reasons": ["水电", "BPO"], "seal_amount": 1e8},
        ],
        "themes": [{"keyword": "压缩空气储能", "count": 1}],
    }
    related_report = {
        "boards": [{"name": "储能", "score": 12, "member_limitup_stocks": [
            {"code": "600868", "name": "梅雁吉祥", "high_days": "2天2板"},
            {"code": "603169", "name": "兰石重装", "high_days": "首板"},
        ], "top_gainers": [], "related_stocks": []}],
        "stock_primary_boards": {"603169": {"board": "机器人概念"}, "600868": {"board": "储能"}},
        "candidates": [],
    }
    global_news = {"themes": [{
        "keyword": "储能",
        "timeline": [],
        "limitup_activity": {"group": ["储能", "压缩空气储能"], "month_hits": [
            {"date": "2026-11-30", "count": 5, "stocks": ["大元泵业", "正泰电源"], "stock_details": [
                {"code": "603757", "name": "大元泵业", "boards": 2, "high_days": "2天2板"},
                {"code": "002150", "name": "正泰电源", "boards": 1, "high_days": "首板"},
            ], "max_board": 2},
        ]},
        "strongest_point": None, "latest_round": {}, "fermentation_active": True, "activity_level": "活跃发酵",
    }]}
    raw = {"limit_up_logic": [{
        "theme": "储能（压缩空气储能）",
        "stocks": ["梅雁吉祥"],
        "news_chain": [
            {"date": "2026-11-30", "role": "★最强发酵点", "is_peak": True, "stocks": [
                {"code": "600868", "name": "梅雁吉祥", "role": "涨停跟风"},
            ]},
            {"date": "2026-12-28", "role": "最新", "stocks": [
                {"code": "600868", "name": "梅雁吉祥", "role": "涨停跟风", "note": "5日+11%"},
            ]},
        ],
    }]}
    monkeypatch.setattr(
        llm_mod, "call_llm",
        lambda messages, env=None: {"ok": True, "skipped": False, "error": None, "model": "mock",
                                    "endpoint": "mock", "content": json.dumps(raw, ensure_ascii=False)},
    )
    out = tmp_path / "ai_analysis.json"
    res = llm_mod.run_ai_analysis(
        "2026-12-28", report, related_report,
        history_path=tmp_path / "ai_history.json", limitup_history_path=tmp_path / "lu_history.json",
        output_path=out, env={}, fetch_news=False, global_news=global_news,
    )
    assert res["meta"]["status"] == "ok"
    item = res["analysis"]["limit_up_logic"][0]
    assert item["stocks"][0] == "兰石重装"
    chain = {c["date"]: c for c in item["news_chain"]}
    assert [s["name"] for s in chain["2026-11-30"]["stocks"]] == ["大元泵业", "正泰电源"]
    assert [s["name"] for s in chain["2026-12-28"]["stocks"]] == ["兰石重装"]
