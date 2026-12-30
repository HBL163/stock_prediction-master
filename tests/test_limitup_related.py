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
sys.path.insert(0, str(LIMITUP_DIR))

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


def test_enrich_related_boards():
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


