"""涨停池解析与涨停逻辑汇总单元测试（不依赖外网）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMITUP_DIR = ROOT / "scripts" / "limitup"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


limit_up = _load("limit_up_under_test", LIMITUP_DIR / "limit_up.py")


RAW_POOL = [
    {
        "code": "002212", "name": "天融信", "latest": 17.41, "change_rate": 9.98,
        "turnover_rate": 18.48, "currency_value": 9883212600.0,
        "order_amount": 265188080.0, "first_limit_up_time": "1798162215",
        "last_limit_up_time": "1798162215", "open_num": None,
        "limit_up_type": "T字板", "high_days": "8天4板",
        "reason_type": "AI安全+网络安全+智算云", "is_new": 0,
    },
    {
        "code": "002101", "name": "广东鸿图", "latest": 12.5, "change_rate": 10.01,
        "turnover_rate": 2.21, "currency_value": 7059182000.0,
        "order_amount": 219323270.0, "first_limit_up_time": "1798161900",
        "last_limit_up_time": "1798161900", "open_num": None,
        "limit_up_type": "一字板", "high_days": "4天4板",
        "reason_type": "机器人关节模组壳体+低空经济+创新基金", "is_new": 0,
    },
    {
        "code": "603232", "name": "格尔软件", "latest": 24.62, "change_rate": 10.0089,
        "turnover_rate": 30.7361, "currency_value": 5694605900.0,
        "order_amount": 106262677.0, "first_limit_up_time": "1798180212",
        "last_limit_up_time": "1798180212", "open_num": None,
        "limit_up_type": "换手板", "high_days": "首板",
        "reason_type": "抗量子密码+AI安全+网络安全", "is_new": 0,
    },
    {
        "code": "002439", "name": "启明星辰", "latest": 17.41, "change_rate": 9.981,
        "turnover_rate": 18.4829, "currency_value": 12684205800.0,
        "order_amount": 61000775.0, "first_limit_up_time": "1798163487",
        "last_limit_up_time": "1798177899", "open_num": 4,
        "limit_up_type": "换手板", "high_days": "首板",
        "reason_type": "AI安全+数据安全+前三季度扭亏", "is_new": 0,
    },
    {
        "code": "600579", "name": "中化装备", "latest": 7.29, "change_rate": 9.9548,
        "turnover_rate": 7.408, "currency_value": 3587975100.0,
        "order_amount": 80186355.0, "first_limit_up_time": "1798179224",
        "last_limit_up_time": "1798179224", "open_num": None,
        "limit_up_type": "换手板", "high_days": "2天2板",
        "reason_type": "机器人概念+熔盐储能+并购重组+央企", "is_new": 0,
    },
]


def test_parse_high_days():
    assert limit_up.parse_high_days("首板") == 1
    assert limit_up.parse_high_days("2天2板") == 2
    assert limit_up.parse_high_days("5天4板") == 4
    assert limit_up.parse_high_days("8天4板") == 4
    assert limit_up.parse_high_days("") == 0


def test_split_reasons_dedupes_and_ignores_missing():
    assert limit_up.split_reasons("抗量子密码+AI安全+网络安全") == ["抗量子密码", "AI安全", "网络安全"]
    assert limit_up.split_reasons("AI安全+AI安全+ ") == ["AI安全"]
    assert limit_up.split_reasons("--") == []
    assert limit_up.split_reasons(None) == []


def test_parse_pool_rows_maps_fields_and_times():
    trade_date, stocks = limit_up.parse_pool_rows(RAW_POOL)
    assert trade_date == "2026-12-25"
    assert len(stocks) == 5
    # 按板数倒序，同板数按封单额倒序
    assert [s["code"] for s in stocks] == ["002212", "002101", "600579", "603232", "002439"]
    top = stocks[0]
    assert top["name"] == "天融信"
    assert top["boards"] == 4
    assert top["first_limit_up_time"] == "09:30:15"
    assert top["open_times"] == 0
    assert top["reasons"] == ["AI安全", "网络安全", "智算云"]
    assert top["seal_amount"] == 265188080.0
    assert round(top["seal_to_cap_pct"], 2) == 2.68
    back = next(s for s in stocks if s["code"] == "002439")
    assert back["first_limit_up_time"] == "09:51:27"
    assert back["last_limit_up_time"] == "13:51:39"
    assert back["open_times"] == 4
    late = next(s for s in stocks if s["code"] == "603232")
    assert late["first_limit_up_time"] == "14:30:12"


def test_analyze_limit_up_builds_ladder_themes_and_summary():
    _, stocks = limit_up.parse_pool_rows(RAW_POOL)
    prev = {"trade_date": "2026-12-24", "total": 10}
    report = limit_up.analyze_limit_up(stocks, "2026-12-25", prev_summary=prev)
    stats = report["stats"]
    assert stats["total"] == 5
    assert stats["first_board"] == 2
    assert stats["multi_board"] == 3
    assert stats["max_board"] == 4
    assert stats["yizi_count"] == 1
    assert stats["early_seal_count"] == 3
    assert stats["reopened_count"] == 1
    assert stats["limit_up_type_counts"] == {"T字板": 1, "一字板": 1, "换手板": 3}

    # 连板梯队：4板 → 2板 → 首板
    ladder = {level["height"]: level for level in report["ladder"]}
    assert sorted(ladder, reverse=True) == [4, 2, 1]
    assert ladder[4]["label"] == "4板" and ladder[4]["count"] == 2
    assert [s["name"] for s in ladder[4]["stocks"]] == ["天融信", "广东鸿图"]
    assert ladder[1]["label"] == "首板" and ladder[1]["count"] == 2

    # 题材统计：AI安全出现 3 次；网络安全出现 2 次
    themes = {t["keyword"]: t for t in report["themes"]}
    assert themes["AI安全"]["count"] == 3
    assert [t["keyword"] for t in report["themes"][:2]] == ["AI安全", "网络安全"]
    assert themes["网络安全"]["count"] == 2
    assert all(t["count"] == 1 for t in report["themes"][2:])

    # 封板强度
    assert report["top_seal_amount"][0]["name"] == "天融信"
    assert report["top_seal_ratio"][0]["name"] == "广东鸿图"

    # 对比与摘要
    assert stats["comparison"] == {"prev_trade_date": "2026-12-24", "prev_total": 10, "delta": -5}
    joined = "\n".join(report["summary"])
    assert "共 5 只个股涨停" in joined
    assert "最高 4 板" in joined
    assert "AI安全（3只）" in joined
    assert "减少 5 只" in joined
    assert "不含预测" in joined


def test_history_previous_day_and_pruning():
    history = {"meta": {}, "days": {}}
    _, stocks = limit_up.parse_pool_rows(RAW_POOL)
    report = limit_up.analyze_limit_up(stocks, "2026-12-25")
    limit_up.update_history(history, report)
    assert "2026-12-25" in history["days"]
    assert history["days"]["2026-12-25"]["total"] == 5
    assert history["days"]["2026-12-25"]["stocks"][0]["name"] == "天融信"
    assert limit_up.previous_day_summary(history, "2026-12-25") is None
    assert limit_up.previous_day_summary(history, "2026-12-26")["trade_date"] == "2026-12-25"
    # 保留天数上限
    for i in range(limit_up.HISTORY_KEEP_DAYS + 5):
        history["days"][f"2025-01-{i:03d}"] = {"trade_date": f"2025-01-{i:03d}", "total": 0}
    limit_up.update_history(history, report)
    assert len(history["days"]) == limit_up.HISTORY_KEEP_DAYS
    assert "2026-12-25" in history["days"]


def test_build_markdown_lists_every_stock_and_theme():
    _, stocks = limit_up.parse_pool_rows(RAW_POOL)
    report = limit_up.analyze_limit_up(stocks, "2026-12-25")
    md = limit_up.build_markdown(report)
    assert "# 2026-12-25 涨停复盘" in md
    for stock in stocks:
        assert stock["code"] in md and stock["name"] in md
    assert "| AI安全 | 3 |" in md
    assert "## 连板梯队" in md


def test_empty_pool_analysis_is_safe():
    report = limit_up.analyze_limit_up([], "2026-12-25")
    assert report["stats"]["total"] == 0
    assert report["stocks"] == []
    assert report["ladder"] == []
    assert "无涨停个股" in report["summary"][0]


def test_upsert_full_history_merges_today_and_trims():
    report = limit_up.analyze_limit_up(limit_up.parse_pool_rows(RAW_POOL)[1], "2026-12-28")
    history = {
        "meta": {"source": "回填", "end_date": "20261225"},
        "days": {
            "2026-12-24": {"trade_date": "2026-12-24", "stocks": []},
            "2026-12-25": {"trade_date": "2026-12-25", "stocks": []},
        },
    }
    merged = limit_up.upsert_full_history(history, report, keep_days=2)
    assert sorted(merged["days"]) == ["2026-12-25", "2026-12-28"]
    day = merged["days"]["2026-12-28"]
    assert {s["name"] for s in day["stocks"]} == {"天融信", "广东鸿图", "格尔软件", "启明星辰", "中化装备"}
    zhong = next(s for s in day["stocks"] if s["name"] == "中化装备")
    assert zhong["boards"] == 2 and "熔盐储能" in zhong["reasons"]
    assert merged["meta"]["end_date"] == "20261228"
    assert merged["meta"]["collected_days"] == 2
    # 原历史对象不被就地改写
    assert "2026-12-28" not in history["days"]
