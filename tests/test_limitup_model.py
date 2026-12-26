"""每日收盘后更新的轻量垂直模型单元测试（不依赖外网）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMITUP_DIR = ROOT / "scripts" / "limitup"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


model_mod = _load("limitup_model_under_test", LIMITUP_DIR / "model.py")


def _report():
    return {
        "meta": {"trade_date": "2026-12-25"},
        "stocks": [
            {"code": "002212", "name": "天融信", "boards": 4, "high_days": "8天4板",
             "limit_up_type": "T字板", "first_limit_up_time": "09:30:15", "open_times": 0,
             "seal_amount": 265188080.0, "seal_to_cap_pct": 2.68, "turnover_rate": 9.48,
             "reasons": ["AI安全", "网络安全"], "reason": "AI安全+网络安全"},
            {"code": "603232", "name": "格尔软件", "boards": 1, "high_days": "首板",
             "limit_up_type": "换手板", "first_limit_up_time": "14:30:12", "open_times": 0,
             "seal_amount": 106262677.0, "seal_to_cap_pct": 1.87, "turnover_rate": 30.74,
             "reasons": ["AI安全", "网络安全"], "reason": "AI安全+网络安全"},
        ],
        "themes": [{"keyword": "AI安全", "count": 2}, {"keyword": "网络安全", "count": 2}],
    }


def _related():
    return {
        "boards": [{"name": "数据安全", "score": 14}],
        "stock_primary_boards": {
            "002212": {"board": "数据安全", "score": 14, "via": "涨停原因"},
            "603232": {"board": "数据安全", "score": 14, "via": "涨停原因"},
        },
        "candidates": [
            {"code": "688499", "name": "利元亨", "change_pct": 7.33, "turnover_pct": 9.72,
             "float_market_cap_100m": 66.73, "pe": 92.97, "pb": 2.53, "net_profit_yoy_pct": 54.0,
             "board_score_sum": 21, "board_limitup_count": 7,
             "boards": [{"name": "数据安全", "score": 14}, {"name": "电池", "score": 7}]},
        ],
    }


def test_first_limit_minutes():
    assert model_mod._first_limit_minutes("09:30:15") == 0.25
    assert model_mod._first_limit_minutes("14:30:12") > 299 and model_mod._first_limit_minutes("14:30:12") < 301
    assert model_mod._first_limit_minutes("") is None


def test_update_samples_labels_previous_day_and_keeps_today_unlabeled():
    history = {
        "days": {
            "2026-12-24": {
                "stocks": [
                    {"code": "002212", "name": "天融信", "high_days": "4天4板", "reason": "AI安全+网络安全"},
                    {"code": "000001", "name": "未晋级", "high_days": "首板", "reason": "其他题材"},
                ]
            }
        }
    }
    samples = model_mod.update_samples(None, "2026-12-25", _report(), _related(), history)
    days = samples["days"]
    assert set(days) == {"2026-12-24", "2026-12-25"}
    prev = days["2026-12-24"]
    assert prev["evaluated_on"] == "2026-12-25"
    assert prev["source"] == "bootstrap_limitup_history"
    by_code = {r["code"]: r for r in prev["limitup"]}
    # 002212 在 12-25 的名单里 → 晋级；000001 不在 → 未晋级
    assert by_code["002212"]["promoted_next"] is True
    assert by_code["000001"]["promoted_next"] is False
    today = days["2026-12-25"]
    assert today["evaluated_on"] if "evaluated_on" in today else True
    assert len(today["limitup"]) == 2 and len(today["candidates"]) == 1
    assert "promoted_next" in today["limitup"][0] and today["limitup"][0]["promoted_next"] is None
    feat = today["limitup"][0]["features"]
    assert feat["boards"] == 4
    assert feat["is_t"] == 1.0
    assert feat["theme_heat"] == 2.0
    assert feat["primary_board_score"] == 14.0
    cand_feat = today["candidates"][0]["features"]
    assert cand_feat["board_score_sum"] == 21.0
    assert cand_feat["n_boards"] == 2.0

    # 幂等：同一天重复更新不会重复标注/破坏结果
    samples2 = model_mod.update_samples(samples, "2026-12-25", _report(), _related(), history)
    assert samples2["days"]["2026-12-24"]["evaluated_on"] == "2026-12-25"
    assert len(samples2["days"]["2026-12-25"]["candidates"]) == 1


def test_train_models_insufficient_and_ok_and_theme_stats():
    rd = _related()
    rep = _report()
    # 构造 3 个交易日的带标签样本：连板高、封单占比高、早封板的更容易晋级
    days = {}
    for i, d in enumerate(["2026-12-18", "2026-12-21", "2026-12-22"]):
        rows = []
        for j in range(10):
            promoted = j < 3
            rows.append(
                {
                    "code": f"{j:06d}", "name": f"股{j}",
                    "reasons": ["AI安全"] if j % 2 == 0 else ["其他"],
                    "features": {
                        "boards": 3.0 if promoted else 1.0,
                        "seal_to_cap_pct": 8.0 if promoted else 1.0,
                        "seal_amount_yi": 3.0 if promoted else 0.5,
                        "first_limit_minutes": 0.0 if promoted else 240.0,
                        "open_times": 0.0 if promoted else 2.0,
                        "turnover_rate": 5.0 if promoted else 20.0,
                        "is_yizi": 1.0 if promoted else 0.0,
                        "is_t": 1.0 if promoted else 0.0,
                        "reason_count": 2.0,
                        "theme_heat": 5.0 if j % 2 == 0 else 1.0,
                        "primary_board_score": 14.0 if promoted else 5.0,
                    },
                    "promoted_next": promoted,
                }
            )
        days[d] = {"limitup": rows, "candidates": [], "evaluated_on": "next"}
    days["2026-12-23"] = {"limitup": [{"code": "999999", "name": "新股", "reasons": ["其他"], "features": {}, "promoted_next": None}], "candidates": []}
    samples = {"days": days}
    report = model_mod.train_models(samples, "2026-12-23")
    pm = report["promotion_model"]
    assert pm["status"] == "ok"
    assert pm["metrics"]["labeled_samples"] == 30
    assert pm["metrics"]["positives"] == 9
    assert "validation" in pm["metrics"]
    assert report["scores"]["limitup"]["999999"] is not None
    # 观察池模型：没有已标注候选样本 → 样本不足
    wm = report["watchlist_model"]
    assert wm["status"] == "insufficient_samples"
    assert report["scores"]["candidates"] == {}
    themes = {t["keyword"]: t for t in report["theme_promotion"]}
    assert themes["AI安全"]["total"] == 15
    assert themes["AI安全"]["promoted"] == 6


def test_watchlist_model_trains_when_enough_labeled_candidates():
    days = {}
    for d in ["2026-12-18", "2026-12-21"]:
        rows = []
        for j in range(12):
            hit = j < 2
            rows.append(
                {
                    "code": f"{j:06d}", "name": f"候选{j}",
                    "features": {
                        "change_pct": 8.0 if hit else 2.0,
                        "turnover_pct": 12.0 if hit else 3.0,
                        "float_market_cap_100m": 50.0,
                        "pe": 20.0, "pb": 2.0, "net_profit_yoy_pct": 30.0 if hit else -10.0,
                        "board_score_sum": 25.0 if hit else 8.0,
                        "primary_board_score": 14.0 if hit else 5.0,
                        "primary_member_limitup_count": 6.0 if hit else 2.0,
                        "n_boards": 3.0 if hit else 1.0,
                    },
                    "next_limitup": hit,
                }
            )
        days[d] = {"limitup": [], "candidates": rows, "evaluated_on": "next"}
    days["2026-12-22"] = {"limitup": [], "candidates": [
        {"code": "111111", "name": "今日候选", "features": {
            "change_pct": 6.0, "turnover_pct": 10.0, "float_market_cap_100m": 60.0,
            "pe": 25.0, "pb": 2.5, "net_profit_yoy_pct": 20.0, "board_score_sum": 20.0,
            "primary_board_score": 14.0, "primary_member_limitup_count": 5.0, "n_boards": 2.0,
        }, "next_limitup": None}
    ]}
    report = model_mod.train_models({"days": days}, "2026-12-22")
    wm = report["watchlist_model"]
    assert wm["status"] == "ok"
    assert wm["metrics"]["labeled_samples"] == 24
    assert "111111" in report["scores"]["candidates"]
    assert 0.0 <= report["scores"]["candidates"]["111111"] <= 1.0


def test_append_sft_record_dedupes_same_trade_date(tmp_path):
    path = tmp_path / "limitup_sft.jsonl"
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "facts"}]
    model_mod.append_sft_record(path, "2026-12-25", msgs, '{"a": 1}', {"llm_status": "ok"})
    model_mod.append_sft_record(path, "2026-12-25", msgs, '{"a": 2}', {"llm_status": "ok"})
    model_mod.append_sft_record(path, "2026-12-26", msgs, '{"a": 3}', {"llm_status": "skipped"})
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [x["trade_date"] for x in lines] == ["2026-12-25", "2026-12-26"]
    assert json.loads(lines[0]["response"]) == {"a": 2}
