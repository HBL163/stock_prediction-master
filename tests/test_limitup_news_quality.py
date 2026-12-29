"""新闻收集质量优化与模型验证增强的单元测试（不依赖外网）。

覆盖：来源分层权重、相关度打分国家感知、事件聚类去重、部委官网列表解析、
覆盖率自检、多周期标签填充、AUC 与 walk-forward 滚动验证。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMITUP_DIR = ROOT / "scripts" / "limitup"
sys.path.insert(0, str(LIMITUP_DIR))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


gn = _load("global_news_quality_under_test", LIMITUP_DIR / "global_news.py")
model_mod = _load("limitup_model_quality_under_test", LIMITUP_DIR / "model.py")


def _item(title, source="同花顺新闻", category=None, time="2026-12-29 02:00"):
    item = {"title": title, "summary": "", "source": source, "publisher": source, "time": time, "url": ""}
    if category:
        item["category"] = category
    return item


# ---------- 来源分层权重 ----------

def test_source_weight_tiers():
    assert gn.source_weight(_item("x", source="新华社")) == 3.0
    assert gn.source_weight(_item("x", source="Reuters")) == 3.0
    assert gn.source_weight(_item("x", source="财联社")) == 2.5
    assert gn.source_weight(_item("x", source="CNBC Top News")) == 2.0
    assert gn.source_weight(_item("x", source="Facebook")) == 0.2
    assert gn.source_weight(_item("x", source="BigGo Finance")) == 0.2
    assert gn.source_weight(_item("x", source="某不知名小站")) == 1.0
    assert gn.is_low_quality_source(_item("x", source="Facebook"))
    assert not gn.is_low_quality_source(_item("x", source="财联社"))


# ---------- 相关度打分：国家感知 ----------

def test_foreign_routine_news_downweighted():
    # 历史问题案例：巴西财政部债务曾靠关键词堆叠拿到最高分排第一
    brazil = _item("巴西财政部预计2026年公共债务总额将占GDP的83.8%")
    france = _item("法国财政部遭到黑客攻击", source="环球市场播报")
    us_auction = _item("美国财政部拍卖700亿美元五年期国债，得标利率4.888%")
    china_policy = _item("证监会：优化中央汇金类平准基金功能，支持资本市场稳定运行", source="新华社")
    for foreign in (brazil, france, us_auction):
        assert gn.is_foreign_routine_news(foreign)
    assert not gn.is_foreign_routine_news(china_policy)
    china_score, _ = gn.score_stock_relevance(china_policy)
    for foreign in (brazil, france, us_auction):
        score, _ = gn.score_stock_relevance(foreign)
        assert score < china_score
        assert score < 0  # 降权后为负，不应进入 Top 相关新闻


def test_foreign_news_about_china_keeps_weight():
    # 美国对华政策不是“外国常规新闻”，必须保留
    tariff = _item("美国宣布对中国芯片加征关税，扩大出口管制清单", source="Reuters")
    assert not gn.is_foreign_routine_news(tariff)
    score, _ = gn.score_stock_relevance(tariff)
    assert score > 0


def test_china_dept_industry_bonus_and_low_quality_penalty():
    dept_industry = _item("工信部：做好光伏、锂电池产能调控，整治无序竞争", source="新华网")
    assert gn.has_china_dept_industry(dept_industry)
    good_score, _ = gn.score_stock_relevance(dept_industry)
    same_title_fb = _item("工信部：做好光伏、锂电池产能调控，整治无序竞争", source="Facebook")
    fb_score, _ = gn.score_stock_relevance(same_title_fb)
    assert good_score > fb_score + 5


def test_classify_foreign_finance_ministry_not_gov():
    assert gn.classify_item(_item("巴西财政部预计公共债务占GDP比重上升")) != gn.CATEGORY_GOV
    assert gn.classify_item(_item("财政部发布专项债发行通知")) == gn.CATEGORY_GOV


# ---------- 事件聚类去重 ----------

def test_cluster_items_keeps_highest_weight_source():
    items = [
        _item("美国芯片出口管制法案将生效，中方警告反制", source="BigGo Finance"),
        _item("美国芯片出口管制法案将生效，中方警告将反制", source="Reuters"),
        _item("工信部部署光伏锂电池产能调控", source="新华社"),
    ]
    for it in items:
        it["relevance_score"] = gn.score_stock_relevance(it)[0]
    clustered = gn.cluster_items(items)
    assert len(clustered) == 2
    chip = next(c for c in clustered if "芯片" in c["title"])
    assert chip["source"] == "Reuters"  # 高权重来源作代表
    assert chip["cluster_size"] == 2
    assert chip["related_sources"][0]["source"] == "BigGo Finance"


def test_title_similarity():
    assert gn.title_similarity("证监会发布资本市场改革意见", "证监会发布资本市场改革意见") == 1.0
    assert gn.title_similarity("证监会发布资本市场改革意见", "巴西财政部债务上升") < 0.2


# ---------- 部委官网一手源解析 ----------

GOV_HTML = """
<html><body>
<nav><a href="/">首页</a><a href="/about">联系我们</a></nav>
<ul>
  <li><a href="/csrc/c100028/c123456/content.shtml" title="证监会召开资本市场改革发展座谈会">证监会召开资本市场改革发展座谈会</a><span>2026-12-28</span></li>
  <li><span>2026年12月27日</span><a href="https://www.csrc.gov.cn/csrc/c100028/c123457/content.shtml">关于优化中央汇金类平准基金功能的通知</a></li>
  <li><a href="javascript:void(0)">点击查看更多新闻资讯内容</a></li>
</ul>
</body></html>
"""


def test_parse_gov_list_html():
    rows = gn.parse_gov_list_html(
        GOV_HTML, source_name="证监会官网", dept="证监会/资本市场",
        base_url="https://www.csrc.gov.cn/csrc/c100028/common_list.shtml",
    )
    assert len(rows) == 2
    assert rows[0]["title"] == "证监会召开资本市场改革发展座谈会"
    assert rows[0]["url"] == "https://www.csrc.gov.cn/csrc/c100028/c123456/content.shtml"
    assert rows[0]["time"] == "2026-12-28"
    assert rows[0]["category"] == gn.CATEGORY_GOV
    assert rows[0]["source_weight"] == 3.0
    assert rows[1]["time"] == "2026-12-27"


def test_fetch_gov_dept_news_degrades_gracefully():
    class BoomSession:
        def get(self, *args, **kwargs):
            raise ConnectionError("unreachable")

    items, errors = gn.fetch_gov_dept_news(1.0, session=BoomSession(), sources=gn.GOV_DEPT_SOURCES[:2])
    assert items == []
    assert len(errors) == 2 and all("请求失败" in e for e in errors)


# ---------- 覆盖率自检 ----------

def test_coverage_warnings():
    macro = {"china_policy": [_item("一条")], "china": [_item("a")] * 5, "us_tech": [],
             "us_economy": [_item("a")] * 3, "us_politics": [_item("a")] * 3, "intl_media": [_item("a")] * 3}
    warnings = gn.coverage_warnings(macro)
    assert any("china_policy" in w and "仅 1 条" in w for w in warnings)
    assert any("us_tech" in w for w in warnings)
    assert not any("us_economy" in w for w in warnings)


# ---------- 模型：多周期标签 ----------

def _report(price=10.0):
    return {
        "stocks": [
            {"code": "002212", "name": "天融信", "boards": 4, "limit_up_type": "T字板",
             "first_limit_up_time": "09:30:15", "open_times": 0, "seal_amount": 2.6e8,
             "seal_to_cap_pct": 2.68, "turnover_rate": 9.48, "price": price,
             "float_market_cap": 9.88e9, "reasons": ["AI安全"], "reason": "AI安全"},
            {"code": "603232", "name": "格尔软件", "boards": 1, "limit_up_type": "换手板",
             "first_limit_up_time": "14:30:12", "open_times": 1, "seal_amount": 1.0e8,
             "seal_to_cap_pct": 1.87, "turnover_rate": 30.74, "price": 20.0,
             "float_market_cap": 5.69e9, "reasons": ["AI安全"], "reason": "AI安全"},
        ],
        "themes": [{"keyword": "AI安全", "count": 2}],
    }


def test_new_market_features():
    related = {"boards": [{"name": "数据安全", "score": 14, "member_limitup_count": 7}],
               "stock_primary_boards": {"002212": {"board": "数据安全", "score": 14}},
               "candidates": []}
    samples = model_mod.update_samples(None, "2026-12-25", _report(), related, None)
    feat = samples["days"]["2026-12-25"]["limitup"][0]["features"]
    assert feat["float_market_cap_100m"] == 98.8
    assert feat["board_member_limitup_count"] == 7.0
    assert feat["market_limitup_total"] == 2.0
    assert feat["market_max_board"] == 4.0
    assert feat["market_first_board_ratio"] == 0.5


def test_multi_horizon_labels_filled_from_price_history():
    price_history = {
        "002212": {
            "2026-12-25": {"open": 9.5, "close": 10.0},
            "2026-12-28": {"open": 10.5, "close": 11.0},
            "2026-12-29": {"open": 11.0, "close": 10.8},
            "2026-12-30": {"open": 10.8, "close": 12.0},
            "2026-12-31": {"open": 12.0, "close": 11.5},
            "2027-01-04": {"open": 11.5, "close": 9.0},
        }
    }
    samples = model_mod.update_samples(None, "2026-12-25", _report(), {"candidates": []}, None,
                                       price_history=price_history)
    row = samples["days"]["2026-12-25"]["limitup"][0]
    labels = row["labels"]
    assert labels["next_open_premium_pct"] == 5.0
    assert labels["next_close_return_pct"] == 10.0
    assert labels["return_3d_pct"] == 20.0
    assert labels["return_5d_pct"] == -10.0
    assert labels["next_big_drop"] is False
    # 没有价格数据的股票标签保持空，不报错
    other = samples["days"]["2026-12-25"]["limitup"][1]
    assert all(v is None for v in other["labels"].values())


def test_big_drop_label():
    price_history = {"002212": {"2026-12-28": {"open": 9.8, "close": 9.0}}}
    samples = model_mod.update_samples(None, "2026-12-25", _report(), {"candidates": []}, None,
                                       price_history=price_history)
    labels = samples["days"]["2026-12-25"]["limitup"][0]["labels"]
    assert labels["next_close_return_pct"] == -10.0
    assert labels["next_big_drop"] is True
    assert labels["return_3d_pct"] is None


# ---------- 模型：AUC 与 walk-forward ----------

def test_auc_score():
    assert model_mod.auc_score([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert model_mod.auc_score([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert model_mod.auc_score([0.5, 0.5], [1, 0]) == 0.5
    assert model_mod.auc_score([0.5], [1]) is None


def _labeled_days(n_days=6, per_day=10):
    labeled = []
    for di in range(n_days):
        date = f"2026-12-{18 + di:02d}"
        for j in range(per_day):
            promoted = j < 3
            labeled.append((date, {
                "code": f"{j:06d}",
                "features": {f: (5.0 if promoted else 1.0) for f in model_mod.LIMITUP_FEATURES},
                "promoted_next": promoted,
                "labels": {"next_close_return_pct": 8.0 if promoted else -3.0},
            }))
    return labeled


def test_walk_forward_validation():
    wf = model_mod.walk_forward_validation(_labeled_days(), model_mod.LIMITUP_FEATURES, "promoted_next")
    assert wf is not None
    assert wf["method"] == "walk_forward_expanding"
    # 前2天凑满20个训练样本，之后4天为验证日
    assert len(wf["folds"]) == 4
    assert all(f["train_samples"] >= 20 for f in wf["folds"])
    assert wf["auc"] == 1.0  # 特征完全可分
    assert wf["accuracy_pct"] == 100.0
    assert wf["baseline_accuracy_pct"] == 70.0  # 全猜不晋级
    assert wf["top20"]["promotion_rate_pct"] == 100.0
    assert wf["bottom20"]["promotion_rate_pct"] == 0.0
    assert wf["top20"]["avg_next_close_return_pct"] == 8.0
    assert wf["bottom20"]["avg_next_close_return_pct"] == -3.0


def test_walk_forward_insufficient_dates():
    assert model_mod.walk_forward_validation(_labeled_days(n_days=1), model_mod.LIMITUP_FEATURES, "promoted_next") is None
