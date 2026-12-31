"""追涨停模型（chase_model）纯逻辑单元测试（不依赖外网）。"""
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


chase = _load("chase_model_under_test", LIMITUP_DIR / "chase_model.py")


def test_net_return_includes_costs():
    # 无涨跌时净收益为负（佣金+印花税+滑点）
    flat = chase.net_return_pct(10.0, 10.0)
    assert flat < 0
    # 涨10%时净收益略低于10%，成本约0.5个百分点
    up = chase.net_return_pct(10.0, 11.0)
    assert 9.3 < up < 9.7
    assert chase.net_return_pct(0, 10.0) == 0.0


def test_one_word_limit_detection():
    assert chase.is_one_word_limit_up({"open": 11.0, "low": 11.0}, 10.0)
    assert not chase.is_one_word_limit_up({"open": 11.0, "low": 10.5}, 10.0)  # 开板过，能买
    assert not chase.is_one_word_limit_up({"open": 10.5, "low": 10.5}, 10.0)
    assert chase.is_one_word_limit_down({"open": 9.0, "high": 9.0}, 10.0)
    assert not chase.is_one_word_limit_down({"open": 9.0, "high": 9.5}, 10.0)
    assert chase.limit_pct_for_code("688981") == 19.8
    assert chase.limit_pct_for_code("002212") == 9.8


def _pool_and_prices():
    stock = {
        "code": "002212", "name": "天融信", "boards": 2, "limit_up_type": "换手板",
        "first_limit_up_time": "09:35:00", "last_limit_up_time": "10:00:00",
        "open_times": 1, "turnover_rate": 10.0, "float_market_cap": 1.0e10,
        "seal_amount": 2.0e8, "seal_to_cap_pct": 2.0,
        "reasons": ["网络安全"], "reason": "网络安全",
    }
    pool = {
        "2026-12-24": {"stocks": [dict(stock, boards=1)]},
        "2026-12-25": {"stocks": [stock]},
        "2026-12-28": {"stocks": []},
    }
    prices = {"002212": {
        "2026-12-23": {"open": 9.0, "close": 9.09, "high": 9.2, "low": 8.9, "volume": 1000},
        "2026-12-24": {"open": 9.5, "close": 10.0, "high": 10.0, "low": 9.4, "volume": 2000},
        "2026-12-25": {"open": 10.2, "close": 11.0, "high": 11.0, "low": 10.1, "volume": 3000},
        "2026-12-28": {"open": 11.5, "close": 11.8, "high": 12.0, "low": 11.2, "volume": 2500},
        "2026-12-29": {"open": 12.1, "close": 12.0, "high": 12.3, "low": 11.9, "volume": 2000},
    }}
    return pool, prices


def test_build_samples_features_and_returns():
    pool, prices = _pool_and_prices()
    samples = chase.build_samples(pool, prices)
    ok = [s for s in samples if s["status"] == "ok"]
    assert len(ok) == 2
    s = next(x for x in ok if x["date"] == "2026-12-25")
    # T+1 开盘 11.5 买、T+2 开盘 12.1 卖，净收益为正但低于毛收益
    gross = (12.1 / 11.5 - 1) * 100
    assert 0 < s["return_open_t2_pct"] < gross
    feat = s["features"]
    assert feat["boards"] == 2
    assert feat["t1_open_premium_pct"] == round((11.5 / 11.0 - 1) * 100, 4)
    # 股性：12-24 涨停过一次且次日晋级（12-25 仍在池中）
    assert feat["hist_limitup_count_20d"] == 1.0
    # 历史晋级率已移除：不进特征
    assert "hist_promotion_rate" not in feat
    assert "hist_promotion_rate" not in chase.FULL_FEATURES
    # 微观：封单/成交额近似 = 2e8 / (1e10*10%) = 20%
    assert feat["seal_to_amount_pct"] == 20.0
    assert feat["reseal_minutes"] == 25.0
    # 预留特征无数据时为 None
    assert feat["lhb_net_buy_ratio"] is None
    assert feat["auction_volume_ratio"] is None


def test_unbuyable_one_word_excluded():
    pool, prices = _pool_and_prices()
    # T+1（12-28）一字涨停：开盘=最低=涨停价
    prices["002212"]["2026-12-28"] = {"open": 12.1, "close": 12.1, "high": 12.1, "low": 12.1, "volume": 100}
    samples = chase.build_samples(pool, prices)
    s = next(x for x in samples if x["date"] == "2026-12-25")
    assert s["status"] == "unbuyable_one_word"
    assert s["return_open_t2_pct"] is None
    variants = chase.run_variants(samples)
    assert variants["A_开盘全追_T2开盘卖"]["trades"] == 1  # 只剩 12-24 那条


def test_backtest_metrics():
    trades = [
        {"date": "2026-12-25", "sell_date": "2026-12-29", "return_pct": 10.0},
        {"date": "2026-12-25", "sell_date": "2026-12-29", "return_pct": -5.0},
        {"date": "2026-12-28", "sell_date": "2026-12-30", "return_pct": -2.0},
    ]
    m = chase.backtest_metrics(trades)
    assert m["trades"] == 3
    assert m["win_rate_pct"] == 33.33
    assert m["avg_net_return_pct"] == 1.0
    assert m["profit_loss_ratio"] == round(10.0 / 3.5, 4)
    assert m["max_drawdown_pct"] < 0


def test_catalyst_and_emotion_stage():
    assert chase.catalyst_type(["业绩预增"]) == "业绩"
    assert chase.catalyst_type(["中标订单"]) == "订单"
    assert chase.catalyst_type(["国企改革"]) == "政策"
    assert chase.catalyst_type(["网络安全"]) == "题材"
    assert chase.emotion_stage(100, 0.3, 6)[0] == "高潮"
    assert chase.emotion_stage(20, 0.1, 2)[0] == "冰点"



def test_ledger_backfill_and_drift():
    ledger = []
    prediction = {"trade_date": "2026-12-25", "model_version": "chase-v1",
                  "predictions": [{"code": "002212", "name": "天融信", "theme": "网络安全", "score": 70.0}]}
    chase.append_predictions_to_ledger(ledger, prediction)
    chase.append_predictions_to_ledger(ledger, prediction)  # 幂等
    assert len(ledger) == 1 and ledger[0]["actual_win"] is None
    samples = [{"date": "2026-12-25", "code": "002212", "status": "ok", "return_open_t2_pct": 5.0}]
    assert chase.backfill_ledger(ledger, samples) == 1
    assert ledger[0]["actual_win"] is True
    assert chase.drift_monitor(ledger)["status"] == "insufficient_data"


def test_recursive_features_no_future_leak():
    ledger = [
        {"date": "2026-12-24", "code": "002212", "theme": "网络安全", "score": 70, "actual_win": True},
        {"date": "2026-12-29", "code": "002212", "theme": "网络安全", "score": 70, "actual_win": False},
    ]
    samples = [{"date": "2026-12-25", "code": "002212", "theme": "网络安全", "features": {}}]
    chase.add_recursive_features(samples, ledger)
    # 只能看到 12-24 的已实现结果（胜），看不到 12-29 的未来结果
    assert samples[0]["features"]["stock_model_win_rate"] == 1.0
    assert samples[0]["features"]["model_recent_win_rate"] == 1.0


def test_shrinkage_and_first_board_filter():
    # 收缩：样本越多越接近真实比率
    assert chase._shrunk_rate(5, 12) == round(7 / 22, 4)
    assert chase._shrunk_rate(50, 100) > chase._shrunk_rate(5, 10) - 0.1
    assert chase._shrunk_rate(0, 0) is None
    # 首板过滤：boards==1 才算首板
    assert chase._is_first_board({"features": {"boards": 1}})
    assert not chase._is_first_board({"features": {"boards": 2}})
    assert not chase._is_first_board({"features": {}})
    # 旧特征已移除出特征矩阵（用户2026-12-31：其他特征不要了）
    assert "is_tail_seal" not in chase.FULL_FEATURES
    assert "low_volume_board" not in chase.FULL_FEATURES
    assert chase.FULL_FEATURES == chase.WATCHPOOL_FEATURES


def test_governance_hard_exclusion():
    # 手动黑名单预置天普股份（借壳炒作/财务造假/立案处罚/实控人禁入）
    blacklist = chase.load_governance_blacklist()
    assert "605255" in blacklist
    reason = chase.governance_exclusion_reason(
        "605255", "天普股份", [], blacklist)
    assert reason and "手动黑名单" in reason
    # 永信至诚：实控人、董事长被监察机关留置（2026-12-29公告），硬排除
    assert "688244" in blacklist
    assert chase.governance_exclusion_reason(
        "688244", "永信至诚", [], blacklist)
    assert chase.governance_exclusion_reason(
        "000001", "某股份", ["实际控制人、董事长被有关监察机关留置"], {})
    # 自动关键词检测：立案/造假/处罚/禁入/审计非标命中即排除
    for text in ("公司被证监会立案调查", "财务造假虚增收入", "收到行政处罚决定书",
                 "实控人被市场禁入", "年报被出具无法表示意见"):
        assert chase.governance_exclusion_reason("000001", "某股份", [text], {}), text
    # 否定语境不误伤；正常题材不排除
    assert chase.governance_exclusion_reason(
        "000001", "某股份", ["公司不存在财务造假情形"], {}) is None
    assert chase.governance_exclusion_reason(
        "002212", "天融信", ["后量子密码+网络安全"], {}) is None
    # ST 名称硬排除
    assert chase.governance_exclusion_reason("000002", "*ST某股", [], {})
    # 汇总口径：黑名单 + 池内关键词，训练/预测共用
    pool = {"2026-12-29": {"stocks": [
        {"code": "605255", "name": "天普股份", "boards": 1, "reasons": ["AI芯片"]},
        {"code": "000003", "name": "某股份", "boards": 1,
         "reasons": ["立案调查"], "reason": "立案调查"},
        {"code": "002212", "name": "天融信", "boards": 1, "reasons": ["网络安全"]},
    ]}}
    excluded = chase.governance_exclusions(pool, blacklist=blacklist, news_texts={})
    assert "605255" in excluded and "000003" in excluded
    assert "002212" not in excluded


def test_divergence_features():
    pool, prices = _pool_and_prices()
    samples = chase.build_samples(pool, prices)
    feat = samples[0]["features"]
    for name in chase.DIVERGENCE_FEATURES:
        assert name not in chase.FULL_FEATURES and name in feat  # 仅展示计算
    # 无封单峰值数据时衰减特征中性填充（None），不编造
    assert feat["seal_decay_ratio"] is None
    # 有峰值字段时自动生效：峰值4亿、收盘2亿 -> 衰减50%
    pool2, prices2 = _pool_and_prices()
    for day in pool2.values():
        for s in day["stocks"]:
            s["seal_peak_amount"] = 4.0e8
    feat2 = chase.build_samples(pool2, prices2)[0]["features"]
    assert feat2["seal_decay_ratio"] == 0.5
    # 分歧×位置交互可计算（换手10% × 位置分位）
    if feat["pos_in_60d_range_pct"] is not None:
        assert feat["turnover_x_pos60"] == round(
            feat["turnover_rate"] * feat["pos_in_60d_range_pct"] / 100, 4)


def test_llm_history_used_in_predict():
    # Muse 历史文件当日分析必须进入打分（旧逻辑只认外部 LLM，恒为 0）
    pool, prices = _pool_and_prices()
    for day in pool.values():
        for s in day["stocks"]:
            s["boards"] = 1
    pool["2026-12-29"] = {"stocks": [dict(pool["2026-12-25"]["stocks"][0])]}
    llm_history = {"2026-12-29": {"002212": {
        "catalyst_type": "题材", "evidence_level": 2, "business_relevance": 0.9,
        "is_rumor": False, "expectation_gap": 0.1, "persistence_score": 0.6,
        "authenticity_score": 0.8, "reason": "主业正宗", "source": "muse"}}}
    result = chase.predict_latest(pool, prices, llm_history=llm_history,
                                  governance_blacklist={})
    assert result["status"] == "ok", result
    assert result["llm_analyzed"] == 1
    assert result["llm_from_history"] == 1
    assert result["llm_from_external"] == 0
    pred = result["predictions"][0]
    assert pred["llm_bonus"] == 0.0  # 纯模型：催化进三特征，不做榜外人工加分
    assert pred["catalyst_authenticity"] == 0.8
    assert pred["score"] == pred["model_score"]
    assert pred["llm_catalyst"]["authenticity_score"] == 0.8
    # 不回写历史结果，避免覆盖 Muse 当日文件
    assert result["llm_history_update"] == {}


def test_model_selection_fallback_and_normalize():
    # 样本日期不足 60 天时选型降级逻辑回归，不报错
    train = [{"date": "2026-12-29", "code": "002212", "status": "ok",
              "return_open_t2_pct": 1.0, "features": {}}]
    selection = chase.select_prediction_model(train, chase.FULL_FEATURES)
    assert selection["chosen"] == "logistic"
    # 历史条目缺 authenticity 时按公式补算；垃圾条目返回 None
    item = chase._normalize_llm_item(
        {"evidence_level": 3, "business_relevance": 1.0,
         "persistence_score": 1.0, "is_rumor": False, "source": "muse"})
    assert item["authenticity_score"] == 1.0 and item["source"] == "muse"
    assert chase._normalize_llm_item({"foo": 1}) is None
    assert chase._normalize_llm_item(None) is None


def test_leader_is_core_stock_not_first_seal_and_lone_not_leader():
    # 龙头=板块核心标的，与是不是第一个涨停无关（用户2026-12-30定义）；
    # 题材只有1家=独苗，永不标龙头。
    from datetime import date, timedelta
    days = [(date(2026, 11, 1) + timedelta(days=i)).isoformat() for i in range(30)]
    pool_day = days[26]

    def prices_for(base):
        return {d: {"open": base, "close": base, "high": base, "low": base,
                    "volume": 1000} for d in days}

    def stock(code, name, theme, seal_time, cap, turnover):
        return {"code": code, "name": name, "boards": 1,
                "limit_up_type": "换手板", "first_limit_up_time": seal_time,
                "last_limit_up_time": seal_time, "open_times": 0,
                "turnover_rate": turnover, "float_market_cap": cap,
                "seal_amount": 1.0e8, "seal_to_cap_pct": 1.0,
                "reasons": [theme], "reason": theme}

    stocks = [
        # 小票垃圾股第一个封板（09:30），真实性低、市值小
        stock("000001", "小票跟风", "后量子密码", "09:30:00", 1.0e9, 5.0),
        # 核心标的尾盘才封板（14:00），真实性高、市值/成交占题材主导
        stock("000002", "核心标的", "后量子密码", "14:00:00", 5.0e10, 10.0),
        stock("000003", "中位跟风", "后量子密码", "10:00:00", 5.0e9, 5.0),
        # 独苗：题材只有1家
        stock("000004", "独苗股", "冷门题材", "09:31:00", 2.0e10, 8.0),
    ]
    pool = {pool_day: {"stocks": stocks}}
    prices = {s["code"]: prices_for(10.0) for s in stocks}
    llm = {pool_day: {
        "000001": {"evidence_level": 0, "business_relevance": 0.05,
                   "persistence_score": 0.1, "is_rumor": True,
                   "authenticity_score": 0.05, "expectation_gap": 0.0,
                   "catalyst_type": "题材", "reason": "蹭热点"},
        # 核心标的题材营收占比极低/真实性分低，仍应凭市值/成交/趋势居核心
        # （业绩权重压低：如吉大正元零PQC营收、电科网安亏损仍是核心）
        "000002": {"evidence_level": 2, "business_relevance": 0.05,
                   "persistence_score": 0.8, "is_rumor": False,
                   "authenticity_score": 0.25, "expectation_gap": 0.2,
                   "catalyst_type": "政策", "reason": "题材归属核心但营收占比低"},
    }}
    samples = chase.build_samples(pool, prices, llm_features=llm)
    feat = {s["code"]: s["features"] for s in samples if s.get("features")}
    # 首封小票不是龙头；晚封核心标的才是龙头
    assert feat["000001"]["is_theme_core"] == 0.0
    assert feat["000001"]["role_code"] != 2.0
    assert feat["000002"]["is_theme_core"] == 1.0
    assert feat["000002"]["role_code"] == 2.0
    assert feat["000002"]["core_score"] > feat["000001"]["core_score"]
    # 独苗不标龙头，role=-1 且 is_lone_theme=1
    assert feat["000004"]["role_code"] == -1.0
    assert feat["000004"]["is_lone_theme"] == 1.0
    assert feat["000004"]["is_theme_core"] == 0.0
    for name in ("core_score", "is_lone_theme", "is_theme_core",
                 "core_rank_in_theme"):
        assert name not in chase.FULL_FEATURES  # 旧特征仅展示
    assert "true_core_score" in chase.FULL_FEATURES
    # 预测层：独苗标"独苗"，纯模型不人工扣分
    pool2, prices2 = _pool_and_prices()
    for day in pool2.values():
        for s in day["stocks"]:
            s["boards"] = 1
    pool2["2026-12-29"] = {"stocks": [dict(pool2["2026-12-25"]["stocks"][0])]}
    result = chase.predict_latest(pool2, prices2, llm_history={},
                                  governance_blacklist={})
    assert result["status"] == "ok", result
    pred = result["predictions"][0]
    assert pred["role"] == "独苗"
    assert pred["lone_penalty"] == 0.0
    assert pred["score"] == pred["model_score"]


def test_theme_stage_and_diffusion_warning():
    # 阶段判定（用户2026-12-30：板块阶段很重要，扩散期概念股危险）
    assert chase.theme_stage(1, 0, 0, 1.0, 1, [1]) == ("独苗", -1.0)
    assert chase.theme_stage(4, 0, 1, 0.75, 4, [0, 4]) == ("启动", 0.0)
    assert chase.theme_stage(5, 3, 2, 0.6, 12, [2, 3, 5]) == ("发酵", 1.0)
    # 炒了3天、8家、后排首板占87.5% = 扩散（垃圾股都涨停了）
    assert chase.theme_stage(8, 6, 3, 0.875, 20, [2, 4, 6, 8]) == ("扩散", 2.0)
    # 家数从10家收缩到5家 = 退潮
    assert chase.theme_stage(5, 10, 5, 0.8, 40, [4, 8, 10, 5]) == ("退潮", 3.0)

    # 端到端：扩散期非核心概念股 diffusion_risk=1 并在预测中扣分+危险标注，
    # 核心标的不误伤
    from datetime import date, timedelta
    days = [(date(2026, 11, 1) + timedelta(days=i)).isoformat() for i in range(34)]

    def prices_for(base):
        return {d: {"open": base, "close": base, "high": base, "low": base,
                    "volume": 1000} for d in days}

    def stock(code, cap, turnover=8.0):
        return {"code": code, "name": f"股{code}", "boards": 1,
                "limit_up_type": "换手板", "first_limit_up_time": "10:00:00",
                "last_limit_up_time": "10:00:00", "open_times": 0,
                "turnover_rate": turnover, "float_market_cap": cap,
                "seal_amount": 1.0e8, "seal_to_cap_pct": 1.0,
                "reasons": ["热门题材"], "reason": "热门题材"}

    core = stock("000101", 8.0e10, 12.0)
    followers = [stock(f"00010{i}", 2.0e9) for i in range(2, 9)]  # 7只后排
    pool = {
        days[27]: {"stocks": [core, followers[0]]},
        days[28]: {"stocks": [core, followers[0], followers[1]]},
        days[29]: {"stocks": [core] + followers[:4]},
        days[30]: {"stocks": [core] + followers},  # 扩散日：8家、后排占87.5%
    }
    prices = {s["code"]: prices_for(10.0) for s in [core] + followers}
    samples = chase.build_samples(pool, prices)
    latest = {s["code"]: s["features"] for s in samples
              if s["date"] == days[30] and s.get("features")}
    assert latest["000101"]["theme_stage_code"] == 2.0
    assert latest["000101"]["is_theme_core"] == 1.0
    assert latest["000101"]["diffusion_risk"] == 0.0  # 核心不误伤
    assert latest["000102"]["diffusion_risk"] == 1.0
    for name in ("theme_stage_code", "is_diffusion_stage", "diffusion_risk"):
        assert name not in chase.FULL_FEATURES

    result = chase.predict_latest(pool, prices, llm_history={},
                                  governance_blacklist={})
    assert result["status"] == "ok", result
    by_code = {p["code"]: p for p in result["predictions"]}
    assert by_code["000102"]["theme_stage"] == "扩散"
    assert by_code["000102"]["warning"] == "扩散期概念股，注意危险"
    assert by_code["000102"]["diffusion_penalty"] == 0.0  # 纯模型，警告仅展示
    assert "注意危险" in by_code["000102"]["brief"]
    assert by_code["000101"]["warning"] == ""
    assert by_code["000101"]["diffusion_penalty"] == 0.0


def test_predict_latest_synthesizes_missing_today_bar_not_stale():
    # 2026-12-30事故回归：池子有当日涨停、价格源当日日线未更新时，
    # 必须用涨停池change_pct合成当日K线出当日榜，不得回退推旧榜。
    pool, prices = _pool_and_prices()
    for day in pool.values():
        for s in day["stocks"]:
            s["boards"] = 1
    latest_stock = dict(pool["2026-12-25"]["stocks"][0], boards=1,
                        change_pct=10.0)
    pool["2026-12-30"] = {"stocks": [latest_stock]}
    # prices 无 2026-12-30 日线（只有到12-29）
    result = chase.predict_latest(pool, prices, llm_history={},
                                  governance_blacklist={})
    assert result["status"] == "ok", result
    assert result["trade_date"] == "2026-12-30"
    assert result["pool_latest_date"] == "2026-12-30"
    assert result["stale"] is False
    assert result["predictions"]


def test_core_ignores_market_cap_and_fermentation_scope():
    # 用户2026-12-30：龙头/核心不看市值；发酵归属先行——板块发酵找
    # 核心/正宗标的，个股发酵个股本身即标的，强催化独苗不扣分。
    from datetime import date, timedelta
    days = [(date(2026, 11, 1) + timedelta(days=i)).isoformat() for i in range(30)]
    pool_day = days[26]

    def prices_for(base=10.0):
        return {d: {"open": base, "close": base, "high": base, "low": base,
                    "volume": 1000} for d in days}

    def stock(code, name, theme, cap, turnover):
        return {"code": code, "name": name, "boards": 1,
                "limit_up_type": "换手板", "first_limit_up_time": "10:00:00",
                "last_limit_up_time": "10:00:00", "open_times": 0,
                "turnover_rate": turnover, "float_market_cap": cap,
                "seal_amount": 1.0e8, "seal_to_cap_pct": 1.0,
                "reasons": [theme], "reason": theme}

    stocks = [
        # 大市值、低正宗度、成交地位低：不得因市值标龙头
        stock("000011", "大市值蹭热点", "后量子密码", 1.0e11, 0.1),
        # 小市值、高正宗度、成交地位高：可标龙头
        stock("000012", "小市值正宗核心", "后量子密码", 1.0e9, 20.0),
        stock("000013", "中位跟风", "后量子密码", 5.0e9, 1.0),
        # 个股发酵独苗：公司自身大订单、证据强
        stock("000014", "个股订单独苗", "某公司订单", 3.0e9, 8.0),
        # 无明确催化独苗
        stock("000015", "无催化独苗", "冷门题材", 3.0e9, 8.0),
    ]
    llm = {pool_day: {
        "000011": {"catalyst_type": "题材", "evidence_level": 0,
                   "business_relevance": 0.05, "persistence_score": 0.1,
                   "is_rumor": True, "authenticity_score": 0.05,
                   "expectation_gap": 0.0, "reason": "蹭热点"},
        "000012": {"catalyst_type": "政策", "evidence_level": 3,
                   "business_relevance": 0.9, "persistence_score": 0.9,
                   "is_rumor": False, "authenticity_score": 0.9,
                   "expectation_gap": 0.2, "reason": "板块正宗核心"},
        "000014": {"catalyst_type": "订单", "evidence_level": 3,
                   "business_relevance": 0.8, "persistence_score": 0.8,
                   "is_rumor": False, "authenticity_score": 0.85,
                   "expectation_gap": 0.3, "reason": "公司公告大额订单"},
        "000015": {"catalyst_type": "无明确催化", "evidence_level": 0,
                   "business_relevance": 0.1, "persistence_score": 0.1,
                   "is_rumor": False, "authenticity_score": 0.08,
                   "expectation_gap": 0.0, "reason": "已搜公告媒体无明确催化"},
    }}
    pool = {pool_day: {"stocks": stocks}}
    prices = {s["code"]: prices_for() for s in stocks}
    samples = chase.build_samples(pool, prices, llm_features=llm)
    rows = {s["code"]: s for s in samples if s.get("features")}
    # 不看市值：大市值低正宗度不是龙头，小市值高正宗度是龙头
    assert rows["000011"]["features"]["is_theme_core"] == 0.0
    assert rows["000012"]["features"]["is_theme_core"] == 1.0
    assert rows["000012"]["features"]["core_score"] > rows["000011"]["features"]["core_score"]
    # 发酵归属：3家梯队=板块发酵；强订单独苗=个股发酵且strong=1
    assert rows["000012"]["fermentation_scope"] == "板块发酵"
    assert rows["000014"]["fermentation_scope"] == "个股发酵"
    assert rows["000014"]["features"]["individual_catalyst_strong"] == 1.0
    assert rows["000014"]["features"]["is_individual_fermentation"] == 1.0
    assert rows["000015"]["features"]["individual_catalyst_strong"] == 0.0
    # 归属判定单元：政策驱动独苗仍是板块发酵（梯队未形成）
    scope = chase.fermentation_scope(1, {"catalyst_type": "政策",
        "evidence_level": 3, "business_relevance": 0.8,
        "persistence_score": 0.8, "is_rumor": False,
        "authenticity_score": 0.8, "reason": "板块政策"})
    assert scope["scope"] == "板块发酵"
    for name in ("is_sector_fermentation", "is_individual_fermentation",
                 "individual_catalyst_strong"):
        assert name not in chase.FULL_FEATURES
    # 预测层：强催化个股独苗不扣分并标注归属，无催化独苗仍扣3分
    pool2, prices2 = _pool_and_prices()
    for day in pool2.values():
        for s in day["stocks"]:
            s["boards"] = 1
    pool2["2026-12-29"] = {"stocks": [dict(pool2["2026-12-25"]["stocks"][0])]}
    strong = chase.predict_latest(pool2, prices2, governance_blacklist={},
        llm_history={"2026-12-29": {"002212": {
            "catalyst_type": "订单", "evidence_level": 3,
            "business_relevance": 0.8, "persistence_score": 0.8,
            "is_rumor": False, "authenticity_score": 0.85,
            "expectation_gap": 0.3, "reason": "公司公告大额订单"}}})
    pred = strong["predictions"][0]
    assert pred["fermentation_scope"] == "个股发酵"
    assert pred["lone_penalty"] == 0.0
    assert "观察池:" in pred["brief"]
    weak = chase.predict_latest(pool2, prices2, llm_history={},
                                 governance_blacklist={})
    assert weak["predictions"][0]["lone_penalty"] == 0.0


def test_seal_quality_core_and_open_board_penalty():
    # 用户2026-12-30指出重大问题：中国一重炸3次13:33才封被标龙头，
    # 中铝国际09:33直线涨停零开板大封单却标跟风。封板质量必须进模型。
    from datetime import date, timedelta
    days = [(date(2026, 11, 1) + timedelta(days=i)).isoformat() for i in range(30)]
    pool_day = days[26]
    def prices_for():
        return {d: {"open": 10.0, "close": 10.0, "high": 10.0, "low": 10.0,
                    "volume": 1000} for d in days}
    # 中铝国际型：09:33直线板、零开板、封单5亿、成交额仅0.4亿（锁筹）
    zhonglv = {"code": "601068", "name": "中铝国际型", "boards": 1,
               "limit_up_type": "换手板", "first_limit_up_time": "09:33:00",
               "last_limit_up_time": "09:33:00", "open_times": 0,
               "turnover_rate": 0.4, "float_market_cap": 1.0e10,
               "seal_amount": 5.0e8, "seal_to_cap_pct": 5.0,
               "reasons": ["中字头"], "reason": "中字头"}
    # 中国一重型：多次开板、13:33才封死、成交额5.23亿、封单小
    yizhong = {"code": "601106", "name": "中国一重型", "boards": 1,
               "limit_up_type": "换手板", "first_limit_up_time": "09:36:00",
               "last_limit_up_time": "13:33:00", "open_times": 3,
               "turnover_rate": 5.23, "float_market_cap": 1.0e10,
               "seal_amount": 1.0e7, "seal_to_cap_pct": 0.1,
               "reasons": ["中字头"], "reason": "中字头"}
    filler = {"code": "000717", "name": "跟风股", "boards": 1,
              "limit_up_type": "换手板", "first_limit_up_time": "09:36:00",
              "last_limit_up_time": "09:36:00", "open_times": 0,
              "turnover_rate": 2.0, "float_market_cap": 5.0e9,
              "seal_amount": 5.0e7, "seal_to_cap_pct": 1.0,
              "reasons": ["中字头"], "reason": "中字头"}
    stocks = [zhonglv, yizhong, filler]
    assert chase.seal_quality_score(zhonglv) > 0.9
    assert chase.seal_quality_score(yizhong) < 0.4
    pool = {pool_day: {"stocks": stocks}}
    prices = {s["code"]: prices_for() for s in stocks}
    llm = {pool_day: {c: {"evidence_level": 2, "business_relevance": 0.6,
                          "persistence_score": 0.6, "is_rumor": False,
                          "authenticity_score": 0.6, "expectation_gap": 0.0,
                          "catalyst_type": "政策", "reason": "央企稳市政策"}
                      for c in ("601068", "601106", "000717")}}
    samples = chase.build_samples(pool, prices, llm_features=llm)
    feat = {s["code"]: s["features"] for s in samples if s.get("features")}
    # 零开板直线板核心分高于多次开板晚封板，龙头不再给一重型
    assert feat["601068"]["core_score"] > feat["601106"]["core_score"]
    assert feat["601068"]["core_rank_in_theme"] < feat["601106"]["core_rank_in_theme"]
    assert feat["601106"]["is_theme_core"] == 0.0
    assert feat["601068"]["seal_quality"] > feat["601106"]["seal_quality"]
    for name in ("seal_quality", "last_seal_minutes", "seal_lock_ratio"):
        assert name not in chase.FULL_FEATURES
    # 预测层：纯模型，旧人工扣分全部为0展示字段
    pool2 = {days[24]: {"stocks": [dict(zhonglv), dict(yizhong), dict(filler)]},
             days[25]: {"stocks": [dict(zhonglv), dict(yizhong), dict(filler)]},
             pool_day: {"stocks": stocks}}
    result = chase.predict_latest(pool2, prices, llm_history=llm,
                                  governance_blacklist={})
    assert result["status"] == "ok", result
    preds = {p["code"]: p for p in result["predictions"]}
    assert preds["601106"]["open_board_penalty"] == 0.0
    assert preds["601106"]["late_seal_penalty"] == 0.0
    assert preds["601106"]["score"] == preds["601106"]["model_score"]
    assert preds["601068"]["open_board_penalty"] == 0.0
    assert preds["601068"]["low_volume_penalty"] == 0.0


def test_watchpool_three_features_only():
    # 用户2026-12-31：训练矩阵只保留三特征体系，旧特征不进矩阵
    assert chase.FULL_FEATURES == chase.WATCHPOOL_FEATURES
    for old in ("boards", "seal_quality", "hist_limitup_count_20d",
                "theme_stage_code", "llm_authenticity_score", "core_score",
                "t1_open_premium_pct", "is_tail_seal", "low_volume_board"):
        assert old not in chase.FULL_FEATURES, old
    assert chase.INTERACTIONS == []


def test_ma_convergence_and_breakout():
    # 构造粘合序列：150日横盘10元、量1000，T日涨10%量2500
    closes = [10.0] * 150
    vols = [1000.0] * 150
    wp = chase.ma_convergence_features(closes, vols, 11.0, 2500.0)
    assert wp["ma_convergence_width"] == 0.0
    assert wp["ma_convergence_days"] == 31.0  # 第120日起可算MA120，共31日
    assert wp["is_converged"] == 1.0
    assert wp["breakout_gain_pct"] == 10.0
    assert wp["volume_vs_convergence"] == 2.5
    assert wp["is_breakout"] == 1.0
    # 定版样本阈值：大涨>=8% + 量>=粘合均量1倍；量比超出部分连续学习
    for vol, expected in ((500.0, 0.0), (900.0, 0.0), (1000.0, 1.0), (1030.0, 1.0)):
        low = chase.ma_convergence_features(closes, vols, 11.0, vol)
        assert low["is_breakout"] == expected
        assert low["volume_vs_convergence"] == vol / 1000.0
    assert "volume_vs_convergence" in chase.FULL_FEATURES
    assert "volume_excess_vs_convergence" in chase.FULL_FEATURES
    # 粘合宽度/天数不设满月开关：开关字段不进特征矩阵
    for switch in ("is_converged", "is_breakout", "in_watchpool", "is_true_core"):
        assert switch not in chase.FULL_FEATURES
    # 涨幅不足8%不算突破（与量无关）
    assert chase.ma_convergence_features(closes, vols, 10.5, 2500.0)["is_breakout"] == 0.0
    # 趋势发散序列不粘合
    rising = [10.0 * (1.01 ** i) for i in range(150)]
    wp2 = chase.ma_convergence_features(rising, vols, rising[-1] * 1.1, 2500.0)
    assert wp2["ma_convergence_days"] == 0.0
    assert wp2["is_converged"] == 0.0
    # 非粘合样本量比用大涨前20日均量作基准；均线已发散不入池（用户定版）
    assert wp2["volume_vs_convergence"] == 2.5
    assert wp2["is_breakout"] == 0.0
    # 历史不足120日不编造
    wp3 = chase.ma_convergence_features([10.0] * 60, [1000.0] * 60, 11.0, 2500.0)
    assert wp3["ma_convergence_width"] is None
    assert wp3["is_converged"] == 0.0


def test_convergence_volume_morphology():
    # 量也要看是否粘合（用户2027-01-01）：平稳/萎缩/突破前异动连续特征
    closes = [10.0] * 150
    flat = chase.ma_convergence_features(closes, [1000.0] * 150, 11.0, 2500.0)
    assert flat["convergence_volume_cv"] == 0.0
    assert flat["convergence_volume_trend_slope"] == 0.0
    assert flat["recent5_volume_vs_convergence"] == 1.0
    # 粘合期量能萎缩：最后31日量2000线性降到500
    vols = [1000.0] * 119 + [2000.0 - 50.0 * i for i in range(31)]
    shrink = chase.ma_convergence_features(closes, vols, 11.0, 2500.0)
    assert shrink["convergence_volume_cv"] > 0.3
    assert shrink["convergence_volume_trend_slope"] < 0  # 萎缩为负
    assert shrink["recent5_volume_vs_convergence"] < 1.0
    # 突破前近5日量能异动放大
    vols2 = [1000.0] * 145 + [3000.0] * 5
    surge = chase.ma_convergence_features(closes, vols2, 11.0, 2500.0)
    assert surge["recent5_volume_vs_convergence"] > 2.0
    assert surge["convergence_volume_trend_slope"] > 0
    # 三特征进第一阶段矩阵学习权重，不设开关；_watchpool_features 透传
    for name in ("convergence_volume_cv", "convergence_volume_trend_slope",
                 "recent5_volume_vs_convergence"):
        assert name in chase.FULL_FEATURES
        assert name in chase.FEATURE_LAYERS["量能粘合"]
    feat = chase._watchpool_features(shrink, None, None, False)
    assert feat["convergence_volume_cv"] == shrink["convergence_volume_cv"]
    assert feat["recent5_volume_vs_convergence"] == \
        shrink["recent5_volume_vs_convergence"]


def test_watchpool_confirm_status():
    # 次日继续上涨确认；微跌3%内承接确认；量不设开关，低量同样确认
    # （量小分低由第二阶段连续量比特征学习，不一刀切）
    assert chase.watchpool_confirm_status([(5.0, 2.5)]) == "confirmed_continue_up"
    assert chase.watchpool_confirm_status([(5.0, 0.5)]) == "confirmed_continue_up"
    assert chase.watchpool_confirm_status([(-2.0, 0.5)]) == "confirmed_pullback_support"
    assert chase.watchpool_confirm_status([(-3.0, 2.0)]) == "confirmed_pullback_support"
    assert chase.watchpool_confirm_status([(-5.0, 3.0), (-4.0, 1.0)]) == "not_confirmed"
    assert chase.watchpool_confirm_status([(None, None)]) == "pending"
    # 2日内第二日确认也算
    assert chase.watchpool_confirm_status([(-5.0, 1.0), (3.0, 2.2)]) == "confirmed_continue_up"


def test_watchpool_in_samples_and_prediction_pure_model():
    # 端到端：粘合满月+大涨放量+真催化核心 -> in_watchpool，预测纯模型排序
    from datetime import date, timedelta
    days = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(170)]
    pool_day = days[160]
    prices = {}
    for code in ("000201", "000202"):
        prices[code] = {d: {"open": 10.0, "close": 10.0, "high": 10.0,
                            "low": 10.0, "volume": 1000} for d in days}
        prices[code][pool_day] = {"open": 10.5, "close": 11.0, "high": 11.0,
                                  "low": 10.4, "volume": 2600}
        prices[code][days[161]] = {"open": 11.2, "close": 11.5, "high": 11.6,
                                   "low": 11.0, "volume": 2400}
        prices[code][days[162]] = {"open": 11.6, "close": 11.8, "high": 11.9,
                                   "low": 11.4, "volume": 2000}
    # 000202 次日后走弱，使训练标签有正有负（量能权重可学习）
    prices["000202"][days[161]] = {"open": 10.0, "close": 10.2, "high": 10.3,
                                   "low": 9.9, "volume": 2000}
    prices["000202"][days[162]] = {"open": 9.5, "close": 9.8, "high": 9.9,
                                   "low": 9.4, "volume": 2000}
    def stock(code, cap, turnover):
        return {"code": code, "name": f"股{code}", "boards": 1,
                "limit_up_type": "换手板", "first_limit_up_time": "10:00:00",
                "last_limit_up_time": "10:00:00", "open_times": 2,
                "turnover_rate": turnover, "float_market_cap": cap,
                "seal_amount": 1.0e8, "seal_to_cap_pct": 1.0,
                "reasons": ["新题材"], "reason": "新题材"}
    stocks = [stock("000201", 5.0e9, 20.0), stock("000202", 5.0e9, 2.0)]
    pool = {pool_day: {"stocks": stocks}}
    llm = {pool_day: {"000201": {"evidence_level": 3, "business_relevance": 0.9,
                                 "persistence_score": 0.9, "is_rumor": False,
                                 "authenticity_score": 0.9, "expectation_gap": 0.2,
                                 "catalyst_type": "政策", "reason": "政策落地真核心"}}}
    samples = chase.build_samples(pool, prices, llm_features=llm)
    row = next(s for s in samples if s["code"] == "000201")
    feat = row["features"]
    assert feat["is_converged"] == 1.0 and feat["is_breakout"] == 1.0
    assert feat["in_watchpool"] == 1.0
    assert feat["catalyst_authenticity"] == 0.9
    assert feat["watchpool_score"] == chase._morphology_score(
        feat["ma_convergence_width"], feat["ma_convergence_days"],
        feat["volume_vs_convergence"], 0.9, feat["true_core_score"])
    assert feat["volume_excess_vs_convergence"] == 1.6
    # 确认状态只在状态字段，不进训练特征
    assert row["watchpool"]["confirm_status"] == "confirmed_continue_up"
    assert "confirm_status" not in feat
    # 预测：纯模型分数，人工加减分全0，三特征字段齐全
    pool2 = {days[158]: {"stocks": stocks}, days[159]: {"stocks": stocks},
             pool_day: {"stocks": stocks}}
    result = chase.predict_latest(pool2, prices, llm_history=llm,
                                  governance_blacklist={})
    assert result["status"] == "ok", result
    assert result["feature_names"] == chase.WATCHPOOL_FEATURES
    assert "volume_vs_convergence" in result["stage1_feature_weights"]["feature_weights"]
    assert result["stage1_feature_weights"]["volume_feature_weight"] is not None
    for pred in result["predictions"]:
        assert pred["score"] == pred["model_score"]
        assert pred["llm_bonus"] == 0.0 and pred["open_board_penalty"] == 0.0
        assert pred["lone_penalty"] == 0.0 and pred["diffusion_penalty"] == 0.0
        assert "ma_convergence_days" in pred and "in_watchpool" in pred
    top = {p["code"]: p for p in result["predictions"]}["000201"]
    assert top["in_watchpool"] is True
    assert top["watchpool_confirm_status"] == "pending"


def _confirm_sample(date, code, feats, label, sell_date="2026-01-10"):
    return {"date": date, "code": code, "name": code,
            "watchpool": {"confirm": {"features": feats,
                                      "label_return_pct": label,
                                      "label_sell_date": sell_date,
                                      "score_asof_date": date}}}


def test_confirm_features_and_formula_veto():
    feats = chase.watchpool_confirm_features(
        5.0, 2.5, -2.0, 3.0, 2.9, 3.2, 0.9, 0.8)
    assert list(feats) == chase.CONFIRM_FEATURES
    out = chase.confirm_score_formula(feats)
    assert feats["confirm_t2_t1_volume_change_pct"] == 20.0  # T+2量/T+1量-1
    # 50+6-3+3*(1.5+2)+0.05*20+1+4+3 = 72.5（量比=1中性，连续计分）
    assert out["score"] == 72.5 and out["vetoed"] is False
    # 量小分低量大分高：同涨幅下量比单调
    low_vol = chase.confirm_score_formula(chase.watchpool_confirm_features(
        5.0, 0.5, -2.0, 0.5, 2.9, 3.2, 0.9, 0.8))
    assert low_vol["score"] < out["score"]
    # 北巴传媒式：大跌后微跌，累计跌幅超5%否决封顶20
    bad = chase.watchpool_confirm_features(
        -6.82, 7.27, -9.58, 5.48, -15.76, 3.224, None, 0.724)
    out2 = chase.confirm_score_formula(bad)
    assert out2["vetoed"] is True and out2["score"] <= 20.0
    assert out2["status"] == "vetoed_cumulative_drop"
    # 量价未齐不编造分数
    pending = chase.watchpool_confirm_features(5.0, 2.5, None, None, None, 3.0, None, None)
    assert chase.confirm_score_formula(pending)["score"] is None


def test_confirm_model_insufficient_sample_formula_fallback():
    feats = chase.watchpool_confirm_features(3.0, 3.0, 2.0, 2.5, 5.06, 3.1, None, 0.6)
    samples = [_confirm_sample(f"2026-01-{i + 1:02d}", f"000{i:03d}", feats,
                               2.0 if i % 2 else -2.0) for i in range(11)]
    model = chase.fit_watchpool_confirm_model(samples)
    assert model["method"] == "formula"
    assert model["insufficient_sample"] is True
    assert model["train_samples"] == 11
    pred = chase.predict_watchpool_confirm(model, feats)
    assert pred["method"] == "formula" and pred["score"] is not None


def test_confirm_model_logistic_when_samples_enough():
    samples = []
    for i in range(60):
        good = i % 2 == 0
        feats = chase.watchpool_confirm_features(
            5.0 if good else -4.0, 3.0 if good else 1.0,
            4.0 if good else -3.0, 3.0 if good else 1.0,
            9.2 if good else -6.88, 3.2, 0.8 if good else 0.2, 0.7)
        samples.append(_confirm_sample(
            f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", f"001{i:03d}",
            feats, 5.0 if good else -5.0))
    model = chase.fit_watchpool_confirm_model(samples)
    assert model["method"] == "logistic"
    assert model["insufficient_sample"] is False
    assert set(model["volume_feature_weights"]) == set(chase.CONFIRM_VOLUME_FEATURES)
    good_feats = samples[0]["watchpool"]["confirm"]["features"]
    bad_feats = samples[1]["watchpool"]["confirm"]["features"]
    assert (chase.predict_watchpool_confirm(model, good_feats)["score"]
            > chase.predict_watchpool_confirm(model, bad_feats)["score"])
    # 否决规则在逻辑回归下仍封顶
    assert chase.predict_watchpool_confirm(model, bad_feats)["score"] <= 20.0


def test_confirm_in_samples_no_leakage_into_stage1():
    # 端到端：入池样本第二阶段特征/标签构造正确，且不进第一阶段特征矩阵
    from datetime import date, timedelta
    days = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(175)]
    pool_day = days[160]
    prices = {"000201": {d: {"open": 10.0, "close": 10.0, "high": 10.0,
                             "low": 10.0, "volume": 1000} for d in days}}
    prices["000201"][pool_day] = {"open": 10.5, "close": 11.0, "high": 11.0,
                                  "low": 10.4, "volume": 2600}
    prices["000201"][days[161]] = {"open": 11.2, "close": 11.55, "high": 11.6,
                                   "low": 11.0, "volume": 2500}   # T+1 +5%
    prices["000201"][days[162]] = {"open": 11.5, "close": 11.32, "high": 11.6,
                                   "low": 11.2, "volume": 3000}   # T+2 约-2%
    prices["000201"][days[163]] = {"open": 11.4, "close": 11.8, "high": 11.9,
                                   "low": 11.3, "volume": 2000}   # T+3 买入日
    prices["000201"][days[164]] = {"open": 12.0, "close": 12.1, "high": 12.2,
                                   "low": 11.9, "volume": 2000}   # T+4 卖出日
    stock = {"code": "000201", "name": "股000201", "boards": 1,
             "limit_up_type": "换手板", "first_limit_up_time": "10:00:00",
             "last_limit_up_time": "10:00:00", "open_times": 2,
             "turnover_rate": 20.0, "float_market_cap": 5.0e9,
             "seal_amount": 1.0e8, "seal_to_cap_pct": 1.0,
             "reasons": ["新题材"], "reason": "新题材"}
    samples = chase.build_samples({pool_day: {"stocks": [stock]}}, prices)
    row = samples[0]
    assert row["features"]["in_watchpool"] == 1.0
    confirm = row["watchpool"]["confirm"]
    feats = confirm["features"]
    assert feats["confirm_t1_gain_pct"] == 5.0
    assert feats["confirm_t1_volume_vs_convergence"] == 2.5
    assert feats["confirm_t2_volume_vs_convergence"] == 3.0
    assert confirm["score_asof_date"] == days[162]
    assert confirm["label_buy_date"] == days[163]
    assert confirm["label_sell_date"] == days[164]
    assert confirm["label_return_pct"] == chase.net_return_pct(11.4, 12.0)
    assert confirm["formula"]["score"] is not None
    # 防泄漏：第二阶段字段不进第一阶段特征矩阵
    for name in chase.CONFIRM_FEATURES:
        assert name not in chase.FULL_FEATURES
        assert name not in row["features"]
    # 回测扩展窗口可跑且标注公式版
    ev = chase.evaluate_watchpool_confirm(samples)
    assert ev["in_watchpool_labeled_samples"] == 1
    assert ev["rows"][0]["method"] == "formula"


def test_big_gain_pool_not_only_limit_up():
    # 用户2027-01-01：第一天大涨8个点以上进观察池，不是涨停首板；
    # 粘合只看30/60/120日均线（去掉5日线）
    from datetime import date, timedelta
    days = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(175)]
    entry_day = days[160]
    prices = {"002268": {d: {"open": 10.0, "close": 10.0, "high": 10.0,
                             "low": 10.0, "volume": 1000} for d in days}}
    # 大涨8.5%未涨停、量比粘合均量1.03（电科11-27形态）-> 过1倍线入池
    prices["002268"][entry_day] = {"open": 10.2, "close": 10.85, "high": 10.9,
                                   "low": 10.1, "volume": 1030}
    prices["002268"][days[161]] = {"open": 10.9, "close": 11.2, "high": 11.3,
                                   "low": 10.8, "volume": 2400}
    prices["002268"][days[162]] = {"open": 11.2, "close": 11.0, "high": 11.3,
                                   "low": 10.9, "volume": 2200}
    prices["002268"][days[163]] = {"open": 11.1, "close": 11.4, "high": 11.5,
                                   "low": 11.0, "volume": 2000}
    prices["002268"][days[164]] = {"open": 11.6, "close": 11.7, "high": 11.8,
                                   "low": 11.5, "volume": 2000}
    samples = chase.build_big_gain_samples(prices, names={"002268": "电科网安"})
    row = next(s for s in samples if s["date"] == entry_day)
    assert row["features"]["breakout_gain_pct"] == 8.5
    assert row["features"]["volume_vs_convergence"] == 1.03
    assert row["features"]["in_watchpool"] == 1.0
    assert row["watchpool"]["confirm"]["features"] is not None
    assert row["watchpool"]["confirm"]["label_return_pct"] is not None
    entries = chase.scan_watchpool_entries(prices, names={"002268": "电科网安"})
    assert [e["date"] for e in entries] == [entry_day]
    assert entries[0]["ma_periods"] == [30, 60, 120]
    # 治理黑名单硬排除：大涨池同样不进
    assert chase.build_big_gain_samples(
        prices, governance_blacklist={"002268": {"reason": "立案"}}) == []
    assert chase.scan_watchpool_entries(
        prices, governance_blacklist={"002268": {"reason": "立案"}}) == []


def test_convergence_excludes_ma5_dianke_shape():
    # 电科网安形态：长均线粘合满月后破位洗盘，MA5已发散；
    # 三线口径(30/60/120)入池，含5日线口径不入池（用户修正去掉5日线）
    closes = [13.9] * 135 + [13.8 - (13.8 - 11.24) * i / 15 for i in range(1, 16)]
    vols = [147000.0] * 150
    wp = chase.ma_convergence_features(closes, vols, 12.37, 303553.0)
    assert wp["is_converged"] == 1.0 and wp["is_breakout"] == 1.0
    assert wp["ma_convergence_days"] >= 20
    assert wp["volume_vs_convergence"] >= 2.0
    wp5 = chase.ma_convergence_features(
        closes, vols, 12.37, 303553.0, ma_periods=(5, 30, 60, 120))
    assert wp5["is_converged"] == 0.0


def test_giant_volume_excluded_from_pool():
    # 用户定版：放巨量进不了池子（量比粘合均量>=5倍）；电科11-27量比1.03入池，
    # 12-07量比10.19不入池
    closes = [10.0] * 150
    vols = [1000.0] * 150
    ok = chase.ma_convergence_features(closes, vols, 10.92, 1030.0)
    assert ok["volume_vs_convergence"] == 1.03
    assert ok["is_giant_volume"] == 0.0 and ok["is_breakout"] == 1.0
    giant = chase.ma_convergence_features(closes, vols, 11.0, 10190.0)
    assert giant["volume_vs_convergence"] == 10.19
    assert giant["is_giant_volume"] == 1.0 and giant["is_breakout"] == 0.0
    feat = chase._watchpool_features(giant, None, None, False)
    assert feat["in_watchpool"] == 0.0 and feat["is_giant_volume"] == 1.0


def test_first_entry_label_observation_and_reevaluate():
    # 第一天入池标签：观察期T+1/T+2不产生新入池，期满T+3重新评估；
    # 巨量日不入池且不开启观察期
    from datetime import date, timedelta
    days = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(180)]
    prices = {"000201": {d: {"open": 10.0, "close": 10.0, "high": 10.0,
                             "low": 10.0, "volume": 1000} for d in days}}
    # T大涨入池，T+1/T+2观察期再大涨，T+3重新评估再大涨，T+6巨量大涨
    seq = [(160, 11.0, 1500), (161, 12.1, 2000), (162, 13.31, 2000),
           (163, 14.64, 2000), (166, 17.72, 20000)]
    prev = 10.0
    for idx, close, vol in seq:
        prices["000201"][days[idx]] = {"open": prev, "close": close,
                                       "high": close, "low": prev, "volume": vol}
        prev = close
    samples = chase.build_big_gain_samples(prices)
    entries = chase.label_watchpool_entries(samples, prices)
    by_date = {s["date"]: s["watchpool"]["entry_label"] for s in samples}
    assert by_date[days[160]] == "first_entry"
    assert by_date[days[161]] == "observation"
    assert by_date[days[162]] == "observation"
    assert by_date[days[163]] == "first_entry"  # 观察期结束重新评估
    # 巨量大涨日学习样本直接排除，不进样本池
    assert days[166] not in by_date
    assert [s["date"] for s in entries] == [days[160], days[163]]
    # 学习不去重：每天假设第一天进池子，观察期大涨日也是学习样本
    learning = chase.build_recommendation_rows(
        samples, prices, base_scores={(days[160], "000201"): 42.0,
                                      (days[161], "000201"): 42.0,
                                      (days[162], "000201"): 42.0,
                                      (days[163], "000201"): 42.0},
        entry_mode="learning")
    assert {r["entry_date"] for r in learning} >= {days[160], days[161],
                                                   days[162], days[163]}


def test_recommendation_score_decay_and_giant_stop():
    # 确认日分数最高，位置/天数惩罚衰减，巨量硬停推，低于阈值停推
    day2 = chase.recommendation_score(
        42.0, position_cum_gain_pct=18.6, days_since_entry=2,
        current_volume_vs_convergence=2.0, confirm_volume_vs_convergence=2.0)
    day5 = chase.recommendation_score(
        42.0, position_cum_gain_pct=50.4, days_since_entry=5,
        current_volume_vs_convergence=1.1, confirm_volume_vs_convergence=2.0)
    giant = chase.recommendation_score(
        42.0, position_cum_gain_pct=65.5, days_since_entry=6,
        current_volume_vs_convergence=11.07, confirm_volume_vs_convergence=2.0)
    assert day2["score"] > day5["score"] > giant["score"]
    assert day2["push"] is True and day5["push"] is True
    assert giant["push"] is False and giant["stop_reason"] == "giant_volume"
    assert giant["components"]["giant_volume_penalty"] > 0
    low = chase.recommendation_score(
        36.0, position_cum_gain_pct=80.0, days_since_entry=10,
        current_volume_vs_convergence=2.0, confirm_volume_vs_convergence=2.0)
    assert low["push"] is False and low["stop_reason"] == "score_below_threshold"


def test_recommendation_rows_continuous_push():
    # 端到端：入池->观察确认->持续推逐日行，巨量日停推
    from datetime import date, timedelta
    days = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(180)]
    prices = {"000201": {d: {"open": 10.0, "close": 10.0, "high": 10.0,
                             "low": 10.0, "volume": 1000} for d in days}}
    path = [(160, 11.0, 1030), (161, 12.1, 2000), (162, 11.9, 2000),
            (163, 12.5, 2100), (164, 13.0, 2000), (165, 14.3, 11000),
            (166, 15.0, 9000), (167, 15.5, 8000)]
    prev = 10.0
    for idx, close, vol in path:
        prices["000201"][days[idx]] = {"open": prev, "close": close,
                                       "high": close, "low": prev, "volume": vol}
        prev = close
    samples = chase.build_big_gain_samples(prices)
    rows = chase.build_recommendation_rows(
        samples, prices, base_scores={(days[160], "000201"): 42.0})
    mine = [r for r in rows if r["entry_date"] == days[160]]
    assert mine[0]["date"] == days[162]  # T+2确认日起持续推
    scores = [r["recommend_score"] for r in mine]
    assert scores[0] == max(scores)  # 确认日分数最高
    giant_row = next(r for r in mine if r["date"] == days[165])
    assert giant_row["push"] is False
    assert giant_row["stop_reason"] == "giant_volume"
    assert set(mine[0]["features"]) == set(chase.RECOMMEND_FEATURES)
    ev = chase.evaluate_recommendation(rows)
    assert ev["giant_volume_stop_rows"] >= 1
    model = chase.fit_recommendation_model(rows)
    assert model["feature_names"] == chase.RECOMMEND_FEATURES


def test_simple_rule_confirm_day():
    # 简化规则确认日：放量大涨/放量微跌确认，一字板不看量
    assert chase.simple_rule_confirm_day(10.0, 2.0, False)["kind"] == "volume_up"
    assert chase.simple_rule_confirm_day(-1.26, 2.01, False)["confirmed"] is True
    assert chase.simple_rule_confirm_day(-3.24, 1.12, False)["confirmed"] is False
    assert chase.simple_rule_confirm_day(5.0, 0.5, False)["confirmed"] is False
    one = chase.simple_rule_confirm_day(10.0, 0.1, True)
    assert one["confirmed"] is True and one["volume_exempt"] is True


def test_simple_rule_rows_dianke_shape():
    # 电科形态：第一天大涨放量入池，第二天涨停放量、第三天微跌放量确认推送；
    # 不设粘合门槛（构造无粘合历史也入池），巨量不入池
    from datetime import date, timedelta
    days = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(60)]
    prices = {"000201": {d: {"open": 10.0, "close": 10.0, "high": 10.0,
                             "low": 10.0, "volume": 1000} for d in days}}
    path = [(30, 10.92, 1030), (31, 12.01, 2060), (32, 11.86, 2010),
            (33, 12.10, 2000), (34, 12.50, 2000), (40, 13.75, 20000)]
    prev = 10.0
    for idx, close, vol in path:
        prices["000201"][days[idx]] = {"open": prev, "close": close,
                                       "high": close, "low": prev, "volume": vol}
        prev = close
    for idx in range(35, 40):
        prices["000201"][days[idx]] = {"open": 12.5, "close": 12.5,
                                       "high": 12.5, "low": 12.5, "volume": 1000}
    rows = chase.build_simple_rule_rows(prices)
    mine = [r for r in rows if r["entry_date"] == days[30]]
    assert len(mine) == 1 and mine[0]["confirmed"] is True
    assert mine[0]["push_date"] == days[32]
    assert mine[0]["label_return_pct"] is not None
    assert all(r["entry_date"] != days[40] for r in rows)  # 巨量不入池
    # 不要形态：规则行不含形态特征，三天量均大于前10天均量
    assert "ma_convergence_width" not in mine[0]
    assert "ma_convergence_days" not in mine[0]
    assert mine[0]["volume_baseline_prior10"] == 1000
    assert mine[0]["entry_volume_vs_baseline"] > 1
    assert all(c["volume_vs_baseline"] > 1 for c in mine[0]["confirm_days"])
    ev = chase.evaluate_simple_rule(rows)
    assert ev["confirmed_pushes"] >= 1


def test_overlay_news_sector_downgrade():
    rows = [{"code": "000201", "push_date": "2026-12-01"},
            {"code": "000202", "push_date": "2026-12-01"}]
    preds = {"000201": {"theme": "PQC", "theme_stage": "发酵",
                        "fermentation_scope": "板块发酵", "role": "龙头",
                        "true_core_score": 0.9, "is_true_core": True,
                        "catalyst_authenticity": 0.85}}
    out = chase.overlay_news_sector(rows, preds, {})
    o1 = out[0]["news_sector_overlay"]
    assert o1["calibration_status"] == "pending_muse_manual_calibration"
    assert o1["downgrade_reasons"] == []
    o2 = out[1]["news_sector_overlay"]
    assert o2["push_decision"] == "pending_calibration"
    assert any("无催化" in r for r in o2["downgrade_reasons"])
