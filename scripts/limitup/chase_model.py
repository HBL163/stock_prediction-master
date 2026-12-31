#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「首板涨停 → 明日追入 → 后天出场」预测 + 回测模型（只针对首板）。

用户定义（2026-12-29）：模型只针对首板预测。训练样本、回测口径、
预测榜均只含首板（boards==1）；连板票不进榜。股性/梯队等特征的
历史计算仍使用全部涨停事件（含连板），只在样本层过滤。
治理硬排除（2026-12-29）：有暴雷、造假经历的股票全部排除——手动
黑名单（data/chase/governance_blacklist.json）+ 关键词自动检测，
训练/回测/预测同口径剔除，预测输出 excluded 公示被剔除者。

策略：T 日涨停的股票，T+1 日买入（A股 T+1 制度下最早 T+2 日卖出），
主方案 T+2 开盘卖出。回测多个入场/出场变体，并用分层特征体系训练
逻辑回归（纯 Python，复用 model.py 的实现）做 walk-forward 滚动验证，
与「无脑全追」基准对比。

特征分层（能拿到数据的实现，拿不到的预留接口并在报告标注数据缺口）：
1. 个股股性/历史行为：历史涨停次日溢价、连板成功率、炸板率、近20日涨停
   次数、近60日最大连板、历史追入收益；
2. 涨停质量微观结构：封单/成交额、封单/流通市值、回封时长、炸板深度
   （日线低点近似）、换手/成交量相对自身20日均值倍数；
3. 板块/题材结构：梯队位置（龙头=板块核心标的/前排/跟风/独苗）、题材
   涨停家数占比、题材连续活跃天数与家数环比、核心标的是否一字；
   龙头按业务正宗度/成交份额/趋势位置判定（不看市值），与封板先后无关；
   发酵归属先行：板块发酵找板块核心/正宗标的，个股发酵个股本身即标的，
   题材只有1家是独苗、不标龙头（用户2026-12-30定义）；
4. 市场情绪周期：涨停家数、连板晋级率、昨日涨停股今日平均溢价（赚钱
   效应）、最高连板及变化、情绪阶段（冰点/修复/高潮/退潮）；
5. 资金席位：龙虎榜净买入/机构席位（接口预留，默认无数据）；
6. 催化真实性：涨停原因类型（政策/业绩/订单/题材）、新闻命中（接口预留）；
7. T+1 竞价：竞价涨幅（开盘涨幅近似；竞价量数据缺口，接口预留）；
8. 位置与估值：距20/60日高点、近5/20日累计涨幅（PE/PB 分位接口预留）。

数据：涨停池历史用仓库已回填的同花顺历史（data/limitup_history_full.json，
约130个交易日）；个股日线用腾讯行情直连接口批量抓取并缓存
（data/chase_cache/price_cache.json，断点可续）。东财涨停池接口
（akshare stock_zt_pool_em）实测只保留最近数日，不适合回补长历史，
仅提供 --fetch-pool-akshare 作为补充入口。

纪律：严格按时间 walk-forward（前段训练、后段预测、滚动推进），
绝不随机切分；计入佣金/印花税/滑点；T+1 一字涨停视为买不进并剔除；
T+2 一字跌停视为卖不出，顺延到下一个可卖日开盘（标注）。
所有输出仅供研究，不构成投资建议。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_catalyst import NEUTRAL as LLM_NEUTRAL, analyze_stocks as llm_analyze_stocks, to_features as llm_to_features  # noqa: E402

CN_TZ = timezone(timedelta(hours=8))


# ---- 基础数值工具（原 model.py 轻量模型已删除，chase 自带实现） ----

def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _fit_logistic(
    X: list[list[float]],
    y: list[int],
    *,
    l2: float = 1.0,
    lr: float = 0.2,
    epochs: int = 600,
) -> tuple[list[float], float]:
    n = len(X)
    d = len(X[0]) if X else 0
    if n == 0 or d == 0:
        return [], 0.0
    w = [0.0] * d
    pos_rate = min(max(sum(y) / n, 1e-3), 1 - 1e-3)
    b = math.log(pos_rate / (1 - pos_rate))
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(X, y):
            z = b + sum(wj * xij for wj, xij in zip(w, xi))
            err = _sigmoid(z) - yi
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j] / n)
        b -= lr * gb / n
    return w, b


def _fit_scaler(rows: list[dict[str, Any]], features: list[str]) -> dict[str, Any]:
    impute: dict[str, float] = {}
    for f in features:
        vals = sorted(v for v in (_num(r.get("features", {}).get(f)) for r in rows) if v is not None)
        if vals:
            mid = vals[len(vals) // 2]
            impute[f] = mid
        else:
            impute[f] = 0.0
    means, stds = [], []
    for f in features:
        vals = [(_num(r.get("features", {}).get(f)) if _num(r.get("features", {}).get(f)) is not None else impute[f]) for r in rows]
        mean = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - mean) ** 2 for v in vals) / len(vals) if vals else 0.0
        means.append(mean)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return {"impute": impute, "mean": means, "std": stds}


def _vector(row: dict[str, Any], features: list[str], scaler: dict[str, Any]) -> list[float]:
    out = []
    for i, f in enumerate(features):
        v = _num(row.get("features", {}).get(f))
        if v is None:
            v = scaler["impute"][f]
        out.append((v - scaler["mean"][i]) / scaler["std"][i])
    return out


def auc_score(scores: list[float], labels: list[int]) -> float | None:
    """Mann-Whitney U 形式的 AUC（处理并列分数），纯 Python 实现。

    正负样本任一为空时返回 None。AUC=0.5 等于随机排序。
    """
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)
def _shrunk_rate(success: float, total: float) -> float | None:
    """小样本比率收缩平滑：(成功+2)/(总数+10)。

    先验相当于预置 10 次试验、2 次成功（先验率 0.2，接近全体晋级率量级）。
    样本少时结果被拉向先验，避免 5/12=41.7% 这类小样本运气被模型当真理；
    样本多时收缩影响自动消失。
    """
    if not total:
        return None
    return round((success + 2.0) / (total + 10.0), 4)


def _shrunk_avg(values: list[float]) -> float | None:
    """小样本均值收缩：均值 × n/(n+10)，向 0 收缩，样本越少越保守。"""
    if not values:
        return None
    n = len(values)
    return round(sum(values) / n * n / (n + 10.0), 4)


def _is_first_board(sample: dict[str, Any]) -> bool:
    """首板判定：样本特征 boards==1（缺失时按非首板处理，不进训练/预测）。"""
    return int(_num((sample.get("features") or {}).get("boards")) or 0) == 1


ROOT = Path(__file__).resolve().parents[2]

# 交易成本假设
COMMISSION_RATE = 0.00025   # 佣金万2.5，双边
STAMP_TAX_RATE = 0.0005     # 印花税卖出 0.05%
SLIPPAGE_RATE = 0.002       # 滑点 0.2%（买入价上浮、卖出价下浮）

BASIC_FEATURES = [
    "boards", "seal_to_cap_pct", "first_limit_minutes", "open_times",
    "turnover_rate", "is_yizi", "is_t", "float_market_cap_100m",
    "theme_count", "market_limitup_total", "market_max_board", "t1_open_premium_pct",
]
# 注意：hist_promotion_rate（历史晋级率）已按用户定义移除——个股过去
# 是否晋级过不影响本次首板判断，不进特征、不加分、不展示。
CHARACTER_FEATURES = [
    "hist_limitup_count_20d", "hist_max_board_60d",
    "hist_next_premium_avg_pct", "hist_chase_return_avg_pct", "hist_open_rate",
]
MICRO_FEATURES = [
    "seal_to_amount_pct", "reseal_minutes", "open_depth_pct",
    "volume_ratio_20d", "amount_ratio_20d",
    # 尾盘封板（14:00后首次封板）= 全天最弱板型，扣分方向；
    # 缩量板（涨停日量/自身20日均量<1 的缺口）= 无承接接力，扣分方向
    "is_tail_seal", "low_volume_board",
    # 封板质量：开板次数/最终封板时间/封单锁筹强度综合分(0-1)
    "seal_quality", "last_seal_minutes", "seal_lock_ratio",
]
THEME_FEATURES = [
    "core_rank_in_theme", "is_theme_core", "theme_share_pct", "theme_active_streak",
    "theme_count_change", "theme_count_5d_avg", "core_is_yizi",
]
SENTIMENT_FEATURES = [
    "market_promotion_rate", "yesterday_premium_avg_pct", "max_board_change",
    "first_board_ratio", "emotion_stage_code",
]
CATALYST_FEATURES = [
    "catalyst_policy", "catalyst_earnings", "catalyst_order", "catalyst_price_up",
    "catalyst_restructure", "catalyst_equity", "catalyst_theme_only",
    "evidence_level", "is_rumor", "catalyst_persistence_score", "prior_runup_5d_pct",
]
# 梯队位置：板块整体状态 + 梯队结构 + 个股位置 + 龙头带动 + 中军验证 + 退潮预警
LADDER_FEATURES = [
    "theme_ladder_thickness", "theme_ladder_gap", "theme_max_board",
    "boards_rank_in_theme", "seal_time_rank_in_theme", "amount_share_in_theme_pct",
    "cap_percentile_in_theme", "role_code", "core_seal_time_diff_min",
    "core_score", "is_lone_theme",
    "theme_amount_share_market_pct", "theme_follower_ratio",
    "core_stock_change_pct", "core_stock_amount_share_pct", "ebb_warning",
]
POSITION_FEATURES = ["dist_to_20d_high_pct", "dist_to_60d_high_pct", "ret_5d_pct", "ret_20d_pct"]
# 股性细化：长期趋势 + 短期趋势 + 成交量结构 + 承接判断
TREND_FEATURES = [
    "ma60_slope_pct", "ma120_slope_pct", "above_ma60_ratio_20d", "trend_strength_60d",
    "pos_in_60d_range_pct", "pos_in_250d_range_pct",
    "ma_bullish_alignment", "ret_5d_speed", "trend_acceleration", "breakout_platform",
    "volume_ladder_5_20", "volume_ladder_20_60", "consecutive_volume_up_days",
    "pullback_volume_shrink", "down_day_volume_share_20d",
    "hist_big_up_next_low_open_pct", "hist_big_up_recovery_rate", "hist_big_up_3d_return_avg_pct",
]
# 发酵阶段与本次发酵强度
FERMENT_FEATURES = [
    "theme_curve_slope", "theme_batch_rank", "theme_cum_limitups_10d",
    "theme_count_growth_rate", "theme_avg_first_seal_minutes", "theme_core_boards",
    "theme_core_seal_to_cap_pct", "theme_diffusion_speed",
    # 板块阶段（启动0/发酵1/扩散2/退潮3/独苗-1）与扩散期概念股风险
    "theme_stage_code", "is_diffusion_stage", "diffusion_risk",
    # 发酵归属：板块发酵(找核心) vs 个股发酵(个股即标的)
    "is_sector_fermentation", "is_individual_fermentation",
    "individual_catalyst_strong",
]
# 预留接口特征：默认无数据（None），接入龙虎榜/竞价量/估值分位后自动生效
RESERVED_FEATURES = [
    "lhb_net_buy_ratio", "lhb_institution_net_ratio", "auction_volume_ratio",
    "pe_percentile", "pb_percentile", "news_relevance_score", "market_limit_down_total",
]
# 分歧特征（2026-12-30 新增）：有交易就有分歧，关键看分歧的方向——
# 高位放量分歧偏出货、低位放量分歧偏吸筹，故构造分歧×位置交互；
# 封单衰减需要封单峰值数据，涨停池目前只有收盘封单快照、无峰值，
# 该特征在数据接入前为 None 中性填充（seal_peak_amount 字段出现后自动生效）。
DIVERGENCE_FEATURES = [
    "seal_decay_ratio", "turnover_x_pos60", "volratio_x_dist60high",
    "open_times_x_pos60",
]
# 大模型催化真实性特征（llm_catalyst.py；无历史积累时中性填充，llm_available 标注）
LLM_FEATURES = [
    "llm_evidence_level", "llm_business_relevance", "llm_is_rumor",
    "llm_expectation_gap", "llm_persistence_score", "llm_authenticity_score",
    "llm_available",
]
# ---- 三特征观察池体系（用户 2026-12-31 晚明确：其他特征不要了，纯用模型预测）----
# 训练/预测特征矩阵只保留以下三组，旧特征列表与计算函数保留作展示/规则判定，
# 不进特征矩阵、不参与打分排序；治理暴雷硬排除、首板过滤、竞价过滤是规则，保留。
# 1) 均线粘合：30/60/120 日均线（用户2027-01-01修正：去掉5日线，
#    粘合度只看大涨之前的30/60/120日均线；发酵前状态，大涨日前计算）。
#    粘合宽度/天数不设满月开关，全部连续形态特征进模型学习权重。
# 2) 大涨放量（用户定版）：样本阈值=大涨>=8% + 量>=粘合均量1倍；
#    量比超出1倍的部分（volume_excess_vs_convergence）连续学习权重。
# 2b) 量能粘合（用户2027-01-01：量也要看是否粘合）：粘合期间量是否平稳/萎缩，
#    变异系数/趋势斜率/近5日均量比全部连续特征进模型学习权重，不设开关。
# 3) 新闻发酵+真核心：催化真实性（llm_catalyst）+ 真核心分（core_score）
WATCHPOOL_FEATURES = [
    "ma_convergence_width", "ma_convergence_days",
    "breakout_gain_pct", "volume_vs_convergence",
    "volume_excess_vs_convergence",
    "convergence_volume_cv", "convergence_volume_trend_slope",
    "recent5_volume_vs_convergence",
    "catalyst_authenticity", "true_core_score",
    "watchpool_score",
]
FULL_FEATURES = list(WATCHPOOL_FEATURES)
# ---- 第二阶段确认模型（用户 2027-01-01：第二天、第三天的量和涨幅也要用模型学习）----
# 两阶段：第一阶段三特征入池（T 日，FULL_FEATURES 不变）；入池后连续观察
# 第二天（T+1）与第三天（T+2）的量价，T+2 收盘后给出 3 天综合确认分；
# 标签为 T+3 开盘买、T+4 开盘卖净收益（与第一阶段 T+1 买/T+2 卖同口径顺延），
# 特征只用 T+1/T+2 及入池时已知信息，严防未来函数。
CONFIRM_FEATURES = [
    "confirm_t1_gain_pct", "confirm_t1_volume_vs_convergence",
    "confirm_t2_gain_pct", "confirm_t2_volume_vs_convergence",
    "confirm_t2_t1_volume_change_pct",
    "confirm_cum_gain_t1_t2_pct", "confirm_watchpool_score",
    "confirm_catalyst_authenticity", "confirm_true_core_score",
]
# 量能特征单列（用户 2027-01-01 强调 T+1/T+2 的量都要考虑）：
# T+1量比、T+2量比（均对粘合均量）+ T+2量/T+1量变化率（量能递增/递减）
CONFIRM_VOLUME_FEATURES = [
    "confirm_t1_volume_vs_convergence",
    "confirm_t2_volume_vs_convergence",
    "confirm_t2_t1_volume_change_pct",
]
CONFIRM_FORMULA_COEFFICIENTS = {
    "base": 50.0, "t1_gain_per_pct": 1.2, "t2_gain_per_pct": 1.5,
    "volume_vs_convergence_per_unit_each_day": 3.0,
    "t2_t1_volume_change_per_pct": 0.05,
    "watchpool_score_per_unit": 5.0, "catalyst_authenticity_per_unit": 10.0,
    "true_core_score_per_unit": 10.0, "cum_drop_veto_cap": 20.0,
}
# 入池样本积累到该量且正负样本都够时才训练逻辑回归，否则公式版兜底并标注样本不足
CONFIRM_MIN_TRAIN_SAMPLES = 30
CONFIRM_MIN_CLASS_SAMPLES = 8
CONFIRM_CUM_DROP_VETO_PCT = -5.0  # T+1~T+2 累计跌幅超 5% 否决（大跌后微跌不算承接）
# ---- 持续推荐（用户定版：观察确认后持续推，分数衰减自动停推）----
# 巨量线按历史分桶定（价格缓存2461只，2026-03-16至12-28）：
# 入池日量比1-1.5倍次日追入均收益-0.32%，5-8倍-1.21%、8-12倍-0.67%；
# 持续推期间当日量比>=8倍次日均收益-1.45%（全档最差）。
# 用户规则：放巨量进不了池子、持续推期间放巨量停推。巨量线取5倍
# （量比粘合均量），线以上连续惩罚 + 硬停推/入池排除双重生效。
GIANT_VOLUME_RATIO = 5.0
# 位置惩罚按分桶定：距粘合区累计涨幅10-20%档次日均收益-0.59%（最优档），
# 20-35%档-0.78%、35-50%档-1.04%、80%以上-1.25%，15%起线性惩罚。
RECOMMEND_POSITION_PENALTY_START_PCT = 15.0
RECOMMEND_POSITION_PENALTY_PER_PCT = 0.12
RECOMMEND_DAYS_PENALTY_PER_DAY = 0.6  # 入池后天数惩罚（确认日T+2起算）
RECOMMEND_CONFIRM_VOLUME_PENALTY_PER_UNIT = 1.0  # 确认期量比超3倍部分
RECOMMEND_GIANT_PENALTY_PER_DOUBLING = 8.0  # 量比超巨量线每翻倍惩罚
RECOMMEND_PUSH_THRESHOLD = 35.0  # 分数衰减到阈值下自动停推
RECOMMEND_MAX_DAYS_SINCE_ENTRY = 12  # 持续推跟踪窗口（入池后交易日）
RECOMMEND_FEATURES = [
    "recommend_watchpool_score", "recommend_confirm_cum_gain_pct",
    "recommend_confirm_volume_vs_convergence",
    "recommend_position_cum_gain_pct", "recommend_days_since_entry",
    "recommend_current_volume_vs_convergence", "recommend_current_gain_pct",
    "recommend_catalyst_authenticity", "recommend_true_core_score",
]
# ---- 简化规则版（用户2027-01-01：模型泛化太差，直接规则）----
# 第一天大涨>=8%放量入池；第二天、第三天持续放量大涨或者微跌确认；
# 一字板不看量。放量=量比基准均量>=1倍，基准=粘合满月用粘合期间均量、
# 否则大涨前20日均量（与形态模型同口径），量比本身作连续特征输出；
# 巨量>=5倍不入池（用户此前定版保留）。不设粘合门槛：粘合宽度/天数
# 只作连续特征记录，不挡入池——泛化靠规则简单，不靠形态拟合。
# 微跌=-3%<=涨幅<=0（用户此前定版），大涨确认=涨幅>0；
# 确认日两天都须放量（一字涨停免量），T+2收盘确认推送，
# 标签=T+3开盘买、T+4开盘卖净收益（与形态模型同口径对比）。
SIMPLE_RULE_ENTRY_GAIN_PCT = 8.0
SIMPLE_RULE_VOLUME_RATIO_MIN = 1.0
SIMPLE_RULE_PULLBACK_MIN_PCT = -3.0
FEATURE_LAYERS = {
    "均线粘合": ["ma_convergence_width", "ma_convergence_days"],
    "大涨放量": ["breakout_gain_pct", "volume_vs_convergence",
                 "volume_excess_vs_convergence"],
    "量能粘合": ["convergence_volume_cv", "convergence_volume_trend_slope",
                 "recent5_volume_vs_convergence"],
    "新闻发酵真核心": ["catalyst_authenticity", "true_core_score",
                       "watchpool_score"],
}
# 旧交互特征随旧特征一并移除，不再构造
INTERACTIONS: list[tuple[str, str]] = []

POLICY_WORDS = ("政策", "国务院", "部委", "规划", "试点", "补贴", "国企改革", "央企")
EARNINGS_WORDS = ("业绩", "扭亏", "净利润", "预增", "预盈", "分红", "回购", "增持", "年报", "季报")
ORDER_WORDS = ("订单", "中标", "合同", "合作", "客户", "供货", "定点")
PRICE_UP_WORDS = ("涨价", "提价", "价格上调", "供不应求", "缺货", "涨价函")
RESTRUCTURE_WORDS = ("重组", "资产注入", "借壳", "收购", "并购", "资产置换")
EQUITY_WORDS = ("股权转让", "实控人变更", "控制权", "举牌", "股权激励", "定增", "增发")
RUMOR_WORDS = ("传闻", "据传", "网传", "消息称", "或将", "有望")
# 催化持续性先验权重（历史样本校准见 catalyst_stats）
CATALYST_PERSISTENCE_PRIOR = {
    "政策": 0.8, "业绩": 0.7, "订单": 0.85, "涨价": 0.75,
    "重组": 0.6, "股权": 0.5, "题材": 0.3, "无明确催化": 0.15,
}

# ---- 治理风险硬排除（用户 2026-12-29 明确：有暴雷、造假经历的全部排除）----
# 起因：天普股份（605255）借壳炒作、财务造假、证监会立案处罚、实控人
# 市场禁入，仍排首板预测榜第 2。技术面再好也是雷，不进榜、不进训练。
# 两层机制：1) 手动黑名单文件兜底（可扩展，人工维护）；
# 2) 自动关键词检测——扫描仓库现有文本字段：涨停池 reason/reasons/名称、
#    site/limitup/global_news.json 的个股新闻标题/摘要与含公司名的快讯、
#    LLM 催化分析 reason。仓库没有公告全文数据源，自动检测覆盖有限，
#    漏检靠手动黑名单补；命中即剔除并在 predictions.json 的 excluded 里公示。
GOVERNANCE_BLACKLIST_PATH = ROOT / "data" / "chase" / "governance_blacklist.json"
GOVERNANCE_NEWS_PATH = ROOT / "site" / "limitup" / "global_news.json"
GOVERNANCE_KEYWORDS = (
    "立案调查", "被立案", "证监会立案", "立案告知书", "被证监会调查",
    "财务造假", "虚增收入", "虚增利润", "虚假记载", "误导性陈述", "重大遗漏",
    "行政处罚", "处罚决定书", "罚没", "市场禁入",
    "实控人被调查", "实际控制人被调查", "董事长被调查", "高管被调查",
    "被留置", "监察机关留置",
    "非标准审计意见", "无法表示意见", "否定意见", "审计保留意见", "保留意见的审计",
    "退市风险警示", "资金占用", "违规担保",
)
_GOVERNANCE_NEGATIONS = ("不存在", "未发现", "没有", "否认", "无", "未")


def load_governance_blacklist(
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """读手动黑名单，返回 {code: {name, reason, ...}}；文件缺失/损坏返回空。"""
    path = path or GOVERNANCE_BLACKLIST_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = data.get("blacklist") if isinstance(data, dict) else data
    result: dict[str, dict[str, Any]] = {}
    if isinstance(entries, dict):
        entries = [{"code": code, **(v if isinstance(v, dict) else {"reason": v})}
                   for code, v in entries.items()]
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        code = str(entry.get("code") or "").strip()
        if code:
            result[code] = entry
    return result


def _governance_keyword_hit(text: str) -> str | None:
    """文本命中治理关键词则返回该词；否定语境（无/未/不存在…）的出现不算。"""
    for keyword in GOVERNANCE_KEYWORDS:
        start = 0
        while True:
            idx = text.find(keyword, start)
            if idx < 0:
                break
            prefix = text[max(0, idx - 6):idx]
            if not any(neg in prefix for neg in _GOVERNANCE_NEGATIONS):
                return keyword
            start = idx + len(keyword)
    return None


def governance_exclusion_reason(
    code: str,
    name: str | None = None,
    texts: list[str] | None = None,
    blacklist: dict[str, dict[str, Any]] | None = None,
) -> str | None:
    """命中暴雷/造假硬排除返回原因，否则 None。黑名单优先，其次 ST 名称、关键词。"""
    code = str(code or "")
    if blacklist and code in blacklist:
        entry = blacklist[code]
        return f"手动黑名单：{entry.get('reason') or '暴雷/造假经历'}"
    clean_name = str(name or "").strip().upper()
    if clean_name.startswith(("*ST", "ST")):
        return "ST/退市风险警示股（治理风险硬排除）"
    for text in texts or []:
        keyword = _governance_keyword_hit(str(text or ""))
        if keyword:
            return f"自动检测命中治理关键词「{keyword}」"
    return None


def _governance_news_texts(
    pool_days: dict[str, Any],
    path: Path | None = None,
) -> dict[str, list[str]]:
    """从 global_news.json 收集与个股绑定的新闻文本 {code: [标题+摘要]}。

    个股条目按 code 直接绑定；宏观/快讯只收标题或摘要含公司名称的，
    避免把别家公司的立案新闻误伤到无关股票。文件缺失返回空。
    """
    path = path or GOVERNANCE_NEWS_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    name_to_code: dict[str, str] = {}
    for day in (pool_days or {}).values():
        for stock in day.get("stocks") or []:
            if stock.get("name") and stock.get("code"):
                name_to_code[str(stock["name"])] = str(stock["code"])
    texts: dict[str, list[str]] = defaultdict(list)
    for entry in data.get("stocks") or []:
        code = str(entry.get("code") or "")
        if not code:
            continue
        for item in entry.get("items") or []:
            texts[code].append(f"{item.get('title') or ''} {item.get('summary') or ''}")
    headlines: list[dict[str, Any]] = list(data.get("global_headlines") or [])
    macro = data.get("macro") or {}
    if isinstance(macro, dict):
        for items in macro.values():
            if isinstance(items, list):
                headlines.extend(x for x in items if isinstance(x, dict))
    macro_24h = data.get("macro_24h") or {}
    if isinstance(macro_24h, dict):
        for items in macro_24h.values():
            if isinstance(items, list):
                headlines.extend(x for x in items if isinstance(x, dict))
    for item in headlines:
        text = f"{item.get('title') or ''} {item.get('summary') or ''}"
        for name, code in name_to_code.items():
            if name and name in text:
                texts[code].append(text)
    return dict(texts)


def governance_exclusions(
    pool_days: dict[str, Any],
    *,
    blacklist: dict[str, dict[str, Any]] | None = None,
    news_texts: dict[str, list[str]] | None = None,
    extra_texts: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """汇总全部治理排除 {code: reason}：黑名单 + 涨停池字段 + 新闻 + 额外文本。

    训练/回测与预测共用同一口径：雷股样本不进训练，避免模型学到雷股
    炒作溢价；代价是回测带一点事后黑名单口径，属用户要求的硬过滤。
    """
    if blacklist is None:
        blacklist = load_governance_blacklist()
    if news_texts is None:
        news_texts = _governance_news_texts(pool_days)
    names: dict[str, str] = {}
    pool_texts: dict[str, list[str]] = defaultdict(list)
    for day in (pool_days or {}).values():
        for stock in day.get("stocks") or []:
            code = str(stock.get("code") or "")
            if not code:
                continue
            if stock.get("name"):
                names[code] = str(stock["name"])
            pool_texts[code].append(
                " ".join([str(stock.get("reason") or "")]
                         + [str(r) for r in stock.get("reasons") or []]))
    exclusions: dict[str, str] = {}
    for code in set(names) | set(blacklist) | set(news_texts) | set(extra_texts or {}):
        texts = (pool_texts.get(code) or []) + (news_texts.get(code) or []) \
            + ((extra_texts or {}).get(code) or [])
        reason = governance_exclusion_reason(
            code, names.get(code) or (blacklist.get(code) or {}).get("name"),
            texts, blacklist)
        if reason:
            exclusions[code] = reason
    return exclusions


def _first_limit_minutes(value: Any) -> float | None:
    text = str(value or "").strip()
    parts = text.split(":")
    if len(parts) != 3:
        return None
    try:
        h, m, s = (int(x) for x in parts)
    except ValueError:
        return None
    return max(0.0, (h * 60 + m + s / 60.0) - (9 * 60 + 30))


def _time_to_minutes(value: Any) -> float | None:
    text = str(value or "").strip()
    parts = text.split(":")
    if len(parts) != 3:
        return None
    try:
        h, m, s = (int(x) for x in parts)
    except ValueError:
        return None
    return h * 60 + m + s / 60.0


def catalyst_type(reasons: list[str]) -> str:
    """催化分类：政策/业绩/订单/涨价/重组/股权/题材蹭热点/无明确催化。"""
    text = "+".join(reasons or [])
    if not text.strip():
        return "无明确催化"
    if any(w in text for w in RESTRUCTURE_WORDS):
        return "重组"
    if any(w in text for w in EARNINGS_WORDS):
        return "业绩"
    if any(w in text for w in ORDER_WORDS):
        return "订单"
    if any(w in text for w in PRICE_UP_WORDS):
        return "涨价"
    if any(w in text for w in EQUITY_WORDS):
        return "股权"
    if any(w in text for w in POLICY_WORDS):
        return "政策"
    return "题材"


def catalyst_evidence_level(ctype: str, reasons: list[str], news_score: float | None = None) -> int:
    """证据等级：3=公司公告级（业绩/订单/重组/股权类通常有公告），2=官方政策，
    1=权威媒体/题材标签，0=传闻/无明确催化。有新闻相关度分数时按分数修正。"""
    text = "+".join(reasons or [])
    if any(w in text for w in RUMOR_WORDS) or ctype == "无明确催化":
        level = 0
    elif ctype in ("业绩", "订单", "重组", "股权"):
        level = 3
    elif ctype in ("政策", "涨价"):
        level = 2
    else:
        level = 1
    if news_score is not None:
        if news_score >= 12:
            level = max(level, 2)
        elif news_score < 0:
            level = min(level, 0)
    return level


def emotion_stage(total: int, promotion_rate: float | None, max_board: int) -> tuple[str, int]:
    """情绪阶段粗判：冰点/修复/高潮/退潮，返回 (名称, 编码)。"""
    pr = promotion_rate if promotion_rate is not None else 0.0
    if total >= 80 and max_board >= 5 and pr >= 0.25:
        return "高潮", 3
    if total <= 30 or max_board <= 2:
        return "冰点", 0
    if pr < 0.12 and total < 50:
        return "退潮", 1
    return "修复", 2


# ---------- 收益与成本（纯逻辑，单元测试覆盖） ----------

def net_return_pct(buy_price: float, sell_price: float,
                   commission: float = COMMISSION_RATE,
                   stamp_tax: float = STAMP_TAX_RATE,
                   slippage: float = SLIPPAGE_RATE) -> float:
    """含佣金（双边）、印花税（卖出）、滑点的净收益率（%）。"""
    if not buy_price or buy_price <= 0 or not sell_price:
        return 0.0
    effective_buy = buy_price * (1 + slippage)
    effective_sell = sell_price * (1 - slippage)
    gross = effective_sell / effective_buy
    cost = (1 - commission) * (1 - commission - stamp_tax)
    return round((gross * cost - 1) * 100, 4)


def is_one_word_limit_up(day: dict[str, Any] | None, prev_close: float | None, limit_pct: float = 9.8) -> bool:
    """一字涨停近似判定：开盘即涨停且全天最低价不低于开盘价（买不进）。"""
    if not day or not prev_close:
        return False
    open_p, low_p = _num(day.get("open")), _num(day.get("low"))
    if open_p is None or low_p is None:
        return False
    return open_p >= prev_close * (1 + limit_pct / 100) and low_p >= open_p * 0.999


def is_one_word_limit_down(day: dict[str, Any] | None, prev_close: float | None, limit_pct: float = 9.8) -> bool:
    """一字跌停近似判定：开盘即跌停且全天最高价不高于开盘价（卖不出）。"""
    if not day or not prev_close:
        return False
    open_p, high_p = _num(day.get("open")), _num(day.get("high"))
    if open_p is None or high_p is None:
        return False
    return open_p <= prev_close * (1 - limit_pct / 100) and high_p <= open_p * 1.001


def limit_pct_for_code(code: str) -> float:
    """涨跌幅限制近似：科创板/创业板 20%，北交所 30%，主板 10%（ST 不单独处理）。"""
    if code.startswith(("688", "300", "301")):
        return 19.8
    if code.startswith(("4", "8", "92")):
        return 29.8
    return 9.8


# ---------- 数据抓取与缓存 ----------

def _tx_symbol(code: str) -> str:
    return ("sh" if code[0] in "69" else "bj" if code[0] in "48" else "sz") + code


def fetch_price_history_tx(code: str, start: str, end: str, session: Any = None) -> dict[str, dict[str, float]]:
    """腾讯行情直连日线（不复权），返回 {date: {open, close, high, low, volume}}。"""
    import requests

    getter = session.get if session is not None else requests.get
    resp = getter(
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
        params={"param": f"{_tx_symbol(code)},day,{start},{end},640,"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    node = (payload.get("data") or {}).get(_tx_symbol(code)) or {}
    rows = node.get("day") or node.get("qfqday") or []
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if len(r) < 6:
            continue
        try:
            out[str(r[0])[:10]] = {
                "open": float(r[1]), "close": float(r[2]),
                "high": float(r[3]), "low": float(r[4]), "volume": float(r[5]),
            }
        except (TypeError, ValueError):
            continue
    return out


def load_price_cache(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    if Path(path).exists():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    return {}


def fetch_prices_cached(codes: list[str], start: str, end: str, cache_path: Path,
                        workers: int = 8, pause: float = 0.05) -> dict[str, Any]:
    """批量抓取日线并缓存到文件（断点可续：已缓存且覆盖 end 的股票跳过）。"""
    import requests

    cache = load_price_cache(cache_path)
    todo = [c for c in codes if not (cache.get(c) and max(cache[c]) >= end)]
    errors: list[str] = []
    done = 0

    def job(code: str) -> tuple[str, dict[str, Any] | None, str | None]:
        try:
            with requests.Session() as sess:
                return code, fetch_price_history_tx(code, start, end, sess), None
        except Exception as exc:  # noqa: BLE001
            return code, None, f"{code}: {type(exc).__name__}: {exc}"

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(job, c) for c in todo]
            for fut in as_completed(futures):
                code, rows, err = fut.result()
                done += 1
                if err:
                    errors.append(err)
                elif rows:
                    cache.setdefault(code, {}).update(rows)
                if done % 200 == 0:
                    print(f"[价格缓存] {done}/{len(todo)} 已处理，失败 {len(errors)}", flush=True)
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(cache), encoding="utf-8")
                if pause:
                    time.sleep(pause)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return {"cache": cache, "fetched": len(todo), "errors": errors}


# ---------- 样本与分层特征构建 ----------

def _series(prices: dict[str, Any], code: str) -> list[tuple[str, dict[str, Any]]]:
    raw = (prices or {}).get(code) or {}
    return sorted((str(d)[:10], v) for d, v in raw.items() if isinstance(v, dict))


def _day_at(series: list[tuple[str, dict[str, Any]]], date: str) -> dict[str, Any] | None:
    for d, v in series:
        if d == date:
            return v
    return None


def _future_days(series: list[tuple[str, dict[str, Any]]], date: str, n: int) -> list[tuple[str, dict[str, Any]]]:
    return [(d, v) for d, v in series if d > date][:n]


def _past_days(series: list[tuple[str, dict[str, Any]]], date: str, n: int) -> list[tuple[str, dict[str, Any]]]:
    return [(d, v) for d, v in series if d < date][-n:]


def _ma(values: list[float], n: int) -> float | None:
    vals = [v for v in values if v is not None]
    if len(vals) < n:
        return None
    return sum(vals[-n:]) / n


def ma_convergence_features(closes_hist: list[float], vols_hist: list[float],
                            close_t: float | None, vol_t: float | None,
                            ma_periods: tuple[int, ...] = (30, 60, 120),
                            width_threshold: float = 0.05) -> dict[str, Any]:
    """三特征之1+2：均线粘合（发酵前）与大涨放量突破。

    closes_hist/vols_hist 为 T 日之前日线（不含 T 日，防未来函数）。
    粘合宽度 = (max(MA30,MA60,MA120)-min(...))/当日收盘，取 T-1 日值；
    ma_convergence_days = 截至 T-1 连续 width<5% 的交易日数；
    is_converged = days>=20（粘合满月）：入池要求大涨前三线仍粘合，
    均线已发散的大涨不入池；宽度/天数在池内连续形态特征学习权重，
    is_converged 本身不进特征矩阵。
    volume_vs_convergence = T 日量 / 基准均量（粘合期>=20日用粘合期间均量，
    不足20日用大涨前20日均量作形态基准，保证非粘合样本量比可比）；
    is_breakout = T 日涨幅>=8% 且 1<=volume_vs_convergence<巨量线5倍
    且大涨前三线粘合满月（用户定版入池条件），量比超出1倍部分连续学习。
    量能粘合（用户2027-01-01：量也要看是否粘合，窗口与基准均量同口径，
    只用 T 日之前量，防未来函数）：
    convergence_volume_cv = 粘合期量总体标准差/均量（越小量越平稳粘合）；
    convergence_volume_trend_slope = 粘合期量线性回归斜率/均量（每日相对变化，
    负=量能萎缩、正=量能渐增）；
    recent5_volume_vs_convergence = 近5日均量/基准均量（突破前量能是否已异动）。
    三者全部连续形态特征进第一阶段模型学习权重，不设开关。
    历史不足最长均线周期时 width=None、days=0，不编造。
    ma_periods/width_threshold 仅供诊断口径复用，默认值即用户修正后参数
    （30/60/120、粘合一个月以上；2027-01-01用户明确去掉5日线）。
    """
    closes = [c for c in closes_hist if c]
    width = None
    days = 0
    longest = max(ma_periods)
    if len(closes) >= longest:
        prefix = [0.0]
        for c in closes:
            prefix.append(prefix[-1] + c)
        def _ma_at(i: int, n: int) -> float:
            return (prefix[i + 1] - prefix[i + 1 - n]) / n
        widths: list[float | None] = [None] * len(closes)
        for i in range(longest - 1, len(closes)):
            mas = [_ma_at(i, n) for n in ma_periods]
            widths[i] = (max(mas) - min(mas)) / closes[i] if closes[i] else None
        width = widths[-1]
        for w in reversed(widths):
            if w is not None and w < width_threshold:
                days += 1
            else:
                break
    baseline_days = days if days >= 20 else 20
    conv_vols = [v for v in vols_hist[-baseline_days:] if v]
    conv_avg_vol = sum(conv_vols) / len(conv_vols) if conv_vols else None
    vol_vs = round(vol_t / conv_avg_vol, 4) if vol_t and conv_avg_vol else None
    # 量能粘合形态：粘合期量平稳度/萎缩趋势/突破前近5日量能异动
    vol_cv = vol_slope = recent5_vs = None
    if conv_avg_vol and len(conv_vols) >= 2:
        variance = sum((v - conv_avg_vol) ** 2 for v in conv_vols) / len(conv_vols)
        vol_cv = round(variance ** 0.5 / conv_avg_vol, 4)
        n = len(conv_vols)
        x_mean = (n - 1) / 2
        denom = sum((i - x_mean) ** 2 for i in range(n))
        if denom:
            slope = sum((i - x_mean) * (v - conv_avg_vol)
                        for i, v in enumerate(conv_vols)) / denom
            vol_slope = round(slope / conv_avg_vol, 6)
    recent5_vols = [v for v in vols_hist[-5:] if v]
    if conv_avg_vol and recent5_vols:
        recent5_vs = round(
            sum(recent5_vols) / len(recent5_vols) / conv_avg_vol, 4)
    prev_close = closes[-1] if closes else None
    gain = round((close_t / prev_close - 1) * 100, 4) if close_t and prev_close else None
    is_converged = 1.0 if days >= 20 else 0.0
    # 巨量排除（用户定版）：大涨日量比>=巨量线(5倍)进不了池子，
    # 样本保留打标学习，in_watchpool/is_breakout 为0。
    is_giant_volume = 1.0 if (vol_vs is not None
                              and vol_vs >= GIANT_VOLUME_RATIO) else 0.0
    # 入池要求大涨前30/60/120仍粘合（用户定版）：粘合满月形态成立
    # 才入池，均线已发散的大涨不入池；宽度/天数在池内连续学习权重。
    is_breakout = 1.0 if (gain is not None and gain >= 8.0
                          and vol_vs is not None and vol_vs >= 1.0
                          and not is_giant_volume
                          and is_converged) else 0.0
    return {
        "ma_convergence_width": round(width, 4) if width is not None else None,
        "ma_convergence_days": float(days),
        "is_converged": is_converged,
        "breakout_gain_pct": gain,
        "volume_vs_convergence": vol_vs,
        "convergence_volume_cv": vol_cv,
        "convergence_volume_trend_slope": vol_slope,
        "recent5_volume_vs_convergence": recent5_vs,
        "is_breakout": is_breakout,
        "is_giant_volume": is_giant_volume,
        "convergence_avg_volume": conv_avg_vol,
    }


def watchpool_confirm_status(day_gains_vols: list[tuple[float | None, float | None]]) -> str:
    """观察池确认状态（只作状态字段输出，不进训练特征，防未来泄漏）。

    入池后 2 日内：继续上涨（涨幅>0）或 3%以内微跌承接
    （-3%<=涨幅<=0）即确认；量不设开关，T+1/T+2 量比纯连续特征
    进第二阶段模型学习权重（量小分低、量大分高）。
    输入为 [(当日涨幅%, 当日量/粘合均量), ...]（T+1、T+2 顺序）。
    """
    seen = [g for g, v in day_gains_vols if g is not None]
    if not seen:
        return "pending"
    for gain in seen:
        if gain > 0:
            return "confirmed_continue_up"
        if -3.0 <= gain <= 0:
            return "confirmed_pullback_support"
    return "not_confirmed"


def watchpool_confirm_features(
    t1_gain_pct: float | None, t1_volume_vs: float | None,
    t2_gain_pct: float | None, t2_volume_vs: float | None,
    cum_gain_t1_t2_pct: float | None, watchpool_score: float | None,
    catalyst_authenticity: float | None, true_core_score: float | None,
) -> dict[str, float | None]:
    """第二阶段确认特征（只用 T+1/T+2 量价 + 入池时已知三特征，防未来函数）。

    量比均为当日量/粘合期间均量，与入池突破量比同基准；
    confirm_t2_t1_volume_change_pct = (T+2量/T+1量-1)*100，量能递增为正。
    """
    def _r(v: float | None) -> float | None:
        return round(v, 4) if v is not None else None
    vol_change = ((t2_volume_vs / t1_volume_vs - 1) * 100
                  if t1_volume_vs and t2_volume_vs is not None else None)
    return {
        "confirm_t1_gain_pct": _r(t1_gain_pct),
        "confirm_t1_volume_vs_convergence": _r(t1_volume_vs),
        "confirm_t2_gain_pct": _r(t2_gain_pct),
        "confirm_t2_volume_vs_convergence": _r(t2_volume_vs),
        "confirm_t2_t1_volume_change_pct": _r(vol_change),
        "confirm_cum_gain_t1_t2_pct": _r(cum_gain_t1_t2_pct),
        "confirm_watchpool_score": _r(watchpool_score),
        "confirm_catalyst_authenticity": _r(catalyst_authenticity),
        "confirm_true_core_score": _r(true_core_score),
    }


def confirm_score_formula(features: dict[str, Any]) -> dict[str, Any]:
    """样本不足时的公式版 3 天综合确认分（0-100，逐日涨幅/量比加权）。

    公式：50 + 1.2*clip(T+1涨幅,-10,10) + 1.5*clip(T+2涨幅,-10,10)
    + 3*[(min(T+1量比,4)-1) + (min(T+2量比,4)-1)]（量比=1中性，量小扣分量大加分）
    + 0.05*clip(T+2量/T+1量变化率%,-50,100)
    + 5*clip(观察池评分-3,-1,1) + 10*(催化真实性-0.5) + 10*(真核心分-0.5)，
    缺失项按中性 0 计；T+1~T+2 累计跌幅超 5% 否决，分数上限 20。
    """
    def _clip(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))
    g1 = _num(features.get("confirm_t1_gain_pct"))
    g2 = _num(features.get("confirm_t2_gain_pct"))
    v1 = _num(features.get("confirm_t1_volume_vs_convergence"))
    v2 = _num(features.get("confirm_t2_volume_vs_convergence"))
    cum = _num(features.get("confirm_cum_gain_t1_t2_pct"))
    if g1 is None or g2 is None or v1 is None or v2 is None:
        return {"score": None, "vetoed": False, "status": "pending",
                "components": {}, "note": "T+1/T+2 量价未齐，观察中"}
    components = {
        "base": 50.0,
        "t1_gain": round(1.2 * _clip(g1, -10.0, 10.0), 4),
        "t2_gain": round(1.5 * _clip(g2, -10.0, 10.0), 4),
        "volume": round(3.0 * ((min(v1, 4.0) - 1.0) + (min(v2, 4.0) - 1.0)), 4),
        "t2_t1_volume_change": round(0.05 * _clip(
            _num(features.get("confirm_t2_t1_volume_change_pct")) or 0.0,
            -50.0, 100.0), 4),
        "watchpool_score": round(5.0 * _clip(
            (_num(features.get("confirm_watchpool_score")) or 3.0) - 3.0, -1.0, 1.0), 4),
        "catalyst_authenticity": round(10.0 * (
            (_num(features.get("confirm_catalyst_authenticity")) or 0.5) - 0.5), 4),
        "true_core_score": round(10.0 * (
            (_num(features.get("confirm_true_core_score")) or 0.5) - 0.5), 4),
    }
    score = _clip(sum(components.values()), 0.0, 100.0)
    vetoed = cum is not None and cum < CONFIRM_CUM_DROP_VETO_PCT
    if vetoed:
        score = min(score, 20.0)
    return {"score": round(score, 2), "vetoed": vetoed,
            "status": "vetoed_cumulative_drop" if vetoed else "scored",
            "components": components,
            "note": "累计跌幅超5%否决" if vetoed else "公式版确认分"}


def _confirm_rows(samples: list[dict[str, Any]], *, labeled_only: bool = True,
                  ) -> list[dict[str, Any]]:
    """抽取入池样本的第二阶段行（特征+标签），按入池日期排序。"""
    rows = []
    for s in samples:
        confirm = ((s.get("watchpool") or {}).get("confirm") or {})
        feats = confirm.get("features")
        if not feats:
            continue
        if labeled_only and confirm.get("label_return_pct") is None:
            continue
        rows.append({"date": s.get("date"), "code": s.get("code"),
                     "name": s.get("name"), "features": feats,
                     "label_return_pct": confirm.get("label_return_pct"),
                     "t2_date": confirm.get("score_asof_date"),
                     "label_buy_date": confirm.get("label_buy_date"),
                     "label_sell_date": confirm.get("label_sell_date")})
    return sorted(rows, key=lambda r: (str(r["date"]), str(r["code"])))


def fit_watchpool_confirm_model(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """训练第二阶段确认模型：样本够用逻辑回归，不足公式版兜底并标注。

    标签 = T+3 开盘买、T+4 开盘卖净收益 > 0。调用方须保证训练样本标签
    在打分时点已经实现（label_sell_date <= 打分日），本函数不做时间过滤。
    """
    rows = _confirm_rows(samples)
    labels = [1 if r["label_return_pct"] > 0 else 0 for r in rows]
    pos, neg = sum(labels), len(labels) - sum(labels)
    base = {"feature_names": list(CONFIRM_FEATURES),
            "volume_features": list(CONFIRM_VOLUME_FEATURES),
            "formula_coefficients": dict(CONFIRM_FORMULA_COEFFICIENTS),
            "train_samples": len(rows), "positive_samples": pos,
            "negative_samples": neg,
            "label": "T+3开盘买、T+4开盘卖净收益>0（含成本滑点，一字涨停买不进无标签）",
            "score_asof": "T+2收盘后（入池T为第1天，T+1/T+2为第二/三天）"}
    if len(rows) < CONFIRM_MIN_TRAIN_SAMPLES or min(pos, neg) < CONFIRM_MIN_CLASS_SAMPLES:
        return {**base, "method": "formula", "insufficient_sample": True,
                "note": (f"入池带标签样本仅{len(rows)}只（正{pos}/负{neg}），"
                         f"不足{CONFIRM_MIN_TRAIN_SAMPLES}只训练门槛，公式版兜底，"
                         "分数仅作观察排序不作概率解释")}
    scaler = _fit_scaler(rows, CONFIRM_FEATURES)
    X = [_vector(r, CONFIRM_FEATURES, scaler) for r in rows]
    w, b = _fit_logistic(X, labels, epochs=200 if len(rows) < 1000 else 60)
    feature_weights = {name: round(v, 6)
                       for name, v in zip(CONFIRM_FEATURES, w)}
    return {**base, "method": "logistic", "insufficient_sample": False,
            "scaler": scaler, "weights": [round(v, 6) for v in w],
            "feature_weights": feature_weights,
            "volume_feature_weights": {
                name: feature_weights[name] for name in CONFIRM_VOLUME_FEATURES},
            "bias": round(b, 6),
            "note": "逻辑回归学习T+1/T+2量价确认强度，累计跌幅超5%仍否决封顶20分"}


def predict_watchpool_confirm(model: dict[str, Any],
                              features: dict[str, Any]) -> dict[str, Any]:
    """给单个入池标的打 3 天综合确认分（0-100）；量价未齐返回 pending。"""
    formula = confirm_score_formula(features)
    if formula["score"] is None:
        return {**formula, "method": model.get("method"),
                "insufficient_sample": model.get("insufficient_sample")}
    if model.get("method") == "logistic":
        x = _vector({"features": features}, CONFIRM_FEATURES, model["scaler"])
        prob = _sigmoid(model["bias"] + sum(wj * xj for wj, xj in zip(model["weights"], x)))
        score = round(prob * 100, 2)
        if formula["vetoed"]:
            score = min(score, 20.0)
        return {"score": score, "vetoed": formula["vetoed"],
                "status": formula["status"], "components": formula["components"],
                "method": "logistic", "insufficient_sample": False,
                "note": "逻辑回归确认概率×100" + ("，累计跌幅超5%否决封顶" if formula["vetoed"] else "")}
    return {**formula, "method": "formula",
            "insufficient_sample": model.get("insufficient_sample", True)}


def evaluate_watchpool_confirm(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """第二阶段回测：按入池日期扩展窗口，只用此前已实现标签训练/打分。

    每个样本打分时训练集为入池日期更早且标签卖出日早于本样本入池日的样本，
    严格防未来函数；样本不足阶段自动公式版。公式系数为人工设定，
    历史回测含设计时已知信息偏差，样本积累后以逻辑回归滚动结果为准。
    """
    rows = _confirm_rows(samples)
    scored = []
    # 样本池扩到全市场大涨后入池样本数千级：按250行分块扩展窗口重训，
    # 块内共用块首日期之前已实现标签训练的模型，防未来函数且可扩展。
    for start in range(0, len(rows), 250):
        block = rows[start:start + 250]
        block_date = str(block[0]["date"])
        prior = [{"date": r["date"], "code": r["code"], "name": r["name"],
                  "watchpool": {"confirm": {
                      "features": r["features"],
                      "label_return_pct": r["label_return_pct"]}}}
                 for r in rows
                 if str(r["date"]) < block_date
                 and (r.get("label_sell_date") or "9999") < block_date]
        model = fit_watchpool_confirm_model(prior)
        for row in block:
            pred = predict_watchpool_confirm(model, row["features"])
            if pred["score"] is not None:
                scored.append({**row, "confirm_score": pred["score"],
                               "vetoed": pred["vetoed"], "method": pred["method"]})
    labels = [1 if r["label_return_pct"] > 0 else 0 for r in scored]
    order = sorted(scored, key=lambda r: -r["confirm_score"])
    half = order[:max(1, len(order) // 2)] if order else []
    def _avg(rs: list[dict[str, Any]]) -> float | None:
        return round(sum(r["label_return_pct"] for r in rs) / len(rs), 4) if rs else None
    return {
        "in_watchpool_labeled_samples": len(rows),
        "scored_samples": len(scored),
        "positive_samples": sum(labels),
        "auc": auc_score([r["confirm_score"] for r in scored], labels),
        "avg_label_return_pct": _avg(scored),
        "win_rate_pct": round(sum(labels) / len(labels) * 100, 2) if labels else None,
        "top_half_avg_label_return_pct": _avg(half),
        "top_half_win_rate_pct": (
            round(sum(1 for r in half if r["label_return_pct"] > 0) / len(half) * 100, 2)
            if half else None),
        "vetoed_samples": sum(1 for r in scored if r["vetoed"]),
        "vetoed_avg_label_return_pct": _avg([r for r in scored if r["vetoed"]]),
        "rows": [{"date": r["date"], "code": r["code"], "name": r["name"],
                  "confirm_score": r["confirm_score"], "vetoed": r["vetoed"],
                  "method": r["method"],
                  "label_return_pct": r["label_return_pct"]} for r in scored],
        "note": ("扩展窗口防未来函数；样本不足阶段为公式版，公式系数人工设定"
                 "含设计偏差，结论不可外推，待入池样本积累后逻辑回归复验"),
    }


def _morphology_score(width: float | None, days: float | None,
                      vol_vs: float | None, catalyst_auth: float | None,
                      true_core_score: float | None) -> float:
    """观察池形态分（连续排序分，非开关）：粘合天数/宽度/量比超出部分。

    天数分=min(天数,60)/60，宽度分=clip(1-宽度/20%,0,1)，
    量分=min(max(量比-1,0),2)/2，再加催化真实性(缺失中性0.5)+真核心分。
    """
    days_score = min(days or 0.0, 60.0) / 60.0
    width_score = max(0.0, min(1.0, 1.0 - (width if width is not None else 0.20) / 0.20))
    vol_score = min(max((vol_vs or 1.0) - 1.0, 0.0), 2.0) / 2.0
    return round(days_score + width_score + vol_score
                 + (catalyst_auth if catalyst_auth is not None else 0.5)
                 + (true_core_score or 0.0), 4)


def _watchpool_features(wp: dict[str, Any], catalyst_auth: float | None,
                        true_core_score: float | None,
                        is_true_core: bool) -> dict[str, Any]:
    """三特征入池判定（用户定版）：大涨>=8% + 量>=粘合均量1倍。

    粘合宽度/天数不设满月开关、量比超出1倍部分全部连续形态特征
    进模型学习权重；in_watchpool 只作样本/观察池标记，不进特征矩阵。
    催化真实性/真核心进形态分与模型学习，不作入池门槛。
    """
    vol_vs = wp["volume_vs_convergence"]
    return {
        "ma_convergence_width": wp["ma_convergence_width"],
        "ma_convergence_days": wp["ma_convergence_days"],
        "is_converged": wp["is_converged"],
        "breakout_gain_pct": wp["breakout_gain_pct"],
        "volume_vs_convergence": vol_vs,
        "volume_excess_vs_convergence": (
            round(max(vol_vs - 1.0, 0.0), 4) if vol_vs is not None else None),
        "convergence_volume_cv": wp.get("convergence_volume_cv"),
        "convergence_volume_trend_slope": wp.get(
            "convergence_volume_trend_slope"),
        "recent5_volume_vs_convergence": wp.get(
            "recent5_volume_vs_convergence"),
        "is_breakout": wp["is_breakout"],
        "is_giant_volume": wp.get("is_giant_volume", 0.0),
        "catalyst_authenticity": catalyst_auth,
        "true_core_score": true_core_score,
        "is_true_core": 1.0 if is_true_core else 0.0,
        "watchpool_score": _morphology_score(
            wp["ma_convergence_width"], wp["ma_convergence_days"], vol_vs,
            catalyst_auth, true_core_score),
        "in_watchpool": 1.0 if wp["is_breakout"] else 0.0,
    }


def _watchpool_confirm_detail(
    future: list[tuple[str, dict[str, Any]]],
    close_t: float | None, close1: float | None, close2: float | None,
    conv_avg_vol: float | None, watchpool_score: float | None,
    catalyst_auth: float | None, true_core_score: float | None,
    limit_pct: float,
) -> tuple[str, dict[str, Any]]:
    """入池样本第二阶段确认构造（首板池与全市场大涨池共用，口径一致）。

    future 为 T 日之后日线 [(T+1,...),(T+2,...),(T+3,...),(T+4,...),...]；
    特征只用 T+1/T+2 量价，标签 T+3 开盘买/T+4 开盘卖，防未来函数。
    """
    (d1, day1), (d2, day2) = future[0], future[1]

    def _gain_vol(prev_c, day):
        c, v = _num(day.get("close")), _num(day.get("volume"))
        gain = (c / prev_c - 1) * 100 if c and prev_c else None
        vol_vs = v / conv_avg_vol if v and conv_avg_vol else None
        return gain, vol_vs

    g1 = _gain_vol(close_t, day1)
    g2 = _gain_vol(close1, day2)
    status = watchpool_confirm_status([g1, g2])
    cum = (close2 / close_t - 1) * 100 if close2 and close_t else None
    if cum is not None and cum < CONFIRM_CUM_DROP_VETO_PCT:
        status = "vetoed_cumulative_drop"
    feats = watchpool_confirm_features(
        g1[0], g1[1], g2[0], g2[1], cum,
        watchpool_score, catalyst_auth, true_core_score)
    label_ret, buy3, sell4, buyable3 = None, None, None, None
    if len(future) >= 4:
        (buy3, day3), (sell4, day4) = future[2], future[3]
        open3, close3 = _num(day3.get("open")), _num(day3.get("close"))
        open4 = _num(day4.get("open"))
        buyable3 = not is_one_word_limit_up(day3, close2, limit_pct)
        if buyable3 and open3 and open4:
            sell_open4, prev_c = open4, close3
            if is_one_word_limit_down(day4, close3, limit_pct):
                sell_open4 = None
                for fd, fv in future[3:]:
                    if not is_one_word_limit_down(fv, prev_c, limit_pct):
                        sell4, sell_open4 = fd, _num(fv.get("open"))
                        break
                    prev_c = _num(fv.get("close")) or prev_c
            if sell_open4:
                label_ret = net_return_pct(open3, sell_open4)
    detail = {
        "features": feats,
        "score_asof_date": d2,
        "label_buy_date": buy3, "label_sell_date": sell4,
        "label_buyable": buyable3,
        "label_return_pct": label_ret,
        "label_win": bool(label_ret > 0) if label_ret is not None else None,
        "formula": confirm_score_formula(feats),
    }
    return status, detail


def _empty_confirm_detail() -> dict[str, Any]:
    return {"features": None, "score_asof_date": None,
            "label_buy_date": None, "label_sell_date": None,
            "label_buyable": None, "label_return_pct": None,
            "label_win": None, "formula": None}


def build_big_gain_samples(
    prices: dict[str, Any],
    *,
    names: dict[str, str] | None = None,
    llm_features: dict[str, Any] | None = None,
    governance_blacklist: dict[str, Any] | None = None,
    min_gain_pct: float = 8.0,
    ma_periods: tuple[int, ...] = (30, 60, 120),
) -> list[dict[str, Any]]:
    """全市场大涨样本池（用户 2027-01-01：第一天大涨8个点以上，不是涨停首板）。

    扫描价格缓存全部股票全部交易日：当日涨幅>=min_gain_pct（不要求涨停）
    且量>=粘合均量1倍即一条样本（用户定版样本阈值），粘合宽度/天数与
    量比超出部分连续形态特征学习权重。覆盖范围 = 价格缓存内的股票与日期（非全A股实时全集，
    缓存外股票抓不到，调用方须在报告中注明覆盖）。治理黑名单硬排除。
    非涨停池标的无题材梯队信息，true_core_score=None、is_true_core=0，
    催化真实性取 llm_features 历史（缺失为 None），不编造。
    样本形状与 build_samples 一致（status/return_open_t2_pct/watchpool.confirm），
    第二阶段确认模型直接适用。
    """
    blacklist = governance_blacklist or {}
    samples: list[dict[str, Any]] = []
    for code in sorted(prices or {}):
        code = str(code)
        if code in blacklist:
            continue
        series = _series(prices, code)
        closes = [_num(v.get("close")) for _, v in series]
        vols = [_num(v.get("volume")) or 0 for _, v in series]
        limit_pct = limit_pct_for_code(code)
        for i, (d, day_t) in enumerate(series):
            if i == 0 or not closes[i] or not closes[i - 1]:
                continue
            gain = (closes[i] / closes[i - 1] - 1) * 100
            if gain < min_gain_pct:
                continue
            close_t, vol_t = closes[i], vols[i]
            wp = ma_convergence_features(
                closes[:i], vols[:i], close_t, vol_t, ma_periods=ma_periods)
            if wp["volume_vs_convergence"] is None or wp["volume_vs_convergence"] < 1.0:
                continue  # 样本阈值：大涨>=8% + 量>=粘合均量1倍
            if wp["is_giant_volume"]:
                continue  # 巨量不进池子，学习样本排除巨量大涨日（用户定版）
            llm_norm = _normalize_llm_item(
                ((llm_features or {}).get(d) or {}).get(code))
            catalyst_auth = llm_norm["authenticity_score"] if llm_norm else None
            wp_features = _watchpool_features(wp, catalyst_auth, None, False)
            future = series[i + 1:i + 7]
            status, return_pct, sell_date = "missing_price", None, None
            close1 = close2 = None
            if len(future) >= 2:
                (d1, day1), (d2, day2) = future[0], future[1]
                open1, close1 = _num(day1.get("open")), _num(day1.get("close"))
                open2, close2 = _num(day2.get("open")), _num(day2.get("close"))
                if open1 and open2:
                    if is_one_word_limit_up(day1, close_t, limit_pct):
                        status = "unbuyable_one_word"
                    else:
                        status = "ok"
                        sell_date, sell_open = d2, open2
                        if is_one_word_limit_down(day2, close1, limit_pct):
                            sell_open, prev_c = None, close1
                            for fd, fv in future[1:]:
                                if not is_one_word_limit_down(fv, prev_c, limit_pct):
                                    sell_date, sell_open = fd, _num(fv.get("open"))
                                    break
                                prev_c = _num(fv.get("close")) or prev_c
                        if sell_open:
                            return_pct = net_return_pct(open1, sell_open)
            if wp_features["in_watchpool"] and len(future) >= 2:
                wp_status, wp_detail = _watchpool_confirm_detail(
                    future, close_t, close1, close2,
                    wp["convergence_avg_volume"], wp_features["watchpool_score"],
                    catalyst_auth, None, limit_pct)
            elif wp_features["in_watchpool"]:
                wp_status, wp_detail = "pending", _empty_confirm_detail()
            else:
                wp_status, wp_detail = "not_in_watchpool", _empty_confirm_detail()
            samples.append({
                "date": d, "code": code,
                "name": (names or {}).get(code),
                "theme": None, "source": "big_gain",
                "status": status,
                "close_t": close_t,
                "close_t1": close1,
                "open_t2": _num(future[1][1].get("open")) if len(future) >= 2 else None,
                "sell_date": sell_date,
                "return_open_t2_pct": return_pct,
                "features": {**wp_features, "boards": 0.0},
                "watchpool": {
                    **wp_features,
                    "convergence_avg_volume": wp["convergence_avg_volume"],
                    "confirm_status": wp_status,
                    "confirm": wp_detail,
                },
            })
    return sorted(samples, key=lambda s: (s["date"], s["code"]))


def label_watchpool_entries(
    samples: list[dict[str, Any]], prices: dict[str, Any],
) -> list[dict[str, Any]]:
    """第一天入池标签（用户定版时序）。

    每天观察是否进池子：第一天满足大涨>=8%+量>=粘合均量1倍且非巨量
    即入池打第一天标签；入池后 T+1/T+2 为观察期，观察期内再满足
    不算第一天进、不产生新入池标签；观察期结束（T+3起）重新单独
    评估是否第一天入池。巨量（量比>=5倍）大涨日进不了池子，
    打 giant_volume_excluded 标签且不开启观察期。
    就地给样本 watchpool 写 entry_label/is_first_entry/entry_date，
    返回第一天入池样本列表。
    """
    day_index: dict[str, dict[str, int]] = {}
    for code in prices or {}:
        day_index[str(code)] = {d: i for i, (d, _)
                                in enumerate(_series(prices, str(code)))}
    ordered = sorted(samples, key=lambda s: (str(s["date"]), str(s["code"])))
    last_entry: dict[str, tuple[int, str]] = {}
    entries: list[dict[str, Any]] = []
    for s in ordered:
        code = str(s["code"])
        idx = (day_index.get(code) or {}).get(s["date"])
        wp = s.setdefault("watchpool", {})
        f = s.get("features") or {}
        if f.get("is_giant_volume"):
            wp.update({"entry_label": "giant_volume_excluded",
                       "is_first_entry": False, "entry_date": None})
            continue
        if not f.get("in_watchpool") or idx is None:
            wp.update({"entry_label": "not_in_watchpool",
                       "is_first_entry": False, "entry_date": None})
            continue
        prev_idx, prev_date = last_entry.get(code, (-10 ** 9, None))
        if idx - prev_idx <= 2:
            # 观察期（T+1/T+2）内：不算第一天进，不产生新入池标签
            wp.update({"entry_label": "observation",
                       "is_first_entry": False, "entry_date": prev_date})
            continue
        # 池外或观察期结束重新评估：满足条件即新一轮第一天入池
        last_entry[code] = (idx, s["date"])
        wp.update({"entry_label": "first_entry",
                   "is_first_entry": True, "entry_date": s["date"]})
        entries.append(s)
    return entries


def scan_watchpool_entries(
    prices: dict[str, Any],
    *,
    names: dict[str, str] | None = None,
    governance_blacklist: dict[str, Any] | None = None,
    ma_periods: tuple[int, ...] = (30, 60, 120),
    dedupe_trading_days: int = 2,
) -> list[dict[str, Any]]:
    """全市场扫描观察池第一天入池标的（大涨>=8%+量1倍至巨量线之间）。

    标签口径见 label_watchpool_entries：观察期2天不重复入池，
    观察期结束重新评估，巨量不入池。dedupe_trading_days 保留兼容，
    实际观察期固定2个交易日（T+1/T+2）。
    ma_periods 默认用户修正口径 30/60/120（去掉5日线）。
    """
    samples = build_big_gain_samples(
        prices, names=names, governance_blacklist=governance_blacklist,
        ma_periods=ma_periods)
    entries: list[dict[str, Any]] = []
    for s in label_watchpool_entries(samples, prices):
        f = s["features"]
        entries.append({
            "date": s["date"], "code": s["code"], "name": s.get("name"),
            "entry_label": "first_entry",
            "breakout_gain_pct": f["breakout_gain_pct"],
            "ma_convergence_days": f["ma_convergence_days"],
            "ma_convergence_width": f["ma_convergence_width"],
            "volume_vs_convergence": f["volume_vs_convergence"],
            "is_giant_volume": bool(f.get("is_giant_volume")),
            "convergence_volume_cv": f.get("convergence_volume_cv"),
            "convergence_volume_trend_slope": f.get(
                "convergence_volume_trend_slope"),
            "recent5_volume_vs_convergence": f.get(
                "recent5_volume_vs_convergence"),
            "watchpool_score": f["watchpool_score"],
            "confirm_status": s["watchpool"]["confirm_status"],
            "ma_periods": list(ma_periods),
        })
    return entries


def recommendation_score(base_score: float, *, position_cum_gain_pct: float,
                         days_since_entry: int,
                         current_volume_vs_convergence: float | None,
                         confirm_volume_vs_convergence: float | None,
                         ) -> dict[str, Any]:
    """持续推分数：确认分基础 - 位置/天数/确认量/巨量惩罚。

    纯逻辑回归在历史样本上学到位置动量为正（涨得越多分越高），
    与用户定版"确认日分数最高、之后衰减停推"相反，故位置惩罚
    按用户设计叠加，系数由历史分桶校准（见 GIANT_VOLUME_RATIO 注释）。
    position_cum_gain_pct 用入池以来峰值累计涨幅（单调不回落），
    保证分数随位置抬升衰减；巨量当日连续惩罚 + 硬停推。
    """
    import math
    position_penalty = RECOMMEND_POSITION_PENALTY_PER_PCT * max(
        position_cum_gain_pct - RECOMMEND_POSITION_PENALTY_START_PCT, 0.0)
    days_penalty = RECOMMEND_DAYS_PENALTY_PER_DAY * max(days_since_entry - 2, 0)
    confirm_volume_penalty = RECOMMEND_CONFIRM_VOLUME_PENALTY_PER_UNIT * max(
        (confirm_volume_vs_convergence or 0.0) - 3.0, 0.0)
    cur_vol = current_volume_vs_convergence or 0.0
    giant_penalty = (RECOMMEND_GIANT_PENALTY_PER_DOUBLING
                     * max(math.log2(cur_vol / GIANT_VOLUME_RATIO), 0.0)
                     if cur_vol > 0 else 0.0)
    score = (base_score - position_penalty - days_penalty
             - confirm_volume_penalty - giant_penalty)
    giant_stop = cur_vol >= GIANT_VOLUME_RATIO
    push = score >= RECOMMEND_PUSH_THRESHOLD and not giant_stop
    return {
        "score": round(score, 2), "push": push,
        "stop_reason": ("giant_volume" if giant_stop else
                        None if push else "score_below_threshold"),
        "components": {
            "base_confirm_score": round(base_score, 2),
            "position_penalty": round(position_penalty, 4),
            "days_penalty": round(days_penalty, 4),
            "confirm_volume_penalty": round(confirm_volume_penalty, 4),
            "giant_volume_penalty": round(giant_penalty, 4),
        },
    }


def build_recommendation_rows(
    samples: list[dict[str, Any]], prices: dict[str, Any],
    *, base_scores: dict[tuple[str, str], float] | None = None,
    confirm_model: dict[str, Any] | None = None,
    entry_mode: str = "push",
) -> list[dict[str, Any]]:
    """持续推逐日行：第一天入池 -> 观察2天 -> T+2确认起每天更新分数。

    entry_mode="push"（推送）：第一天标签去重，观察期不重复入池；
    entry_mode="learning"（学习，用户定版）：每天假设第一天进池子
    学习、不去重，巨量大涨日样本已在样本构造时排除。

    每行特征只用当日及之前信息；标签为次日开盘买、再下一日开盘卖
    净收益（一字涨停买不进无标签）。base_scores 为样本外确认分
    {(entry_date, code): score}，缺失时用 confirm_model/公式版打分。
    跟踪至入池后 RECOMMEND_MAX_DAYS_SINCE_ENTRY 个交易日，
    巨量日与停推日保留行供验证停推时点。
    """
    if entry_mode == "learning":
        entries = [s for s in samples
                   if (s.get("features") or {}).get("in_watchpool")]
    else:
        entries = label_watchpool_entries(samples, prices)
    rows: list[dict[str, Any]] = []
    for s in entries:
        code = str(s["code"])
        series = _series(prices, code)
        idx = next((i for i, (d, _) in enumerate(series)
                    if d == s["date"]), None)
        if idx is None or idx + 2 >= len(series):
            continue
        f = s["features"]
        wp = s.get("watchpool") or {}
        conv_avg_vol = wp.get("convergence_avg_volume")
        confirm = wp.get("confirm") or {}
        cf = confirm.get("features") or {}
        if not cf:
            continue
        base = (base_scores or {}).get((s["date"], code))
        if base is None:
            if confirm_model is not None:
                base = predict_watchpool_confirm(confirm_model, cf)["score"]
            else:
                base = confirm_score_formula(cf)["score"]
        if base is None:
            continue
        gain_t = f.get("breakout_gain_pct") or 0.0
        pre_close = s["close_t"] / (1 + gain_t / 100) if s.get("close_t") else None
        if not pre_close:
            continue
        confirm_vol = None
        vols = [cf.get("confirm_t1_volume_vs_convergence"),
                cf.get("confirm_t2_volume_vs_convergence")]
        vols = [v for v in vols if v is not None]
        if vols:
            confirm_vol = sum(vols) / len(vols)
        peak_close = s["close_t"]
        limit_pct = limit_pct_for_code(code)
        for k in range(2, RECOMMEND_MAX_DAYS_SINCE_ENTRY + 1):
            j = idx + k
            if j >= len(series):
                break
            d, day = series[j]
            close = _num(day.get("close"))
            if not close:
                continue
            peak_close = max(peak_close, close)
            prev_close = _num(series[j - 1][1].get("close"))
            cur_vol_vs = (_num(day.get("volume")) / conv_avg_vol
                          if _num(day.get("volume")) and conv_avg_vol else None)
            position_cum = (peak_close / pre_close - 1) * 100
            scored = recommendation_score(
                base, position_cum_gain_pct=position_cum,
                days_since_entry=k,
                current_volume_vs_convergence=cur_vol_vs,
                confirm_volume_vs_convergence=confirm_vol)
            label_ret, buy_date, sell_date = None, None, None
            if j + 2 < len(series):
                buy_date, buy_day = series[j + 1]
                sell_date, sell_day = series[j + 2]
                if not is_one_word_limit_up(buy_day, close, limit_pct):
                    label_ret = net_return_pct(
                        _num(buy_day.get("open")), _num(sell_day.get("open")))
            rows.append({
                "date": d, "entry_date": s["date"], "code": code,
                "name": s.get("name"), "days_since_entry": k,
                "close": close,
                "features": {
                    "recommend_watchpool_score": f.get("watchpool_score"),
                    "recommend_confirm_cum_gain_pct": cf.get(
                        "confirm_cum_gain_t1_t2_pct"),
                    "recommend_confirm_volume_vs_convergence": (
                        round(confirm_vol, 4) if confirm_vol is not None else None),
                    "recommend_position_cum_gain_pct": round(position_cum, 4),
                    "recommend_days_since_entry": float(k),
                    "recommend_current_volume_vs_convergence": (
                        round(cur_vol_vs, 4) if cur_vol_vs is not None else None),
                    "recommend_current_gain_pct": (
                        round((close / prev_close - 1) * 100, 4)
                        if prev_close else None),
                    "recommend_catalyst_authenticity": f.get(
                        "catalyst_authenticity"),
                    "recommend_true_core_score": f.get("true_core_score"),
                },
                "recommend_score": scored["score"],
                "push": scored["push"],
                "stop_reason": scored["stop_reason"],
                "score_components": scored["components"],
                "label_return_pct": label_ret,
                "label_buy_date": buy_date, "label_sell_date": sell_date,
            })
    return sorted(rows, key=lambda r: (r["date"], r["code"], r["entry_date"]))


def fit_recommendation_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """持续推特征逻辑回归（学习权重报告；推送分数用位置惩罚衰减分）。

    如实标注：纯逻辑回归学到的位置权重方向与衰减设计可能相反，
    权重供审查，推送/停推以 recommendation_score 为准。
    """
    labeled = [r for r in rows if r.get("label_return_pct") is not None]
    labels = [1 if r["label_return_pct"] > 0 else 0 for r in labeled]
    base = {"feature_names": list(RECOMMEND_FEATURES),
            "train_samples": len(labeled),
            "positive_samples": sum(labels),
            "negative_samples": len(labels) - sum(labels),
            "label": "次日开盘买、再下一日开盘卖净收益>0",
            "push_threshold": RECOMMEND_PUSH_THRESHOLD,
            "giant_volume_ratio": GIANT_VOLUME_RATIO}
    if len(labeled) < CONFIRM_MIN_TRAIN_SAMPLES or \
            min(sum(labels), len(labels) - sum(labels)) < CONFIRM_MIN_CLASS_SAMPLES:
        return {**base, "method": "insufficient_sample",
                "insufficient_sample": True}
    scaler = _fit_scaler(labeled, RECOMMEND_FEATURES)
    X = [_vector(r, RECOMMEND_FEATURES, scaler) for r in labeled]
    w, b = _fit_logistic(X, labels, epochs=40)
    return {**base, "method": "logistic", "insufficient_sample": False,
            "scaler": scaler, "weights": [round(v, 6) for v in w],
            "feature_weights": {name: round(v, 6) for name, v
                                in zip(RECOMMEND_FEATURES, w)},
            "bias": round(b, 6),
            "note": "逻辑回归权重供审查；推送分数=确认分-位置/天数/巨量惩罚，"
                    "巨量硬停推，分数低于阈值自动停推"}


def evaluate_recommendation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """持续推回测：衰减分数排序能力与推送子集收益（标签次日买再下一日卖）。"""
    labeled = [r for r in rows if r.get("label_return_pct") is not None]
    labels = [1 if r["label_return_pct"] > 0 else 0 for r in labeled]
    order = sorted(labeled, key=lambda r: -r["recommend_score"])
    pushed = [r for r in labeled if r.get("push")]
    def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        if not rs:
            return {"samples": 0, "avg_label_return_pct": None,
                    "win_rate_pct": None}
        return {"samples": len(rs),
                "avg_label_return_pct": round(
                    sum(r["label_return_pct"] for r in rs) / len(rs), 4),
                "win_rate_pct": round(
                    sum(1 for r in rs if r["label_return_pct"] > 0)
                    / len(rs) * 100, 2)}
    return {
        "rows": len(rows), "labeled_rows": len(labeled),
        "auc": auc_score([r["recommend_score"] for r in labeled], labels),
        "all": _stats(labeled),
        "top20pct": _stats(order[:max(1, len(order) // 5)] if order else []),
        "pushed": _stats(pushed),
        "giant_volume_stop_rows": sum(
            1 for r in rows if r.get("stop_reason") == "giant_volume"),
        "push_threshold": RECOMMEND_PUSH_THRESHOLD,
        "giant_volume_ratio": GIANT_VOLUME_RATIO,
        "note": "分数=确认分-位置/天数/确认量/巨量惩罚；巨量硬停推；"
                "惩罚系数按历史分桶校准，含设计偏差，不可外推",
    }


def simple_rule_confirm_day(gain_pct: float | None,
                            volume_vs_baseline: float | None,
                            is_one_word: bool) -> dict[str, Any]:
    """简化规则确认日判定：放量大涨或者微跌，一字板不看量。

    放量=量比基准均量>=1倍（连续特征，判定只用门槛）；
    大涨=涨幅>0，微跌=-3%<=涨幅<=0；一字涨停免量直接确认。
    """
    if gain_pct is None:
        return {"confirmed": False, "kind": "missing", "volume_exempt": False}
    if is_one_word:
        return {"confirmed": True, "kind": "one_word_limit_up",
                "volume_exempt": True}
    volume_ok = (volume_vs_baseline is not None
                 and volume_vs_baseline > SIMPLE_RULE_VOLUME_RATIO_MIN)
    if gain_pct > 0:
        kind = "volume_up" if volume_ok else "up_without_volume"
    elif gain_pct >= SIMPLE_RULE_PULLBACK_MIN_PCT:
        kind = "volume_pullback" if volume_ok else "pullback_without_volume"
    else:
        kind = "drop_too_deep"
    return {"confirmed": bool(volume_ok and kind in
                              ("volume_up", "volume_pullback")),
            "kind": kind, "volume_exempt": False}


def build_simple_rule_rows(
    prices: dict[str, Any],
    *,
    names: dict[str, str] | None = None,
    governance_blacklist: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """简化规则版逐入池行（用户2027-01-01定版）。

    第一天大涨>=8%放量入池，第二天第三天持续放量大涨或者微跌确认，
    两天都确认才推送（push_date=T+2）。三天量均须大于入池前10天均量，
    任一天量比前10天均量>=5倍巨量直接放弃，一字板不看量。
    不要形态（用户2027-01-01定版）：均线粘合等形态特征不计算、
    不记录、不进推送决策。推送去重：入池后观察期2天内不重复
    入池，期满重新评估（与形态版推送标签同口径）。
    标签=T+3开盘买、T+4开盘卖净收益（一字涨停买不进无标签，
    一字跌停卖出顺延），与形态模型确认标签同口径可直接对比。
    治理黑名单硬排除。覆盖=价格缓存内股票/日期。
    """
    blacklist = governance_blacklist or {}
    rows: list[dict[str, Any]] = []
    for code in sorted(prices or {}):
        code = str(code)
        if code in blacklist:
            continue
        series = _series(prices, code)
        closes = [_num(v.get("close")) for _, v in series]
        vols = [_num(v.get("volume")) or 0 for _, v in series]
        limit_pct = limit_pct_for_code(code)
        last_entry_idx = -10 ** 9
        for i, (d, day_t) in enumerate(series):
            if i == 0 or not closes[i] or not closes[i - 1]:
                continue
            gain = (closes[i] / closes[i - 1] - 1) * 100
            if gain < SIMPLE_RULE_ENTRY_GAIN_PCT:
                continue
            if i - last_entry_idx <= 2:
                continue  # 观察期不重复入池
            prior10 = [v for v in vols[max(0, i - 10):i] if v]
            baseline_vol = (sum(prior10) / len(prior10)) if prior10 else None
            vol_vs = (vols[i] / baseline_vol
                      if vols[i] and baseline_vol else None)
            one_word = is_one_word_limit_up(day_t, closes[i - 1], limit_pct)
            if vol_vs is not None and vol_vs >= GIANT_VOLUME_RATIO \
                    and not one_word:
                continue  # 巨量不入池
            if not one_word and (vol_vs is None
                                 or vol_vs <= SIMPLE_RULE_VOLUME_RATIO_MIN):
                continue  # 第一天量须大于前10天均量（一字板不看量）
            last_entry_idx = i
            confirm_days = []
            for k in (1, 2):
                j = i + k
                if j >= len(series) or not closes[j] or not closes[j - 1]:
                    confirm_days.append(None)
                    continue
                d_k, day_k = series[j]
                gain_k = (closes[j] / closes[j - 1] - 1) * 100
                vol_vs_k = (vols[j] / baseline_vol
                            if vols[j] and baseline_vol else None)
                verdict = simple_rule_confirm_day(
                    gain_k, vol_vs_k,
                    is_one_word_limit_up(day_k, closes[j - 1], limit_pct))
                if (vol_vs_k is not None and vol_vs_k >= GIANT_VOLUME_RATIO
                        and not verdict["volume_exempt"]):
                    verdict = {"confirmed": False, "kind": "giant_volume_abandon",
                               "volume_exempt": False}
                confirm_days.append({
                    "date": d_k, "gain_pct": round(gain_k, 4),
                    "volume_vs_baseline": (round(vol_vs_k, 4)
                                           if vol_vs_k is not None else None),
                    **verdict,
                })
            confirmed = all(c and c["confirmed"] for c in confirm_days)
            push_date = confirm_days[1]["date"] if confirmed else None
            label_ret, buy_date, sell_date, buyable = None, None, None, None
            if confirmed and i + 4 < len(series):
                buy_date, buy_day = series[i + 3]
                sell_date, sell_day = series[i + 4]
                buyable = not is_one_word_limit_up(
                    buy_day, closes[i + 2], limit_pct)
                if buyable:
                    sell_open, prev_c = _num(sell_day.get("open")), closes[i + 3]
                    if is_one_word_limit_down(sell_day, closes[i + 3],
                                              limit_pct):
                        sell_open = None
                        for fd, fv in series[i + 4:]:
                            if not is_one_word_limit_down(fv, prev_c,
                                                          limit_pct):
                                sell_date, sell_open = fd, _num(fv.get("open"))
                                break
                            prev_c = _num(fv.get("close")) or prev_c
                    if sell_open:
                        label_ret = net_return_pct(
                            _num(buy_day.get("open")), sell_open)
            rows.append({
                "entry_date": d, "code": code,
                "name": (names or {}).get(code),
                "entry_gain_pct": round(gain, 4),
                "entry_volume_vs_baseline": vol_vs,
                "entry_one_word": one_word,
                "volume_baseline_prior10": baseline_vol,
                "confirm_days": confirm_days,
                "confirmed": confirmed,
                "push_date": push_date,
                "label_buy_date": buy_date if confirmed else None,
                "label_sell_date": sell_date if confirmed else None,
                "label_buyable": buyable,
                "label_return_pct": label_ret,
            })
    return sorted(rows, key=lambda r: (r["entry_date"], r["code"]))


def overlay_news_sector(rows, predictions_by_code=None, llm_by_code=None):
    """规则版推送叠加新闻与板块发酵（用户2027-01-01定版）。

    模型只给规则确认清单并附催化/梯队/真核心证据字段，最终是否推送
    由 Muse 手动校准全球新闻发酵与真核心后决定；无新闻发酵证据或
    非真核心默认降级标注，不直接推。校准前状态一律 pending，
    不编造新闻结论。
    """
    preds = predictions_by_code or {}
    llms = llm_by_code or {}
    out = []
    for r in rows or []:
        code = str(r.get("code"))
        pred = preds.get(code) or {}
        llm = llms.get(code) or pred.get("llm_catalyst") or {}
        authenticity = llm.get("authenticity_score", pred.get("catalyst_authenticity"))
        is_core = bool(pred.get("is_true_core"))
        reasons = []
        if authenticity is None:
            reasons.append("无催化真实性记录，待查全球新闻发酵")
        elif authenticity < 0.5:
            reasons.append("催化真实性低，新闻发酵证据弱")
        if llm.get("is_rumor"):
            reasons.append("催化为传闻未证实")
        if not pred:
            reasons.append("不在当日涨停池，无板块梯队/核心判定，待手动校准")
        elif not is_core:
            reasons.append("非真核心判定，板块发酵时不推后排")
        stage = pred.get("theme_stage")
        if stage and any(k in str(stage) for k in ("扩散", "退潮")):
            reasons.append(f"板块阶段{stage}，扩散/退潮危险")
        out.append({**r, "news_sector_overlay": {
            "catalyst_authenticity": authenticity,
            "catalyst_type": llm.get("catalyst_type"),
            "evidence_level": llm.get("evidence_level"),
            "business_relevance": llm.get("business_relevance"),
            "is_rumor": llm.get("is_rumor"),
            "catalyst_reason": llm.get("reason"),
            "global_news_fermentation": "pending_muse_manual_check",
            "sector_theme": pred.get("theme") or pred.get("concept"),
            "sector_stage": stage,
            "fermentation_scope": pred.get("fermentation_scope"),
            "ladder_role": pred.get("role"),
            "true_core_score": pred.get("true_core_score"),
            "is_true_core": is_core,
            "calibration_status": "pending_muse_manual_calibration",
            "push_decision": "pending_calibration",
            "downgrade_reasons": reasons,
        }})
    return out

def evaluate_simple_rule(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """简化规则回测：入池->确认推送样本量/胜率/收益（标签同形态版）。"""
    pushed = [r for r in rows if r.get("confirmed")]
    labeled = [r for r in pushed if r.get("label_return_pct") is not None]
    def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        if not rs:
            return {"samples": 0, "avg_label_return_pct": None,
                    "win_rate_pct": None}
        return {"samples": len(rs),
                "avg_label_return_pct": round(
                    sum(r["label_return_pct"] for r in rs) / len(rs), 4),
                "win_rate_pct": round(
                    sum(1 for r in rs if r["label_return_pct"] > 0)
                    / len(rs) * 100, 2)}
    return {
        "definition": "不要形态:第一天大涨>=8%放量入池,第二天第三天"
                      "持续放量大涨(涨幅>0)或者微跌(-3%<=涨幅<=0)确认;"
                      "三天量均大于入池前10天均量,任一天量比>=5倍巨量"
                      "直接放弃,一字板不看量;两天都确认T+2收盘推送,"
                      "叠加新闻发酵板块核心校准后才推,"
                      "标签T+3开盘买T+4开盘卖净收益",
        "entries": len(rows),
        "confirmed_pushes": len(pushed),
        "confirm_rate_pct": (round(len(pushed) / len(rows) * 100, 2)
                             if rows else None),
        "unbuyable_pushes": sum(1 for r in pushed
                                if r.get("label_buyable") is False),
        "pushed_labeled": _stats(labeled),
        "note": "覆盖=价格缓存内股票/日期,非全A股实时全集;规则参数为用户"
                "定版,回测含设计时已知信息,不可外推",
    }


def _recommendation_report(samples: list[dict[str, Any]],
                           prices: dict[str, Any],
                           confirm_eval: dict[str, Any] | None = None,
                           ) -> dict[str, Any]:
    """回测用持续推报告：基础分取第二阶段扩展窗口样本外确认分。"""
    if confirm_eval is None:
        confirm_eval = evaluate_watchpool_confirm(samples)
    base_scores = {(r["date"], str(r["code"])): r["confirm_score"]
                   for r in confirm_eval.get("rows") or []}
    learning_rows = build_recommendation_rows(
        samples, prices, base_scores=base_scores, entry_mode="learning")
    push_rows = build_recommendation_rows(
        samples, prices, base_scores=base_scores, entry_mode="push")
    return {
        "definition": "学习:每天假设第一天进池子不去重、巨量样本排除、"
                      "入池要求大涨前30/60/120粘合满月;推送:第一天入池"
                      "→观察2天确认→T+2起持续推，分数=确认分-位置/天数/"
                      "确认量/巨量惩罚，巨量硬停推、低于阈值自动停推",
        "model": fit_recommendation_model(learning_rows),
        "backtest": evaluate_recommendation(learning_rows),
        "learning_rows_total": len(learning_rows),
        "push_rows_total": len(push_rows),
    }


def _linreg_slope_pct(values: list[float]) -> float | None:
    """线性回归斜率（每日涨幅%，相对均价），衡量趋势方向与强度。"""
    vals = [v for v in values if v is not None and v > 0]
    if len(vals) < 10:
        return None
    n = len(vals)
    x_mean = (n - 1) / 2
    y_mean = sum(vals) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0 or y_mean == 0:
        return None
    slope = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(vals)) / denom
    return round(slope / y_mean * 100, 4)


def _range_position(close: float, highs: list[float], lows: list[float]) -> float | None:
    if not highs or not lows:
        return None
    hi, lo = max(highs), min(lows)
    if hi <= lo:
        return None
    return round((close - lo) / (hi - lo) * 100, 2)


def _stock_amount(stock: dict[str, Any]) -> float:
    """当日成交额：优先池内真实成交额字段；无字段时以流通市值×换手率近似。

    注意：近似式只是成交额的数据兜底，核心判定本身不看市值（用户
    2026-12-30：不看市值，大市值不等于核心）。
    """
    for key in ("amount", "turnover_amount", "amount_yuan", "deal_amount"):
        val = _num(stock.get(key))
        if val:
            return val
    cap, turn = _num(stock.get("float_market_cap")), _num(stock.get("turnover_rate"))
    return cap * turn / 100 if cap and turn else 0.0


# 个股自身催化类型（公司公告/订单/业绩/重组/股权）vs 板块驱动类型
INDIVIDUAL_CATALYST_TYPES = {"订单", "业绩", "重组", "股权"}
SECTOR_CATALYST_TYPES = {"政策", "涨价"}


def fermentation_scope(theme_count: int, llm_item: dict[str, Any] | None) -> dict[str, Any]:
    """发酵归属判定（用户2026-12-30）：先看发酵和个股相关还是和板块相关。

    - 板块发酵：题材多家涨停形成梯队，或催化本身是政策/涨价等板块
      驱动——找板块核心/正宗标的，非核心概念股（尤其扩散期）扣分提醒。
    - 个股发酵：题材无梯队且催化是公司自身公告/订单/业绩/重组/股权
      且证据强——个股本身就是标的，不找板块核心、不因独苗扣分。
    - 无梯队且无明确强催化：归个股发酵但 strong=False，独苗仍扣分
      （与蹭板块扩散的跟风区分：前者是无催化独苗，后者走扩散扣分）。
    """
    item = _normalize_llm_item(llm_item) if llm_item else None
    ctype = (item or {}).get("catalyst_type") or ""
    evidence = (item or {}).get("evidence_level") or 0.0
    authenticity = (item or {}).get("authenticity_score") or 0.0
    strong_individual = bool(
        item and ctype in INDIVIDUAL_CATALYST_TYPES and evidence >= 2
        and not item.get("is_rumor") and authenticity >= 0.45)
    if theme_count >= 3:
        return {"scope": "板块发酵", "strong_individual": False,
                "basis": f"题材{theme_count}家涨停形成梯队，板块发酵找核心/正宗标的"}
    if strong_individual:
        return {"scope": "个股发酵", "strong_individual": True,
                "basis": f"题材仅{theme_count}家无梯队，催化为公司自身{ctype}"
                         f"(证据等级{evidence:.0f})，个股本身即标的"}
    if item and ctype in SECTOR_CATALYST_TYPES and evidence >= 2:
        return {"scope": "板块发酵", "strong_individual": False,
                "basis": f"催化为{ctype}等板块驱动，题材仅{theme_count}家梯队未形成"}
    return {"scope": "个股发酵", "strong_individual": False,
            "basis": f"题材仅{theme_count}家无梯队且无明确强催化，独苗仍扣分"}


THEME_STAGE_LABELS = {-1.0: "独苗", 0.0: "启动", 1.0: "发酵",
                      2.0: "扩散", 3.0: "退潮"}


def theme_stage(theme_today: int, theme_prev: int, streak: int,
                follower_ratio: float | None, cum_10d: int,
                series: list[int]) -> tuple[str, float]:
    """板块阶段判定（用户2026-12-30：板块阶段很重要，扩散期概念股危险）。

    只用可得数据：题材涨停家数及变化、连续活跃天数（家数>=2）、
    后排/跟风占比（首板占比）、近10日累计涨停家数（板块累计热度代理，
    无板块指数累计涨幅数据时以此近似，不编造）。
    启动：刚活跃/家数跳升；发酵：活跃2-3天、家数增长、梯队形成；
    扩散：活跃>=3天且家数多、后排首板占比高——垃圾股都涨停了，
    是退潮前兆；退潮：家数明显收缩。题材仅1家为独苗（另行扣分）。
    """
    if theme_today <= 1:
        return "独苗", -1.0
    follower = follower_ratio if follower_ratio is not None else 0.0
    peak_10d = max(series) if series else theme_today
    # 退潮：家数较昨日或近10日峰值明显收缩
    if (theme_prev >= 4 and theme_today <= theme_prev * 0.6) or (
            peak_10d >= 8 and theme_today <= peak_10d * 0.5 and streak >= 3):
        return "退潮", 3.0
    # 扩散：炒了多日 + 家数多 + 后排首板占比高（概念股普涨）
    if streak >= 3 and theme_today >= 6 and follower >= 0.75:
        return "扩散", 2.0
    if streak >= 4 and theme_today >= 5 and cum_10d >= 25:
        return "扩散", 2.0
    # 启动：本轮刚活跃，或家数从无到有跳升
    if streak <= 1 or (theme_prev <= 1 and theme_today >= 3):
        return "启动", 0.0
    return "发酵", 1.0


def seal_quality_score(stock: dict[str, Any]) -> float:
    """封板质量分 0-1（用户2026-12-30：封板质量没进模型是重大问题）。

    数据字段（涨停池真实字段）：open_times 开板次数、
    last_limit_up_time 最终封板时间、seal_amount 收盘封单金额、
    seal_to_cap_pct 封单/流通市值。构成：开板次数40%（零开板=1，
    每多开一次明显降）+ 最终封板时间30%（越早封死越强，13:33才
    封死明显弱）+ 锁筹强度30%（封单/成交额比，早封大封单小成交额
    是锁筹不是没承接）。字段缺失时该项中性0.5，不编造。
    注意：这是封板质量维度，不是"第一个封板=龙头"——核心判定仍
    与正宗度/成交地位/趋势一起看。
    """
    open_times = _num(stock.get("open_times"))
    if open_times is None:
        open_part = 0.5
    else:
        open_part = {0: 1.0, 1: 0.7, 2: 0.45, 3: 0.25}.get(int(open_times), 0.1)
    last_min = _first_limit_minutes(stock.get("last_limit_up_time"))
    if last_min is None:
        last_min = _first_limit_minutes(stock.get("first_limit_up_time"))
    if last_min is None:
        time_part = 0.5
    elif last_min <= 30:
        time_part = 1.0
    elif last_min <= 120:
        time_part = 0.8
    elif last_min <= 210:
        time_part = 0.55
    elif last_min <= 270:
        time_part = 0.35
    else:
        time_part = 0.15
    seal = _num(stock.get("seal_amount"))
    amount = _stock_amount(stock)
    seal_to_cap = _num(stock.get("seal_to_cap_pct"))
    lock_candidates = []
    if seal and amount:
        ratio = seal / amount
        lock_candidates.append(
            1.0 if ratio >= 5 else 0.85 if ratio >= 2 else 0.7 if ratio >= 1
            else 0.55 if ratio >= 0.5 else 0.4 if ratio >= 0.2 else 0.25)
    if seal_to_cap is not None:
        lock_candidates.append(
            1.0 if seal_to_cap >= 3 else 0.85 if seal_to_cap >= 1.5
            else 0.7 if seal_to_cap >= 0.8 else 0.55 if seal_to_cap >= 0.4
            else 0.35)
    lock_part = max(lock_candidates) if lock_candidates else 0.5
    return round(0.40 * open_part + 0.30 * time_part + 0.30 * lock_part, 4)


def _core_score(stock: dict[str, Any], members: list[dict[str, Any]],
                prices: dict[str, Any], date: str,
                llm_item: dict[str, Any] | None) -> float:
    """板块核心分（0-1）：龙头=相关板块核心标的，与封板先后无关。

    构成（用户2026-12-30定义）：题材归属正宗度 20% + 成交地位
    （成交额+封单）题材内分位 30% + 趋势位置（近20日涨幅）25%
    + 封板质量 25%（开板次数/最终封板时间/锁筹强度）。不看市值（用户补充：
    大市值不等于核心），市值不进核心分、同分也不以市值优先。
    业绩权重压低（用户补充）：盈利/题材营收占比低不否定核心地位
    （电科网安亏损、吉大正元零PQC营收仍是核心），正宗度设下限，
    核心主要看正宗度、成交地位、趋势与资金认可；造假/暴雷/
    被留置仍走治理硬排除，不在核心分里打折。无 LLM 分析时正宗度
    中性 0.5，不编造。
    连板数不参与核心判定；封板先后本身不决定龙头，但封板质量
    （零开板直线板 vs 多次开板晚封）是核心判定的一个维度。
    局限：只能在当日涨停池成员内判定，未涨停的核心中军（如电科网安
    不涨停时）不在池内，无法被标为龙头——这是数据源缺口，非定义问题。
    """
    item = _normalize_llm_item(llm_item) if llm_item else None
    authenticity = item["authenticity_score"] if item else 0.5
    # 成交地位用"成交额+封单"：早封大封单锁筹的票成交额小是买不到，
    # 不是没承接（中铝国际型），封单本身就是资金认可，不许惩罚锁筹。
    def _effective_amount(x: dict[str, Any]) -> float:
        return _stock_amount(x) + (_num(x.get("seal_amount")) or 0.0)
    amounts = sorted(_effective_amount(x) for x in members)
    amount = _effective_amount(stock)
    amount_pct = (sum(1 for a in amounts if a <= amount) / len(amounts)) if amounts else 0.5
    series = _series(prices, str(stock.get("code") or ""))
    closes = [_num(v.get("close")) for d_, v in series if d_ <= date]
    closes = [c for c in closes if c]
    if len(closes) >= 21 and closes[-21]:
        ret20 = (closes[-1] / closes[-21] - 1) * 100
        trend = (max(-10.0, min(50.0, ret20)) + 10.0) / 60.0
    else:
        trend = 0.5  # 历史日线不足时中性，不编造趋势
    # 正宗度下限 0.3：营收占比低/亏损不把核心分打穿
    authenticity_adj = 0.3 + 0.7 * authenticity
    return round(0.20 * authenticity_adj + 0.30 * amount_pct
                 + 0.25 * trend + 0.25 * seal_quality_score(stock), 4)


def build_samples(
    pool_days: dict[str, Any],
    prices: dict[str, Any],
    *,
    lhb: dict[str, Any] | None = None,
    news_scores: dict[str, Any] | None = None,
    valuation_pct: dict[str, Any] | None = None,
    limit_down_counts: dict[str, int] | None = None,
    llm_features: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """从涨停池历史 + 日线构建追涨停样本（每只 T 日涨停股一条）。

    lhb/news_scores/valuation_pct/limit_down_counts 为预留接口：
    传入 {date: {code: {...}}} 结构即可填充对应特征，默认 None 时特征留空。
    样本包含特征、T+1/T+2 价格与各变体净收益；买不进/数据缺失单独标注。
    """
    dates = sorted(pool_days or {})
    date_index = {d: i for i, d in enumerate(dates)}
    # 题材每日涨停家数（主原因 = reasons[0]）
    theme_counts: dict[str, Counter] = {}
    for d in dates:
        counter: Counter = Counter()
        for s in pool_days[d].get("stocks") or []:
            reasons = s.get("reasons") or []
            if reasons:
                counter[reasons[0]] += 1
        theme_counts[d] = counter
    # 个股历史涨停事件（股性特征，只用 T 日之前的数据，防未来函数）
    events_by_code: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for d in dates:
        for s in pool_days[d].get("stocks") or []:
            events_by_code[str(s.get("code"))].append((d, s))

    samples: list[dict[str, Any]] = []
    for idx, d in enumerate(dates):
        stocks = pool_days[d].get("stocks") or []
        if not stocks:
            continue
        prev_date = dates[idx - 1] if idx > 0 else None
        prev_codes = {str(s.get("code")) for s in (pool_days[prev_date].get("stocks") or [])} if prev_date else set()
        today_codes = {str(s.get("code")) for s in stocks}
        max_board = max((int(_num(s.get("boards")) or 0) for s in stocks), default=0)
        prev_max_board = (
            max((int(_num(s.get("boards")) or 0) for s in pool_days[prev_date].get("stocks") or []), default=0)
            if prev_date else 0
        )
        promotion_rate = (len(prev_codes & today_codes) / len(prev_codes)) if prev_codes else None
        # 昨日涨停股今日平均溢价（赚钱效应）
        yesterday_premiums = []
        if prev_date:
            for s in pool_days[prev_date].get("stocks") or []:
                code = str(s.get("code"))
                series = _series(prices, code)
                prev_day = _day_at(series, prev_date)
                today_day = _day_at(series, d)
                if prev_day and today_day and _num(prev_day.get("close")):
                    yesterday_premiums.append((_num(today_day.get("open")) / _num(prev_day.get("close")) - 1) * 100)
        yesterday_premium_avg = (
            round(sum(yesterday_premiums) / len(yesterday_premiums), 4) if yesterday_premiums else None
        )
        stage_name, stage_code = emotion_stage(len(stocks), promotion_rate, max_board)
        # 题材核心判定：龙头=板块核心标的（核心分最高且达门槛），
        # 与是不是第一个涨停无关；题材只有1家=独苗，永不标龙头。
        theme_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in stocks:
            reasons = s.get("reasons") or []
            if reasons:
                theme_members[reasons[0]].append(s)
        llm_day = ((llm_features or {}).get(d) or {})
        theme_core: dict[str, dict[str, Any]] = {}
        for theme, members in theme_members.items():
            scored = [
                (s, _core_score(s, members, prices, d, llm_day.get(str(s.get("code")))))
                for s in members
            ]
            # 同分时以成交额大者优先（成交地位），不看市值、不看封板先后
            ordered = sorted(
                scored,
                key=lambda x: (-x[1], -_stock_amount(x[0]),
                               str(x[0].get("code") or "")),
            )
            lone = len(members) == 1
            for rank, (s, score) in enumerate(ordered, start=1):
                is_core = (not lone) and rank == 1 and score >= 0.45
                if lone:
                    role_code = -1.0  # 独苗
                elif is_core:
                    role_code = 2.0   # 龙头（核心标的）
                elif rank <= 3 and score >= 0.35:
                    role_code = 1.0   # 前排
                else:
                    role_code = 0.0   # 跟风
                scope = fermentation_scope(
                    len(members), llm_day.get(str(s.get("code"))))
                theme_core[str(s.get("code"))] = {
                    "rank": rank, "core_score": score, "is_core": is_core,
                    "role_code": role_code, "is_lone": lone,
                    "core_stock": ordered[0][0] if not lone else {},
                    "fermentation_scope": scope["scope"],
                    "fermentation_basis": scope["basis"],
                    "individual_catalyst_strong": scope["strong_individual"],
                }

        for s in stocks:
            code = str(s.get("code") or "")
            if not code:
                continue
            series = _series(prices, code)
            day_t = _day_at(series, d)
            future = _future_days(series, d, 6)
            if not day_t or len(future) < 2:
                samples.append({"date": d, "code": code, "name": s.get("name"),
                                "status": "missing_price", "features": {}})
                continue
            (d1, day1), (d2, day2) = future[0], future[1]
            close_t = _num(day_t.get("close"))
            open1, close1 = _num(day1.get("open")), _num(day1.get("close"))
            open2, close2 = _num(day2.get("open")), _num(day2.get("close"))
            if not close_t or not open1 or not open2:
                samples.append({"date": d, "code": code, "name": s.get("name"),
                                "status": "missing_price", "features": {}})
                continue
            limit_pct = limit_pct_for_code(code)
            buyable = not is_one_word_limit_up(day1, close_t, limit_pct)
            # T+2 一字跌停卖不出：顺延到下一个可卖日开盘
            sell_day, sell_open, sell_delayed = d2, open2, False
            if is_one_word_limit_down(day2, close1, limit_pct):
                sell_delayed = True
                prev_close = close1
                sell_open = None
                for fd, fv in future[1:]:
                    if not is_one_word_limit_down(fv, prev_close, limit_pct):
                        sell_day, sell_open = fd, _num(fv.get("open"))
                        break
                    prev_close = _num(fv.get("close")) or prev_close
            reasons = list(s.get("reasons") or [])
            theme = reasons[0] if reasons else ""
            core_info = theme_core.get(code) or {}
            rank = core_info.get("rank")
            leader = core_info.get("core_stock") or {}  # 板块核心标的（非首封股）
            # 题材生命周期：连续活跃天数（家数>=2 视为活跃）与家数环比
            streak = 0
            for back in range(idx, -1, -1):
                if theme_counts[dates[back]].get(theme, 0) >= 2:
                    streak += 1
                else:
                    break
            theme_today = theme_counts[d].get(theme, 0)
            theme_prev = theme_counts[prev_date].get(theme, 0) if prev_date else 0
            theme_5d = [theme_counts[dates[j]].get(theme, 0) for j in range(max(0, idx - 4), idx + 1)]
            # 股性：T 日之前的历史涨停事件
            hist_events = [(ed, es) for ed, es in events_by_code.get(code, []) if ed < d]
            hist_20 = [(ed, es) for ed, es in hist_events if date_index[d] - date_index[ed] <= 20]
            hist_60 = [(ed, es) for ed, es in hist_events if date_index[d] - date_index[ed] <= 60]
            hist_premiums, hist_chase, hist_promoted, hist_opened = [], [], [], []
            for ed, es in hist_events:
                e_idx = date_index[ed]
                next_pool_date = dates[e_idx + 1] if e_idx + 1 < len(dates) else None
                if next_pool_date:
                    hist_promoted.append(code in {str(x.get("code")) for x in pool_days[next_pool_date].get("stocks") or []})
                e_series = series
                e_day = _day_at(e_series, ed)
                e_future = _future_days(e_series, ed, 2)
                if e_day and len(e_future) >= 2 and _num(e_day.get("close")):
                    e_open1 = _num(e_future[0][1].get("open"))
                    e_open2 = _num(e_future[1][1].get("open"))
                    if e_open1:
                        hist_premiums.append((e_open1 / _num(e_day.get("close")) - 1) * 100)
                        if e_open2 and not is_one_word_limit_up(e_future[0][1], _num(e_day.get("close")), limit_pct):
                            hist_chase.append(net_return_pct(e_open1, e_open2))
                hist_opened.append(1.0 if (_num(es.get("open_times")) or 0) > 0 else 0.0)
            # 微观结构与位置（日线）
            past20 = _past_days(series, d, 20)
            past60 = _past_days(series, d, 60)
            vol_t = _num(day_t.get("volume"))
            vol_20_avg = (sum(_num(v.get("volume")) or 0 for _, v in past20) / len(past20)) if past20 else None
            amount_t = (close_t * vol_t) if vol_t else None
            amount_20_avg = (
                sum((_num(v.get("close")) or 0) * (_num(v.get("volume")) or 0) for _, v in past20) / len(past20)
            ) if past20 else None
            seal = _num(s.get("seal_amount"))
            float_cap = _num(s.get("float_market_cap"))
            turnover = _num(s.get("turnover_rate"))
            # 当日成交额近似 = 流通市值 × 换手率
            amount_approx = float_cap * turnover / 100 if float_cap and turnover else None
            first_min = _first_limit_minutes(s.get("first_limit_up_time"))
            last_min = _time_to_minutes(s.get("last_limit_up_time"))
            first_abs = _time_to_minutes(s.get("first_limit_up_time"))
            low_t = _num(day_t.get("low"))
            # ---- 股性细化：长期/短期趋势 + 量能结构 + 承接 ----
            past_all = [(pd_, pv) for pd_, pv in series if pd_ < d]
            closes_hist = [_num(v.get("close")) for _, v in past_all]
            closes_with_today = closes_hist + [close_t]
            vols_hist = [_num(v.get("volume")) or 0 for _, v in past_all]
            ma5, ma10 = _ma(closes_with_today, 5), _ma(closes_with_today, 10)
            ma20, ma60 = _ma(closes_with_today, 20), _ma(closes_with_today, 60)
            ma60_prev = _ma(closes_hist, 60)
            ma120 = _ma(closes_with_today, 120)
            ma120_prev = _ma(closes_hist, 120)
            above_ma60 = None
            if len(closes_with_today) >= 80:
                ratios = []
                for i in range(len(closes_with_today) - 20, len(closes_with_today)):
                    window_ma = _ma(closes_with_today[: i + 1], 60)
                    if window_ma:
                        ratios.append(1.0 if closes_with_today[i] > window_ma else 0.0)
                above_ma60 = round(sum(ratios) / len(ratios), 4) if ratios else None
            # 趋势强度：60日回归斜率 / 60日收益波动
            rets_60 = [
                (closes_hist[i] / closes_hist[i - 1] - 1) * 100
                for i in range(max(1, len(closes_hist) - 59), len(closes_hist))
                if closes_hist[i] and closes_hist[i - 1]
            ]
            vol_60 = (sum((r - sum(rets_60) / len(rets_60)) ** 2 for r in rets_60) / len(rets_60)) ** 0.5 if len(rets_60) > 5 else None
            slope_60 = _linreg_slope_pct(closes_hist[-60:])
            trend_strength = round(slope_60 / vol_60, 4) if slope_60 is not None and vol_60 else None
            highs_60 = [_num(v.get("high")) or 0 for _, v in past60] + [_num(day_t.get("high")) or close_t]
            lows_60 = [_num(v.get("low")) or close_t for _, v in past60] + [low_t or close_t]
            highs_250 = [_num(v.get("high")) or 0 for _, v in past_all[-249:]] + [_num(day_t.get("high")) or close_t]
            lows_250 = [_num(v.get("low")) or close_t for _, v in past_all[-249:]] + [low_t or close_t]
            ret5 = (close_t / closes_hist[-5] - 1) * 100 if len(closes_hist) >= 5 and closes_hist[-5] else None
            ret5_prev = (
                (closes_hist[-5] / closes_hist[-10] - 1) * 100
                if len(closes_hist) >= 10 and closes_hist[-10] else None
            )
            # 平台突破：今日收盘创近20日（不含今日）新高
            breakout = 1.0 if past20 and close_t > max(_num(v.get("high")) or 0 for _, v in past20) else 0.0
            # 量能阶梯与连续放量
            vol5_avg = sum(vols_hist[-5:]) / 5 if len(vols_hist) >= 5 else None
            vol60_avg = sum(vols_hist[-60:]) / 60 if len(vols_hist) >= 60 else None
            consec_vol_up = 0
            vol_seq = vols_hist + [vol_t or 0]
            for i in range(len(vol_seq) - 1, 0, -1):
                if vol_seq[i] > vol_seq[i - 1]:
                    consec_vol_up += 1
                else:
                    break
            # 承接：近20日下跌日量占比、回调缩量（最近3日均量/20日均量，回调期越低承接越稳）
            down_vol = total_vol = 0.0
            for i in range(max(1, len(past_all) - 19), len(past_all)):
                v = _num(past_all[i][1].get("volume")) or 0
                total_vol += v
                if closes_hist[i] and closes_hist[i - 1] and closes_hist[i] < closes_hist[i - 1]:
                    down_vol += v
            # 历史大涨（涨幅>=7%）后承接：次日低开幅度、收复率（次日收盘>=大涨日收盘）、3日收益
            big_low_opens, big_recovery, big_3d = [], [], []
            for i in range(1, len(past_all)):
                prev_c, cur_c = closes_hist[i - 1], closes_hist[i]
                if not prev_c or not cur_c or cur_c / prev_c - 1 < 0.07:
                    continue
                nxt = past_all[i + 1][1] if i + 1 < len(past_all) else day_t
                nxt_open, nxt_close = _num(nxt.get("open")), _num(nxt.get("close"))
                if nxt_open:
                    big_low_opens.append((nxt_open / cur_c - 1) * 100)
                if nxt_close:
                    big_recovery.append(1.0 if nxt_close >= cur_c else 0.0)
                if i + 3 < len(past_all) and _num(past_all[i + 3][1].get("close")):
                    big_3d.append((_num(past_all[i + 3][1].get("close")) / cur_c - 1) * 100)
            # ---- 发酵阶段与强度 ----
            theme_series = [theme_counts[dates[j]].get(theme, 0) for j in range(max(0, idx - 9), idx + 1)]
            theme_curve_slope = _linreg_slope_pct([float(x) + 1 for x in theme_series]) if theme else None
            # 个股是题材第几批：该题材本轮活跃以来，个股首次涨停在第几天
            batch_rank = None
            if theme:
                first_theme_day = idx - streak + 1 if streak else idx
                own_days = [date_index[ed] for ed, _ in hist_events
                            if (pool_days[ed].get("stocks") and theme in
                                [ (x.get("reasons") or [""])[0] for x in pool_days[ed]["stocks"] if str(x.get("code")) == code])]
                own_in_round = [x for x in own_days if x >= first_theme_day]
                batch_rank = float((min(own_in_round) if own_in_round else idx) - first_theme_day + 1)
            theme_members_today = theme_members.get(theme) or []
            avg_seal_min = (
                round(sum(_first_limit_minutes(x.get("first_limit_up_time")) or 240 for x in theme_members_today)
                      / len(theme_members_today), 2)
                if theme_members_today else None
            )
            # ---- 梯队位置 ----
            members = theme_members_today
            member_boards = [int(_num(x.get("boards")) or 0) for x in members]
            theme_max_b = max(member_boards, default=0)
            ladder_thickness = sum(1 for b in member_boards if b >= 2)
            ladder_gap = 1.0 if theme_max_b >= 3 and (theme_max_b - 1) not in member_boards else 0.0
            boards_rank = 1 + sum(1 for b in member_boards if b > int(_num(s.get("boards")) or 0))
            seal_mins = [_first_limit_minutes(x.get("first_limit_up_time")) for x in members]
            my_seal_min = _first_limit_minutes(s.get("first_limit_up_time"))
            seal_rank = (
                1 + sum(1 for m in seal_mins if m is not None and my_seal_min is not None and m < my_seal_min)
            ) if members else None
            def _amount_of(x: dict[str, Any]) -> float:
                cap, turn = _num(x.get("float_market_cap")), _num(x.get("turnover_rate"))
                return cap * turn / 100 if cap and turn else 0.0
            theme_amount = sum(_amount_of(x) for x in members)
            market_amount = sum(_amount_of(x) for x in stocks)
            my_amount = _amount_of(s)
            caps = sorted(_num(x.get("float_market_cap")) or 0 for x in members)
            cap_pct = (
                round(sum(1 for c in caps if c <= (float_cap or 0)) / len(caps) * 100, 2) if caps else None
            )
            # 龙头2=核心标的 / 前排1 / 跟风0 / 独苗-1（题材仅1家，不标龙头）
            role_code = core_info.get("role_code", 0.0)
            leader_seal_min = _first_limit_minutes(leader.get("first_limit_up_time")) if leader else None
            follower_ratio = (
                round(sum(1 for b in member_boards if b <= 1) / len(member_boards), 4)
                if member_boards else None
            )
            # 中军即核心标的本身（核心分判定；独苗无中军，留空）
            core = leader
            ebb_warning = 1.0 if (
                theme_today < theme_prev and (follower_ratio or 0) > 0.8
                and (_num(leader.get("seal_to_cap_pct")) or 99) < 1.0
            ) else 0.0
            # 板块阶段与扩散风险：扩散/退潮期非核心概念股危险，核心不误伤
            stage_label, stage_code_val = theme_stage(
                theme_today, theme_prev, streak, follower_ratio,
                int(sum(theme_series)), theme_series)
            is_diffusion = 1.0 if stage_code_val == 2.0 else 0.0
            diffusion_risk = (
                1.0 if stage_code_val in (2.0, 3.0)
                and core_info.get("fermentation_scope") == "板块发酵"
                and not core_info.get("is_core")
                and not core_info.get("is_lone") else 0.0
            )
            ctype = catalyst_type(reasons)
            news_score_val = _num(((news_scores or {}).get(d) or {}).get(code))
            lhb_row = ((lhb or {}).get(d) or {}).get(code) or {}
            val_row = ((valuation_pct or {}).get(d) or {}).get(code) or {}
            pos60 = _range_position(close_t, highs_60, lows_60)
            pos250 = _range_position(close_t, highs_250, lows_250)
            dist60_high = (
                round((close_t / max(_num(v.get("high")) or close_t for _, v in past60 + [(d, day_t)]) - 1) * 100, 4)
                if past60 else None
            )
            vol_ratio_20d = round(vol_t / vol_20_avg, 4) if vol_t and vol_20_avg else None
            # 封单衰减：(峰值封单-收盘封单)/峰值封单；无峰值字段时 None 中性填充
            seal_peak = _num(s.get("seal_peak_amount")) or _num(s.get("seal_amount_peak"))
            seal_decay = (
                round(max(0.0, min(1.0, (seal_peak - seal) / seal_peak)), 4)
                if seal_peak and seal is not None and seal_peak > 0 else None
            )
            # ---- 三特征观察池（唯一进训练/预测矩阵的特征）----
            wp = ma_convergence_features(closes_hist, vols_hist, close_t, vol_t)
            _llm_norm = _normalize_llm_item(((llm_features or {}).get(d) or {}).get(code))
            catalyst_auth = _llm_norm["authenticity_score"] if _llm_norm else None
            true_core_score = core_info.get("core_score")
            wp_features = _watchpool_features(
                wp, catalyst_auth, true_core_score, bool(core_info.get("is_core")))
            # 观察池确认状态：用 T+1/T+2 实际量价判定，只作状态字段，
            # 不进 features 训练矩阵（预测时未来未知，防泄漏）；
            # 第二阶段特征/标签与全市场大涨池共用同一构造，口径一致。
            if wp_features["in_watchpool"]:
                wp_confirm, wp_confirm_detail = _watchpool_confirm_detail(
                    future, close_t, close1, close2,
                    wp["convergence_avg_volume"], wp_features["watchpool_score"],
                    catalyst_auth, true_core_score, limit_pct)
            else:
                wp_confirm = "not_in_watchpool"
                wp_confirm_detail = _empty_confirm_detail()
            features = {
                **wp_features,
                # 以下旧特征仅保留计算作展示/规则判定，不进特征矩阵（FULL_FEATURES）
                # 基础
                "boards": _num(s.get("boards")),
                "seal_to_cap_pct": _num(s.get("seal_to_cap_pct")),
                "first_limit_minutes": first_min,
                "open_times": _num(s.get("open_times")),
                "turnover_rate": turnover,
                "is_yizi": 1.0 if s.get("limit_up_type") == "一字板" else 0.0,
                "is_t": 1.0 if s.get("limit_up_type") == "T字板" else 0.0,
                "float_market_cap_100m": round(float_cap / 1e8, 4) if float_cap else None,
                "theme_count": float(theme_today),
                "market_limitup_total": float(len(stocks)),
                "market_max_board": float(max_board),
                "t1_open_premium_pct": round((open1 / close_t - 1) * 100, 4),
                # 股性
                "hist_limitup_count_20d": float(len(hist_20)),
                "hist_max_board_60d": float(max((int(_num(es.get("boards")) or 0) for _, es in hist_60), default=0)),
                "hist_next_premium_avg_pct": _shrunk_avg(hist_premiums),
                "hist_chase_return_avg_pct": _shrunk_avg(hist_chase),
                "hist_open_rate": _shrunk_rate(sum(hist_opened), len(hist_opened)),
                # 微观结构
                "seal_to_amount_pct": round(seal / amount_approx * 100, 4) if seal and amount_approx else None,
                "reseal_minutes": round(last_min - first_abs, 2) if last_min is not None and first_abs is not None else None,
                "open_depth_pct": round((close_t - low_t) / close_t * 100, 4) if low_t and (_num(s.get("open_times")) or 0) > 0 else 0.0,
                "volume_ratio_20d": vol_ratio_20d,
                "amount_ratio_20d": round(amount_t / amount_20_avg, 4) if amount_t and amount_20_avg else None,
                # 尾盘封板：first_min 为距9:30的分钟数（含午休），14:00 对应 270
                "is_tail_seal": 1.0 if first_min is not None and first_min >= 270 else 0.0,
                "seal_quality": seal_quality_score(s),
                "last_seal_minutes": (
                    _first_limit_minutes(s.get("last_limit_up_time"))
                    if s.get("last_limit_up_time") else first_min),
                "seal_lock_ratio": (
                    round(seal / amount_approx, 4) if seal and amount_approx else None),
                # 缩量板缺口：涨停日成交量相对自身20日均量越低，值越大（换手同比例）
                "low_volume_board": (
                    round(max(0.0, 1.0 - vol_t / vol_20_avg), 4) if vol_t and vol_20_avg else None
                ),
                # 题材结构
                "core_rank_in_theme": float(rank) if rank else None,
                "is_theme_core": 1.0 if core_info.get("is_core") else 0.0,
                "theme_share_pct": round(theme_today / len(stocks) * 100, 4) if stocks else None,
                "theme_active_streak": float(streak),
                "theme_count_change": float(theme_today - theme_prev),
                "theme_count_5d_avg": round(sum(theme_5d) / len(theme_5d), 4) if theme_5d else None,
                "core_is_yizi": 1.0 if leader.get("limit_up_type") == "一字板" else 0.0,
                # 情绪周期
                "market_promotion_rate": round(promotion_rate, 4) if promotion_rate is not None else None,
                "yesterday_premium_avg_pct": yesterday_premium_avg,
                "max_board_change": float(max_board - prev_max_board),
                "first_board_ratio": round(
                    sum(1 for x in stocks if int(_num(x.get("boards")) or 0) <= 1) / len(stocks), 4
                ) if stocks else None,
                "emotion_stage_code": float(stage_code),
                # 催化真实性
                "catalyst_policy": 1.0 if ctype == "政策" else 0.0,
                "catalyst_earnings": 1.0 if ctype == "业绩" else 0.0,
                "catalyst_order": 1.0 if ctype == "订单" else 0.0,
                "catalyst_price_up": 1.0 if ctype == "涨价" else 0.0,
                "catalyst_restructure": 1.0 if ctype == "重组" else 0.0,
                "catalyst_equity": 1.0 if ctype == "股权" else 0.0,
                "catalyst_theme_only": 1.0 if ctype in ("题材", "无明确催化") else 0.0,
                "evidence_level": float(catalyst_evidence_level(ctype, reasons, news_score_val)),
                "is_rumor": 1.0 if any(w in "+".join(reasons) for w in RUMOR_WORDS) else 0.0,
                "catalyst_persistence_score": CATALYST_PERSISTENCE_PRIOR.get(ctype, 0.3),
                "prior_runup_5d_pct": round(ret5, 4) if ret5 is not None else None,
                # 梯队位置
                "theme_ladder_thickness": float(ladder_thickness),
                "theme_ladder_gap": ladder_gap,
                "theme_max_board": float(theme_max_b),
                "boards_rank_in_theme": float(boards_rank),
                "seal_time_rank_in_theme": float(seal_rank) if seal_rank else None,
                "amount_share_in_theme_pct": round(my_amount / theme_amount * 100, 4) if theme_amount else None,
                "cap_percentile_in_theme": cap_pct,
                "role_code": role_code,
                # 与核心标的的封板时间差仅作弱参考，不参与龙头判定
                "core_seal_time_diff_min": (
                    round(my_seal_min - leader_seal_min, 2)
                    if my_seal_min is not None and leader_seal_min is not None else None
                ),
                "core_score": core_info.get("core_score"),
                "is_lone_theme": 1.0 if core_info.get("is_lone") else 0.0,
                "theme_amount_share_market_pct": (
                    round(theme_amount / market_amount * 100, 4) if market_amount else None
                ),
                "theme_follower_ratio": follower_ratio,
                "core_stock_change_pct": _num(core.get("change_pct")) if core else None,
                "core_stock_amount_share_pct": (
                    round(_amount_of(core) / theme_amount * 100, 4) if core and theme_amount else None
                ),
                "ebb_warning": ebb_warning,
                # 位置
                "dist_to_20d_high_pct": (
                    round((close_t / max(_num(v.get("high")) or close_t for _, v in past20 + [(d, day_t)]) - 1) * 100, 4)
                    if past20 else None
                ),
                "dist_to_60d_high_pct": dist60_high,
                "ret_5d_pct": (
                    round((close_t / _num(past20[-5][1].get("close")) - 1) * 100, 4)
                    if len(past20) >= 5 and _num(past20[-5][1].get("close")) else None
                ),
                "ret_20d_pct": (
                    round((close_t / _num(past20[0][1].get("close")) - 1) * 100, 4)
                    if len(past20) >= 20 and _num(past20[0][1].get("close")) else None
                ),
                # 股性细化：趋势/量能/承接
                "ma60_slope_pct": round((ma60 / ma60_prev - 1) * 100, 4) if ma60 and ma60_prev else None,
                "ma120_slope_pct": round((ma120 / ma120_prev - 1) * 100, 4) if ma120 and ma120_prev else None,
                "above_ma60_ratio_20d": above_ma60,
                "trend_strength_60d": trend_strength,
                "pos_in_60d_range_pct": pos60,
                "pos_in_250d_range_pct": pos250,
                "ma_bullish_alignment": (
                    1.0 if ma5 and ma10 and ma20 and ma5 > ma10 > ma20 else 0.0
                ),
                "ret_5d_speed": round(ret5 / 5, 4) if ret5 is not None else None,
                "trend_acceleration": round(ret5 - ret5_prev, 4) if ret5 is not None and ret5_prev is not None else None,
                "breakout_platform": breakout,
                "volume_ladder_5_20": round(vol5_avg / vol_20_avg, 4) if vol5_avg and vol_20_avg else None,
                "volume_ladder_20_60": round(vol_20_avg / vol60_avg, 4) if vol_20_avg and vol60_avg else None,
                "consecutive_volume_up_days": float(consec_vol_up),
                "pullback_volume_shrink": (
                    round((sum(vols_hist[-3:]) / 3) / vol_20_avg, 4)
                    if len(vols_hist) >= 3 and vol_20_avg else None
                ),
                "down_day_volume_share_20d": round(down_vol / total_vol, 4) if total_vol else None,
                "hist_big_up_next_low_open_pct": _shrunk_avg(big_low_opens),
                "hist_big_up_recovery_rate": _shrunk_rate(sum(big_recovery), len(big_recovery)),
                "hist_big_up_3d_return_avg_pct": _shrunk_avg(big_3d),
                # 发酵阶段与强度
                "theme_curve_slope": theme_curve_slope,
                "theme_batch_rank": batch_rank,
                "theme_cum_limitups_10d": float(sum(theme_series)),
                "theme_count_growth_rate": (
                    round((theme_today - theme_prev) / theme_prev, 4) if theme_prev else None
                ),
                "theme_avg_first_seal_minutes": avg_seal_min,
                "theme_core_boards": float(int(_num(leader.get("boards")) or 0)) if leader else None,
                "theme_core_seal_to_cap_pct": _num(leader.get("seal_to_cap_pct")) if leader else None,
                "theme_diffusion_speed": round(theme_today - theme_prev, 4),
                "theme_stage_code": stage_code_val,
                "is_diffusion_stage": is_diffusion,
                "diffusion_risk": diffusion_risk,
                "is_sector_fermentation": (
                    1.0 if core_info.get("fermentation_scope") == "板块发酵" else 0.0),
                "is_individual_fermentation": (
                    1.0 if core_info.get("fermentation_scope") == "个股发酵" else 0.0),
                "individual_catalyst_strong": (
                    1.0 if core_info.get("individual_catalyst_strong") else 0.0),
                # 分歧：封单衰减（无峰值数据时 None）+ 分歧×位置交互
                "seal_decay_ratio": seal_decay,
                "turnover_x_pos60": (
                    round(turnover * pos60 / 100, 4) if turnover is not None and pos60 is not None else None
                ),
                "volratio_x_dist60high": (
                    round(vol_ratio_20d * dist60_high, 4)
                    if vol_ratio_20d is not None and dist60_high is not None else None
                ),
                "open_times_x_pos60": (
                    round((_num(s.get("open_times")) or 0) * pos60 / 100, 4) if pos60 is not None else None
                ),
                # 预留接口（默认无数据）
                "lhb_net_buy_ratio": _num(lhb_row.get("net_buy_ratio")),
                "lhb_institution_net_ratio": _num(lhb_row.get("institution_net_ratio")),
                "auction_volume_ratio": None,
                "pe_percentile": _num(val_row.get("pe_percentile")),
                "pb_percentile": _num(val_row.get("pb_percentile")),
                "news_relevance_score": _num(((news_scores or {}).get(d) or {}).get(code)),
                "market_limit_down_total": (
                    float(limit_down_counts[d]) if limit_down_counts and d in limit_down_counts else None
                ),
                # 大模型催化特征：有历史积累用真实值，无则中性填充（llm_available=0）
                **llm_to_features(((llm_features or {}).get(d) or {}).get(code)),
            }
            samples.append(
                {
                    "date": d, "code": code, "name": s.get("name"), "theme": theme,
                    "fermentation_scope": core_info.get("fermentation_scope"),
                    "fermentation_basis": core_info.get("fermentation_basis"),
                    "catalyst_type": ctype, "emotion_stage": stage_name,
                    "status": "ok" if buyable else "unbuyable_one_word",
                    "buyable": buyable, "sell_delayed": sell_delayed,
                    "t1_date": d1, "t2_date": d2, "sell_date": sell_day,
                    "close_t": close_t, "open_t1": open1, "close_t1": close1,
                    "open_t2": open2, "close_t2": close2,
                    "features": features,
                    "watchpool": {**wp_features,
                                  "convergence_avg_volume": wp["convergence_avg_volume"],
                                  "confirm_status": wp_confirm,
                                  "confirm": wp_confirm_detail},
                    "return_open_t2_pct": net_return_pct(open1, sell_open) if buyable and sell_open else None,
                    "return_close_t2_pct": net_return_pct(open1, close2) if buyable and close2 else None,
                }
            )
    return samples


# ---------- 回测变体与指标 ----------

VARIANTS = {
    "A_开盘全追_T2开盘卖": lambda s: True,
    "B_高开0-5%_T2开盘卖": lambda s: 0 <= (s["features"].get("t1_open_premium_pct") or -99) <= 5,
    "B2_低开至高开3%_T2开盘卖": lambda s: -3 <= (s["features"].get("t1_open_premium_pct") or -99) <= 3,
    "C_T1打板_T2开盘卖": lambda s: (s.get("close_t1") or 0) >= (s.get("close_t") or 1) * (1 + limit_pct_for_code(s["code"]) / 100) * 0.999,
    "A2_开盘全追_T2收盘卖": lambda s: True,
}


def _variant_return(sample: dict[str, Any], variant: str) -> float | None:
    if variant.endswith("T2收盘卖"):
        return sample.get("return_close_t2_pct")
    if variant.startswith("C_"):
        # 打板买入价按 T+1 涨停价（收盘价）近似
        if sample.get("close_t1") and sample.get("open_t2"):
            return net_return_pct(sample["close_t1"], sample["open_t2"])
        return None
    return sample.get("return_open_t2_pct")


def backtest_metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """胜率/平均净收益/盈亏比/最大回撤（按出场日等权组合净值曲线）。"""
    rets = [t["return_pct"] for t in trades if t.get("return_pct") is not None]
    if not rets:
        return {"trades": 0}
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    by_day: dict[str, list[float]] = defaultdict(list)
    for t in trades:
        if t.get("return_pct") is not None:
            by_day[t.get("sell_date") or t["date"]].append(t["return_pct"])
    equity, peak, max_dd = 1.0, 1.0, 0.0
    for day in sorted(by_day):
        equity *= 1 + (sum(by_day[day]) / len(by_day[day])) / 100
        peak = max(peak, equity)
        max_dd = min(max_dd, equity / peak - 1)
    return {
        "trades": len(rets),
        "win_rate_pct": round(len(wins) / len(rets) * 100, 2),
        "avg_net_return_pct": round(sum(rets) / len(rets), 4),
        "median_net_return_pct": round(sorted(rets)[len(rets) // 2], 4),
        "profit_loss_ratio": (
            round((sum(wins) / len(wins)) / abs(sum(losses) / len(losses)), 4)
            if wins and losses and sum(losses) != 0 else None
        ),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "final_equity": round(equity, 4),
    }


def run_variants(samples: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [s for s in samples if s.get("status") == "ok"]
    out: dict[str, Any] = {}
    for name, cond in VARIANTS.items():
        trades = [
            {"date": s["date"], "sell_date": s.get("sell_date"), "code": s["code"],
             "return_pct": _variant_return(s, name)}
            for s in ok if cond(s)
        ]
        out[name] = backtest_metrics(trades)
    return out


# ---------- 模型：walk-forward + 消融 ----------

def _design_row(sample: dict[str, Any], feature_names: list[str], scaler: dict[str, Any]) -> list[float]:
    row = {"features": dict(sample.get("features") or {})}
    base = _vector(row, feature_names, scaler)
    pos = {f: i for i, f in enumerate(feature_names)}
    extra = []
    for a, b in INTERACTIONS:
        if a in pos and b in pos:
            extra.append(base[pos[a]] * base[pos[b]])
    return base + extra


def walk_forward_model(
    samples: list[dict[str, Any]],
    feature_names: list[str],
    *,
    train_days: int = 60,
    test_days: int = 20,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """滚动验证：前 train_days 个交易日训练、后 test_days 个交易日预测，滚动推进。

    只用 status=ok（买得进）的样本；标签为 T+2 开盘卖净收益是否为正。
    输出 AUC、打分前20%/后20% 分组收益、特征重要性（|权重| 排序）。
    """
    ok = [s for s in samples if s.get("status") == "ok" and s.get("return_open_t2_pct") is not None]
    dates = sorted({s["date"] for s in ok})
    scored: list[dict[str, Any]] = []
    folds = []
    fold_starts = list(range(train_days, len(dates), test_days))
    if max_folds:
        fold_starts = fold_starts[-max_folds:]
    last_weights: dict[str, float] = {}
    for start in fold_starts:
        # 扩展窗口：用验证期之前全部历史训练（样本量有限时比固定窗口更稳）
        train_dates = set(dates[:start])
        test_dates = dates[start:start + test_days]
        train = [s for s in ok if s["date"] in train_dates]
        test = [s for s in ok if s["date"] in set(test_dates)]
        if train and test:
            scaler = _fit_scaler([{"features": s["features"]} for s in train], feature_names)
            X = [_design_row(s, feature_names, scaler) for s in train]
            y = [1 if s["return_open_t2_pct"] > 0 else 0 for s in train]
            if 0 < sum(y) < len(y):
                w, b = _fit_logistic(X, y, epochs=40)
                names = feature_names + [f"{a}×{bb}" for a, bb in INTERACTIONS if a in feature_names and bb in feature_names]
                last_weights = {n: round(v, 4) for n, v in zip(names, w)}
                for s in test:
                    x = _design_row(s, feature_names, scaler)
                    p = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, x)))
                    scored.append({**s, "score": round(p, 4)})
                folds.append({"train_end": dates[start - 1], "test_start": test_dates[0],
                              "test_end": test_dates[-1], "train_samples": len(train),
                              "test_samples": len(test)})
    if not scored:
        return {"status": "insufficient_data", "folds": folds, "scored_samples": 0}
    scores = [s["score"] for s in scored]
    labels = [1 if s["return_open_t2_pct"] > 0 else 0 for s in scored]
    order = sorted(scored, key=lambda s: -s["score"])
    group = max(1, int(len(order) * 0.2))
    def group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return backtest_metrics([
            {"date": s["date"], "sell_date": s.get("sell_date"), "return_pct": s["return_open_t2_pct"]}
            for s in rows
        ])
    importance = sorted(last_weights.items(), key=lambda kv: -abs(kv[1]))
    return {
        "status": "ok",
        "folds": folds,
        "scored_samples": len(scored),
        "auc": auc_score(scores, labels),
        "top20": group_metrics(order[:group]),
        "bottom20": group_metrics(order[-group:]),
        "all_scored_baseline": group_metrics(scored),
        "feature_importance": [{"feature": k, "weight": v} for k, v in importance[:20]],
        "feature_weights": last_weights,
        "volume_feature_weight": last_weights.get("volume_vs_convergence"),
        "scored": scored,
    }


def run_backtest(pool_days: dict[str, Any], prices: dict[str, Any],
                 llm_history: dict[str, Any] | None = None) -> dict[str, Any]:
    # 只针对首板：回测/训练样本过滤 boards==1（股性特征已用全部历史事件算好）
    # 治理硬排除与预测同口径：暴雷/造假股样本不进训练/回测，避免学到雷股溢价
    gov_excluded = governance_exclusions(pool_days)
    samples = [s for s in build_samples(pool_days, prices, llm_features=llm_history)
               if _is_first_board(s) and str(s.get("code")) not in gov_excluded
               and not (s.get("features") or {}).get("is_giant_volume")]
    _names = {}
    for _day in (pool_days or {}).values():
        for _s in _day.get("stocks") or []:
            _names[str(_s.get("code"))] = _s.get("name")
    _big_samples = [x for x in build_big_gain_samples(
        prices, names=_names, llm_features=llm_history)
        if str(x.get("code")) not in gov_excluded]
    _big_entries = scan_watchpool_entries(prices, names=_names)
    _big_entries = [e for e in _big_entries if e["code"] not in gov_excluded]
    _sample_keys = {(x["date"], str(x.get("code"))) for x in samples}
    _confirm_samples = samples + [
        x for x in _big_samples
        if (x["date"], str(x.get("code"))) not in _sample_keys]
    ok = [s for s in samples if s.get("status") == "ok"]
    dates = sorted(pool_days or {})
    variants = run_variants(samples)
    # 纯三特征模型（用户2026-12-31：其他特征不要了）；basic/full 同口径保留键名兼容报告
    full = walk_forward_model(samples, FULL_FEATURES)
    basic = full
    # 消融：基础 / +股性趋势承接 / +发酵阶段强度 / 全特征
    def _ablation_entry(res: dict[str, Any]) -> dict[str, Any]:
        return {
            "auc": res.get("auc"),
            "top20_avg": (res.get("top20") or {}).get("avg_net_return_pct"),
            "top20_win_rate": (res.get("top20") or {}).get("win_rate_pct"),
            "bottom20_avg": (res.get("bottom20") or {}).get("avg_net_return_pct"),
        }
    ablation = {"三特征观察池": _ablation_entry(full)}
    for res in (basic, full):
        res.pop("scored", None)
    # 各类催化历史统计：次日溢价 / 晋级率 / 追入净收益（数据校准持续性）
    catalyst_stats: dict[str, Any] = {}
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for smp in ok:
        if smp.get("return_open_t2_pct") is not None:
            by_type[smp.get("catalyst_type") or "题材"].append(smp)
    for ctype_name, rows in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        premiums = [r["features"]["t1_open_premium_pct"] for r in rows
                    if r["features"].get("t1_open_premium_pct") is not None]
        promoted = [
            1.0 if (r.get("close_t1") or 0) >= (r.get("close_t") or 1) * (1 + limit_pct_for_code(r["code"]) / 100) * 0.999 else 0.0
            for r in rows
        ]
        catalyst_stats[ctype_name] = {
            "samples": len(rows),
            "next_premium_avg_pct": round(sum(premiums) / len(premiums), 4) if premiums else None,
            "promotion_rate_pct": round(sum(promoted) / len(promoted) * 100, 2) if promoted else None,
            "chase_avg_net_return_pct": round(
                sum(r["return_open_t2_pct"] for r in rows) / len(rows), 4),
            "chase_win_rate_pct": round(
                sum(1 for r in rows if r["return_open_t2_pct"] > 0) / len(rows) * 100, 2),
            "persistence_prior": CATALYST_PERSISTENCE_PRIOR.get(ctype_name),
        }
    _confirm_eval = evaluate_watchpool_confirm(_confirm_samples)
    _rec_report = _recommendation_report(
        _confirm_samples, prices, confirm_eval=_confirm_eval)
    _simple_rows = build_simple_rule_rows(
        prices, names=_names,
        governance_blacklist={c: {} for c in gov_excluded})
    _simple_eval = evaluate_simple_rule(_simple_rows)
    return {
        "meta": {
            "generated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
            "pool_days": len(dates),
            "pool_range": [dates[0], dates[-1]] if dates else [],
            "total_samples": len(samples),
            "buyable_samples": len(ok),
            "unbuyable_one_word": sum(1 for s in samples if s.get("status") == "unbuyable_one_word"),
            "missing_price": sum(1 for s in samples if s.get("status") == "missing_price"),
            "sell_delayed": sum(1 for s in ok if s.get("sell_delayed")),
            "cost_assumptions": {
                "commission_rate": COMMISSION_RATE, "stamp_tax_rate": STAMP_TAX_RATE,
                "slippage_rate": SLIPPAGE_RATE,
            },
            "governance_excluded_codes": sorted(gov_excluded),
            "note": "只含首板（boards==1）：T日首板涨停、T+1买入、T+2卖出；含成本与滑点；一字涨停买不进已剔除；暴雷/造假治理黑名单股训练与预测同步硬排除；仅供研究，不构成投资建议。",
        },
        "variants": variants,
        "model_basic": basic,
        "model_full": full,
        "ablation": ablation,
        "catalyst_stats": catalyst_stats,
        "model_comparison": compare_models(samples),
        "update_modes": compare_update_modes(samples),
        # 第二阶段确认模型：入池后 T+1/T+2 量价学习，标签 T+3 买/T+4 卖；
        # 入池样本含全市场大涨池（去重，首板样本优先）
        "stage1_feature_weights": stage1_feature_weights(
            [x for x in _confirm_samples if x.get("status") == "ok"]),
        "watchpool_confirm_model": fit_watchpool_confirm_model(_confirm_samples),
        "watchpool_confirm_backtest": _confirm_eval,
        # 持续推荐：确认后每天更新衰减分数，巨量/低于阈值停推；
        # 基础分用第二阶段样本外确认分，防未来函数
        "watchpool_recommendation": _rec_report,
        # 简化规则版（用户2027-01-01）与形态模型同标签口径对比：
        # 标签均为确认后次日开盘买、再下一日开盘卖净收益
        "simple_rule": _simple_eval,
        "simple_rule_vs_morphology": {
            "label": "确认后次日开盘买、再下一日开盘卖净收益(含成本滑点)",
            "simple_rule_pushed": _simple_eval["pushed_labeled"],
            "morphology_confirm_top_half": {
                "samples": None,
                "avg_label_return_pct": _confirm_eval.get(
                    "top_half_avg_label_return_pct"),
                "win_rate_pct": _confirm_eval.get("top_half_win_rate_pct"),
                "auc": _confirm_eval.get("auc"),
            },
            "morphology_recommendation_pushed": (
                (_rec_report.get("backtest") or {}).get("pushed")),
            "note": "形态版入池要求粘合满月,样本远少于规则版;"
                    "规则版不设粘合门槛,推送量大,胜率收益直接对比",
        },
        "watchpool_big_gain_pool": {
            "definition": "全市场当日涨幅>=8%（不要求涨停）+30/60/120日均线形态"
                          "（粘合宽度/天数连续形态特征）+量>=粘合均量1倍，量比超出部分连续学习权重",
            "coverage_codes": len(prices or {}),
            "big_gain_samples": len(_big_samples),
            "entries_total_deduped": len(_big_entries),
            "entries": _big_entries,
            "note": "覆盖=价格缓存内股票/日期，非全A股实时全集；第一天入池标签："
                    "观察期2天不重复入池，期满重新评估，巨量不入池。",
        },
    }



# ---------- 模型对比（同一特征集/同一切分/同一标签） ----------

def _matrix(rows: list[dict[str, Any]], feature_names: list[str],
            impute: dict[str, float] | None = None) -> tuple[list[list[float]], dict[str, float]]:
    """特征矩阵：缺失值用训练集内中位数填充（严禁用全样本均值，防未来泄漏）。"""
    if impute is None:
        impute = {}
        for f in feature_names:
            vals = sorted(v for v in (_num(r["features"].get(f)) for r in rows) if v is not None)
            impute[f] = vals[len(vals) // 2] if vals else 0.0
    matrix = [
        [(_num(r["features"].get(f)) if _num(r["features"].get(f)) is not None else impute[f])
         for f in feature_names]
        for r in rows
    ]
    return matrix, impute


def _brier(scores: list[float], labels: list[int]) -> float | None:
    if not scores:
        return None
    return round(sum((p - y) ** 2 for p, y in zip(scores, labels)) / len(scores), 4)


def compare_models(samples: list[dict[str, Any]], feature_names: list[str] | None = None,
                   *, train_days: int = 60, test_days: int = 20) -> dict[str, Any]:
    """模型公平对比：逻辑回归 / LightGBM / 随机森林 / MLP / LGBM排序 / 集成。

    sklearn/lightgbm 为可选依赖（不进 requirements.txt）：环境装了才参与对比，
    没装的在结果里标注 unavailable。所有模型用同一 walk-forward 切分与标签。
    """
    feature_names = feature_names or FULL_FEATURES
    ok = [s for s in samples if s.get("status") == "ok" and s.get("return_open_t2_pct") is not None]
    dates = sorted({s["date"] for s in ok})
    folds = []
    start = train_days
    while start < len(dates):
        folds.append((set(dates[:start]), set(dates[start:start + test_days])))
        start += test_days
    if not folds:
        return {"status": "insufficient_data", "models": {}}

    try:
        import lightgbm as lgb  # type: ignore
    except ImportError:
        lgb = None
    try:
        from sklearn.ensemble import RandomForestClassifier  # type: ignore
        from sklearn.neural_network import MLPClassifier  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
        has_sklearn = True
    except ImportError:
        has_sklearn = False

    model_names = ["逻辑回归"]
    if lgb is not None:
        model_names += ["LightGBM", "LGBMRanker(排序)"]
    if has_sklearn:
        model_names += ["随机森林", "MLP"]
    unavailable = []
    if lgb is None:
        unavailable += ["LightGBM", "LGBMRanker(排序)"]
    if not has_sklearn:
        unavailable += ["随机森林", "MLP"]

    scored_by_model: dict[str, list[dict[str, Any]]] = {name: [] for name in model_names}
    train_seconds: dict[str, float] = {name: 0.0 for name in model_names}
    for train_dates, test_dates in folds:
        train = [s for s in ok if s["date"] in train_dates]
        test = [s for s in ok if s["date"] in test_dates]
        if not train or not test:
            continue
        y_train = [1 if s["return_open_t2_pct"] > 0 else 0 for s in train]
        if not (0 < sum(y_train) < len(y_train)):
            continue
        X_train, impute = _matrix(train, feature_names)
        X_test, _ = _matrix(test, feature_names, impute)
        predictions: dict[str, list[float]] = {}

        t0 = time.time()
        scaler = _fit_scaler([{"features": s["features"]} for s in train], feature_names)
        Xtr = [_design_row(s, feature_names, scaler) for s in train]
        w, b = _fit_logistic(Xtr, y_train, epochs=40)
        predictions["逻辑回归"] = [
            _sigmoid(b + sum(wj * xj for wj, xj in zip(w, _design_row(s, feature_names, scaler))))
            for s in test
        ]
        train_seconds["逻辑回归"] += time.time() - t0

        if lgb is not None:
            t0 = time.time()
            clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                     subsample=0.8, colsample_bytree=0.8, verbose=-1)
            clf.fit(X_train, y_train)
            predictions["LightGBM"] = [float(p) for p in clf.predict_proba(X_test)[:, 1]]
            train_seconds["LightGBM"] += time.time() - t0
            t0 = time.time()
            # 排序模型：以净收益分档为相关性等级，按交易日分组
            rel = [2 if s["return_open_t2_pct"] > 3 else (1 if s["return_open_t2_pct"] > 0 else 0)
                   for s in train]
            groups = [sum(1 for s in train if s["date"] == d) for d in sorted(train_dates)
                      if any(s["date"] == d for s in train)]
            ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=300,
                                    learning_rate=0.05, num_leaves=31, verbose=-1)
            # 训练集需按日期连续排列
            order = sorted(range(len(train)), key=lambda i: train[i]["date"])
            ranker.fit([X_train[i] for i in order], [rel[i] for i in order], group=groups)
            raw = [float(v) for v in ranker.predict(X_test)]
            lo, hi = min(raw), max(raw)
            predictions["LGBMRanker(排序)"] = [
                (v - lo) / (hi - lo) if hi > lo else 0.5 for v in raw
            ]
            train_seconds["LGBMRanker(排序)"] += time.time() - t0
        if has_sklearn:
            t0 = time.time()
            rf = RandomForestClassifier(n_estimators=300, max_depth=8, n_jobs=-1, random_state=42)
            rf.fit(X_train, y_train)
            predictions["随机森林"] = [float(p) for p in rf.predict_proba(X_test)[:, 1]]
            train_seconds["随机森林"] += time.time() - t0
            t0 = time.time()
            sc = StandardScaler().fit(X_train)
            mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=42)
            mlp.fit(sc.transform(X_train), y_train)
            predictions["MLP"] = [float(p) for p in mlp.predict_proba(sc.transform(X_test))[:, 1]]
            train_seconds["MLP"] += time.time() - t0
        for name, preds in predictions.items():
            for smp, p in zip(test, preds):
                scored_by_model[name].append({**smp, "score": round(float(p), 4)})

    # 集成：逻辑回归 + LightGBM 简单平均（两者都可用时）
    if "LightGBM" in scored_by_model and scored_by_model["LightGBM"]:
        lgb_map = {(s["date"], s["code"]): s["score"] for s in scored_by_model["LightGBM"]}
        ensemble = []
        for s in scored_by_model["逻辑回归"]:
            other = lgb_map.get((s["date"], s["code"]))
            if other is not None:
                ensemble.append({**s, "score": round((s["score"] + other) / 2, 4)})
        if ensemble:
            scored_by_model["集成(逻辑回归+LightGBM)"] = ensemble
            train_seconds["集成(逻辑回归+LightGBM)"] = (
                train_seconds["逻辑回归"] + train_seconds["LightGBM"]
            )

    results: dict[str, Any] = {}
    for name, scored in scored_by_model.items():
        if not scored:
            continue
        scores = [s["score"] for s in scored]
        labels = [1 if s["return_open_t2_pct"] > 0 else 0 for s in scored]
        order = sorted(scored, key=lambda s: -s["score"])
        group = max(1, int(len(order) * 0.2))
        def gm(rows: list[dict[str, Any]]) -> dict[str, Any]:
            return backtest_metrics([
                {"date": r["date"], "sell_date": r.get("sell_date"),
                 "return_pct": r["return_open_t2_pct"]} for r in rows
            ])
        results[name] = {
            "scored_samples": len(scored),
            "auc": auc_score(scores, labels),
            "brier": _brier(scores, labels),
            "top20": gm(order[:group]),
            "bottom20": gm(order[-group:]),
            "train_seconds": round(train_seconds.get(name, 0.0), 2),
        }
    # 最优模型概率校准（Platt：用 OOF 分数拟合一元逻辑回归，Brier 前后对比）
    calibration = None
    if results:
        best_name = max(results, key=lambda n: results[n]["auc"] or 0)
        scored = scored_by_model[best_name]
        scores = [s["score"] for s in scored]
        labels = [1 if s["return_open_t2_pct"] > 0 else 0 for s in scored]
        eps = 1e-6
        logits = [[math.log(min(max(p, eps), 1 - eps) / (1 - min(max(p, eps), 1 - eps)))] for p in scores]
        w, b = _fit_logistic(logits, labels, epochs=40)
        calibrated = [_sigmoid(b + w[0] * x[0]) for x in logits]
        calibration = {
            "model": best_name,
            "method": "Platt(OOF拟合, 略乐观)",
            "brier_before": _brier(scores, labels),
            "brier_after": _brier(calibrated, labels),
        }
    return {
        "status": "ok" if results else "insufficient_data",
        "models": results,
        "unavailable": unavailable,
        "calibration": calibration,
        "note": "同一特征集/同一walk-forward切分/同一标签；sklearn/lightgbm 为可选依赖，未写入 requirements.txt。",
    }

def render_report(result: dict[str, Any]) -> str:
    meta = result["meta"]
    lines = [
        "# 追涨停回测报告（只含首板：今日首板 → 明日追入 → 后天出场）",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- 涨停池历史：{meta['pool_days']} 个交易日（{meta['pool_range'][0]} ~ {meta['pool_range'][1]}）"
        if meta["pool_range"] else "- 涨停池历史：无",
        f"- 样本口径：只含首板（boards==1），连板不纳入训练/回测/预测",
        f"- 总样本 {meta['total_samples']}，可买入 {meta['buyable_samples']}，"
        f"T+1一字涨停买不进剔除 {meta['unbuyable_one_word']}，价格缺失 {meta['missing_price']}，"
        f"T+2一字跌停顺延卖出 {meta['sell_delayed']}",
        f"- 成本假设：佣金万2.5双边、印花税卖出0.05%、滑点{SLIPPAGE_RATE * 100:.1f}%",
        "",
        "## 策略变体（无脑执行，不经模型筛选）",
        "",
        "| 变体 | 交易数 | 胜率% | 平均净收益% | 中位数% | 盈亏比 | 最大回撤% |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in result["variants"].items():
        if m.get("trades"):
            lines.append(
                f"| {name} | {m['trades']} | {m['win_rate_pct']} | {m['avg_net_return_pct']} | "
                f"{m['median_net_return_pct']} | {m['profit_loss_ratio']} | {m['max_drawdown_pct']} |"
            )
    lines += ["", "## 模型 walk-forward 验证（前60个交易日训练、后20日预测滚动）", ""]
    for label, key in (("三特征观察池", "model_full"),):
        m = result[key]
        if m.get("status") != "ok":
            lines.append(f"- {label}：样本不足，未能验证")
            continue
        lines.append(
            f"- {label}：验证样本 {m['scored_samples']}，AUC {m['auc']}；"
            f"打分前20% 胜率 {(m['top20'] or {}).get('win_rate_pct')}%、平均净收益 {(m['top20'] or {}).get('avg_net_return_pct')}%；"
            f"后20% 胜率 {(m['bottom20'] or {}).get('win_rate_pct')}%、平均净收益 {(m['bottom20'] or {}).get('avg_net_return_pct')}%；"
            f"同期无脑全追平均净收益 {(m['all_scored_baseline'] or {}).get('avg_net_return_pct')}%"
        )
    wc = result.get("watchpool_confirm_backtest") or {}
    wcm = result.get("watchpool_confirm_model") or {}
    if wc:
        lines += ["", "## 观察池第二阶段确认模型（T+1/T+2 量价学习，T+3 买/T+4 卖）", "",
                  f"- 入池带标签样本 {wc.get('in_watchpool_labeled_samples')} 只，"
                  f"当前方法 {wcm.get('method')}，样本不足={wcm.get('insufficient_sample')}；"
                  f"{wcm.get('note', '')}",
                  f"- 扩展窗口回测：打分 {wc.get('scored_samples')} 只，AUC {wc.get('auc')}，"
                  f"标签平均净收益 {wc.get('avg_label_return_pct')}%，胜率 {wc.get('win_rate_pct')}%，"
                  f"前半平均 {wc.get('top_half_avg_label_return_pct')}%、胜率 {wc.get('top_half_win_rate_pct')}%，"
                  f"累计跌幅否决 {wc.get('vetoed_samples')} 只（平均 {wc.get('vetoed_avg_label_return_pct')}%）",
                  f"- {wc.get('note', '')}"]
    lines += ["", "## 特征分层消融（逐层叠加）", "", "| 特征集 | AUC | 前20%平均净收益% |", "|---|---|---|"]
    for name, a in result["ablation"].items():
        lines.append(f"| {name} | {a.get('auc')} | {a.get('top20_avg')} |")
    full = result["model_full"]
    if full.get("feature_importance"):
        lines += ["", "## 全特征模型重要性 Top20（逻辑回归权重绝对值）", ""]
        for item in full["feature_importance"]:
            lines.append(f"- {item['feature']}：{item['weight']}")
    if result.get("catalyst_stats"):
        lines += ["", "## 各类催化历史表现（追入是否赚钱）", "",
                  "| 催化类型 | 样本 | 次日溢价均值% | 晋级率% | 追入平均净收益% | 追入胜率% |",
                  "|---|---|---|---|---|---|"]
        for name, st in result["catalyst_stats"].items():
            lines.append(
                f"| {name} | {st['samples']} | {st['next_premium_avg_pct']} | {st['promotion_rate_pct']} | "
                f"{st['chase_avg_net_return_pct']} | {st['chase_win_rate_pct']} |"
            )
    comp = result.get("model_comparison") or {}
    if comp.get("models"):
        lines += ["", "## 模型对比（同一特征集/同一切分/同一标签）", "",
                  "| 模型 | AUC | Brier | 前20%胜率% | 前20%平均净收益% | 前20%最大回撤% | 训练耗时s |",
                  "|---|---|---|---|---|---|---|"]
        for name, m in comp["models"].items():
            top = m.get("top20") or {}
            lines.append(
                f"| {name} | {m.get('auc')} | {m.get('brier')} | {top.get('win_rate_pct')} | "
                f"{top.get('avg_net_return_pct')} | {top.get('max_drawdown_pct')} | {m.get('train_seconds')} |"
            )
        if comp.get("unavailable"):
            lines.append(f"\n环境未安装而未参与对比：{'、'.join(comp['unavailable'])}（可选依赖，未写入 requirements.txt；本地 pip install scikit-learn lightgbm 后重跑即自动参与）。")
        cal = comp.get("calibration")
        if cal:
            lines.append(f"\n概率校准（{cal['model']}，{cal['method']}）：Brier {cal['brier_before']} → {cal['brier_after']}。")
    um = result.get("update_modes") or {}
    if um.get("modes"):
        lines += ["", "## 递归更新方式对比", "",
                  "| 更新方式 | AUC | 前20%平均净收益% | 前20%胜率% |", "|---|---|---|---|"]
        for name, m in um["modes"].items():
            lines.append(f"| {name} | {m.get('auc')} | {m.get('top20_avg_net_return_pct')} | {m.get('top20_win_rate_pct')} |")
        lines.append(f"\n当前数据下最优：{um.get('best_mode')}。每日闭环：预测→账本记录→T+2结果回填→新样本入训→模型更新→次日预测；漂移监控见预测JSON。")
    lines += [
        "",
        "## 外部项目借鉴与取舍",
        "",
        "- microsoft/qlib：采纳其 walk-forward 滚动训练与多模型公平对比方法论；不引入为依赖（平台过重，本任务单脚本可完成）。",
        "- Tick级首次触板预测类项目：采纳样本纯度与防未来函数填充纪律（缺失值只用训练集内统计量填充）；无 Tick 数据，盘口特征列为缺口。",
        "- limit-up-sniper（MIT）：采纳「股性候选池 → 情绪/板块/资金逐层确认」的漏斗结构，与本模型特征分层一致；LLM 只做催化文本理解与候选发现，不做买卖决策。",
        "- 一进二竞价打板付费项目：只借鉴竞价评分选 TOP 的产品形态，其宣称胜率不可验证，不采信。",
        "- QMT 量化打板执行框架：借鉴执行与股票池管理思路；本仓库无 QMT 环境，不做实盘执行。",
        "- A股本地数据湖/连板梯队档案/情绪周期面板类项目：作为历史数据回补与梯队、情绪指标定义的备选参考；当前用同花顺涨停池回填 + 腾讯日线已可跑通，未切换数据源。",
        "- LLM 微调（仓库 finetune/ LoRA）定位：适合催化文本理解与特征抽取，不适合直接做收益预测；分工为 LLM 抽催化特征 → GBDT/排序模型做选股排序。",
    ]
    lines += [
        "",
        "## 数据缺口与局限",
        "",
        "- 龙虎榜席位、T+1竞价成交量、PE/PB分位、跌停家数、新闻相关度：接口已预留，当前无数据，特征为空。",
        "- 炸板深度用日线最低价近似，无分时数据；封单变化（尾盘）无数据。",
        "- 涨停池历史约130个交易日，walk-forward 验证期有限，结论需更长历史复核。",
        "- 打板变体按涨停价成交近似，实际排队成交率更低，收益高估。",
        "- 本报告仅供研究，不构成投资建议。",
        "",
    ]
    return "\n".join(lines)


BACKFILL_TARGET_DAYS = 750  # 约3年交易日


def backfill_state(pool_days: dict[str, Any], target_days: int = BACKFILL_TARGET_DAYS) -> dict[str, Any]:
    """回补进度：已完成区间/目标/百分比，供状态文件与页面展示。"""
    dates = sorted(pool_days or {})
    done = len(dates)
    return {
        "done_days": done,
        "target_days": target_days,
        "percent": round(min(done / target_days, 1.0) * 100, 1) if target_days else 100.0,
        "range": [dates[0], dates[-1]] if dates else [],
        "complete": done >= target_days,
        "updated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
    }


# ---------- 预测模型选型：逻辑回归 vs 树模型（walk-forward 验证选优）----------
# 2026-12-30 升级：逻辑回归是线性打分，学不了分歧×位置等交互；
# 候选 LightGBM / 随机森林（GitHub Actions 已 pip install lightgbm
# scikit-learn），本地无库时自动降级。选型只看 walk-forward 验证的
# AUC（主）与 Top20% 平均净收益（次），不许拍脑袋换模型。

def _normalize_llm_item(raw: Any) -> dict[str, Any] | None:
    """规范化历史文件/外部 LLM 的单票催化结果；缺 authenticity 时按公式补算。"""
    if not isinstance(raw, dict):
        return None
    evidence = _num(raw.get("evidence_level"))
    relevance = _num(raw.get("business_relevance"))
    persistence = _num(raw.get("persistence_score"))
    authenticity = _num(raw.get("authenticity_score"))
    if authenticity is None:
        if evidence is None or relevance is None or persistence is None:
            return None
        # 业绩/营收占比权重压低（用户2026-12-30）：重证据与持续性（资金认可），
        # relevance 仅 15%，亏损/低营收占比不否定题材地位；造假暴雷走硬排除
        authenticity = evidence / 3 * 0.5 + relevance * 0.15 + persistence * 0.35
        if raw.get("is_rumor"):
            authenticity *= 0.4
    return {
        "catalyst_type": str(raw.get("catalyst_type") or "题材"),
        "evidence_level": evidence if evidence is not None else 1.0,
        "business_relevance": relevance if relevance is not None else 0.5,
        "is_rumor": bool(raw.get("is_rumor")),
        "expectation_gap": _num(raw.get("expectation_gap")) or 0.0,
        "persistence_score": persistence if persistence is not None else 0.5,
        "authenticity_score": round(max(0.0, min(1.0, authenticity)), 4),
        "reason": str(raw.get("reason") or "")[:120],
        "source": str(raw.get("source") or "history"),
    }


def _fit_predict_scores(model_name: str, train: list[dict[str, Any]],
                        rows: list[dict[str, Any]],
                        feature_names: list[str]) -> list[float]:
    """用指定模型在 train 上训练、给 rows 打分（概率 0-1）。"""
    y = [1 if x["return_open_t2_pct"] > 0 else 0 for x in train]
    if model_name == "logistic":
        scaler = _fit_scaler([{"features": x["features"]} for x in train], feature_names)
        w, b = _fit_logistic(
            [_design_row(x, feature_names, scaler) for x in train], y, epochs=40)
        return [_sigmoid(b + sum(wj * xj for wj, xj in zip(
            w, _design_row(r, feature_names, scaler)))) for r in rows]
    X_train, impute = _matrix(train, feature_names)
    X_rows, _ = _matrix(rows, feature_names, impute)
    if model_name == "lightgbm":
        import lightgbm as lgb  # type: ignore
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                 num_leaves=31, subsample=0.8,
                                 colsample_bytree=0.8, verbose=-1)
    elif model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier  # type: ignore
        clf = RandomForestClassifier(n_estimators=300, max_depth=8,
                                     n_jobs=-1, random_state=42)
    else:
        raise ValueError(f"未知模型 {model_name}")
    clf.fit(X_train, y)
    return [float(p) for p in clf.predict_proba(X_rows)[:, 1]]


def stage1_feature_weights(train: list[dict[str, Any]],
                           feature_names: list[str] | None = None) -> dict[str, Any]:
    """第一阶段逻辑回归标准化权重（量比纯连续特征，单列量能权重）。

    volume_vs_convergence 超出1倍部分作为连续特征进
    FULL_FEATURES 训练矩阵由模型学习权重；此处在全量训练集上拟合
    逻辑回归并报告标准化权重（正=量比越大分越高，负=量比越大分越低，
    以数据学习结果为准，不人工定方向）。
    """
    feature_names = feature_names or list(FULL_FEATURES)
    rows = [x for x in train if x.get("return_open_t2_pct") is not None]
    if not rows:
        return {"method": "logistic_standardized", "train_samples": 0,
                "feature_weights": {}, "volume_feature": "volume_vs_convergence",
                "volume_feature_weight": None}
    y = [1 if x["return_open_t2_pct"] > 0 else 0 for x in rows]
    if not (0 < sum(y) < len(y)):
        return {"method": "logistic_standardized", "train_samples": len(rows),
                "feature_weights": {}, "volume_feature": "volume_vs_convergence",
                "volume_feature_weight": None}
    scaler = _fit_scaler([{"features": x["features"]} for x in rows], feature_names)
    w, b = _fit_logistic(
        [_design_row(x, feature_names, scaler) for x in rows], y, epochs=40)
    weights = {name: round(v, 6) for name, v in zip(feature_names, w)}
    return {"method": "logistic_standardized", "train_samples": len(rows),
            "feature_weights": weights,
            "volume_feature": "volume_vs_convergence",
            "volume_feature_weight": weights.get("volume_vs_convergence"),
            "bias": round(b, 6),
            "note": "量比超出1倍部分纯连续特征学习权重；标准化权重"}


def select_prediction_model(train: list[dict[str, Any]],
                            feature_names: list[str]) -> dict[str, Any]:
    """walk-forward（扩展窗口 60 日训练/20 日验证滚动）比较候选模型。

    返回 {chosen, candidates:{name:{auc,top20_avg_return_pct,top20_win_rate,
    scored_samples}}, unavailable:[...]}。样本/日期不足时直接用逻辑回归。
    """
    candidates = ["logistic"]
    unavailable = []
    try:
        import lightgbm  # noqa: F401
        candidates.append("lightgbm")
    except ImportError:
        unavailable.append("lightgbm")
    try:
        import sklearn  # noqa: F401
        candidates.append("random_forest")
    except ImportError:
        unavailable.append("random_forest")
    dates = sorted({x["date"] for x in train})
    folds = [(set(dates[:s]), set(dates[s:s + 20]))
             for s in range(60, len(dates), 20)]
    if not folds or len(candidates) == 1:
        return {"chosen": "logistic", "candidates": {}, "unavailable": unavailable,
                "note": "验证折不足或无树模型库，降级逻辑回归"}
    scored: dict[str, list[dict[str, Any]]] = {n: [] for n in candidates}
    for train_dates, test_dates in folds:
        tr = [x for x in train if x["date"] in train_dates]
        te = [x for x in train if x["date"] in test_dates]
        if not tr or not te:
            continue
        for name in candidates:
            try:
                probs = _fit_predict_scores(name, tr, te, feature_names)
            except Exception as exc:  # noqa: BLE001 单模型失败不拖垮流水线
                print(f"[model-select] {name} 验证失败，跳过: {exc}")
                scored[name] = []
                continue
            scored[name].extend({**x, "score": p} for x, p in zip(te, probs))
    results: dict[str, Any] = {}
    for name, rows in scored.items():
        if not rows:
            continue
        labels = [1 if x["return_open_t2_pct"] > 0 else 0 for x in rows]
        order = sorted(rows, key=lambda x: -x["score"])
        top = order[:max(1, int(len(order) * 0.2))]
        metrics = backtest_metrics([
            {"date": x["date"], "sell_date": x.get("sell_date"),
             "return_pct": x["return_open_t2_pct"]} for x in top])
        results[name] = {
            "auc": auc_score([x["score"] for x in rows], labels),
            "top20_avg_return_pct": metrics.get("avg_net_return_pct"),
            "top20_win_rate_pct": metrics.get("win_rate_pct"),
            "scored_samples": len(rows),
        }
    if not results:
        return {"chosen": "logistic", "candidates": {}, "unavailable": unavailable,
                "note": "全部候选验证失败，降级逻辑回归"}
    chosen = max(results, key=lambda n: (
        results[n]["auc"] or 0, results[n]["top20_avg_return_pct"] or -99))
    return {"chosen": chosen, "candidates": results, "unavailable": unavailable,
            "note": "walk-forward 扩展窗口60/20日；AUC主、Top20%平均净收益次"}



def predict_latest(pool_days: dict[str, Any], prices: dict[str, Any], top_n: int = 30,
                   llm_history: dict[str, Any] | None = None,
                   governance_blacklist: dict[str, dict[str, Any]] | None = None,
                   ) -> dict[str, Any]:
    """当日预测排序：训练样本池 = 首板样本 + 全市场大涨>=8%样本（用户
    2027-01-01：第一天大涨8个点以上进观察池，不是涨停首板；不含 T+1 竞价
    涨幅，因收盘时未知），榜单仍给最新交易日首板股票打分排序，连板不进榜，
    全市场大涨观察池入池标的另行输出 watchpool_big_gain_pool。
    暴雷/造假治理黑名单股硬排除：不进训练、不进榜，记入 excluded 公示。"""
    samples = build_samples(pool_days, prices, llm_features=llm_history)
    dates = sorted(pool_days or {})
    if not dates:
        return {"status": "no_data", "predictions": [], "excluded": []}
    if governance_blacklist is None:
        governance_blacklist = load_governance_blacklist()
    # 全市场大涨池：覆盖范围=价格缓存内股票/日期，缓存外抓不到（报告注明）
    _names = {}
    for _day in (pool_days or {}).values():
        for _s in _day.get("stocks") or []:
            _names[str(_s.get("code"))] = _s.get("name")
    big_samples = build_big_gain_samples(
        prices, names=_names, llm_features=llm_history,
        governance_blacklist=governance_blacklist)
    _price_dates = sorted({d for series in (prices or {}).values()
                           for d in (series or {})})
    feature_names = list(FULL_FEATURES)  # 纯三特征，无竞价等旧特征
    # 最新交易日可能尚无收盘价（盘中运行/价格源未更新）：向前回退到最近一个能构造特征的交易日，
    # 避免用空预测覆盖上一期好数据。
    latest = dates[-1]
    train: list[dict[str, Any]] = []
    latest_rows: list[dict[str, Any]] = []
    gov_excluded: dict[str, str] = {}
    for candidate in reversed(dates[-5:]):
        latest = candidate
        train = [x for x in samples if x.get("status") == "ok" and x["date"] < latest
                 and x.get("return_open_t2_pct") is not None and _is_first_board(x)
                 and not (x.get("features") or {}).get("is_giant_volume")]
        _train_keys = {(x["date"], str(x.get("code"))) for x in train}
        train += [x for x in big_samples
                  if x.get("status") == "ok" and x["date"] < latest
                  and x.get("return_open_t2_pct") is not None
                  and (x["date"], str(x.get("code"))) not in _train_keys]
        synthetic = {code: dict(series) for code, series in (prices or {}).items()}
        for stock in pool_days[latest].get("stocks") or []:
            code = str(stock.get("code"))
            series = _series(prices, code)
            last = _day_at(series, latest)
            if not last:
                # 价格源当日日线未更新（如收盘后腾讯日线延迟）时，用涨停池
                # change_pct + 前收合成当日K线兜底，避免整榜回退到上一交易日
                # 推旧榜（2026-12-30事故：池子有当日41只却出12-29榜）。
                past = [(d, v) for d, v in series if d < latest]
                chg = _num(stock.get("change_pct"))
                if not past or chg is None:
                    continue
                prev_close = _num(past[-1][1].get("close")) or 0
                if prev_close <= 0:
                    continue
                close = prev_close * (1 + chg / 100)
                amount = _stock_amount(stock)
                volume = amount / close / 100 if amount and close else (
                    _num(past[-1][1].get("volume")) or 0)
                last = {"open": close, "close": close, "high": close,
                        "low": close, "volume": volume}
                synthetic.setdefault(code, {})[latest] = last
            base = _num(last.get("close")) or 0
            synthetic.setdefault(code, {})
            for offset in (1, 2):
                fake_date = (datetime.strptime(latest, "%Y-%m-%d") + timedelta(days=offset)).strftime("%Y-%m-%d")
                synthetic[code].setdefault(fake_date, {"open": base, "close": base, "high": base, "low": base, "volume": 0})
        latest_rows = [x for x in build_samples(pool_days, synthetic, llm_features=llm_history)
                       if x["date"] == latest and x.get("features") and _is_first_board(x)]
        # 治理硬排除：黑名单 + 涨停池/新闻关键词 + 当日 LLM 催化 reason 关键词；
        # 训练样本与当日候选同口径剔除（雷股溢价不学、雷股不进榜）
        llm_day = (llm_history or {}).get(latest) or {}
        extra_texts = {
            str(code): [str((item or {}).get("reason") or "")]
            for code, item in llm_day.items() if isinstance(item, dict)
        }
        gov_excluded = governance_exclusions(
            pool_days, blacklist=governance_blacklist, extra_texts=extra_texts)
        train = [x for x in train if str(x.get("code")) not in gov_excluded]
        latest_rows = [x for x in latest_rows if str(x.get("code")) not in gov_excluded]
        if train and latest_rows:
            break
    # 当日涨停池中被治理排除的股票公示（不限首板，便于用户核对剔除了谁）
    excluded = [
        {"code": str(s.get("code")), "name": s.get("name"),
         "boards": int(_num(s.get("boards")) or 0),
         "reason": gov_excluded[str(s.get("code"))]}
        for s in pool_days[latest].get("stocks") or []
        if str(s.get("code")) in gov_excluded
    ]
    if not train or not latest_rows:
        return {"status": "insufficient_data", "trade_date": latest,
                "predictions": [], "excluded": excluded}
    # 催化真实性：优先读 llm_catalyst_history.json 当日分析（Muse 每日
    # 15:10 写入，source=muse）；历史文件没有的票才调外部 LLM 兜底。
    # 旧逻辑只认外部调用结果，外部未配置时 llm_analyzed 恒为 0，
    # Muse 的分析从未进入打分修正——这是 2026-12-30 修复的根源问题。
    candidate_codes = {row["code"] for row in latest_rows}
    llm_results: dict[str, dict[str, Any]] = {}
    for code, raw in ((llm_history or {}).get(latest) or {}).items():
        item = _normalize_llm_item(raw)
        if item and str(code) in candidate_codes:
            llm_results[str(code)] = item
    llm_from_history = len(llm_results)
    missing_stocks = [
        s for s in pool_days[latest].get("stocks") or []
        if int(_num(s.get("boards")) or 0) == 1
        and str(s.get("code")) not in gov_excluded
        and str(s.get("code")) not in llm_results]
    external_results = llm_analyze_stocks(missing_stocks, latest) if missing_stocks else {}
    for code, raw in external_results.items():
        item = _normalize_llm_item(raw)
        if item:
            llm_results[str(code)] = item
    llm_from_external = len(llm_results) - llm_from_history
    for row in latest_rows:
        item = llm_results.get(row["code"])
        if item:
            row["features"].update(llm_to_features(item))
            row["llm_catalyst"] = item
            # 催化真实性作为三特征输入进模型（不做榜外人工加分）；
            # 外部兜底新分析在此回填，同步更新组合分
            f = row["features"]
            f["catalyst_authenticity"] = item["authenticity_score"]
            f["watchpool_score"] = _morphology_score(
                f.get("ma_convergence_width"), f.get("ma_convergence_days"),
                f.get("volume_vs_convergence"), item["authenticity_score"],
                f.get("true_core_score"))
            if isinstance(row.get("watchpool"), dict):
                row["watchpool"].update({
                    "catalyst_authenticity": item["authenticity_score"],
                    "watchpool_score": f["watchpool_score"]})
    # 第二阶段确认模型：只用标签已在 latest 前实现的入池样本训练，防未来函数；
    # 今日刚完成 T+2 观察的入池标的在此给出 3 天综合确认分。
    # 第二阶段样本=入池标的（不要求第一阶段 T+1 买得进，T+3 买入另行判定）
    _confirm_keys = set()
    confirm_train = []
    for x in samples + big_samples:
        key = (x["date"], str(x.get("code")))
        if key in _confirm_keys:
            continue
        if (x["date"] < latest
                and str(x.get("code")) not in gov_excluded
                and x.get("features", {}).get("in_watchpool")
                and (((x.get("watchpool") or {}).get("confirm") or {})
                     .get("label_sell_date") or "9999") <= latest):
            _confirm_keys.add(key)
            confirm_train.append(x)
    confirm_model = fit_watchpool_confirm_model(confirm_train)
    watchpool_confirmations = []
    _confirmation_keys = set()
    for row in samples + big_samples:
        confirm = ((row.get("watchpool") or {}).get("confirm") or {})
        _key = (row["date"], str(row.get("code")))
        if (row.get("features", {}).get("in_watchpool")
                and confirm.get("score_asof_date") == latest
                and _key not in _confirmation_keys
                and str(row.get("code")) not in gov_excluded):
            _confirmation_keys.add(_key)
            pred_confirm = predict_watchpool_confirm(
                confirm_model, confirm.get("features") or {})
            watchpool_confirmations.append({
                "entry_date": row["date"], "code": row["code"],
                "name": row.get("name"), "theme": row.get("theme"),
                "score_asof_date": latest,
                "confirm_features": confirm.get("features"),
                "confirm_score": pred_confirm["score"],
                "confirm_status": row["watchpool"].get("confirm_status"),
                "vetoed": pred_confirm["vetoed"],
                "method": pred_confirm["method"],
                "insufficient_sample": pred_confirm["insufficient_sample"],
                "note": pred_confirm["note"],
            })
    selection = select_prediction_model(train, feature_names)
    chosen_model = selection["chosen"]
    try:
        row_scores = _fit_predict_scores(chosen_model, train, latest_rows, feature_names)
    except Exception as exc:  # noqa: BLE001 树模型全量训练失败时降级
        print(f"[model-select] {chosen_model} 全量训练失败，降级逻辑回归: {exc}")
        chosen_model = "logistic"
        selection = {**selection, "chosen": "logistic",
                     "note": selection.get("note", "") + "；全量训练失败降级"}
        row_scores = _fit_predict_scores("logistic", train, latest_rows, feature_names)
    predictions = []
    for row, score in zip(latest_rows, row_scores):
        feat = row["features"]
        role_label = {2.0: "龙头", 1.0: "前排", 0.0: "跟风", -1.0: "独苗"}.get(feat.get("role_code"), "-")
        llm_item = row.get("llm_catalyst")
        # 纯模型预测（用户2026-12-31）：排序/评分只由三特征模型输出决定，
        # 不加人工主观调整；旧人工扣分/加分（llm_bonus、开板、晚封/尾盘、
        # 缩量、独苗、扩散）全部移除，仅保留 0.0 展示字段兼容旧榜单格式。
        # 催化真实性与真核心分已作为三特征输入进模型，不做榜外加分。
        llm_bonus = 0.0
        tail_penalty = 0.0
        lone_penalty = 0.0
        stage_code_val = feat.get("theme_stage_code")
        stage_label = THEME_STAGE_LABELS.get(stage_code_val, "-")
        diffusion_penalty = 0.0
        warning = f"{stage_label}期概念股，注意危险" if feat.get("diffusion_risk") else ""
        volume_penalty = 0.0
        open_board_penalty = 0.0
        late_seal_penalty = 0.0
        final_score = round(score * 100, 1)
        predictions.append({
            "code": row["code"], "name": row.get("name"), "theme": row.get("theme"),
            "catalyst_type": (llm_item or {}).get("catalyst_type") or row.get("catalyst_type"),
            "role": role_label,
            "score": final_score,
            "model_score": round(score * 100, 1),
            "llm_bonus": llm_bonus,
            "tail_seal_penalty": tail_penalty,
            "open_board_penalty": open_board_penalty,
            "late_seal_penalty": late_seal_penalty,
            "seal_quality": feat.get("seal_quality"),
            "low_volume_penalty": volume_penalty,
            "lone_penalty": lone_penalty,
            "theme_stage": stage_label,
            "fermentation_scope": row.get("fermentation_scope"),
            "fermentation_basis": row.get("fermentation_basis"),
            "diffusion_penalty": diffusion_penalty,
            "warning": warning,
            "win_probability_pct": round(score * 100, 1),
            # 三特征观察池（榜单可见；确认状态预测时为 pending，次日量价确认）
            "ma_convergence_width": feat.get("ma_convergence_width"),
            "ma_convergence_days": feat.get("ma_convergence_days"),
            "is_converged": bool(feat.get("is_converged")),
            "breakout_gain_pct": feat.get("breakout_gain_pct"),
            "volume_vs_convergence": feat.get("volume_vs_convergence"),
            "convergence_volume_cv": feat.get("convergence_volume_cv"),
            "convergence_volume_trend_slope": feat.get(
                "convergence_volume_trend_slope"),
            "recent5_volume_vs_convergence": feat.get(
                "recent5_volume_vs_convergence"),
            "is_breakout": bool(feat.get("is_breakout")),
            "catalyst_authenticity": feat.get("catalyst_authenticity"),
            "true_core_score": feat.get("true_core_score"),
            "is_true_core": bool(feat.get("is_true_core")),
            "watchpool_score": feat.get("watchpool_score"),
            "in_watchpool": bool(feat.get("in_watchpool")),
            "watchpool_confirm_status": (
                "pending" if feat.get("in_watchpool") else "not_in_watchpool"),
            # 第二阶段确认分 T+2 收盘后才有，入池当日为 pending 不编造
            "watchpool_confirm_score": None,
            "watchpool_confirm_method": confirm_model.get("method"),
            "watchpool_confirm_insufficient_sample": confirm_model.get(
                "insufficient_sample"),
            "llm_catalyst": (
                {"catalyst_type": llm_item["catalyst_type"],
                 "evidence_level": llm_item["evidence_level"],
                 "business_relevance": llm_item["business_relevance"],
                 "is_rumor": llm_item["is_rumor"],
                 "authenticity_score": llm_item["authenticity_score"],
                 "reason": llm_item["reason"]}
                if llm_item else None
            ),
            "brief": (
                f"粘合:{feat.get('ma_convergence_days')}日"
                f"(宽{feat.get('ma_convergence_width')}) "
                f"突破:涨{feat.get('breakout_gain_pct')}%"
                f"量比粘合均量{feat.get('volume_vs_convergence')} "
                f"催化真实性:{feat.get('catalyst_authenticity')} "
                f"真核心分:{feat.get('true_core_score')} "
                f"观察池:{'是' if feat.get('in_watchpool') else '否'} "
                f"梯队:{role_label} 阶段:{stage_label}"
                + (f" ⚠{warning}" if warning else "")
            ),
        })
    predictions.sort(key=lambda r: -r["score"])
    # 持续推荐：第一天入池->观察2天确认->每天更新衰减分数持续推，
    # 巨量硬停推、分数低于阈值自动停推（用户定版）
    _rec_keys = set()
    _rec_samples = []
    for x in samples + big_samples:
        _k = (x["date"], str(x.get("code")))
        if _k in _rec_keys or str(x.get("code")) in gov_excluded:
            continue
        _rec_keys.add(_k)
        _rec_samples.append(x)
    _rec_rows = build_recommendation_rows(
        _rec_samples, prices, confirm_model=confirm_model, entry_mode="push")
    _rec_learning_rows = build_recommendation_rows(
        _rec_samples, prices, confirm_model=confirm_model, entry_mode="learning")
    _rec_train_rows = [r for r in _rec_learning_rows
                       if (r.get("label_sell_date") or "9999") <= latest]
    _latest_price_date0 = _price_dates[-1] if _price_dates else latest
    watchpool_recommendations = sorted(
        [r for r in _rec_rows if r["date"] == _latest_price_date0],
        key=lambda r: -r["recommend_score"])
    watchpool_recommendation_model = fit_recommendation_model(_rec_train_rows)
    _simple_rows = build_simple_rule_rows(
        prices, names=_names,
        governance_blacklist={c: {} for c in gov_excluded})
    _pred_by_code = {str(r.get("code")): r for r in predictions}
    _simple_pushes = overlay_news_sector(
        [r for r in _simple_rows if r.get("push_date") == _latest_price_date0],
        _pred_by_code, llm_results)
    _simple_entries_latest = overlay_news_sector(
        [r for r in _simple_rows if r["entry_date"] == _latest_price_date0],
        _pred_by_code, llm_results)
    _big_entries = scan_watchpool_entries(
        prices, names=_names, governance_blacklist=governance_blacklist)
    _latest_price_date = _price_dates[-1] if _price_dates else None
    watchpool_big_gain_pool = {
        "definition": "全市场当日涨幅>=8%（不要求涨停）+30/60/120日均线形态"
                      "（粘合宽度/天数连续形态特征）+量>=粘合均量1倍，量比超出部分连续学习权重",
        "coverage_codes": len(prices or {}),
        "coverage_date_range": [_price_dates[0], _price_dates[-1]] if _price_dates else [],
        "big_gain_samples": len(big_samples),
        "entries_total_deduped": len(_big_entries),
        "entries_latest_price_date": [
            e for e in _big_entries if e["date"] == _latest_price_date],
        "latest_price_date": _latest_price_date,
        "note": "覆盖=价格缓存内股票/日期，非全A股实时全集；缓存外股票与缓存"
                "最新日之后的大涨标的抓不到，需先补价格缓存。同股5个交易日内"
                "重复满足只记第一次入池。",
    }
    return {
        "status": "ok",
        "model_version": f"chase-v2-{chosen_model}",
        "model_selection": selection,
        "backfill": backfill_state(pool_days),
        "trade_date": latest,
        "pool_latest_date": dates[-1],
        "stale": latest < dates[-1],
        "generated_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
        "train_samples": len(train),
        "feature_names": feature_names,
        "excluded": excluded,
        "governance_blacklist_size": len(governance_blacklist),
        "note": "训练池=首板+全市场大涨>=8%样本，榜单只含首板：纯三特征模型预测（均线粘合30/60/120宽度/天数连续形态+大涨>=8%+量>=粘合均量1倍（量比超出部分连续学习权重）+新闻催化真实性/真核心分），排序/评分只由模型输出决定，无人工加减分；旧特征与人工扣分仅保留展示字段不参与排序；观察池标记in_watchpool；第二阶段确认模型学习入池后T+1/T+2量价，T+2收盘后给3天综合确认分（watchpool_confirmations），标签T+3开盘买/T+4开盘卖，样本不足时公式版兜底并标注；治理暴雷硬排除见excluded。仅供研究，不构成投资建议。",
        "stage1_feature_weights": stage1_feature_weights(train, feature_names),
        "watchpool_confirm_model": confirm_model,
        "watchpool_confirmations": watchpool_confirmations,
        "push_basis": "simple_rule_only_no_morphology",
        "push_note": "不要形态(用户2027-01-01定版):推送只用简化规则版"
                     "(大涨>=8%放量入池/观察2天确认/三天量>前10天均量/"
                     "5倍量放弃/一字板不看量)叠加新闻发酵板块核心校准;"
                     "形态特征与形态模型分数不进推送决策,相关字段仅研究留存",
        "simple_rule_pushes": _simple_pushes,
        "simple_rule_entries_latest": _simple_entries_latest,
        "simple_rule_backtest": evaluate_simple_rule(_simple_rows),
        "legacy_morphology_research_only": {
            "watchpool_recommendation_model": watchpool_recommendation_model,
            "watchpool_big_gain_pool": watchpool_big_gain_pool,
            "note": "形态研究留存,不进推送决策"},
        "llm_analyzed": len(llm_results),
        "llm_from_history": llm_from_history,
        "llm_from_external": llm_from_external,
        # 只回写外部新分析，避免覆盖 Muse 已写入的历史文件当日结果
        "llm_history_update": (
            {latest: {c: llm_results[c] for c in external_results if c in llm_results}}
            if external_results else {}),
        "predictions": predictions[:top_n],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="追涨停预测+回测（T涨停→T+1买→T+2卖）")
    parser.add_argument("--pool", default=str(ROOT / "data" / "limitup_history_full.json"))
    parser.add_argument("--cache", default=str(ROOT / "data" / "chase_cache" / "price_cache.json"))
    parser.add_argument("--fetch-prices", action="store_true", help="抓取/补齐日线价格缓存")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", default=str(ROOT / "docs" / "chase_backtest_report.md"))
    parser.add_argument("--json", default=str(ROOT / "data" / "chase_backtest.json"))
    parser.add_argument("--predict", action="store_true", help="生成最新交易日涨停池预测排序")
    parser.add_argument("--prediction", default=str(ROOT / "site" / "chase" / "predictions.json"))
    args = parser.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    pool_days = pool.get("days") or {}
    dates = sorted(pool_days)
    codes = sorted({str(s.get("code")) for d in dates for s in pool_days[d].get("stocks") or [] if s.get("code")})
    cache_path = Path(args.cache)
    if args.fetch_prices:
        start = (datetime.strptime(dates[0], "%Y-%m-%d") - timedelta(days=100)).strftime("%Y-%m-%d")
        end = (datetime.strptime(dates[-1], "%Y-%m-%d") + timedelta(days=10)).strftime("%Y-%m-%d")
        info = fetch_prices_cached(codes, start, end, cache_path, workers=args.workers)
        print(f"价格缓存：抓取 {info['fetched']} 只，失败 {len(info['errors'])} 只")
        for err in info["errors"][:10]:
            print(" ", err)
        prices = info["cache"]
    else:
        prices = load_price_cache(cache_path)
    llm_hist_path = ROOT / "data" / "chase" / "llm_catalyst_history.json"
    llm_history: dict[str, Any] = {}
    if llm_hist_path.exists():
        try:
            llm_history = json.loads(llm_hist_path.read_text(encoding="utf-8"))
        except ValueError:
            llm_history = {}
    result = run_backtest(pool_days, prices, llm_history=llm_history)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(render_report(result), encoding="utf-8")
    state_path = ROOT / "data" / "chase" / "backfill_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(backfill_state(pool_days), ensure_ascii=False, indent=2),
                          encoding="utf-8")
    if args.predict:
        prediction = predict_latest(pool_days, prices, llm_history=llm_history)
        update = prediction.pop("llm_history_update", {})
        if update:
            for day_key, day_items in update.items():
                merged = dict(llm_history.get(day_key) or {})
                merged.update(day_items or {})
                llm_history[day_key] = merged
            llm_hist_path.parent.mkdir(parents=True, exist_ok=True)
            llm_hist_path.write_text(json.dumps(llm_history, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
            print(f"大模型催化特征已落盘积累：{llm_hist_path}（共{len(llm_history)}个交易日）")
        # 递归闭环：账本回填实际结果 → 漂移监控 → 当日预测入账 → 模型版本留档
        ledger_path = ROOT / "data" / "chase" / "predictions_ledger.json"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger = []
        if ledger_path.exists():
            try:
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            except ValueError:
                ledger = []
        all_samples = build_samples(pool_days, prices)
        backfill_ledger(ledger, all_samples)
        prediction["drift"] = drift_monitor(ledger)
        append_predictions_to_ledger(ledger, prediction)
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
        versions_dir = ROOT / "data" / "chase" / "model_versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        version_file = versions_dir / f"model_{prediction.get('trade_date')}.json"
        version_file.write_text(json.dumps(
            {"trade_date": prediction.get("trade_date"), "model_version": prediction.get("model_version"),
             "train_samples": prediction.get("train_samples"), "drift": prediction.get("drift")},
            ensure_ascii=False, indent=2), encoding="utf-8")
        for old_file in sorted(versions_dir.glob("model_*.json"))[:-10]:
            old_file.unlink()
        Path(args.prediction).parent.mkdir(parents=True, exist_ok=True)
        if not prediction.get("predictions") and Path(args.prediction).exists():
            try:
                old = json.loads(Path(args.prediction).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
            if old.get("predictions"):
                print("本次预测为空，保留上一期预测数据不覆盖")
                prediction = old
        Path(args.prediction).write_text(
            json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"预测排序已写入 {args.prediction}（{prediction.get('status')}）")
    print(json.dumps(result["meta"], ensure_ascii=False, indent=2))
    print(f"报告已写入 {args.report} 与 {args.json}")



# ---------- 递归更新：预测账本 / 标签回填 / 漂移监控 / 更新方式对比 ----------

RECURSIVE_FEATURES = ["model_recent_win_rate", "stock_model_win_rate", "theme_model_win_rate"]


def append_predictions_to_ledger(ledger: list[dict[str, Any]], prediction: dict[str, Any]) -> list[dict[str, Any]]:
    """把当日预测写入账本（同日期+代码去重，重复运行幂等）。"""
    seen = {(e.get("date"), e.get("code")) for e in ledger}
    for pred in prediction.get("predictions") or []:
        key = (prediction.get("trade_date"), pred.get("code"))
        if key in seen:
            continue
        ledger.append({
            "date": prediction.get("trade_date"), "code": pred.get("code"),
            "name": pred.get("name"), "theme": pred.get("theme"),
            "score": pred.get("score"), "model_version": prediction.get("model_version"),
            "actual_return_pct": None, "actual_win": None,
        })
        seen.add(key)
    return ledger


def backfill_ledger(ledger: list[dict[str, Any]], samples: list[dict[str, Any]]) -> int:
    """用已实现样本回填账本实际结果（T+2 净收益），返回新回填条数。"""
    by_key = {(s["date"], s["code"]): s for s in samples if s.get("status") == "ok"}
    filled = 0
    for entry in ledger:
        if entry.get("actual_return_pct") is not None:
            continue
        sample = by_key.get((entry.get("date"), entry.get("code")))
        if sample and sample.get("return_open_t2_pct") is not None:
            entry["actual_return_pct"] = sample["return_open_t2_pct"]
            entry["actual_win"] = bool(sample["return_open_t2_pct"] > 0)
            filled += 1
    return filled


def drift_monitor(ledger: list[dict[str, Any]], window: int = 200) -> dict[str, Any]:
    """漂移监控：近期已实现预测的 AUC/胜率，低于阈值报警。"""
    realized = [e for e in ledger if e.get("actual_win") is not None][-window:]
    if len(realized) < 30:
        return {"status": "insufficient_data", "realized": len(realized), "alert": False}
    scores = [float(e.get("score") or 0) for e in realized]
    labels = [1 if e["actual_win"] else 0 for e in realized]
    auc = auc_score(scores, labels)
    win_rate = round(sum(labels) / len(labels) * 100, 2)
    alert = bool((auc is not None and auc < 0.52) or win_rate < 45)
    return {
        "status": "ok", "realized": len(realized), "recent_auc": auc,
        "recent_win_rate_pct": win_rate, "alert": alert,
        "action": "触发全量重训并检查特征漂移" if alert else "正常",
    }


def add_recursive_features(samples: list[dict[str, Any]], ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """递归特征：模型自身历史预测表现（严格只用样本日期之前已实现的结果，防泄漏）。"""
    realized = [e for e in ledger if e.get("actual_win") is not None]
    for sample in samples:
        past = [e for e in realized if str(e.get("date")) < sample["date"]]
        def win_rate(rows: list[dict[str, Any]]) -> float | None:
            return round(sum(1 for e in rows if e["actual_win"]) / len(rows), 4) if rows else None
        sample["features"]["model_recent_win_rate"] = win_rate(past[-200:])
        sample["features"]["stock_model_win_rate"] = win_rate(
            [e for e in past if e.get("code") == sample["code"]])
        sample["features"]["theme_model_win_rate"] = win_rate(
            [e for e in past if e.get("theme") == sample.get("theme")])
    return samples


def _fit_logistic_weighted(X: list[list[float]], y: list[int], weights: list[float],
                           *, l2: float = 1.0, lr: float = 0.2, epochs: int = 40) -> tuple[list[float], float]:
    """带样本权重的逻辑回归（时间衰减权重用）。"""
    n = len(X)
    d = len(X[0]) if X else 0
    if not n or not d:
        return [], 0.0
    w = [0.0] * d
    total_w = sum(weights) or 1.0
    pos_rate = min(max(sum(wi * yi for wi, yi in zip(weights, y)) / total_w, 1e-3), 1 - 1e-3)
    b = math.log(pos_rate / (1 - pos_rate))
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi, wi in zip(X, y, weights):
            err = (_sigmoid(b + sum(wj * xij for wj, xij in zip(w, xi))) - yi) * wi
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / total_w + l2 * w[j] / n)
        b -= lr * gb / total_w
    return w, b


def compare_update_modes(samples: list[dict[str, Any]], feature_names: list[str] | None = None,
                         *, train_days: int = 60, test_days: int = 20,
                         half_life_days: float = 40.0) -> dict[str, Any]:
    """递归更新方式对比：(a)固定窗口滚动重训 (b)时间衰减权重 (c)LightGBM增量续训。

    同一切分/同一标签，输出各方式 AUC 与前20%分组收益。
    """
    feature_names = feature_names or FULL_FEATURES
    ok = [s for s in samples if s.get("status") == "ok" and s.get("return_open_t2_pct") is not None]
    dates = sorted({s["date"] for s in ok})
    date_index = {d: i for i, d in enumerate(dates)}
    try:
        import lightgbm as lgb  # type: ignore
    except ImportError:
        lgb = None
    modes = ["滚动窗口重训(60日)", "时间衰减权重"]
    if lgb is not None:
        modes.append("LightGBM增量续训")
    scored: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    lgb_model = None
    start = train_days
    while start < len(dates):
        test_dates = set(dates[start:start + test_days])
        test = [s for s in ok if s["date"] in test_dates]
        if not test:
            start += test_days
            continue
        # (a) 固定窗口
        window_dates = set(dates[start - train_days:start])
        train_w = [s for s in ok if s["date"] in window_dates]
        # (b) 扩展窗口 + 时间衰减
        train_all = [s for s in ok if date_index[s["date"]] < start]
        for mode, train in (("滚动窗口重训(60日)", train_w), ("时间衰减权重", train_all)):
            if not train:
                continue
            y = [1 if s["return_open_t2_pct"] > 0 else 0 for s in train]
            if not (0 < sum(y) < len(y)):
                continue
            scaler = _fit_scaler([{"features": s["features"]} for s in train], feature_names)
            X = [_design_row(s, feature_names, scaler) for s in train]
            if mode == "时间衰减权重":
                weights = [0.5 ** ((start - 1 - date_index[s["date"]]) / half_life_days) for s in train]
                w, b = _fit_logistic_weighted(X, y, weights)
            else:
                w, b = _fit_logistic(X, y, epochs=40)
            for s in test:
                x = _design_row(s, feature_names, scaler)
                scored[mode].append({**s, "score": round(_sigmoid(b + sum(wj * xj for wj, xj in zip(w, x))), 4)})
        # (c) LightGBM warm start：在上一折模型上用新数据继续训练
        if lgb is not None and train_all:
            y = [1 if s["return_open_t2_pct"] > 0 else 0 for s in train_all]
            if 0 < sum(y) < len(y):
                X_train, impute = _matrix(train_all, feature_names)
                X_test, _ = _matrix(test, feature_names, impute)
                clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=31, verbose=-1)
                clf.fit(X_train, y, init_model=lgb_model)
                lgb_model = clf
                for s, p in zip(test, clf.predict_proba(X_test)[:, 1]):
                    scored["LightGBM增量续训"].append({**s, "score": round(float(p), 4)})
        start += test_days
    out: dict[str, Any] = {}
    for mode, rows in scored.items():
        if not rows:
            continue
        scores = [r["score"] for r in rows]
        labels = [1 if r["return_open_t2_pct"] > 0 else 0 for r in rows]
        order = sorted(rows, key=lambda r: -r["score"])
        group = max(1, int(len(order) * 0.2))
        top = backtest_metrics([{"date": r["date"], "sell_date": r.get("sell_date"),
                                 "return_pct": r["return_open_t2_pct"]} for r in order[:group]])
        out[mode] = {"scored_samples": len(rows), "auc": auc_score(scores, labels),
                     "top20_avg_net_return_pct": top.get("avg_net_return_pct"),
                     "top20_win_rate_pct": top.get("win_rate_pct")}
    best = max(out, key=lambda m: out[m]["auc"] or 0) if out else None
    return {"modes": out, "best_mode": best,
            "note": "LightGBM增量续训需可选依赖 lightgbm；其余两种纯Python实现。"}


if __name__ == "__main__":
    main()
