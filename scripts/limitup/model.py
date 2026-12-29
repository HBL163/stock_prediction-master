#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""每日收盘后更新的轻量垂直模型（纯 Python 逻辑回归 + 题材晋级统计）。

定位：不训练 LLM 权重，只用每日新增的涨停/观察池样本做两件可核验的事：
1. 连板晋级模型：用当日涨停股特征（连板数、封单/流通市值、首封时间、开板次数、
   换手、涨停类型、题材热度、最强相关板块评分）预测次日继续涨停概率；
2. 观察池模型：用候选股特征（涨幅、换手、市值、估值、盈利、所属强相关板块评分等）
   预测次日涨停概率（样本不足时保持“样本积累中”，不输出概率）；
3. 题材晋级率统计：按同花顺涨停原因关键词统计历史样本的次日晋级比例。

同时把每日数据导出为 JSONL（data/limitup_sft.jsonl），供后续在 GPU 环境微调
垂直 LLM 使用。所有输出仅供研究，不构成投资建议。
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CN_TZ = timezone(timedelta(hours=8))
MIN_TRAIN_SAMPLES = 20
KEEP_DAYS = 120
MODEL_VERSION = 1

LIMITUP_FEATURES = [
    "boards",
    "seal_to_cap_pct",
    "seal_amount_yi",
    "first_limit_minutes",
    "open_times",
    "turnover_rate",
    "is_yizi",
    "is_t",
    "reason_count",
    "theme_heat",
    "primary_board_score",
    "news_hits",
    "float_market_cap_100m",
    "board_member_limitup_count",
    "market_limitup_total",
    "market_max_board",
    "market_first_board_ratio",
]

# 多周期标签（有后续价格数据时填充，没有则留空）：
# 次日开盘溢价 / 次日收盘收益 / 3日收益 / 5日收益 / 次日是否大面（收盘跌幅<=阈值）
LABEL_KEYS = [
    "next_open_premium_pct",
    "next_close_return_pct",
    "return_3d_pct",
    "return_5d_pct",
    "next_big_drop",
]
BIG_DROP_THRESHOLD_PCT = -5.0


def _empty_labels() -> dict[str, Any]:
    return {k: None for k in LABEL_KEYS}

WATCHLIST_FEATURES = [
    "change_pct",
    "turnover_pct",
    "float_market_cap_100m",
    "pe",
    "pb",
    "net_profit_yoy_pct",
    "board_score_sum",
    "primary_board_score",
    "primary_member_limitup_count",
    "n_boards",
]


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _split_reason(text: Any) -> list[str]:
    parts = [p.strip() for p in str(text or "").split("+") if p.strip()]
    out, seen = [], set()
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _first_limit_minutes(value: Any) -> float | None:
    """把 HH:MM:SS 转换为开盘后分钟数（09:30 = 0）。"""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        h, m, s = [int(x) for x in text.split(":")]
    except (ValueError, TypeError):
        return None
    return max(0.0, (h * 60 + m + s / 60.0) - (9 * 60 + 30))


def _features_limitup(
    stock: dict[str, Any],
    report: dict[str, Any],
    related_report: dict[str, Any],
    news_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    theme_counts = {t.get("keyword"): t.get("count") or 0 for t in report.get("themes") or []}
    reasons = stock.get("reasons") or _split_reason(stock.get("reason"))
    theme_heat = max([theme_counts.get(k, 0) for k in reasons] or [0])
    news_theme_counts = {
        t.get("keyword"): int(t.get("item_count") or 0)
        for t in (news_report or {}).get("themes") or []
    }
    news_stock_counts = {
        s.get("code"): int(s.get("item_count") or 0)
        for s in (news_report or {}).get("stocks") or []
    }
    news_hits = max([news_theme_counts.get(k, 0) for k in reasons] or [0]) + news_stock_counts.get(
        stock.get("code"), 0
    )
    primary = ((related_report.get("stock_primary_boards") or {}).get(stock.get("code")) or {})
    limit_type = str(stock.get("limit_up_type") or "")
    seal = _num(stock.get("seal_amount"))
    # 大盘情绪与板块强度：从当日涨停池 report / 强相关板块直接可得
    pool = report.get("stocks") or []
    boards_list = [int(_num(x.get("boards")) or 0) for x in pool if isinstance(x, dict)]
    board_member_count = _num(primary.get("member_limitup_count"))
    if board_member_count is None:
        for b in related_report.get("boards") or []:
            if b.get("name") == primary.get("board"):
                board_member_count = _num(b.get("member_limitup_count"))
                break
    float_cap = _num(stock.get("float_market_cap"))
    return {
        "boards": _num(stock.get("boards")),
        "seal_to_cap_pct": _num(stock.get("seal_to_cap_pct")),
        "seal_amount_yi": round(seal / 1e8, 4) if seal is not None else None,
        "first_limit_minutes": _first_limit_minutes(stock.get("first_limit_up_time")),
        "open_times": _num(stock.get("open_times")),
        "turnover_rate": _num(stock.get("turnover_rate")),
        "is_yizi": 1.0 if limit_type == "一字板" else 0.0,
        "is_t": 1.0 if limit_type == "T字板" else 0.0,
        "reason_count": float(len(reasons)),
        "theme_heat": float(theme_heat),
        "primary_board_score": float(primary.get("score") or 0.0),
        "news_hits": float(news_hits),
        "float_market_cap_100m": round(float_cap / 1e8, 4) if float_cap is not None else None,
        "board_member_limitup_count": board_member_count,
        "market_limitup_total": float(len(pool)) if pool else None,
        "market_max_board": float(max(boards_list)) if boards_list else None,
        "market_first_board_ratio": (
            round(sum(1 for b in boards_list if b <= 1) / len(boards_list), 4) if boards_list else None
        ),
    }


def _features_candidate(cand: dict[str, Any]) -> dict[str, Any]:
    boards = cand.get("boards") or []
    primary = boards[0] if boards else {}
    board_score_sum = cand.get("board_score_sum")
    if board_score_sum is None:
        board_score_sum = sum(b.get("score") or 0 for b in boards)
    return {
        "change_pct": _num(cand.get("change_pct")),
        "turnover_pct": _num(cand.get("turnover_pct")),
        "float_market_cap_100m": _num(cand.get("float_market_cap_100m")),
        "pe": _num(cand.get("pe")),
        "pb": _num(cand.get("pb")),
        "net_profit_yoy_pct": _num(cand.get("net_profit_yoy_pct")),
        "board_score_sum": float(board_score_sum or 0.0),
        "primary_board_score": float((primary.get("score") if primary else 0) or 0.0),
        "primary_member_limitup_count": float(cand.get("board_limitup_count") or 0.0),
        "n_boards": float(len(boards)),
    }


def _bootstrap_from_history(
    samples: dict[str, Any],
    limitup_history: dict[str, Any] | None,
    trade_date: str,
) -> None:
    """把此前只存了精简涨停名单的历史日补成样本（仅能填部分特征，缺失留 None）。"""
    days = samples.setdefault("days", {})
    hist_days = (limitup_history or {}).get("days") or {}
    for d in sorted(hist_days):
        if d >= trade_date or d in days:
            continue
        stocks = hist_days[d].get("stocks") or []
        if not stocks:
            continue
        kw_counter: Counter[str] = Counter()
        parsed = []
        for s in stocks:
            if not isinstance(s, dict) or not s.get("code"):
                continue
            reasons = _split_reason(s.get("reason"))
            for kw in reasons:
                kw_counter[kw] += 1
            parsed.append((s, reasons))
        rows = []
        for s, reasons in parsed:
            heat = max([kw_counter.get(k, 0) for k in reasons] or [0])
            features = {k: None for k in LIMITUP_FEATURES}
            features["boards"] = _num(s.get("boards"))
            features["reason_count"] = float(len(reasons))
            features["theme_heat"] = float(heat)
            hist_boards = [int(_num(x.get("boards")) or 0) for x, _ in parsed]
            features["market_limitup_total"] = float(len(parsed))
            features["market_max_board"] = float(max(hist_boards)) if hist_boards else None
            features["market_first_board_ratio"] = (
                round(sum(1 for b in hist_boards if b <= 1) / len(hist_boards), 4) if hist_boards else None
            )
            rows.append(
                {
                    "code": str(s.get("code")).zfill(6),
                    "name": s.get("name") or "",
                    "reasons": reasons,
                    "features": features,
                    "promoted_next": None,
                    "labels": _empty_labels(),
                }
            )
        if rows:
            days[d] = {"limitup": rows, "candidates": [], "source": "bootstrap_limitup_history"}


def update_samples(
    samples: dict[str, Any] | None,
    trade_date: str,
    report: dict[str, Any],
    related_report: dict[str, Any],
    limitup_history: dict[str, Any] | None = None,
    news_report: dict[str, Any] | None = None,
    price_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """累加当日样本，并用下一个交易日的涨停名单给前一日样本打标签。"""
    samples = samples if isinstance(samples, dict) else {}
    if not isinstance(samples.get("days"), dict):
        samples["days"] = {}
    samples.setdefault("meta", {})["note"] = "每日涨停晋级与观察池候选样本（次日结果用于训练轻量垂直模型）"
    _bootstrap_from_history(samples, limitup_history, trade_date)
    days = samples["days"]

    limitup_rows = []
    for s in report.get("stocks") or []:
        limitup_rows.append(
            {
                "code": s["code"],
                "name": s.get("name") or "",
                "reasons": list(s.get("reasons") or _split_reason(s.get("reason"))),
                "features": _features_limitup(s, report, related_report, news_report),
                "promoted_next": None,
                "close_price": _num(s.get("price")),
                "labels": _empty_labels(),
            }
        )
    candidate_rows = []
    for c in related_report.get("candidates") or []:
        candidate_rows.append(
            {
                "code": c["code"],
                "name": c.get("name") or "",
                "features": _features_candidate(c),
                "next_limitup": None,
            }
        )
    days[trade_date] = {"limitup": limitup_rows, "candidates": candidate_rows, "source": "daily_collector"}

    dates = sorted(days)
    for i, d in enumerate(dates[:-1]):
        nxt = dates[i + 1]
        if days[d].get("evaluated_on") == nxt:
            continue
        next_codes = {r.get("code") for r in days[nxt].get("limitup") or []}
        for r in days[d].get("limitup") or []:
            r["promoted_next"] = r.get("code") in next_codes
        for r in days[d].get("candidates") or []:
            r["next_limitup"] = r.get("code") in next_codes
        days[d]["evaluated_on"] = nxt

    _fill_price_labels(samples, price_history)

    for d in sorted(days)[:-KEEP_DAYS]:
        days.pop(d, None)
    return samples


def _price_series(price_history: dict[str, Any] | None, code: str) -> list[tuple[str, dict[str, Any]]]:
    """把 price_history 中某只股票的价格整理成按日期排序的 [(date, {open, close}), ...]。

    支持两种结构：{code: {date: {open, close}}} 或 {code: [{date, open, close}, ...]}。
    """
    raw = (price_history or {}).get(code) if isinstance(price_history, dict) else None
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        for d, v in raw.items():
            if isinstance(v, dict):
                out.append((str(d)[:10], v))
    elif isinstance(raw, list):
        for v in raw:
            if isinstance(v, dict) and v.get("date"):
                out.append((str(v["date"])[:10], v))
    return sorted(out)


def _fill_price_labels(samples: dict[str, Any], price_history: dict[str, Any] | None) -> None:
    """用后续价格数据填充多周期标签；数据缺失的标签保持 None，不报错。

    基准价为样本当日收盘价（行内 close_price，缺失时从 price_history 当日 close 取）。
    次日/3日/5日按 price_history 中该股后续交易日顺序取（第1/3/5个后续交易日）。
    """
    days = samples.get("days") or {}
    for d in sorted(days):
        for row in days[d].get("limitup") or []:
            labels = row.setdefault("labels", _empty_labels())
            for k in LABEL_KEYS:
                labels.setdefault(k, None)
            code = str(row.get("code") or "")
            series = _price_series(price_history, code)
            if not series:
                continue
            base = _num(row.get("close_price"))
            if base is None:
                for sd, sv in series:
                    if sd == d:
                        base = _num(sv.get("close"))
                        break
            if not base or base <= 0:
                continue
            future = [(sd, sv) for sd, sv in series if sd > d]
            if not future:
                continue
            nxt = future[0][1]
            next_open, next_close = _num(nxt.get("open")), _num(nxt.get("close"))
            if next_open is not None:
                labels["next_open_premium_pct"] = round((next_open / base - 1) * 100, 4)
            if next_close is not None:
                ret = round((next_close / base - 1) * 100, 4)
                labels["next_close_return_pct"] = ret
                labels["next_big_drop"] = bool(ret <= BIG_DROP_THRESHOLD_PCT)
            for horizon, key in ((3, "return_3d_pct"), (5, "return_5d_pct")):
                if len(future) >= horizon:
                    close_h = _num(future[horizon - 1][1].get("close"))
                    if close_h is not None:
                        labels[key] = round((close_h / base - 1) * 100, 4)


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


def _accuracy(X: list[list[float]], y: list[int], w: list[float], b: float) -> float:
    if not y:
        return 0.0
    correct = 0
    for xi, yi in zip(X, y):
        p = _sigmoid(b + sum(wj * xij for wj, xij in zip(w, xi)))
        correct += int((p >= 0.5) == bool(yi))
    return round(correct / len(y), 4)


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


def walk_forward_validation(
    labeled: list[tuple[str, dict[str, Any]]],
    features: list[str],
    label_key: str,
    *,
    min_train_samples: int = MIN_TRAIN_SAMPLES,
    max_folds: int = 20,
) -> dict[str, Any] | None:
    """按时间滚动的 walk-forward 验证：用历史日期训练、预测后续日期，绝不随机切分。

    扩展窗口：依次把每个后续日期作为验证日（训练集为该日之前全部样本），
    最多评估最近 max_folds 个验证日以控制计算量。汇总 AUC、准确率、
    “全猜不晋级”基准准确率，以及打分前20%/后20%分组的实际晋级率与
    次日收盘收益（标签里有 next_close_return_pct 时）。
    """
    dates = sorted({d for d, _ in labeled})
    if len(dates) < 2:
        return None
    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d, r in labeled:
        by_date[d].append(r)
    val_dates = []
    train_count = 0
    for d in dates:
        if train_count >= min_train_samples:
            val_dates.append(d)
        train_count += len(by_date[d])
    if not val_dates:
        return None
    val_dates = val_dates[-max_folds:]

    all_scores: list[float] = []
    all_labels: list[int] = []
    all_returns: list[float | None] = []
    folds = []
    for val_date in val_dates:
        train = [(d, r) for d, r in labeled if d < val_date]
        y_train = [1 if r.get(label_key) else 0 for _, r in train]
        if not train or sum(y_train) == 0 or sum(y_train) == len(y_train):
            continue
        scaler = _fit_scaler([r for _, r in train], features)
        X_train = [_vector(r, features, scaler) for _, r in train]
        w, b = _fit_logistic(X_train, y_train)
        val_rows = by_date[val_date]
        fold_scores = []
        for r in val_rows:
            x = _vector(r, features, scaler)
            p = _sigmoid(b + sum(wj * xij for wj, xij in zip(w, x)))
            fold_scores.append(p)
            all_scores.append(p)
            all_labels.append(1 if r.get(label_key) else 0)
            all_returns.append(_num((r.get("labels") or {}).get("next_close_return_pct")))
        folds.append(
            {
                "validation_date": val_date,
                "train_samples": len(train),
                "validation_samples": len(val_rows),
                "validation_positives": sum(1 for r in val_rows if r.get(label_key)),
            }
        )
    if not all_labels or not folds:
        return None

    n = len(all_labels)
    positives = sum(all_labels)
    accuracy = sum(1 for p, y in zip(all_scores, all_labels) if (p >= 0.5) == bool(y)) / n
    baseline_accuracy = max(positives, n - positives) / n  # 全猜多数类（通常是全猜不晋级）
    order = sorted(range(n), key=lambda i: -all_scores[i])
    group = max(1, int(n * 0.2))
    def _group_stats(idxs: list[int]) -> dict[str, Any]:
        rets = [all_returns[i] for i in idxs if all_returns[i] is not None]
        return {
            "samples": len(idxs),
            "promotion_rate_pct": round(sum(all_labels[i] for i in idxs) / len(idxs) * 100, 2) if idxs else None,
            "avg_next_close_return_pct": round(sum(rets) / len(rets), 4) if rets else None,
        }
    return {
        "method": "walk_forward_expanding",
        "folds": folds,
        "validation_samples": n,
        "validation_positives": positives,
        "base_rate_pct": round(positives / n * 100, 2),
        "auc": auc_score(all_scores, all_labels),
        "accuracy_pct": round(accuracy * 100, 2),
        "baseline_accuracy_pct": round(baseline_accuracy * 100, 2),
        "top20": _group_stats(order[:group]),
        "bottom20": _group_stats(order[-group:]),
    }


def _train_model(
    labeled: list[tuple[str, dict[str, Any]]],
    features: list[str],
    label_key: str,
    now: str,
) -> dict[str, Any]:
    positives = sum(1 for _, r in labeled if r.get(label_key))
    base = {
        "version": MODEL_VERSION,
        "features": features,
        "trained_at": now,
        "metrics": {
            "labeled_samples": len(labeled),
            "positives": positives,
            "base_rate_pct": round(positives / len(labeled) * 100, 2) if labeled else None,
            "min_samples": MIN_TRAIN_SAMPLES,
        },
    }
    if len(labeled) < MIN_TRAIN_SAMPLES or positives == 0 or positives == len(labeled):
        base["status"] = "insufficient_samples"
        base["note"] = (
            f"已标注样本 {len(labeled)} 条、正样本 {positives} 条，"
            f"需要至少 {MIN_TRAIN_SAMPLES} 条且正负样本都存在后才输出概率"
        )
        base["scaler"] = None
        base["weights"] = None
        base["intercept"] = None
        return base

    rows_all = [r for _, r in labeled]
    scaler_all = _fit_scaler(rows_all, features)
    X_all = [_vector(r, features, scaler_all) for r in rows_all]
    y_all = [1 if r.get(label_key) else 0 for r in rows_all]

    dates = sorted({d for d, _ in labeled})
    validation = None
    if len(dates) >= 2:
        val_date = dates[-1]
        train = [(d, r) for d, r in labeled if d < val_date]
        val = [r for d, r in labeled if d == val_date]
        if len(train) >= MIN_TRAIN_SAMPLES // 2 and sum(1 for _, r in train if r.get(label_key)) > 0:
            sc = _fit_scaler([r for _, r in train], features)
            Xtr = [_vector(r, features, sc) for _, r in train]
            ytr = [1 if r.get(label_key) else 0 for _, r in train]
            wv, bv = _fit_logistic(Xtr, ytr)
            Xva = [_vector(r, features, sc) for r in val]
            yva = [1 if r.get(label_key) else 0 for r in val]
            validation = {
                "train_dates": sorted({d for d, _ in train}),
                "validation_date": val_date,
                "validation_samples": len(val),
                "validation_positives": sum(yva),
                "validation_accuracy_pct": round(_accuracy(Xva, yva, wv, bv) * 100, 2),
                "validation_base_rate_pct": round(sum(yva) / len(yva) * 100, 2) if yva else None,
            }

    w, b = _fit_logistic(X_all, y_all)
    base["status"] = "ok"
    base["scaler"] = scaler_all
    base["weights"] = [round(x, 6) for x in w]
    base["intercept"] = round(b, 6)
    base["metrics"]["train_accuracy_pct"] = round(_accuracy(X_all, y_all, w, b) * 100, 2)
    base["metrics"]["baseline_accuracy_pct"] = round(
        max(positives, len(labeled) - positives) / len(labeled) * 100, 2
    ) if labeled else None
    if validation:
        base["metrics"]["validation"] = validation
    wf = walk_forward_validation(labeled, features, label_key)
    if wf:
        base["metrics"]["walk_forward"] = wf
    base["note"] = "纯 Python 逻辑回归，每个交易日收盘后使用全部已标注样本重新训练；概率仅供研究参考。"
    return base


def score_rows(model: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, float]:
    """用训练好的模型给样本行打分；模型不可用时返回空字典。"""
    if not model or model.get("status") != "ok" or not model.get("weights"):
        return {}
    features = model["features"]
    scaler = model["scaler"]
    w = model["weights"]
    b = model["intercept"]
    scores: dict[str, float] = {}
    for row in rows:
        code = row.get("code")
        if not code:
            continue
        x = _vector(row, features, scaler)
        p = _sigmoid(b + sum(wj * xij for wj, xij in zip(w, x)))
        scores[code] = round(p, 4)
    return scores


def theme_promotion_stats(samples: dict[str, Any], top_n: int = 20) -> list[dict[str, Any]]:
    """按同花顺涨停原因关键词统计历史样本的次日晋级率。"""
    totals: Counter[str] = Counter()
    promoted: Counter[str] = Counter()
    for entry in (samples.get("days") or {}).values():
        for r in entry.get("limitup") or []:
            if r.get("promoted_next") is None:
                continue
            hit = bool(r.get("promoted_next"))
            for kw in set(r.get("reasons") or []):
                totals[kw] += 1
                if hit:
                    promoted[kw] += 1
    rows = [
        {
            "keyword": kw,
            "total": totals[kw],
            "promoted": promoted[kw],
            "rate_pct": round(promoted[kw] / totals[kw] * 100, 1),
        }
        for kw in totals
    ]
    rows.sort(key=lambda x: (-x["total"], -x["rate_pct"], x["keyword"]))
    return rows[:top_n]


def train_models(samples: dict[str, Any], trade_date: str) -> dict[str, Any]:
    """训练/更新两个轻量模型，并给当日样本打分。"""
    now = datetime.now(CN_TZ).isoformat(timespec="seconds")
    days = (samples or {}).get("days") or {}
    limitup_labeled = [
        (d, r)
        for d in sorted(days)
        for r in days[d].get("limitup") or []
        if r.get("promoted_next") is not None
    ]
    cand_labeled = [
        (d, r)
        for d in sorted(days)
        for r in days[d].get("candidates") or []
        if r.get("next_limitup") is not None
    ]
    promotion_model = _train_model(limitup_labeled, LIMITUP_FEATURES, "promoted_next", now)
    watchlist_model = _train_model(cand_labeled, WATCHLIST_FEATURES, "next_limitup", now)
    today = days.get(trade_date) or {}
    promotion_scores = score_rows(promotion_model, today.get("limitup") or [])
    watchlist_scores = score_rows(watchlist_model, today.get("candidates") or [])
    weight_pairs = []
    if promotion_model.get("status") == "ok":
        weight_pairs = sorted(
            zip(promotion_model["features"], promotion_model["weights"]),
            key=lambda x: -abs(x[1]),
        )[:8]
    return {
        "meta": {
            "trade_date": trade_date,
            "generated_at": now,
            "note": (
                "轻量垂直模型在每个交易日收盘后用新增样本重新训练（纯 Python 逻辑回归，CPU 秒级完成），"
                "不是 LLM 权重训练；模型概率仅供研究参考，不构成投资建议。"
            ),
        },
        "promotion_model": promotion_model,
        "promotion_feature_weights": [{"feature": f, "weight": w} for f, w in weight_pairs],
        "watchlist_model": watchlist_model,
        "theme_promotion": theme_promotion_stats(samples),
        "scores": {
            "trade_date": trade_date,
            "limitup": promotion_scores,
            "candidates": watchlist_scores,
        },
    }


def append_sft_record(
    path: Path,
    trade_date: str,
    messages: list[dict[str, str]],
    response: str,
    meta: dict[str, Any] | None = None,
    keep_days: int = KEEP_DAYS,
) -> None:
    """把每日事实+分析追加到 JSONL 数据集，供后续在 GPU 环境微调垂直 LLM。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict) and item.get("trade_date") != trade_date:
                records.append(item)
    records.append(
        {
            "trade_date": trade_date,
            "messages": messages,
            "response": response,
            "meta": meta or {},
            "exported_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
        }
    )
    records = records[-keep_days:]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
