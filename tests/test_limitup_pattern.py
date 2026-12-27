"""低位首板放量规则筛选单元测试（不依赖外网）。"""
from __future__ import annotations

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "limitup"))

import pattern_screen as ps  # noqa: E402

TRADE_DATE = "2026-12-25"


def _prior_dates(n: int) -> list[str]:
    out = []
    d = date(2026, 12, 24)  # 涨停日前一交易日
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return sorted(out)


def _bar(d: str, *, close=10.0, high=10.2, low=9.8, open_=10.0, volume=1000.0, amount=1_000_000.0, chg=0.0):
    return {
        "date": d,
        "open": open_,
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "change_pct": chg,
        "turnover_pct": 1.0,
    }


def _history(extra: list[dict] | None = None, current_volume: float = 2500.0, current_chg: float = 10.0):
    bars = [_bar(d) for d in _prior_dates(120)]
    bars.append(_bar(TRADE_DATE, close=11.0, high=11.0, low=10.5, open_=10.5, volume=current_volume, amount=2_750_000.0, chg=current_chg))
    bars.extend(extra or [])
    bars.sort(key=lambda b: b["date"])
    return {"code": "002882", "name": "金龙羽", "source": "test", "bars": bars}


def test_limit_up_threshold_and_avg_price():
    assert ps.limit_up_pct("002882", "金龙羽") == 10.0
    assert ps.limit_up_pct("300340", "科恒股份") == 20.0
    assert ps.limit_up_pct("688001", "华兴源创") == 20.0
    assert ps.limit_up_pct("830001", "北交样本") == 30.0
    assert ps.limit_up_pct("002001", "ST样本") == 5.0
    bar = {"volume": 1000.0, "amount": 1_200_000.0, "high": 99, "low": 99, "close": 99}
    assert abs(ps.daily_avg_price(bar) - 12.0) < 1e-9
    bar2 = {"volume": 0, "amount": 0, "high": 12.0, "low": 9.0, "close": 9.0}
    assert abs(ps.daily_avg_price(bar2) - 10.0) < 1e-9


def test_pattern_screen_pass_with_five_year_high_and_old_high_excluded():
    stock = {"code": "002882", "name": "金龙羽", "high_days": "首板", "boards": 1, "reason": "固态电池"}
    extra = [
        _bar("2023-06-01", close=30.0, high=31.0, low=29.0, open_=30.0),  # 5年内最高价 31
        _bar("2019-01-02", close=99.0, high=100.0, low=98.0, open_=99.0),  # 超过5年，不计入
    ]
    row = ps.evaluate_stock(stock, _history(extra), TRADE_DATE)
    assert row["passed"] is True
    assert all(row["checks"].values())
    m = row["metrics"]
    assert m["volume_ratio"] == 2.5
    assert m["month_avg_price_fluctuation_pct"] <= 10.0
    assert m["five_year_high"] == 31.0
    assert m["five_year_high_multiple"] >= 3.0
    assert m["five_year_position_pct"] <= 20.0
    assert m["daily_return_std_pct"] <= 2.5
    assert row["checks"]["bottoming"] is True
    assert row["failed_checks"] == []


def test_pattern_screen_each_condition_can_fail():
    stock = {"code": "002882", "name": "金龙羽", "high_days": "首板", "boards": 1}
    extra = [_bar("2023-06-01", close=30.0, high=31.0, low=29.0, open_=30.0)]

    # 1) 成交量不足2倍
    row = ps.evaluate_stock(stock, _history(extra, current_volume=1500.0), TRADE_DATE)
    assert row["passed"] is False and row["checks"]["volume_ratio_2x"] is False

    # 2) 最近一个月内已有涨停
    hist = _history(extra)
    hist["bars"][5] = dict(hist["bars"][5], change_pct=10.0)
    row = ps.evaluate_stock(stock, hist, TRADE_DATE)
    assert row["passed"] is False and row["checks"]["first_limit_up_in_month"] is False

    # 3) 近月均价波动超过10%
    hist = _history(extra)
    hist["bars"][3] = dict(hist["bars"][3], high=12.5, low=12.0, close=12.2, amount=1_220_000.0)
    row = ps.evaluate_stock(stock, hist, TRADE_DATE)
    assert row["passed"] is False and row["checks"]["price_fluctuation_within_10pct"] is False

    # 4) 5年最高价不足3倍
    row = ps.evaluate_stock(stock, _history([]), TRADE_DATE)
    assert row["passed"] is False and row["checks"]["five_year_high_3x"] is False

    # 5) 不在近5年底部区域（5年区间低位有更低点，当前价处于区间上部）
    extra_low = [_bar("2023-06-01", close=30.0, high=31.0, low=29.0, open_=30.0),
                 _bar("2022-01-04", close=1.5, high=2.0, low=1.0, open_=1.5)]
    row = ps.evaluate_stock(stock, _history(extra_low), TRADE_DATE)
    assert row["passed"] is False and row["checks"]["bottoming"] is False
    assert any("底部区域" in x for x in row["failed_checks"])

    # 6) 近120日波动偏大（日涨跌幅标准差超过2.5%）
    hist = _history(extra)
    for i in range(1, 120, 2):
        hist["bars"][i] = dict(hist["bars"][i], change_pct=-8.0)
    row = ps.evaluate_stock(stock, hist, TRADE_DATE)
    assert row["passed"] is False and row["checks"]["bottoming"] is False
    assert any("波动偏大" in x for x in row["failed_checks"])

    # 7) 无历史数据
    row = ps.evaluate_stock(stock, None, TRADE_DATE)
    assert row["passed"] is False and row["bars_count"] == 0
    assert row["failed_checks"]


def test_screen_stocks_and_csv(tmp_path):
    stock = {"code": "002882", "name": "金龙羽", "high_days": "首板", "boards": 1, "reason": "固态电池"}
    extra = [_bar("2023-06-01", close=30.0, high=31.0, low=29.0, open_=30.0)]
    histories = {"002882": _history(extra), "000001": None}
    stocks = [stock, {"code": "000001", "name": "缺失样本", "high_days": "首板", "boards": 1}]
    report = ps.screen_stocks(stocks, histories, TRADE_DATE, primary_boards={"002882": "固态电池"})
    assert report["meta"]["total_limit_up"] == 2
    assert report["meta"]["matched_count"] == 1
    assert report["meta"]["missed_data_count"] == 1
    assert report["matched"][0]["code"] == "002882"
    assert report["matched"][0]["primary_board"] == "固态电池"
    out = tmp_path / "pattern.csv"
    ps.write_pattern_csv(report, out)
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert len(rows) == 2
    passed = next(r for r in rows if r["code"] == "002882")
    assert passed["passed"] == "是"
    assert passed["volume_ratio"] == "2.5"
