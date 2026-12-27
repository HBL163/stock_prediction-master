"""近10年市盈率估值通道低位板块筛选单元测试（不依赖外网）。"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "limitup"))

import low_valuation as lv  # noqa: E402


def _series(name: str, category: str, code: str, latest_value: float, *, latest_date: str = "2026-12-23", n: int = 120, stale: bool = False):
    end = date(2024, 9, 27) if stale else date.fromisoformat(latest_date)
    dates = [end - timedelta(days=30 * (n - 1 - i)) for i in range(n)]
    values = [10.0 + i * (40.0 / (n - 1)) for i in range(n)]
    values[-1] = latest_value
    points = [[d.isoformat(), round(v, 4), 2.0] for d, v in zip(dates, values)]
    return {"code": code, "name": name, "category": category, "points": points}


def test_quantile_matches_linear_interpolation():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert lv.quantile(vals, 0) == 1.0
    assert lv.quantile(vals, 50) == 3.0
    assert lv.quantile(vals, 100) == 5.0
    assert abs(lv.quantile(vals, 25) - 2.0) < 1e-9
    assert lv.quantile([], 20) is None


def test_analyze_board_is_near_ten_year_min_line():
    row = lv.analyze_board(_series("低位板块", "行业板块", "881001", 10.2))
    assert row is not None
    assert row["current_pe"] == 10.2
    # 最低估值线(E线)=10年窗口PE(TTM)历史最小值（序列首个点为10.0）
    assert row["low_line_pe"] == 10.0
    assert abs(row["ratio"] - 1.02) < 1e-3
    assert abs(row["above_low_line_pct"] - 2.0) < 1e-6
    assert row["within_tolerance"] is True
    assert row["coverage_years"] >= 9.0


def test_build_report_filters_stale_sorts_and_limits_top_n(tmp_path):
    val_dir = tmp_path / "valuation"
    series_dir = val_dir / "board_valuation"
    series_dir.mkdir(parents=True)
    (val_dir / "valuation.json").write_text(json.dumps({"meta": {"data_date": "2026-12-24"}}), encoding="utf-8")
    # 5 个低于/接近最低线的板块 + 1 个高估 + 1 个过期
    specs = [
        ("A最低", "行业板块", "881001", 10.0),
        ("B次低", "概念板块", "302002", 10.1),
        ("C接近线", "行业板块", "881003", 10.2),
        ("D略高", "概念板块", "302004", 10.3),
        ("E略高2", "行业板块", "881005", 10.4),
        ("F高估", "行业板块", "881006", 45.0),
    ]
    for name, cat, code, val in specs:
        (series_dir / f"{code}.json").write_text(
            json.dumps(_series(name, cat, code, val), ensure_ascii=False), encoding="utf-8"
        )
    (series_dir / "309999.json").write_text(
        json.dumps(_series("过期板块", "概念板块", "309999", 5.0, stale=True), ensure_ascii=False), encoding="utf-8"
    )
    report = lv.build_low_valuation_report(val_dir, top_n=5, tolerance_pct=5.0)
    meta = report["meta"]
    assert meta["boards_scanned"] == 7
    assert meta["boards_fresh"] == 6
    top = report["top"]
    assert len(top) == 5
    ratios = [r["ratio"] for r in top]
    assert ratios == sorted(ratios)
    names = [r["name"] for r in top]
    assert "F高估" not in names
    assert "过期板块" not in names
    assert names[0] == "A最低"
    assert all(r["status"] in ("处于10年最低估值线", "非常接近10年最低估值线") for r in top)
    assert all(r["rank"] == i + 1 for i, r in enumerate(top))
    # 精简数据下符合条件数量
    assert meta["qualified_count"] >= 5
