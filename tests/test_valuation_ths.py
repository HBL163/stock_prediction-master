"""同花顺估值采集模块单元测试（不依赖外网）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "scripts" / "valuation"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ths_data = _load("ths_data_under_test", VAL_DIR / "ths_data.py")
collect_valuation = _load("collect_valuation_under_test", VAL_DIR / "collect_valuation.py")


def test_ths_num_parses_units_and_missing():
    assert ths_data.ths_num("434.79") == 434.79
    assert ths_data.ths_num("38.08亿") == 38.08e8
    assert ths_data.ths_num("2.64万") == 26400.0
    assert ths_data.ths_num("12.5%") == 12.5
    assert ths_data.ths_num("1,234.5") == 1234.5
    assert ths_data.ths_num("--") is None
    assert ths_data.ths_num("") is None
    assert ths_data.ths_num(None) is None


def test_market_for_code():
    assert ths_data.market_for_code("600519") == "sh"
    assert ths_data.market_for_code("688981") == "sh"
    assert ths_data.market_for_code("000001") == "sz"
    assert ths_data.market_for_code("300750") == "sz"
    assert ths_data.market_for_code("920001") == "bj"
    assert ths_data.market_for_code("830799") == "bj"


CONCEPT_HTML = """
<html><body>
<table class="series-table"><tbody><tr><td>贵州茅台+2.02% 山西汾酒+1.72%</td></tr></tbody></table>
<span class="page_info">1/5</span>
<table class="m-table m-pager-table">
  <thead><tr>
    <th>序号</th><th>代码</th><th>名称</th><th>现价</th><th>涨跌幅(%)</th><th>涨跌</th>
    <th>涨速(%)</th><th>换手(%)</th><th>量比</th><th>振幅(%)</th><th>成交额</th>
    <th>流通股</th><th>流通市值</th><th>市盈率</th>
  </tr></thead>
  <tbody>
    <tr>
      <td>1</td><td>600365</td><td>ST通葡</td><td>2.88</td><td>7.46</td><td>0.20</td>
      <td>0.70</td><td>1.93</td><td>2.40</td><td>8.58</td><td>0.24亿</td>
      <td>4.39亿</td><td>12.65亿</td><td>--</td>
    </tr>
    <tr>
      <td>2</td><td>000799</td><td>酒鬼酒</td><td>33.00</td><td>0.52</td><td>0.17</td>
      <td>0.10</td><td>2.50</td><td>1.10</td><td>3.00</td><td>1.20亿</td>
      <td>3.25亿</td><td>107.25亿</td><td>88.5</td>
    </tr>
  </tbody>
</table>
</body></html>
"""


def test_parse_board_page_skips_series_table_and_maps_columns():
    rows, pages = ths_data.parse_board_page(CONCEPT_HTML)
    assert pages == 5
    assert len(rows) == 2
    first = rows[0]
    assert first["code"] == "600365"
    assert first["name"] == "ST通葡"
    assert first["price"] == 2.88
    assert first["pe"] is None
    assert first["float_market_cap"] == 12.65e8
    second = rows[1]
    assert second["code"] == "000799"
    assert second["pe"] == 88.5
    assert second["float_market_cap"] == 107.25e8


FINANCE_PAYLOAD = {
    "data": {
        "data": [
            {
                "date": "2026-09-30",
                "report_name": "2026三季报",
                "index_list": {
                    "operating_income_total": {"value": "103100000000", "single": "32483000000", "yoy": "0.0242"},
                    "parent_holder_net_profit": {"value": "39186000000", "single": "13490000000", "yoy": "0.0221"},
                    "calculate_operating_income_total_yoy_growth_ratio": {"value": "2.42"},
                    "calculate_parent_holder_net_profit_yoy_growth_ratio": {"value": "2.21"},
                    "calc_per_net_assets": {"value": "24.56"},
                    "index_deduct_holder_net_profit": {"value": "39124000000", "single": "13491000000"},
                    "sale_gross_margin": {"value": "38.0", "single": "41.5"},
                    "basic_eps": {"value": "1.94"},
                },
            },
            {
                "date": "2026-06-30",
                "report_name": "2026中报",
                "index_list": {
                    "operating_income_total": {"value": "70617000000", "single": "35340000000", "yoy": "0.0178"},
                    "parent_holder_net_profit": {"value": "25696000000", "single": "11173000000", "yoy": "0.0332"},
                    "calculate_operating_income_total_yoy_growth_ratio": {"value": "1.78"},
                    "calculate_parent_holder_net_profit_yoy_growth_ratio": {"value": "3.32"},
                    "calc_per_net_assets": {"value": "24.13"},
                    "sale_gross_margin": {"value": "36.39", "single": "31.62"},
                },
            },
            {"date": "bad-date", "index_list": {}},
        ]
    }
}


def test_parse_financial_reports_extracts_latest_period_metrics():
    points = ths_data.parse_financial_reports(FINANCE_PAYLOAD)
    assert [p["date"] for p in points] == ["2026-06-30", "2026-09-30"]
    latest = points[-1]
    assert latest["revenue"] == 103100000000.0
    assert latest["revenue_yoy_pct"] == 2.42
    assert latest["net_profit"] == 39186000000.0
    assert latest["net_profit_yoy_pct"] == 2.21
    assert latest["bvps"] == 24.56
    assert latest["deducted_net_profit_single"] == 13491000000.0
    assert latest["gross_margin_pct"] == 38.0
    assert latest["gross_margin_single_pct"] == 41.5


def test_compute_percentile_requires_min_observations_and_respects_window():
    today = "2026-12-20"
    points = [{"date": f"2026-12-{i:02d}", "pe_dynamic_median": float(i)} for i in range(1, 21)]
    assert collect_valuation.compute_percentile(10.0, points, "pe_dynamic_median", 5, today) == 50.0
    assert collect_valuation.compute_percentile(10.0, points[:19], "pe_dynamic_median", 5, today) is None
    assert collect_valuation.compute_percentile(None, points, "pe_dynamic_median", 5, today) is None
    old_points = [{"date": "2010-01-01", "pe_dynamic_median": 1.0}] * 25
    assert collect_valuation.compute_percentile(10.0, old_points, "pe_dynamic_median", 5, today) is None
    # ISO 日期窗口边界：2021-12-20 起算 5 年，之前的数据不计入
    boundary = [{"date": "2021-12-21", "pe_dynamic_median": 5.0}] * 10 + [
        {"date": "2021-12-19", "pe_dynamic_median": 999.0}
    ] * 15
    assert collect_valuation.compute_percentile(10.0, boundary, "pe_dynamic_median", 5, today) is None
    boundary += [{"date": "2025-01-02", "pe_dynamic_median": 5.0}] * 10
    assert collect_valuation.compute_percentile(10.0, boundary, "pe_dynamic_median", 5, today) == 100.0


def test_latest_report_date_is_conservative():
    from datetime import datetime

    assert collect_valuation.latest_report_date(datetime(2026, 12, 20)) == "20260930"
    assert collect_valuation.latest_report_date(datetime(2026, 9, 1)) == "20260630"
    assert collect_valuation.latest_report_date(datetime(2026, 6, 1)) == "20260331"
    assert collect_valuation.latest_report_date(datetime(2026, 3, 1)) == "20251231"


QUOTE_JS = (
    'quotebridge_v6_realhead_33_000001_last({"items":{"5":"000001","name":"平安银行",'
    '"10":"11.70","199112":"-0.68","2942":"4.346","1149395":"0.476","3475914":"227046510000.000",'
    '"3541450":"227049240000.000"},"status":"ok"});'
)


def test_parse_quote_js():
    quote = ths_data.parse_quote_js(QUOTE_JS)
    assert quote["code"] == "000001"
    assert quote["name"] == "平安银行"
    assert quote["price"] == 11.70
    assert quote["pe_dynamic"] == 4.346
    assert quote["pb"] == 0.476
    assert quote["float_market_cap"] == 227046510000.0
    assert quote["total_market_cap"] == 227049240000.0


def test_market_id_for_code():
    assert ths_data.market_id_for_code("600519") == 17
    assert ths_data.market_id_for_code("688981") == 17
    assert ths_data.market_id_for_code("000001") == 33
    assert ths_data.market_id_for_code("300750") == 33
    assert ths_data.market_id_for_code("920001") == 33


def test_normalize_constituents_dedup_and_filter():
    rows = collect_valuation._normalize_constituents(
        [{"code": "600519", "name": "贵州茅台"}, {"code": "600519", "name": "重复"}, {"code": "", "name": "x"}]
    )
    assert rows == [{"code": "600519", "name": "贵州茅台"}]
