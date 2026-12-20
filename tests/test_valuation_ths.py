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
                    "index_deduct_holder_net_profit": {"value": "39124000000", "single": "13491000000", "yoy": "0.0215"},
                    "deduct_net_profit_yoy_growth_ratio": {"value": "2.15"},
                    "sale_gross_margin": {"value": "38.0", "single": "41.5"},
                    "sale_net_interest_ratio": {"value": "35.6", "single": "36.2"},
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
    # 主口径为扣非净利润及扣非同比，归母净利润保留用于对照
    assert latest["net_profit"] == 39124000000.0
    assert latest["net_profit_yoy_pct"] == 2.15
    assert latest["deducted_net_profit"] == 39124000000.0
    assert latest["parent_net_profit"] == 39186000000.0
    assert latest["parent_net_profit_yoy_pct"] == 2.21
    assert latest["bvps"] == 24.56
    assert latest["deducted_net_profit_single"] == 13491000000.0
    assert latest["gross_margin_pct"] == 38.0
    assert latest["gross_margin_single_pct"] == 41.5
    assert latest["net_margin_pct"] == 35.6


def test_compute_percentile_requires_min_observations_and_respects_window():
    today = "2026-12-20"
    points = [{"date": f"2026-12-{i:02d}", "pe_dynamic_median": float(i)} for i in range(1, 21)]
    # 严格小于当前值口径：1..9 共 9 个 < 10，占 20 个样本的 45%
    assert collect_valuation.compute_percentile(10.0, points, "pe_dynamic_median", 5, today) == 45.0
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


INDEX_LINE_JS = (
    'quotebridge_v4_line_bk_881121_01_2026({"data":"20260105,12092.836,12466.865,12092.836,12466.865,2724632700,205797920000.000,,,,0;'
    '20260106,12455.680,12738.208,12455.680,12738.208,2724632700,205797920000.000,,,,0"});'
)


def test_parse_index_line_js():
    points = ths_data.parse_index_line_js(INDEX_LINE_JS)
    assert len(points) == 2
    assert points[0]["date"] == "2026-01-05"
    assert points[0]["close"] == 12466.865
    assert points[1]["high"] == 12738.208
    assert points[1]["open"] == 12455.68


def test_iwencai_helpers_and_row_metrics():
    iw = _load("iwencai_data_under_test", VAL_DIR / "iwencai_data.py")
    assert iw.clean_api_key("export IWENCAI_API_KEY=Bearer abc\n123") == "abc123"
    assert iw.parse_key_date("市盈率分位点[20261218]") == "2026-12-18"
    assert iw.parse_key_date("无日期") is None
    assert iw.board_code_from_row({"指数代码": "881157.TI"}) == "881157"
    assert iw.board_name_from_row({"指数简称": "证券"}) == "证券"

    iwc = _load("collect_iwencai_under_test", VAL_DIR / "collect_iwencai_valuations.py")
    row = {
        "指数代码": "881157.TI",
        "指数简称": "证券",
        "市盈率分位点[20261218]": 0.0027548209366391185,
        "市盈率(pe,ttm)[20261218]": 11.724059,
        "市净率分位点[20261218]": 0.13941018766756033,
        "市净率[20261218]": 1.107022,
    }
    metrics = iwc._row_metrics(row)
    assert metrics["date"] == "2026-12-18"
    assert metrics["pe_ttm"] == 11.7241
    assert metrics["pb"] == 1.107
    assert metrics["pe_pct"] == 0.28
    assert metrics["pb_pct"] == 13.94


def test_derive_valuation_uses_strictly_less_percentile():
    iwc = _load("collect_iwencai_under_test", ROOT / "scripts" / "valuation" / "collect_iwencai_valuations.py")
    points = {}
    for i in range(1, 31):
        points[f"2026-01-{i:02d}"] = [float(i), float(i) / 10]
    points["2026-02-01"] = [10.0, 1.0]
    derived = iwc._derive_valuation(points)
    # 在 31 个样本中，严格小于 10 的有 9 个（1..9），四舍五入 29.03%
    assert derived["pe_ttm"] == 10.0
    assert derived["pe_percentile_3y_pct"] == round(100 * 9 / 31, 2)


def test_hot_sector_reason_summary_and_news_normalize():
    hs = _load("collect_hot_sectors_under_test", ROOT / "scripts" / "valuation" / "collect_hot_sectors.py")
    summary, reason_type = hs._reason_summary(
        "半导体", "行业板块", 3.2,
        [{"title": "大基金三期加码半导体设备"}],
        [{"name": "北方华创", "change_pct": 8.1}, {"name": "中芯国际", "change_pct": 5.2}],
    )
    assert "大基金三期" in summary
    assert "北方华创" in summary
    assert reason_type == "新闻/公告催化"
    summary2, reason_type2 = hs._reason_summary("测试概念", "概念板块", 2.1, [], [{"name": "甲", "change_pct": 10.0}])
    assert "暂无明确单一催化" not in summary2 and "暂未检索到明确单一催化" in summary2
    assert "待核实" in reason_type2
    item = hs._normalize_news_item({"title": "标题", "digest": "摘要"}, "同花顺新闻")
    assert item["title"] == "标题" and item["summary"] == "摘要"


def test_official_payload_merges_official_and_derived():
    iwc = _load("collect_iwencai_under_test2", ROOT / "scripts" / "valuation" / "collect_iwencai_valuations.py")
    board = {"code": "881157", "name": "证券", "category": "行业板块"}
    payload = collect_valuation._official_payload_for(
        board,
        {
            "official_valuation": {"source": "问财官方", "date": "2026-12-18", "pe_ttm": 11.72,
                                   "pe_percentile_3y_pct": 0.28},
            "derived_valuation": {"date": "2026-12-18", "pe_ttm": 11.72, "pb": 1.107,
                                  "pe_percentile_3y_pct": 0.27, "pe_percentile_5y_pct": 0.17,
                                  "pb_percentile_5y_pct": 8.44},
        },
    )
    assert payload["pe_percentile_3y_pct"] == 0.28
    assert payload["pe_percentile_5y_pct"] == 0.17
    assert payload["pb"] == 1.107
    assert payload["pb_percentile_5y_pct"] == 8.44
    row = {"pe_dynamic_median": 12.2, "pb_median": 0.96, "profit_yoy_median_pct": 10.0}
    collect_valuation._apply_official_to_row(row, payload)
    assert row["pe_percentile_5y"] == 0.17
    assert row["pb_percentile_5y"] == 8.44
    assert row["pe_percentile_3y"] == 0.28


def test_write_board_detail_with_synthetic_context(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_valuation, "DETAIL_DIR", tmp_path / "boards")
    monkeypatch.setattr(collect_valuation, "INDEX_DIR", tmp_path / "board_index")
    monkeypatch.setattr(collect_valuation, "SERIES_DIR", tmp_path / "board_valuation")
    monkeypatch.setattr(collect_valuation, "OUT", tmp_path)
    monkeypatch.setattr(collect_valuation, "STOCKS_FILE", tmp_path / "stocks.json")
    from datetime import datetime
    now = datetime(2026, 12, 20, 16, 0)
    board = {"category": "行业板块", "name": "证券", "code": "881157", "source": "同花顺"}
    row = {
        "date": "2026-12-20", "type": "industry", "category": "行业板块", "name": "证券", "code": "881157",
        "collection_status": "success", "constituents": 2, "source": "同花顺",
        "pe_dynamic_median": 12.0, "pb_median": 1.0, "profit_yoy_median_pct": 5.0,
        "revenue_yoy_median_pct": 3.0, "pe_coverage": 2, "pb_coverage": 2, "earnings_coverage": 2,
        "sector_revenue_100m": 100.0, "sector_net_profit_100m": 20.0,
        "revenue_financial_coverage": 2, "profit_financial_coverage": 2,
        "leader_stocks": [{"code": "600030", "name": "中信证券", "revenue_100m": 50.0,
                           "revenue_share_pct": 50.0, "net_profit_100m": 10.0,
                           "net_profit_share_pct": 50.0, "leader_reason": "营收前5+净利润前5"}],
        "valuation_method": "同花顺", "divergence": "估值偏低且盈利增长：重点观察",
    }
    context = {
        "usable": {0: {"updated_at": now.isoformat(), "constituents": [
            {"code": "600030", "name": "中信证券"}, {"code": "000001", "name": "平安银行"}
        ]}},
        "quotes": {
            "600030": {"name": "中信证券", "price": 20.0, "change_pct": 2.5, "pe_dynamic": 15.0,
                       "pb": 1.2, "float_market_cap": 1e11},
            "000001": {"name": "平安银行", "price": 11.0, "change_pct": -0.5, "pe_dynamic": 5.0,
                       "pb": 0.5, "float_market_cap": 2e11},
        },
        "snaps": {
            "600030": {"report_date": "2026-09-30", "report_name": "2026三季报", "revenue": 1e10,
                       "revenue_yoy_pct": 10.0, "net_profit": 2e9, "net_profit_yoy_pct": 12.0,
                       "deducted_net_profit": 2e9, "deducted_net_profit_yoy_pct": 12.0,
                       "parent_net_profit": 2.1e9, "parent_net_profit_yoy_pct": 11.0,
                       "bvps": 10.0, "gross_margin_pct": 30.0, "net_margin_pct": 20.0,
                       "basic_eps": 1.0},
            "000001": {"report_date": "2026-09-30", "report_name": "2026三季报", "revenue": 5e9,
                       "revenue_yoy_pct": -2.0, "net_profit": 1e9, "net_profit_yoy_pct": -3.0,
                       "deducted_net_profit": 1e9, "deducted_net_profit_yoy_pct": -3.0,
                       "parent_net_profit": 1e9, "parent_net_profit_yoy_pct": -3.0,
                       "bvps": 20.0, "gross_margin_pct": None, "net_margin_pct": 15.0,
                       "basic_eps": 0.5},
        },
    }
    stocks = collect_valuation._build_stock_details(context)
    assert set(stocks) == {"600030", "000001"}
    assert stocks["600030"]["change_pct"] == 2.5
    assert stocks["600030"]["net_profit_100m"] == 20.0
    assert stocks["000001"]["gross_margin_pct"] is None
    collect_valuation._dump_stocks_file(stocks, now)
    assert (tmp_path / "stocks.json").exists()
    written, payloads = collect_valuation._write_board_details(
        [board], [row], context, {"行业板块:证券": {"leaders": []}}, {"boards": {}}, {},
        "20260930", now, {},
    )
    assert written == 1 and "881157" in payloads
    detail = __import__("json").loads((tmp_path / "boards" / "881157.json").read_text("utf-8"))
    assert detail["meta"]["board"] == "证券"
    assert detail["constituents"] == ["600030", "000001"]
    assert detail["summary"]["profit_yoy_median_pct"] == 5.0


def test_hot_sector_index_summary_and_trade_date(tmp_path, monkeypatch):
    hs = _load("collect_hot_sectors_under_test2", ROOT / "scripts" / "valuation" / "collect_hot_sectors.py")
    idx = tmp_path / "board_index"
    idx.mkdir()
    (idx / "881121.json").write_text('{"code":"881121","name":"半导体","category":"行业板块","points":[["2026-12-17",100.0],["2026-12-18",103.0]]}', encoding="utf-8")
    (idx / "885311.json").write_text('{"code":"885311","name":"概念A","category":"概念板块","points":[["2026-12-17",10.0],["2026-12-18",10.5]]}', encoding="utf-8")
    (idx / "881157.json").write_text('{"code":"881157","name":"证券","category":"行业板块","points":[["2026-12-17",100.0],["2026-12-18",99.0]]}', encoding="utf-8")
    monkeypatch.setattr(hs, "INDEX_DIR", idx)
    summaries, trade_date = hs.load_index_summaries()
    assert trade_date == "2026-12-18"
    by_code = {x["code"]: x for x in summaries}
    assert by_code["881121"]["change_pct"] == 3.0
    assert by_code["885311"]["change_pct"] == 5.0
    assert by_code["881157"]["change_pct"] == -1.0


def test_parse_blockrank_and_concept_code_map():
    blockrank = (
        'quotebridge_v2_blockrank_885806_199112_d1000({"block":{"name":"华为概念","subcodeCount":2},'
        '"items":[{"5":"300730","55":"科创信息","10":"10.54","199112":"13.212","2034120":"",'
        '"3475914":"2179201600.000","3541450":"2541604500.000"},'
        '{"5":"600030","55":"中信证券","10":"25.15","199112":"-0.16"}]});'
    )
    block, items = ths_data.parse_blockrank_js(blockrank)
    assert block["subcodeCount"] == 2 and len(items) == 2
    rows = ths_data._blockrank_to_rows(items)
    assert rows[0]["code"] == "300730" and rows[0]["name"] == "科创信息"
    assert rows[0]["price"] == 10.54 and rows[0]["change_pct"] == 13.212
    assert ths_data.resolve_board_index_code("301459") == "885806"
    assert ths_data.resolve_board_index_code("881157") == "881157"
