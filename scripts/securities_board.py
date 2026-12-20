#!/usr/bin/env python3
"""单独采集/计算同花顺“证券”行业板块的估值与成分股详情。

仅访问同花顺公开页面与接口：
- 板块成分股：同花顺板块详情页（单板块，仅 3 页，远低于访问验证阈值）
- 成分股行情：同花顺 realhead 行情接口
- 财务指标：同花顺 F10 主要指标接口
输出 data/securities_board.json 与 site/valuation/securities_board.json。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "valuation"))
import collect_valuation as cv  # noqa: E402
import ths_data as ths  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
BOARD_NAME = "证券"
BOARD_CATEGORY = "行业板块"
OUT_FILES = [ROOT / "data" / "securities_board.json", ROOT / "site" / "valuation" / "securities_board.json"]
HISTORY_FILES = [
    ROOT / "data" / "securities_board_history.json",
    ROOT / "site" / "valuation" / "securities_board_history.json",
]
INDEX_HISTORY_FILES = [
    ROOT / "data" / "ths_board_history.json",
    ROOT / "site" / "valuation" / "ths_board_history.json",
]
INDEX_HISTORY_WINDOW_DAYS = 90
CATALOG = ROOT / "site" / "valuation" / "board_universe.json"


def _median(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 2) if values else None


def _num(value) -> float | None:
    try:
        x = float(value)
        return x if x == x else None
    except Exception:
        return None


def load_board() -> dict:
    catalog = json.loads(CATALOG.read_text("utf-8"))
    for board in catalog.get("boards", []):
        if board.get("category") == BOARD_CATEGORY and board.get("name") == BOARD_NAME:
            return board
    raise RuntimeError(f"同花顺板块目录中找不到 {BOARD_CATEGORY}/{BOARD_NAME}")


def _fetch_board_line_year(code: str, year: int) -> list[dict]:
    url = f"https://d.10jqka.com.cn/v4/line/bk_{code}/01/{year}.js"
    resp = requests.get(
        url,
        headers={"User-Agent": ths.THS_UA, "Referer": "http://q.10jqka.com.cn"},
        timeout=20,
    )
    if resp.status_code in (401, 403):
        raise ths.ThsCaptchaError(f"同花顺板块日线接口返回 HTTP {resp.status_code}（访问验证）")
    if resp.status_code != 200:
        return []
    text = resp.text
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start + 1 : end])
    except Exception:
        return []
    data_text = str(payload.get("data") or "")
    out = []
    for part in data_text.split(";"):
        fields = part.split(",")
        if len(fields) < 5:
            continue
        raw_date = fields[0].strip()
        if len(raw_date) != 8 or not raw_date.isdigit():
            continue
        try:
            close = float(fields[4])
        except Exception:
            continue
        out.append(
            {
                "date": f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}",
                "index_close": round(close, 4),
            }
        )
    return out


def _fetch_index_close_map(code: str, start_year: int = 2016) -> dict[str, float]:
    """获取板块指数多年日线收盘点位映射（用于估值通道图）。"""
    import datetime as _dt
    result: dict[str, float] = {}
    end_year = datetime.now(TZ).year
    for idx, year in enumerate(range(start_year, end_year + 1)):
        if idx:
            time.sleep(0.3)
        try:
            for item in _fetch_board_line_year(code, year):
                if item.get("index_close") is not None:
                    result[item["date"]] = item["index_close"]
        except Exception as exc:
            print(f"[证券板块] 获取 {year} 年指数日线失败: {type(exc).__name__}: {exc}", flush=True)
    return result


def _update_ths_board_history(board: dict, points: list[dict], now: datetime) -> None:
    today = now.strftime("%Y-%m-%d")
    key = f'{board["category"]}|同花顺|{board["code"]}|{board["name"]}'
    for path in INDEX_HISTORY_FILES:
        try:
            if path.exists():
                payload = json.loads(path.read_text("utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("boards"), dict):
                    payload = {"boards": {}, "meta": {}}
            else:
                payload = {"boards": {}, "meta": {}}
            payload["boards"][key] = {
                "category": board["category"],
                "name": board["name"],
                "code": board["code"],
                "source": "同花顺",
                "points": points,
                "status": "ok",
                "updated_at": today,
            }
            meta = payload.setdefault("meta", {})
            if isinstance(meta, dict):
                meta["generated_at"] = now.isoformat()
                meta.setdefault("note", "同花顺板块近期日频指数点位；证券板块由单板块流水线补充刷新。")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
        except Exception as exc:
            print(f"[证券板块] 更新 {path} 失败: {type(exc).__name__}: {exc}", flush=True)


def _fetch_reference_valuation() -> dict | None:
    """获取蛋卷基金（雪球）证券公司指数估值分位，作为第三方参考口径。"""
    url = "https://danjuanfunds.com/djapi/index_eva/detail/SZ399975"
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": ths.THS_UA, "Referer": "https://danjuanfunds.com/"},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None

        def _pct(value):
            try:
                return round(float(value) * 100, 2)
            except Exception:
                return None

        return {
            "source": "蛋卷基金（雪球）指数估值",
            "index_name": data.get("name"),
            "index_code": data.get("index_code"),
            "date": data.get("date"),
            "pe": data.get("pe"),
            "pb": data.get("pb"),
            "pe_percentile_pct": _pct(data.get("pe_percentile")),
            "pb_percentile_pct": _pct(data.get("pb_percentile")),
            "eva_type": data.get("eva_type"),
            "url": url,
            "note": (
                "第三方参考口径：蛋卷基金“证券公司”指数（SZ399975，中证全指证券公司指数），"
                "与同花顺证券行业板块（881157）成分和指数编制不同；百分位为蛋卷基金按其历史数据计算。"
            ),
        }
    except Exception as exc:
        print(f"[证券板块] 获取蛋卷参考估值失败（不影响同花顺主数据）: {type(exc).__name__}: {exc}", flush=True)
        return None


IWENCAI_QUERY_URL = "https://openapi.iwencai.com/v1/query2data"
IWENCAI_SECTOR_SKILL = "hithink-sector-selector"


def _clean_iwencai_key(value: str | None) -> str:
    text = str(value or "").strip()
    if text.lower().startswith("export "):
        text = text[7:].strip()
    if text.startswith("IWENCAI_API_KEY="):
        text = text.split("=", 1)[1]
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    text = text.strip().strip('"').strip("'")
    # 去掉复制/Secret 粘贴时可能带入的换行、制表符、空格等非法 header 字符
    return re.sub(r"\s+", "", text)


def _iwencai_api_key() -> str | None:
    key = _clean_iwencai_key(os.environ.get("IWENCAI_API_KEY"))
    if key:
        return key
    for path in (Path.home() / ".config" / "iwencai_api_key", ROOT / ".iwencai_api_key"):
        try:
            if path.exists():
                value = _clean_iwencai_key(path.read_text("utf-8"))
                if value:
                    return value
        except Exception:
            pass
    return None


def _query_iwencai_sector(query: str) -> dict | None:
    key = _iwencai_api_key()
    if not key:
        return None
    payload = {"query": query, "page": "1", "limit": "10", "is_cache": "1", "expand_index": "true"}
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-Claw-Call-Type": "normal",
        "X-Claw-Skill-Id": IWENCAI_SECTOR_SKILL,
        "X-Claw-Skill-Version": "1.0.0",
        "X-Claw-Trace-Id": secrets.token_hex(32),
    }
    resp = requests.post(IWENCAI_QUERY_URL, headers=headers, json=payload, timeout=30)
    if resp.status_code in (401, 403):
        raise RuntimeError(f"同花顺问财 OpenAPI 鉴权失败 HTTP {resp.status_code}")
    resp.raise_for_status()
    return resp.json()


def _fetch_ths_official_valuation(board_code: str = "881157") -> dict | None:
    """通过同花顺问财官方 OpenAPI（hithink-sector-selector skill）获取行业指数估值分位。"""
    if not _iwencai_api_key():
        print("[证券板块] 未配置 IWENCAI_API_KEY，跳过同花顺问财官方估值分位", flush=True)
        return None
    result: dict = {
        "source": "同花顺问财 OpenAPI（hithink-sector-selector）",
        "index_code": f"{board_code}.TI",
        "index_name": "证券",
        "date": None,
        "pe_ttm": None,
        "pb": None,
        "pe_percentile_3y_pct": None,
        "pe_percentile_5y_pct": None,
        "pe_percentile_10y_pct": None,
        "pb_percentile_3y_pct": None,
        "pb_percentile_5y_pct": None,
        "pb_percentile_10y_pct": None,
        "note": (
            "同花顺行业指数口径（881157.TI，即同花顺证券行业指数）；分位由同花顺问财按对应统计窗口的历史交易日计算，"
            "与成分股中位数口径不同。"
        ),
    }
    windows = [("", "3y"), ("近5年", "5y"), ("近10年", "10y")]
    metrics = [("市盈率", "pe"), ("市净率", "pb")]
    for metric_cn, metric_key in metrics:
        for window_cn, window_key in windows:
            query = f"证券行业 {window_cn}{metric_cn}分位点".replace("  ", " ")
            try:
                data = _query_iwencai_sector(query)
                rows = data.get("datas") if isinstance(data, dict) else None
                row = None
                for item in rows or []:
                    if str(item.get("指数代码", "")).startswith(str(board_code)):
                        row = item
                        break
                if row is None and rows:
                    row = rows[0]
                if not row:
                    continue
                for k, v in row.items():
                    if k.startswith(f"{metric_cn}分位点") and isinstance(v, (int, float)):
                        result[f"{metric_key}_percentile_{window_key}_pct"] = round(float(v) * 100, 2)
                        if "[" in k and "]" in k:
                            raw_date = k[k.find("[") + 1 : k.find("]")]
                            if len(raw_date) == 8 and raw_date.isdigit():
                                result["date"] = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                    elif metric_key == "pe" and k.startswith("市盈率(pe,ttm)") and isinstance(v, (int, float)):
                        result["pe_ttm"] = round(float(v), 4)
                    elif metric_key == "pb" and k.startswith("市净率") and "分位" not in k and isinstance(v, (int, float)):
                        result["pb"] = round(float(v), 4)
            except Exception as exc:
                print(f"[证券板块] 同花顺问财查询失败 {query}: {type(exc).__name__}: {exc}", flush=True)
    if all(
        result.get(k) is None
        for k in (
            "pe_percentile_3y_pct",
            "pe_percentile_5y_pct",
            "pe_percentile_10y_pct",
            "pb_percentile_3y_pct",
            "pb_percentile_5y_pct",
            "pb_percentile_10y_pct",
        )
    ):
        return None
    return result


def _fetch_ths_valuation_series(board_code: str = "881157") -> list[dict]:
    """用同花顺问财技能查询证券行业指数近10年每日 PE(TTM) 与 PB 序列，用于前端历史图表。"""
    if not _iwencai_api_key():
        return []
    series: dict[str, dict] = {}
    queries = [
        ("pe", "证券行业 近10年每日市盈率(pe)"),
        ("pb", "证券行业 近10年每日市净率"),
    ]
    for metric, query in queries:
        try:
            data = _query_iwencai_sector(query)
            rows = data.get("datas") if isinstance(data, dict) else None
            if not rows:
                continue
            row = rows[0]
            pattern = re.compile(r"^(?:市盈率\(pe,ttm\)|市净率)\[(\d{8})\]$") if metric == "pe" else re.compile(r"^市净率\[(\d{8})\]$")
            count = 0
            for key, value in row.items():
                m = pattern.match(str(key))
                if not m:
                    continue
                try:
                    num = float(value)
                except Exception:
                    continue
                if not (num > 0):
                    continue
                raw_date = m.group(1)
                iso = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                point = series.setdefault(iso, {"date": iso, "pe_ttm": None, "pb": None,
                                                "profit_yoy_median_pct": None, "revenue_yoy_median_pct": None})
                point[f"{metric}_ttm" if metric == "pe" else "pb"] = round(num, 4)
                count += 1
            print(f"[证券板块] 问财 {query}: {count} 个数据点", flush=True)
        except Exception as exc:
            print(f"[证券板块] 获取历史估值序列失败 {query}: {type(exc).__name__}: {exc}", flush=True)
    points = [series[k] for k in sorted(series) if series[k].get("pe_ttm") is not None or series[k].get("pb") is not None]
    if points:
        close_map = _fetch_index_close_map(board_code, 2016)
        for point in points:
            if close_map:
                point["index_close"] = close_map.get(point["date"])
        print(f"[证券板块] 合并指数收盘点位 {sum(1 for p in points if p.get('index_close') is not None)} 个", flush=True)
    return points


def main() -> int:
    now = datetime.now(TZ)
    board = load_board()
    previous_payload = {}
    previous_payload_path = ROOT / "site" / "valuation" / "securities_board.json"
    try:
        if previous_payload_path.exists():
            previous_payload = json.loads(previous_payload_path.read_text("utf-8"))
    except Exception:
        previous_payload = {}
    print(f"[证券板块] 板块代码 {board['code']}，开始抓取同花顺成分股...", flush=True)
    constituents = ths.fetch_board_constituents("industry", board["name"], board["code"])
    print(f"[证券板块] 成分股 {len(constituents)} 只", flush=True)

    # 并发获取同花顺 realhead 行情
    quotes: dict[str, dict] = {}
    quote_errors: list[str] = []

    def _quote(code: str):
        return code, ths.fetch_quote(code, retries=6)

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {executor.submit(_quote, item["code"]): item["code"] for item in constituents}
        for future in as_completed(future_map):
            code = future_map[future]
            try:
                code, quote = future.result()
                quotes[code] = quote
            except Exception as exc:
                quote_errors.append(f"{code}: {type(exc).__name__}: {exc}")
    print(f"[证券板块] 行情获取 {len(quotes)}/{len(constituents)}，失败 {len(quote_errors)}", flush=True)

    # 并发获取同花顺 F10 财务指标（净利润统一使用扣非净利润口径）
    target_report_date = cv.latest_report_date(now)
    target_iso = cv._iso_date(target_report_date)
    snaps: dict[str, dict | None] = {}
    finance_errors: list[str] = []

    def _finance(code: str):
        params = {
            "code": code,
            "id": "client_stock_importance",
            "market": ths.market_for_code(code),
            "type": "stock",
            "page": "1",
            "size": "50",
            "period": "0",
        }
        resp = ths.ths_get(
            ths.FINANCE_API,
            params=params,
            headers={"Referer": f"https://basic.10jqka.com.cn/new/{code}/finance.html"},
            timeout=20,
            use_cookie=False,
        )
        raw_reports = ((resp.json().get("data") or {}).get("data") or [])
        parsed: list[dict] = []
        for rep in raw_reports:
            if not isinstance(rep, dict):
                continue
            date = str(rep.get("date") or "").strip()
            il = rep.get("index_list") or {}
            if not date or not isinstance(il, dict):
                continue

            def metric(key: str, field: str = "value"):
                item = il.get(key)
                if not isinstance(item, dict):
                    return None
                return ths.ths_num(item.get(field))

            deducted_yoy = metric("index_deduct_holder_net_profit", "yoy")
            deducted_yoy_pct = deducted_yoy * 100 if deducted_yoy is not None else metric("deduct_net_profit_yoy_growth_ratio")
            parent_yoy = metric("parent_holder_net_profit", "yoy")
            parent_yoy_pct = parent_yoy * 100 if parent_yoy is not None else metric("calculate_parent_holder_net_profit_yoy_growth_ratio")
            parsed.append(
                {
                    "date": date,
                    "report_name": rep.get("report_name"),
                    "revenue": metric("operating_income_total"),
                    "revenue_yoy_pct": metric("calculate_operating_income_total_yoy_growth_ratio"),
                    "net_profit": metric("index_deduct_holder_net_profit"),
                    "net_profit_yoy_pct": deducted_yoy_pct,
                    "deducted_net_profit": metric("index_deduct_holder_net_profit"),
                    "parent_net_profit": metric("parent_holder_net_profit"),
                    "parent_net_profit_yoy_pct": parent_yoy_pct,
                    "bvps": metric("calc_per_net_assets"),
                    "gross_margin_pct": metric("sale_gross_margin"),
                    "net_margin_pct": metric("sale_net_interest_ratio"),
                    "basic_eps": metric("basic_eps"),
                }
            )
        parsed = [x for x in parsed if x["date"]]
        if not parsed:
            raise RuntimeError(f"同花顺财务接口未返回 {code} 的有效报告期数据")
        parsed.sort(key=lambda x: x["date"])
        eligible = [r for r in parsed if r["date"] <= target_iso]
        chosen = eligible[-1] if eligible else parsed[-1]
        return code, chosen

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {executor.submit(_finance, item["code"]): item["code"] for item in constituents}
        for future in as_completed(future_map):
            code = future_map[future]
            try:
                code, snap = future.result()
                snaps[code] = snap
            except Exception as exc:
                finance_errors.append(f"{code}: {type(exc).__name__}: {exc}")
    print(f"[证券板块] 财务获取 {len(snaps)}/{len(constituents)}，失败 {len(finance_errors)}", flush=True)

    # 同步同花顺证券板块指数日线（用于主看板“指数点位”图表）
    index_points: list[dict] = []
    try:
        start_day = (now - timedelta(days=INDEX_HISTORY_WINDOW_DAYS)).strftime("%Y-%m-%d")
        end_day = now.strftime("%Y-%m-%d")
        years = sorted({int(start_day[:4]), int(end_day[:4])})
        raw_points: list[dict] = []
        for idx_year, year in enumerate(years):
            if idx_year:
                time.sleep(0.5)
            raw_points.extend(_fetch_board_line_year(board["code"], year))
        seen_dates = set()
        for point in sorted(raw_points, key=lambda p: p["date"]):
            if point["date"] < start_day or point["date"] > end_day or point["date"] in seen_dates:
                continue
            if point["index_close"] is None:
                continue
            seen_dates.add(point["date"])
            index_points.append(
                {
                    "date": point["date"],
                    "name": board["name"],
                    "index_code": board["code"],
                    "index_close": point["index_close"],
                    "pe_ttm": None,
                    "pb": None,
                    "level": board["category"],
                    "frequency": "daily",
                    "source": "同花顺",
                }
            )
        if index_points:
            _update_ths_board_history(board, index_points, now)
            print(f"[证券板块] 指数日线 {len(index_points)} 点已写入共享 ths_board_history", flush=True)
    except Exception as exc:
        print(f"[证券板块] 获取指数日线失败（不影响估值结果）: {type(exc).__name__}: {exc}", flush=True)

    row, leader_entry = cv._build_row(
        board, constituents, quotes, snaps, now.isoformat()
    )
    row["valuation_method"] = (
        str(row.get("valuation_method") or "")
        + "；净利润及同比为扣非净利润口径"
    ).strip("；")

    # 板块估值历史快照与分位：每个交易日留存一条，有效样本达到门槛后才计算分位。
    today = now.strftime("%Y-%m-%d")
    board_key = f'{board["category"]}:{board["name"]}'
    history_path = ROOT / "data" / "securities_board_history.json"
    try:
        history = json.loads(history_path.read_text("utf-8"))
        if not isinstance(history, dict) or not isinstance(history.get("boards"), dict):
            history = {"boards": {}}
    except Exception:
        history = {"boards": {}}
    board_points = history["boards"].setdefault(board_key, [])
    snapshot = {
        "date": today,
        "pe_ttm": row.get("pe_dynamic_median"),
        "pb": row.get("pb_median"),
        "profit_yoy_median_pct": row.get("profit_yoy_median_pct"),
        "revenue_yoy_median_pct": row.get("revenue_yoy_median_pct"),
    }
    existing_point = next((p for p in board_points if p.get("date") == today), None)
    if existing_point is not None:
        existing_point.update(snapshot)
    else:
        board_points.append(snapshot)
    cutoff_10y = f"{int(today[:4]) - 10:04d}-{today[5:]}"
    board_points[:] = [p for p in board_points if str(p.get("date", "")) >= cutoff_10y]
    board_points.sort(key=lambda p: str(p.get("date", "")))

    row["pe_percentile_5y"] = cv.compute_percentile(row["pe_dynamic_median"], board_points, "pe_ttm", 5, today)
    row["pe_percentile_10y"] = cv.compute_percentile(row["pe_dynamic_median"], board_points, "pe_ttm", 10, today)
    row["pb_percentile_5y"] = cv.compute_percentile(row["pb_median"], board_points, "pb", 5, today)
    row["pb_percentile_10y"] = cv.compute_percentile(row["pb_median"], board_points, "pb", 10, today)
    if row["pe_percentile_5y"] is None and row["pb_percentile_5y"] is None:
        row["divergence"] = f"历史样本不足（{len(board_points)}/{cv.MIN_PERCENTILE_OBSERVATIONS} 个交易日），暂不判断"
    elif row["pe_percentile_5y"] is not None and row["profit_yoy_median_pct"] is not None:
        p5 = row["pe_percentile_5y"]
        profit = row["profit_yoy_median_pct"]
        if p5 <= 20 and profit < 0:
            row["divergence"] = "低估值但盈利同比为负：警惕价值陷阱"
        elif p5 >= 80 and profit < 0:
            row["divergence"] = "高估值且盈利同比为负：估值/盈利双重压力"
        elif p5 <= 30 and profit > 0:
            row["divergence"] = "估值偏低且盈利增长：重点观察"
        else:
            row["divergence"] = "估值与盈利信号暂未触发"
    else:
        row["divergence"] = "历史样本或盈利数据不足，暂不判断"

    history["meta"] = {
        "generated_at": now.isoformat(),
        "source": "同花顺",
        "board": board["name"],
        "code": board["code"],
        "observations": len(board_points),
        "min_observations": cv.MIN_PERCENTILE_OBSERVATIONS,
        "first_date": board_points[0]["date"] if board_points else None,
        "last_date": board_points[-1]["date"] if board_points else None,
        "note": "每个交易日留存一条同花顺板块估值快照；有效样本不足20个交易日时历史分位为空，不伪造历史。",
    }
    for path in HISTORY_FILES:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(history, ensure_ascii=False, indent=2), "utf-8")

    valuation_series = _fetch_ths_valuation_series(board["code"])
    if not valuation_series:
        try:
            prev_hist = json.loads((ROOT / "site" / "valuation" / "valuation_history.json").read_text("utf-8"))
            prev_series = prev_hist.get("boards", {}).get(f'{board["category"]}:{board["name"]}', [])
            if prev_series:
                close_map = _fetch_index_close_map(board["code"], 2016)
                for point in prev_series:
                    if close_map and point.get("index_close") is None:
                        point["index_close"] = close_map.get(point.get("date"))
                valuation_series = prev_series
                print(f"[证券板块] 问财序列本次不可用，沿用已保存的 {len(valuation_series)} 个交易日序列", flush=True)
        except Exception as exc:
            print(f"[证券板块] 读取历史序列缓存失败: {type(exc).__name__}: {exc}", flush=True)
    if valuation_series:
        print(
            f"[证券板块] 同花顺官方估值历史序列 {len(valuation_series)} 个交易日"
            f"（{valuation_series[0]['date']} ~ {valuation_series[-1]['date']}）",
            flush=True,
        )

    # 与主估值流水线共用成分股缓存、历史快照和前端估值历史文件，保持数据口径联动。
    shared_key = f'{board["category"]}:{board["name"]}'
    history_type = "industry" if board["category"] == "行业板块" else "concept"
    shared_history_key = f'{history_type}:{board["name"]}'
    try:
        cache_path = ROOT / "data" / "ths_board_constituents.json"
        if cache_path.exists():
            shared_cache = json.loads(cache_path.read_text("utf-8"))
        else:
            shared_cache = {"boards": {}}
        if not isinstance(shared_cache, dict) or not isinstance(shared_cache.get("boards"), dict):
            shared_cache = {"boards": {}}
        shared_cache["boards"][shared_key] = {
            "category": board["category"],
            "name": board["name"],
            "code": board["code"],
            "updated_at": now.isoformat(),
            "constituents": [
                {"code": item["code"], "name": item.get("name") or item["code"]}
                for item in constituents
            ],
        }
        shared_cache["meta"] = {
            "generated_at": now.isoformat(),
            "source": "同花顺",
            "boards_count": len(shared_cache["boards"]),
            "note": "板块成分股名单缓存；主估值流水线与证券板块流水线共用。",
        }
        cache_path.write_text(json.dumps(shared_cache, ensure_ascii=False, indent=2), "utf-8")
        print(f"[证券板块] 已更新共享成分股缓存 {cache_path}", flush=True)
    except Exception as exc:
        print(f"[证券板块] 更新共享成分股缓存失败: {type(exc).__name__}: {exc}", flush=True)

    try:
        shared_hist_path = ROOT / "data" / "valuation_history_ths.json"
        if shared_hist_path.exists():
            shared_hist = json.loads(shared_hist_path.read_text("utf-8"))
        else:
            shared_hist = {}
        if not isinstance(shared_hist, dict):
            shared_hist = {}
        shared_points = shared_hist.setdefault(shared_history_key, [])
        shared_snapshot = {
            "date": today,
            "pe_dynamic_median": row.get("pe_dynamic_median"),
            "pb_median": row.get("pb_median"),
            "profit_yoy_median_pct": row.get("profit_yoy_median_pct"),
            "revenue_yoy_median_pct": row.get("revenue_yoy_median_pct"),
        }
        existing_shared = next((p for p in shared_points if p.get("date") == today), None)
        if existing_shared is not None:
            existing_shared.update(shared_snapshot)
        else:
            shared_points.append(shared_snapshot)
        shared_points.sort(key=lambda p: str(p.get("date", "")))
        shared_hist_path.write_text(json.dumps(shared_hist, ensure_ascii=False), "utf-8")
        print(f"[证券板块] 已更新共享估值历史 {shared_hist_path}", flush=True)

        site_hist_path = ROOT / "site" / "valuation" / "valuation_history.json"
        try:
            site_hist = json.loads(site_hist_path.read_text("utf-8"))
            if not isinstance(site_hist, dict) or not isinstance(site_hist.get("boards"), dict):
                site_hist = {"meta": {}, "boards": {}}
        except Exception:
            site_hist = {"meta": {}, "boards": {}}
        site_hist["meta"] = {
            "generated_at": datetime.now(TZ).isoformat(),
            "source": "同花顺",
            "note": "本工作流每日留存的同花顺板块估值快照，用于前端历史图表；每个交易日一条记录。",
        }
        if valuation_series:
            site_hist["boards"][shared_key] = valuation_series
        elif site_hist.get("boards", {}).get(shared_key):
            pass
        else:
            site_hist["boards"][shared_key] = [
                {
                    "date": p.get("date"),
                    "pe_ttm": p.get("pe_ttm"),
                    "pb": p.get("pb"),
                    "profit_yoy_median_pct": p.get("profit_yoy_median_pct"),
                    "revenue_yoy_median_pct": p.get("revenue_yoy_median_pct"),
                }
                for p in board_points
                if p.get("pe_ttm") is not None or p.get("pb") is not None
            ]
        site_hist_path.write_text(json.dumps(site_hist, ensure_ascii=False), "utf-8")
        print(f"[证券板块] 已更新前端估值历史 {site_hist_path}", flush=True)
    except Exception as exc:
        print(f"[证券板块] 更新共享估值历史失败: {type(exc).__name__}: {exc}", flush=True)

    stock_details = []
    for item in constituents:
        code = item["code"]
        q = quotes.get(code) or {}
        snap = snaps.get(code) or {}
        stock_details.append(
            {
                "code": code,
                "name": item.get("name") or code,
                "price": q.get("price"),
                "pe_dynamic": q.get("pe_dynamic"),
                "pb": q.get("pb"),
                "float_market_cap_100m": round(q["float_market_cap"] / 1e8, 2)
                if q.get("float_market_cap") is not None
                else None,
                "report_date": snap.get("report_date"),
                "report_name": snap.get("report_name"),
                "revenue_100m": round(snap["revenue"] / 1e8, 2)
                if snap.get("revenue") is not None
                else None,
                "revenue_yoy_pct": snap.get("revenue_yoy_pct"),
                "net_profit_100m": round(snap["net_profit"] / 1e8, 2)
                if snap.get("net_profit") is not None
                else None,
                "net_profit_yoy_pct": snap.get("net_profit_yoy_pct"),
                "parent_net_profit_100m": round(snap["parent_net_profit"] / 1e8, 2)
                if snap.get("parent_net_profit") is not None
                else None,
                "parent_net_profit_yoy_pct": snap.get("parent_net_profit_yoy_pct"),
                "bvps": snap.get("bvps"),
                "deducted_net_profit": snap.get("deducted_net_profit"),
                "gross_margin_pct": snap.get("gross_margin_pct"),
                "net_margin_pct": snap.get("net_margin_pct"),
            }
        )

    official_valuation = _fetch_ths_official_valuation(board["code"])
    if not official_valuation and isinstance(previous_payload.get("ths_official_valuation"), dict):
        official_valuation = previous_payload["ths_official_valuation"]
        official_valuation["cached_fallback"] = True
        print("[证券板块] 问财官方分位本次不可用，沿用上次已保存的官方分位", flush=True)
    if official_valuation:
        print(
            "[证券板块] 同花顺官方分位：PE 5年 %s%%，PE 10年 %s%%，PB 5年 %s%%，PB 10年 %s%%"
            % (
                official_valuation.get("pe_percentile_5y_pct"),
                official_valuation.get("pe_percentile_10y_pct"),
                official_valuation.get("pb_percentile_5y_pct"),
                official_valuation.get("pb_percentile_10y_pct"),
            ),
            flush=True,
        )
        # 页面/主估值表优先展示同花顺官方指数口径分位
        if official_valuation.get("pe_percentile_5y_pct") is not None:
            row["pe_percentile_5y"] = official_valuation["pe_percentile_5y_pct"]
        if official_valuation.get("pe_percentile_10y_pct") is not None:
            row["pe_percentile_10y"] = official_valuation["pe_percentile_10y_pct"]
        if official_valuation.get("pb_percentile_5y_pct") is not None:
            row["pb_percentile_5y"] = official_valuation["pb_percentile_5y_pct"]
        if official_valuation.get("pb_percentile_10y_pct") is not None:
            row["pb_percentile_10y"] = official_valuation["pb_percentile_10y_pct"]
        p5 = row.get("pe_percentile_5y") if row.get("pe_percentile_5y") is not None else row.get("pb_percentile_5y")
        profit = row.get("profit_yoy_median_pct")
        if p5 is not None and profit is not None:
            if p5 <= 20 and profit < 0:
                row["divergence"] = "低估值但盈利同比为负：警惕价值陷阱"
            elif p5 >= 80 and profit < 0:
                row["divergence"] = "高估值且盈利同比为负：估值/盈利双重压力"
            elif p5 <= 30 and profit > 0:
                row["divergence"] = "估值偏低且盈利增长：重点观察"
            else:
                row["divergence"] = "估值与盈利信号暂未触发"

    reference_valuation = _fetch_reference_valuation()
    if not reference_valuation and isinstance(previous_payload.get("reference_valuation"), dict):
        reference_valuation = previous_payload["reference_valuation"]
    if reference_valuation:
        print(
            "[证券板块] 蛋卷参考分位：PE分位 %s%%，PB分位 %s%%（证券公司指数 SZ399975）"
            % (reference_valuation.get("pe_percentile_pct"), reference_valuation.get("pb_percentile_pct")),
            flush=True,
        )

    payload = {
        "meta": {
            "board": board["name"],
            "code": board["code"],
            "category": board["category"],
            "data_date": now.strftime("%Y-%m-%d"),
            "generated_at": now.isoformat(),
            "source": "同花顺",
            "source_policy": "全部数据与板块名称来自同花顺",
            "earnings_report_period": target_report_date,
            "constituents_updated_at": now.isoformat(),
            "quote_errors": quote_errors,
            "finance_errors": finance_errors,
            "net_profit_basis": "扣非净利润（扣除非经常性损益后的归母净利润）",
            "gross_margin_note": "同花顺F10销售毛利率；券商等金融企业财报无营业成本，未披露时为—",
            "pe_history_observations": len(board_points),
            "min_percentile_observations": cv.MIN_PERCENTILE_OBSERVATIONS,
            "pe_history_first_date": board_points[0]["date"] if board_points else None,
            "pe_history_last_date": board_points[-1]["date"] if board_points else None,
            "index_history_points": len(index_points),
            "valuation_history_points": len(valuation_series),
            "valuation_history_start": valuation_series[0]["date"] if valuation_series else None,
            "valuation_history_end": valuation_series[-1]["date"] if valuation_series else None,
        },
        "summary": {
            k: row.get(k)
            for k in (
                "collection_status",
                "constituents",
                "pe_dynamic_median",
                "pb_median",
                "profit_yoy_median_pct",
                "revenue_yoy_median_pct",
                "pe_coverage",
                "pb_coverage",
                "earnings_coverage",
                "sector_revenue_100m",
                "sector_net_profit_100m",
                "revenue_financial_coverage",
                "profit_financial_coverage",
                "pe_percentile_5y",
                "pe_percentile_10y",
                "pb_percentile_5y",
                "pb_percentile_10y",
                "valuation_method",
                "source",
                "divergence",
            )
        },
        "leaders_by_financial": row.get("leader_stocks", []),
        "leaders_by_float_market_cap": leader_entry.get("leaders", []),
        "index_history": index_points,
        "ths_official_valuation": official_valuation,
        "reference_valuation": reference_valuation,
        "constituents": sorted(
            stock_details,
            key=lambda x: (x.get("float_market_cap_100m") is not None, x.get("float_market_cap_100m") or 0),
            reverse=True,
        ),
    }
    for path in OUT_FILES:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")

    # 同步更新主估值表中的证券板块行，便于主页面直接展示该板块详情。
    main_valuation_path = ROOT / "site" / "valuation" / "valuation.json"
    if main_valuation_path.exists():
        try:
            main_data = json.loads(main_valuation_path.read_text("utf-8"))
            if isinstance(main_data, dict) and isinstance(main_data.get("rows"), list):
                merged_row = dict(row)
                merged_row.setdefault("pe_percentile_5y", None)
                merged_row.setdefault("pe_percentile_10y", None)
                merged_row.setdefault("pb_percentile_5y", None)
                merged_row.setdefault("pb_percentile_10y", None)
                replaced = False
                for idx, existing in enumerate(main_data["rows"]):
                    if (
                        existing.get("category") == board["category"]
                        and existing.get("name") == board["name"]
                    ):
                        main_data["rows"][idx] = merged_row
                        replaced = True
                        break
                if not replaced:
                    main_data["rows"].append(merged_row)
                main_valuation_path.write_text(
                    json.dumps(main_data, ensure_ascii=False, indent=2), "utf-8"
                )
                print(f"[证券板块] 已同步更新 {main_valuation_path}", flush=True)
        except Exception as exc:
            print(f"[证券板块] 同步主估值表失败（不影响独立输出）: {type(exc).__name__}: {exc}", flush=True)

    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# trigger: standalone securities board action rerun

# trigger: 使用 IWENCAI_API_KEY Secret 获取同花顺问财官方估值分位

# trigger: 部署新版时间刻度图表

# trigger: 部署拉高后的图表

# trigger: 部署PE/PB与分位同图

# trigger: 部署分位口径修复

# trigger: 部署分位口径修复v2
