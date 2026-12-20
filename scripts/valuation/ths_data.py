#!/usr/bin/env python3
"""同花顺数据源公共模块。

本模块统一封装板块目录、板块成分股页面、个股财务指标接口的访问与解析，
供估值采集、龙头股财务历史采集脚本共用。所有数据均来自同花顺公开页面/接口，
不混入东方财富、腾讯、申万等其他数据源。
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

THS_BASE = "https://q.10jqka.com.cn"
THS_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
FINANCE_API = "https://basic.10jqka.com.cn/basicapi/finance/index/v1/app_data/"

# 同花顺接口限速：所有请求共享最小间隔，避免高频访问触发风控。
MIN_INTERVAL = float(os.environ.get("THS_MIN_INTERVAL", "0.25"))
CIRCUIT_THRESHOLD = int(os.environ.get("THS_CIRCUIT_THRESHOLD", "15"))
_LAST_REQUEST_TS = 0.0
_COOKIE: str | None = None
_COOKIE_FAILED = False
_CONSECUTIVE_FAILURES = 0
_CIRCUIT_OPEN = False
_RATE_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_COOKIE_LOCK = threading.Lock()


def ths_num(value: Any) -> float | None:
    """解析同花顺页面/接口中的数值文本。

    支持 ``52.94``、``251.89亿``、``3.2万``、``12.5%``、带千分位逗号以及
    ``--`` / 空串等缺失值；缺失值返回 ``None``，不补 0。
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            x = float(value)
        except Exception:
            return None
        return x if x == x else None  # 排除 NaN
    text = str(value).strip().replace(",", "").replace("\xa0", "")
    if text in ("", "--", "-", "—", "None", "nan", "NaN"):
        return None
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*(亿|万)?$", text)
    if not m:
        return None
    number = float(m.group(1))
    unit = m.group(2)
    if unit == "亿":
        number *= 1e8
    elif unit == "万":
        number *= 1e4
    return number


def market_for_code(code: str) -> str:
    """根据 A 股代码推断同花顺接口使用的市场标识。"""
    c = str(code or "").strip().zfill(6)
    if c.startswith(("4", "8")) or c.startswith("92"):
        return "bj"
    if c.startswith(("6", "9")):
        return "sh"
    return "sz"


def _make_cookie() -> str | None:
    """调用 akshare 自带的 ths.js 生成同花顺页面 cookie。"""
    try:
        import py_mini_racer
        from akshare.datasets import get_ths_js

        js = py_mini_racer.MiniRacer()
        with open(get_ths_js("ths.js"), encoding="utf-8") as fh:
            js.eval(fh.read())
        return js.call("v")
    except Exception as exc:  # 无 cookie 时多数页面仍可访问，失败不致命
        warnings.warn(f"生成同花顺 cookie 失败，尝试匿名访问: {type(exc).__name__}: {exc}")
        return None


def _cookie() -> str | None:
    global _COOKIE, _COOKIE_FAILED
    with _COOKIE_LOCK:
        if _COOKIE is None and not _COOKIE_FAILED:
            _COOKIE = _make_cookie()
            _COOKIE_FAILED = _COOKIE is None
        return _COOKIE


def _refresh_cookie(stale: str | None = None) -> str | None:
    global _COOKIE, _COOKIE_FAILED
    with _COOKIE_LOCK:
        if stale is not None and _COOKIE != stale:
            return _COOKIE
        _COOKIE = _make_cookie()
        _COOKIE_FAILED = _COOKIE is None
        return _COOKIE


class ThsTransientError(RuntimeError):
    """同花顺接口暂时不可用（限流/5xx/超时），可重试。"""


class ThsCircuitOpenError(RuntimeError):
    """连续多次请求失败，熔断本轮采集，避免继续无效请求或发布残缺数据。"""


class ThsCaptchaError(RuntimeError):
    """同花顺返回访问验证页面（401/403）；立即停止该页面采集，不重试、不绕过验证。"""


def reset_circuit() -> None:
    """重置熔断状态（测试或手动重试时使用）。"""
    global _CONSECUTIVE_FAILURES, _CIRCUIT_OPEN
    with _STATE_LOCK:
        _CONSECUTIVE_FAILURES = 0
        _CIRCUIT_OPEN = False


def _circuit_open() -> bool:
    with _STATE_LOCK:
        return _CIRCUIT_OPEN


def _record_success() -> None:
    global _CONSECUTIVE_FAILURES
    with _STATE_LOCK:
        _CONSECUTIVE_FAILURES = 0


def _record_transient_failure() -> None:
    global _CONSECUTIVE_FAILURES, _CIRCUIT_OPEN
    with _STATE_LOCK:
        _CONSECUTIVE_FAILURES += 1
        if _CONSECUTIVE_FAILURES >= CIRCUIT_THRESHOLD:
            _CIRCUIT_OPEN = True


def _throttle() -> None:
    """线程安全的全局限速：控制请求启动间隔，允许多个请求并发等待响应。"""
    global _LAST_REQUEST_TS
    with _RATE_LOCK:
        wait = MIN_INTERVAL - (time.monotonic() - _LAST_REQUEST_TS)
        if wait > 0:
            time.sleep(wait + random.uniform(0, 0.03))
        _LAST_REQUEST_TS = time.monotonic()


def ths_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20,
    retries: int = 4,
    use_cookie: bool = True,
) -> requests.Response:
    """礼貌访问同花顺公开接口：全局限速、有限重试、403 刷新 cookie、连续失败熔断。"""
    if _circuit_open():
        raise ThsCircuitOpenError("同花顺接口连续失败次数过多，本轮已熔断")
    last_error: Exception | None = None
    for attempt in range(retries):
        _throttle()
        req_headers = {"User-Agent": THS_UA}
        if headers:
            req_headers.update(headers)
        cookie = None
        if use_cookie:
            cookie = _cookie()
            if cookie:
                req_headers.setdefault("Cookie", f"v={cookie}")
        try:
            resp = requests.get(url, params=params, headers=req_headers, timeout=timeout)
            if resp.status_code in (401, 403):
                # 同花顺返回滑动验证/访问限制页面：立即停止，不做任何绕过或高频重试。
                raise ThsCaptchaError(f"HTTP {resp.status_code}（同花顺访问验证）")
            if resp.status_code == 429 or resp.status_code >= 500:
                raise ThsTransientError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            _record_success()
            return resp
        except Exception as exc:  # noqa: BLE001 - 统一分类后重试
            last_error = exc
            msg = f"{type(exc).__name__}: {exc}".lower()
            transient = isinstance(exc, ThsTransientError) or any(
                k in msg
                for k in (
                    "429", "too many requests", "502", "503", "504",
                    "timeout", "timed out", "connection reset", "remote end closed",
                )
            )
            if not transient or attempt == retries - 1:
                if transient:
                    _record_transient_failure()
                    raise ThsTransientError(str(last_error)) from exc
                raise
            delay = (3, 8, 20)[min(attempt, 2)] + random.uniform(0.2, 1.0)
            time.sleep(delay)
    _record_transient_failure()
    raise ThsTransientError(f"同花顺请求失败: {last_error}")

def fetch_board_page(kind: str, code: str, page: int) -> tuple[list[dict[str, Any]], int]:
    """抓取同花顺板块详情页单页成分股。

    返回 ``(成分股列表, 总页数)``。概念板块页面在成分表前可能还有产业链
    ``series-table``，因此必须按表头（含“代码”“名称”）定位主表，不能直接取
    第一个 ``tbody``。
    """
    seg = "gn" if kind == "concept" else "thshy"
    if page <= 1:
        url = f"{THS_BASE}/{seg}/detail/code/{code}/"
    else:
        url = f"{THS_BASE}/{seg}/detail/code/{code}/page/{page}/"
    resp = ths_get(url, headers={"Referer": f"{THS_BASE}/{seg}/detail/code/{code}/"})
    html = resp.content.decode("gbk", errors="replace")
    return parse_board_page(html)


def _norm_header(text: str) -> str:
    cleaned = re.sub(r"[（(]\s*%.*?[)）]", "", str(text or ""))
    cleaned = re.sub(r"[（(].*?[)）]", "", cleaned)
    return cleaned.replace("\xa0", "").strip()


def _table_header_cells(table: Any) -> list[str]:
    thead = table.find("thead")
    if thead is not None:
        cells = thead.find_all("th")
        if not cells:
            cells = thead.find_all("td")
        return [_norm_header(c.get_text(strip=True)) for c in cells]
    first_tr = table.find("tr")
    if first_tr is None:
        return []
    return [_norm_header(c.get_text(strip=True)) for c in first_tr.find_all(["th", "td"])]


def _col_index(headers: list[str], *names: str) -> int | None:
    for name in names:
        if name in headers:
            return headers.index(name)
    for name in names:
        for i, header in enumerate(headers):
            if name in header:
                return i
    return None


def parse_board_page(html: str) -> tuple[list[dict[str, Any]], int]:
    """解析同花顺板块详情页 HTML，返回成分股行与总页数。"""
    soup = BeautifulSoup(html, "lxml")
    pages = 1
    info = soup.find("span", class_="page_info")
    if info:
        m = re.search(r"(\d+)\s*/\s*(\d+)", info.get_text(strip=True))
        if m:
            pages = max(1, int(m.group(2)))

    main_table = None
    headers: list[str] = []
    for table in soup.find_all("table"):
        candidate_headers = _table_header_cells(table)
        if _col_index(candidate_headers, "代码") is not None and _col_index(candidate_headers, "名称", "简称") is not None:
            main_table = table
            headers = candidate_headers
            break
    if main_table is None:
        return [], pages

    idx = {
        "code": _col_index(headers, "代码"),
        "name": _col_index(headers, "名称", "简称"),
        "price": _col_index(headers, "现价"),
        "change_pct": _col_index(headers, "涨跌幅"),
        "turnover_pct": _col_index(headers, "换手"),
        "amount": _col_index(headers, "成交额"),
        "float_shares": _col_index(headers, "流通股"),
        "float_market_cap": _col_index(headers, "流通市值"),
        "pe": _col_index(headers, "市盈率"),
        "pb": _col_index(headers, "市净率"),
        "total_market_cap": _col_index(headers, "总市值"),
    }

    rows: list[dict[str, Any]] = []
    tbody = main_table.find("tbody") or main_table
    for tr in tbody.find_all("tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tds) < len(headers):
            continue

        def cell(key: str) -> str | None:
            i = idx.get(key)
            if i is None or i >= len(tds):
                return None
            return tds[i]

        raw_code = cell("code")
        code = re.sub(r"\D", "", raw_code or "")
        if not code:
            continue
        code = code.zfill(6)
        rows.append(
            {
                "code": code,
                "name": cell("name") or "",
                "price": ths_num(cell("price")),
                "change_pct": ths_num(cell("change_pct")),
                "turnover_pct": ths_num(cell("turnover_pct")),
                "amount": ths_num(cell("amount")),
                "float_shares": ths_num(cell("float_shares")),
                "float_market_cap": ths_num(cell("float_market_cap")),
                "pe": ths_num(cell("pe")),
                "pb_ths": ths_num(cell("pb")),
                "total_market_cap": ths_num(cell("total_market_cap")),
            }
        )
    return rows, pages


BOARD_CODE_MAP_PATH = Path(__file__).resolve().parents[2] / "data" / "ths_board_code_map.json"
_BOARD_CODE_MAP: dict[str, dict] | None = None


def load_board_code_map() -> dict[str, dict]:
    """读取同花顺板块目录代码 → 板块指数代码映射缓存。"""
    global _BOARD_CODE_MAP
    if _BOARD_CODE_MAP is None:
        try:
            payload = json.loads(BOARD_CODE_MAP_PATH.read_text("utf-8"))
            boards = payload.get("boards") if isinstance(payload, dict) else None
            _BOARD_CODE_MAP = boards if isinstance(boards, dict) else {}
        except Exception:
            _BOARD_CODE_MAP = {}
    return _BOARD_CODE_MAP


def resolve_board_index_code(code: str) -> str:
    """将目录板块代码解析为同花顺指数接口使用的板块指数代码（概念 30xxxx → 885xxx/886xxx）。"""
    code = str(code or "").strip()
    entry = load_board_code_map().get(code)
    if isinstance(entry, dict) and entry.get("index_code"):
        return str(entry["index_code"])
    return code


def parse_blockrank_js(text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """解析同花顺板块成分排行 JSONP，返回 (block 信息, items 列表)。"""
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        return {}, []
    payload = json.loads(text[start + 1 : end])
    block = payload.get("block") if isinstance(payload, dict) else {}
    items = payload.get("items") if isinstance(payload, dict) else []
    return (block if isinstance(block, dict) else {}), (items if isinstance(items, list) else [])


def _blockrank_to_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_code = re.sub(r"\D", "", str(item.get("5") or ""))
        if not raw_code:
            continue
        code = raw_code.zfill(6)
        rows.append(
            {
                "code": code,
                "name": str(item.get("55") or "").strip(),
                "price": ths_num(item.get("10")),
                "change_pct": ths_num(item.get("199112")),
                "float_market_cap": ths_num(item.get("3475914")),
                "total_market_cap": ths_num(item.get("3541450")),
                "pe": ths_num(item.get("2034120")),
                "pb_ths": None,
            }
        )
    return rows


def fetch_blockrank_constituents(index_code: str, *, max_sorts: int = 4) -> list[dict[str, Any]]:
    """通过同花顺板块成分排行接口一次获取板块全部成分股（无需逐页抓取详情页）。

    接口 ``/v2/blockrank/<index_code>/<sort_field>/d3000.js`` 单次最多返回 3000 只；
    对超大概念板块（如融资融券）依次用不同排序字段合并去重，尽量取全成分。
    """
    code = str(index_code or "").strip()
    if not code:
        return []
    sort_fields = ["199112", "3475914", "3541450", "264648"][: max(1, max_sorts)]
    seen: dict[str, dict[str, Any]] = {}
    subcode_count = 0
    last_error: Exception | None = None
    for field in sort_fields:
        url = f"https://d.10jqka.com.cn/v2/blockrank/{code}/{field}/d3000.js"
        payload = None
        for attempt in range(4):
            _quote_throttle()
            try:
                resp = requests.get(
                    url,
                    headers={"User-Agent": THS_UA, "Referer": "http://q.10jqka.com.cn/"},
                    timeout=35,
                )
                if resp.status_code in (401, 403):
                    raise ThsCaptchaError(f"同花顺板块成分接口返回 HTTP {resp.status_code}（访问验证）")
                if resp.status_code == 404:
                    return []
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise ThsTransientError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                block, items = parse_blockrank_js(resp.text)
                try:
                    subcode_count = max(subcode_count, int(block.get("subcodeCount") or 0))
                except Exception:
                    pass
                payload = items
                break
            except ThsCaptchaError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                msg = f"{type(exc).__name__}: {exc}".lower()
                transient = isinstance(exc, ThsTransientError) or any(
                    k in msg for k in ("429", "502", "503", "504", "timeout", "timed out", "connection reset", "remote end closed")
                )
                if not transient or attempt == 3:
                    break
                time.sleep((0.6, 1.5, 3.0)[min(attempt, 2)] + random.uniform(0.0, 0.3))
        if payload is None:
            if last_error:
                raise last_error
            continue
        added = 0
        for row in _blockrank_to_rows(payload):
            if row["code"] not in seen:
                seen[row["code"]] = row
                added += 1
        if not seen:
            return []
        if subcode_count and len(seen) >= subcode_count:
            break
        if len(seen) >= 3000 and added == 0:
            break
    return list(seen.values())


def fetch_board_constituents(
    kind: str,
    name: str,
    code: str,
    *,
    sleep: float = 0.0,
    max_pages: int = 80,
    index_code: str | None = None,
) -> list[dict[str, Any]]:
    """获取同花顺板块全部成分股。

    优先调用 d.10jqka 板块成分排行接口（一次返回全部/前3000只，含量价与涨跌幅）；
    接口不可用时回退到板块详情页分页抓取。概念板块需先通过代码映射解析出指数代码。
    """
    resolved = str(index_code or resolve_board_index_code(code) or code)
    try:
        rows = fetch_blockrank_constituents(resolved)
        if rows:
            return rows
    except ThsCaptchaError:
        raise
    except Exception as exc:  # noqa: BLE001 - 排行接口失败时回退详情页
        warnings.warn(f"同花顺板块成分排行接口获取 {name}({code}/{resolved}) 失败，回退详情页: {exc}")
    if kind == "concept" and resolved == str(code):
        raise RuntimeError(f"概念板块 {name}({code}) 缺少板块指数代码映射，无法获取成分股；请先运行 collect_board_code_map.py")

    first_rows, pages = fetch_board_page(kind, code, 1)
    all_rows = list(first_rows)
    for page in range(2, min(pages, max_pages) + 1):
        if sleep > 0:
            time.sleep(sleep)
        more, _ = fetch_board_page(kind, code, page)
        if not more:
            break
        all_rows.extend(more)
    if not all_rows:
        raise RuntimeError(f"同花顺板块 {name}({code}) 成分股页面为空")

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in all_rows:
        if row["code"] in seen:
            continue
        seen.add(row["code"])
        deduped.append(row)
    return deduped


def _metric(index_list: dict[str, Any], key: str, field: str = "value") -> float | None:
    item = index_list.get(key)
    if not isinstance(item, dict):
        return None
    return ths_num(item.get(field))


def build_leader_points(reports: list[dict[str, Any]], max_periods: int = 12) -> list[dict[str, Any]]:
    """把同花顺报告期指标转为龙头股季度曲线点（扣非净利润/毛利率优先取单季度值）。"""
    points: list[dict[str, Any]] = []
    for rep in reports[-max_periods:]:
        points.append(
            {
                "date": rep.get("date"),
                "accounts_receivable": None,
                "adjusted_net_profit": rep.get("deducted_net_profit_single")
                if rep.get("deducted_net_profit_single") is not None
                else rep.get("deducted_net_profit"),
                "gross_margin": rep.get("gross_margin_single_pct")
                if rep.get("gross_margin_single_pct") is not None
                else rep.get("gross_margin_pct"),
            }
        )
    return points


def parse_financial_reports(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """解析同花顺 F10 主要指标接口返回的季度/报告期数据。

    净利润及同比统一采用扣非净利润口径（index_deduct_holder_net_profit），
    同时保留归母净利润字段用于对照；毛利率、销售净利率来自同花顺 F10。
    """
    reports = ((payload or {}).get("data") or {}).get("data") or []
    points: list[dict[str, Any]] = []
    for rep in reports:
        if not isinstance(rep, dict):
            continue
        date = str(rep.get("date") or "").strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
            continue
        il = rep.get("index_list") or {}
        revenue_yoy = _metric(il, "calculate_operating_income_total_yoy_growth_ratio")
        if revenue_yoy is None:
            frac = _metric(il, "operating_income_total", "yoy")
            revenue_yoy = frac * 100 if frac is not None else None

        # 归母净利润同比（仅用于对照展示）
        parent = _metric(il, "parent_holder_net_profit")
        parent_yoy = _metric(il, "calculate_parent_holder_net_profit_yoy_growth_ratio")
        if parent_yoy is None:
            frac = _metric(il, "parent_holder_net_profit", "yoy")
            parent_yoy = frac * 100 if frac is not None else None

        # 扣非净利润及同比（主口径，与同花顺 F10 页面一致）
        deducted = _metric(il, "index_deduct_holder_net_profit")
        deducted_yoy_frac = _metric(il, "index_deduct_holder_net_profit", "yoy")
        if deducted_yoy_frac is not None:
            deducted_yoy = deducted_yoy_frac * 100
        else:
            deducted_yoy = _metric(il, "deduct_net_profit_yoy_growth_ratio")

        gross_margin = _metric(il, "sale_gross_margin")
        gross_margin_single = _metric(il, "sale_gross_margin", "single")
        net_margin = _metric(il, "sale_net_interest_ratio")
        net_margin_single = _metric(il, "sale_net_interest_ratio", "single")

        points.append(
            {
                "date": date,
                "report_name": rep.get("report_name"),
                "revenue": _metric(il, "operating_income_total"),
                "revenue_yoy_pct": revenue_yoy,
                "net_profit": deducted if deducted is not None else parent,
                "net_profit_yoy_pct": deducted_yoy,
                "deducted_net_profit": deducted,
                "deducted_net_profit_single": _metric(il, "index_deduct_holder_net_profit", "single"),
                "deducted_net_profit_yoy_pct": deducted_yoy,
                "parent_net_profit": parent,
                "parent_net_profit_yoy_pct": parent_yoy,
                "gross_margin_pct": gross_margin,
                "gross_margin_single_pct": gross_margin_single,
                "net_margin_pct": net_margin,
                "net_margin_single_pct": net_margin_single,
                "bvps": _metric(il, "calc_per_net_assets"),
                "basic_eps": _metric(il, "basic_eps"),
            }
        )
    points.sort(key=lambda item: item["date"])
    return points


def fetch_financial_reports(code: str) -> list[dict[str, Any]]:
    """抓取单只股票同花顺财务主要指标（按报告期，最多近 50 期）。"""
    code = str(code).strip().zfill(6)
    params = {
        "code": code,
        "id": "client_stock_importance",
        "market": market_for_code(code),
        "type": "stock",
        "page": "1",
        "size": "50",
        "period": "0",
    }
    resp = ths_get(
        FINANCE_API,
        params=params,
        headers={"Referer": f"https://basic.10jqka.com.cn/new/{code}/finance.html"},
        timeout=20,
        use_cookie=False,
    )
    payload = resp.json()
    points = parse_financial_reports(payload)
    if not points:
        raise RuntimeError(f"同花顺财务接口未返回 {code} 的有效报告期数据")
    return points

# ---------------------------------------------------------------------------
# 同花顺实时行情接口（d.10jqka.com.cn）：按股票代码获取现价、动态PE、PB、流通市值。
# 用于每日估值刷新，避免每天重复访问板块详情页触发同花顺访问验证。
# ---------------------------------------------------------------------------
QUOTE_MIN_INTERVAL = float(os.environ.get("THS_QUOTE_MIN_INTERVAL", "0.18"))
_QUOTE_LOCK = threading.Lock()
_LAST_QUOTE_TS = 0.0


def _quote_throttle() -> None:
    global _LAST_QUOTE_TS
    with _QUOTE_LOCK:
        wait = QUOTE_MIN_INTERVAL - (time.monotonic() - _LAST_QUOTE_TS)
        if wait > 0:
            time.sleep(wait + random.uniform(0, 0.03))
        _LAST_QUOTE_TS = time.monotonic()


def market_id_for_code(code: str) -> int:
    """同花顺 realhead 接口市场编号：沪市 17，深市/北交所 33。"""
    c = str(code or "").strip().zfill(6)
    if c.startswith(("4", "8")) or c.startswith("92"):
        return 33
    if c.startswith(("6", "9")):
        return 17
    return 33


def parse_quote_js(text: str) -> dict[str, Any]:
    """解析同花顺 realhead last.js 响应。"""
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        raise ValueError("同花顺行情响应格式异常")
    payload = json.loads(text[start + 1 : end])
    items = payload.get("items") or {}
    if not isinstance(items, dict):
        raise ValueError("同花顺行情响应缺少 items")
    raw_code = str(items.get("5") or "").strip()
    code = re.sub(r"\D", "", raw_code).zfill(6) if raw_code else ""
    return {
        "code": code,
        "name": items.get("name"),
        "price": ths_num(items.get("10")),
        "change_pct": ths_num(items.get("199112")),
        "pe_dynamic": ths_num(items.get("2942")),
        "pb": ths_num(items.get("1149395")),
        "float_market_cap": ths_num(items.get("3475914")),
        "total_market_cap": ths_num(items.get("3541450")),
    }


def fetch_quote(code: str, retries: int = 4) -> dict[str, Any]:
    """获取单只股票同花顺实时行情；502/504/超时做有限退避重试。"""
    code = str(code).strip().zfill(6)
    url = f"https://d.10jqka.com.cn/v6/realhead/{market_id_for_code(code)}_{code}/last.js"
    last_error: Exception | None = None
    for attempt in range(retries):
        _quote_throttle()
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": THS_UA, "Referer": "http://q.10jqka.com.cn"},
                timeout=15,
            )
            if resp.status_code in (401, 403):
                raise ThsCaptchaError(f"同花顺行情接口返回 HTTP {resp.status_code}（访问验证）")
            if resp.status_code == 429 or resp.status_code >= 500:
                raise ThsTransientError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            data = parse_quote_js(resp.text)
            if not data.get("code"):
                data["code"] = code
            if data.get("price") is None and data.get("pe_dynamic") is None and data.get("pb") is None:
                raise ThsTransientError("行情字段为空")
            return data
        except ThsCaptchaError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            msg = f"{type(exc).__name__}: {exc}".lower()
            transient = isinstance(exc, ThsTransientError) or any(
                k in msg for k in ("502", "503", "504", "429", "timeout", "timed out", "connection reset", "remote end closed")
            )
            if not transient or attempt == retries - 1:
                if transient:
                    raise ThsTransientError(f"同花顺行情获取失败 {code}: {last_error}") from exc
                raise
            time.sleep((0.6, 1.5, 3.0)[min(attempt, 2)] + random.uniform(0.0, 0.4))
    raise ThsTransientError(f"同花顺行情获取失败 {code}: {last_error}")



# ---------------------------------------------------------------------------
# 同花顺板块指数日线（d.10jqka.com.cn）：按年返回日期、开盘、最高、最低、收盘等。
# 供全板块指数点位历史与每日涨跌幅统计使用。
# ---------------------------------------------------------------------------
INDEX_LINE_MIN_INTERVAL = float(os.environ.get("THS_INDEX_MIN_INTERVAL", "0.15"))
_INDEX_LINE_LOCK = threading.Lock()
_LAST_INDEX_LINE_TS = 0.0


def _index_line_throttle() -> None:
    global _LAST_INDEX_LINE_TS
    with _INDEX_LINE_LOCK:
        wait = INDEX_LINE_MIN_INTERVAL - (time.monotonic() - _LAST_INDEX_LINE_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_INDEX_LINE_TS = time.monotonic()


def parse_index_line_js(text: str) -> list[dict[str, Any]]:
    """解析同花顺 ``/v4/line/bk_<code>/01/<year>.js`` 日线响应。"""
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start + 1 : end])
    except Exception:
        return []
    data_text = str((payload or {}).get("data") or "")
    out: list[dict[str, Any]] = []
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
        if not (close > 0):
            continue
        point: dict[str, Any] = {
            "date": f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}",
            "close": round(close, 4),
        }
        # 可选保留开高低，便于前端后续扩展 K 线展示
        for idx, key in ((1, "open"), (2, "high"), (3, "low")):
            try:
                val = float(fields[idx])
                if val > 0:
                    point[key] = round(val, 4)
            except Exception:
                pass
        out.append(point)
    return out


def fetch_index_line_year(code: str, year: int, *, retries: int = 4, timeout: float = 20) -> list[dict[str, Any]]:
    """抓取单个板块指数某年的日线；502/504/超时做有限退避重试，401/403 抛访问验证异常。"""
    url = f"https://d.10jqka.com.cn/v4/line/bk_{code}/01/{year}.js"
    last_error: Exception | None = None
    for attempt in range(retries):
        _index_line_throttle()
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": THS_UA, "Referer": "http://q.10jqka.com.cn"},
                timeout=timeout,
            )
            if resp.status_code in (401, 403):
                raise ThsCaptchaError(f"同花顺板块日线接口返回 HTTP {resp.status_code}（访问验证）")
            if resp.status_code == 404:
                return []
            if resp.status_code == 429 or resp.status_code >= 500:
                raise ThsTransientError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return parse_index_line_js(resp.text)
        except ThsCaptchaError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            msg = f"{type(exc).__name__}: {exc}".lower()
            transient = isinstance(exc, ThsTransientError) or any(
                k in msg
                for k in ("429", "502", "503", "504", "timeout", "timed out", "connection reset", "remote end closed")
            )
            if not transient or attempt == retries - 1:
                if transient:
                    raise ThsTransientError(f"同花顺板块日线获取失败 {code}/{year}: {last_error}") from exc
                raise
            time.sleep((0.8, 2.0, 4.0)[min(attempt, 2)] + random.uniform(0.0, 0.3))
    raise ThsTransientError(f"同花顺板块日线获取失败 {code}/{year}: {last_error}")
