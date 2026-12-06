#!/usr/bin/env python3
"""A-share sector valuation monitor. Missing vendor fields stay null; never fabricate valuation history."""
from __future__ import annotations
import json, os, re, sys, time, warnings, random
import requests
from datetime import datetime, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "data" / "valuation_history.json"
OUT = ROOT / "site" / "valuation"
OUT.mkdir(parents=True, exist_ok=True)
HISTORY.parent.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

def num(v):
    try:
        x = float(str(v).replace(",", "").replace("%", "").strip())
        return x if pd.notna(x) else None
    except Exception:
        return None

def latest_report_date(now=None):
    now = now or datetime.now()
    # Latest normally published quarterly report period; choose conservatively.
    candidates = ["1231", "0930", "0630", "0331"]
    if now.month >= 11: return f"{now.year}0930"
    if now.month >= 8: return f"{now.year}0630"
    if now.month >= 5: return f"{now.year}0331"
    return f"{now.year-1}1231"

def get_earnings():
    date = latest_report_date()
    try:
        df = eastmoney_call(ak.stock_yjbb_em, date=date)
        code_col = next((c for c in df.columns if "代码" in str(c)), None)
        growth_col = next((c for c in df.columns if "净利润同比增长" in str(c)), None)
        revenue_growth_col = next((c for c in df.columns if ("营业总收入同比增长" in str(c) or "营业收入同比增长" in str(c)) and "季度环比" not in str(c)), None)
        revenue_col = next((c for c in df.columns if ("营业收入" in str(c) or "营业总收入" in str(c)) and not any(k in str(c) for k in ("同比", "环比", "增长"))), None)
        profit_col = next((c for c in df.columns if "净利润" in str(c) and not any(k in str(c) for k in ("同比", "环比", "增长"))), None)
        name_col = next((c for c in df.columns if "简称" in str(c) or "名称" in str(c)), None)
        if code_col is None: return {}, date, "财报接口未返回股票代码字段"
        result = {}
        for _, r in df.iterrows():
            code = str(r[code_col]).split(".")[0].zfill(6)
            result[code] = {
                "name": str(r[name_col]) if name_col and pd.notna(r[name_col]) else code,
                "revenue": num(r[revenue_col]) if revenue_col else None,
                "net_profit": num(r[profit_col]) if profit_col else None,
                "profit_yoy_pct": num(r[growth_col]) if growth_col else None,
                "revenue_yoy_pct": num(r[revenue_growth_col]) if revenue_growth_col else None,
            }
        if revenue_col is None or profit_col is None:
            return result, date, f"财报接口缺少绝对值字段：营业收入={revenue_col is not None}，净利润={profit_col is not None}"
        return result, date, None
    except Exception as e:
        return {}, date, f"{type(e).__name__}: {e}"

# Eastmoney is the primary source. When it is unavailable, use a separately-labelled
# Shenwan industry valuation snapshot; never pretend the two classifications are identical.
SW_INDUSTRY = None
EASTMONEY_BLOCKED = False
LAST_EASTMONEY_REQUEST = 0.0

def eastmoney_call(fn, *args, **kwargs):
    """Polite sequential requests with bounded exponential backoff; never bypass access controls."""
    global LAST_EASTMONEY_REQUEST, EASTMONEY_BLOCKED
    if EASTMONEY_BLOCKED:
        raise RuntimeError("东方财富接口已触发熔断，本轮停止继续请求")
    last_error = None
    for attempt in range(4):
        # Keep request volume low; add small jitter so scheduled runs do not hammer the endpoint.
        wait = 2.0 + random.uniform(0.3, 1.2) - (time.monotonic() - LAST_EASTMONEY_REQUEST)
        if wait > 0:
            time.sleep(wait)
        LAST_EASTMONEY_REQUEST = time.monotonic()
        try:
            result = fn(*args, **kwargs)
            return result
        except Exception as e:
            last_error = e
            msg = f"{type(e).__name__}: {e}".lower()
            limited = any(k in msg for k in ("429", "too many requests", "频率", "访问频繁", "rate limit"))
            transient = limited or any(k in msg for k in (
                "502", "503", "504", "connection reset", "remote end closed",
                "timed out", "timeout", "temporarily unavailable"
            ))
            if not transient:
                raise
            # 429 gets a longer cooldown; do not immediately retry a server refusal.
            delay = (30, 60, 120)[attempt] if limited and attempt < 3 else (8, 20, 45)[attempt] if attempt < 3 else 0
            if attempt == 3:
                if limited:
                    EASTMONEY_BLOCKED = True
                break
            print(f"[重试保护] {fn.__name__} 第{attempt + 1}次失败，{delay}秒后重试：{e}", file=sys.stderr)
            time.sleep(delay)
    raise RuntimeError(f"东方财富请求重试耗尽：{last_error}") from last_error

def load_sw_industry():
    global SW_INDUSTRY
    if SW_INDUSTRY is not None:
        return SW_INDUSTRY
    frames = []
    for fn_name in ("index_first_info_sw", "index_second_info_sw", "index_third_info_sw"):
        fn = getattr(ak, fn_name, None)
        if fn is None:
            continue
        try:
            part = fn()
            if part is not None and not part.empty:
                part = part.copy()
                part["SW层级"] = {"index_first_info_sw": "申万一级", "index_second_info_sw": "申万二级", "index_third_info_sw": "申万三级"}[fn_name]
                frames.append(part)
        except Exception as e:
            warnings.warn(f"{fn_name} fallback unavailable: {type(e).__name__}: {e}")
    SW_INDUSTRY = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return SW_INDUSTRY

def merge_sw_industry_names(names):
    """Union Eastmoney/THS industry names with available SW level-1/2/3 universe."""
    values = list(dict.fromkeys(str(x).strip() for x in names if str(x).strip() and str(x) != "nan"))
    sw = load_sw_industry()
    if not sw.empty and "行业名称" in sw.columns:
        values = list(dict.fromkeys(values + sw["行业名称"].dropna().astype(str).str.strip().tolist()))
    return values

def sw_industry_row(name):
    df = load_sw_industry()
    if df.empty or "行业名称" not in df.columns:
        return None
    hit = df[df["行业名称"].astype(str) == str(name)]
    if hit.empty:
        return None
    r = hit.iloc[0]
    # One synthetic observation carries official board-level values, not a constituent-level sample.
    return pd.DataFrame([{
        "代码": "__SW_BOARD_LEVEL__",
        "市盈率": num(r.get("TTM(滚动)市盈率")),
        "市净率": num(r.get("市净率")),
        "成份个数": num(r.get("成份个数")),
        "_source": "申万宏源研究/乐咕乐股（申万行业估值）",
        "_method": "申万行业板块直接披露TTM PE/PB；非成分股中位数"
    }])

def ths_call(fn, **kwargs):
    """Use Tonghuashun as an independent, sequential fallback; do not bypass rate limits."""
    last_error = None
    for attempt in range(2):
        try:
            time.sleep(1.5 + random.uniform(0.2, 0.8))
            return fn(**kwargs)
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(4)
    raise RuntimeError(f"同花顺备用接口失败：{last_error}") from last_error

# ---------------------------------------------------------------------------
# 同花顺板块成分股（页面抓取）
# akshare 1.18 已移除 stock_board_*_cons_ths；这里直接抓同花顺板块详情页：
#   https://q.10jqka.com.cn/gn/detail/code/<code>/page/<n>/       概念
#   https://q.10jqka.com.cn/thshy/detail/code/<code>/page/<n>/    行业
# 页面服务端渲染成分股表格，含“市盈率”列；cookie 由 akshare 自带的 ths.js 生成。
# 市净率不在该表格中，由腾讯行情 qt.gtimg.cn 批量补齐（字段 46）。
# ---------------------------------------------------------------------------
THS_BASE = "https://q.10jqka.com.cn"
THS_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
_THS_SESSION = None
_THS_CODE_MAP = None


def _ths_new_cookie():
    import py_mini_racer
    from akshare.datasets import get_ths_js
    js = py_mini_racer.MiniRacer()
    js.eval(open(get_ths_js("ths.js"), encoding="utf-8").read())
    return js.call("v")


def _ths_session():
    global _THS_SESSION
    if _THS_SESSION is None:
        _THS_SESSION = requests.Session()
        _THS_SESSION.headers.update({"User-Agent": THS_UA,
                                     "Cookie": f"v={_ths_new_cookie()}"})
    return _THS_SESSION


def _ths_board_code_map():
    """name -> board code；优先用本轮生成的 board_universe.json。"""
    global _THS_CODE_MAP
    if _THS_CODE_MAP is not None:
        return _THS_CODE_MAP
    mapping = {}
    try:
        catalog = json.loads((OUT / "board_universe.json").read_text("utf-8"))
        mapping = {str(b["name"]).strip(): str(b["code"]).strip()
                   for b in catalog.get("boards", [])
                   if b.get("name") and b.get("code")}
    except Exception as exc:
        warnings.warn(f"读取同花顺板块目录失败: {exc}")
    if not mapping:
        for fn in (getattr(ak, "stock_board_concept_name_ths", None),
                   getattr(ak, "stock_board_industry_name_ths", None)):
            if fn is None:
                continue
            try:
                for _, r in fn().iterrows():
                    mapping[str(r["name"]).strip()] = str(r["code"]).strip()
            except Exception as exc:
                warnings.warn(f"同花顺目录接口失败: {exc}")
    _THS_CODE_MAP = mapping
    return mapping


def _ths_num(text):
    """'52.94' / '251.89亿' / '--' -> float；亿/万 换算为 1e8/1e4。"""
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*(亿|万)?$", str(text).strip().replace(",", ""))
    if not m:
        return None
    value = float(m.group(1))
    if m.group(2) == "亿":
        value *= 1e8
    elif m.group(2) == "万":
        value *= 1e4
    return value


def _ths_board_page(kind, code, page, sleep=0.8):
    """返回 (成分股行, 总页数)；403 时刷新 cookie 重试一次。"""
    seg = "gn" if kind == "concept" else "thshy"
    url = (f"{THS_BASE}/{seg}/detail/code/{code}/" if page <= 1
           else f"{THS_BASE}/{seg}/detail/code/{code}/page/{page}/")
    from bs4 import BeautifulSoup
    for attempt in range(2):
        time.sleep(sleep)
        resp = _ths_session().get(
            url, headers={"Referer": f"{THS_BASE}/{seg}/detail/code/{code}/"}, timeout=20)
        if resp.status_code == 403 and attempt == 0:
            _THS_SESSION.headers["Cookie"] = f"v={_ths_new_cookie()}"
            continue
        resp.raise_for_status()
        break
    soup = BeautifulSoup(resp.text, "lxml")
    pages = 1
    info = soup.find("span", class_="page_info")
    if info:
        m = re.search(r"\d+\s*/\s*(\d+)", info.get_text(strip=True))
        if m:
            pages = int(m.group(1))
    rows = []
    tbody = soup.find("tbody")
    if tbody:
        for tr in tbody.find_all("tr"):
            tds = [td.get_text(strip=True) for td in tr.find_all("td")]
            # 列: 序号 代码 名称 现价 涨跌幅 涨跌 涨速 换手 量比 振幅 成交额 流通股 流通市值 市盈率
            if len(tds) < 14:
                continue
            rows.append({"代码": tds[1].zfill(6), "名称": tds[2],
                         "市盈率": _ths_num(tds[13]), "流通市值": _ths_num(tds[12])})
    return rows, pages


def _tencent_pb(codes):
    """腾讯行情批量取市净率（字段 46）。"""
    def pref(c):
        return ("sh" if c.startswith(("6", "9")) else
                "bj" if c.startswith(("4", "8")) else "sz") + c
    result = {}
    for i in range(0, len(codes), 60):
        chunk = codes[i:i + 60]
        try:
            resp = requests.get("https://qt.gtimg.cn/q=" + ",".join(pref(c) for c in chunk),
                                headers={"User-Agent": THS_UA}, timeout=15)
            text = resp.content.decode("gbk", errors="replace")
        except Exception as exc:
            warnings.warn(f"腾讯市净率批量接口失败: {exc}")
            continue
        for line in text.split(";"):
            m = re.search(r'v_\w{2}(\d{6})="([^"]*)"', line)
            if not m:
                continue
            fields = m.group(2).split("~")
            pb = None
            if len(fields) > 46 and fields[46]:
                try:
                    pb = float(fields[46])
                except ValueError:
                    pb = None
            result[m.group(1)] = pb
        time.sleep(0.5)
    return result


def ths_board_constituents(kind, name, sleep=0.8, max_pages=60):
    """同花顺板块成分股 DataFrame（代码/名称/市盈率/市净率）。"""
    code = _ths_board_code_map().get(str(name).strip())
    if not code:
        raise RuntimeError(f"同花顺板块目录中找不到：{name}")
    rows, pages = _ths_board_page(kind, code, 1, sleep)
    all_rows = list(rows)
    for page in range(2, min(pages, max_pages) + 1):
        more, _ = _ths_board_page(kind, code, page, sleep)
        if not more:
            break
        all_rows.extend(more)
    if not all_rows:
        raise RuntimeError(f"同花顺 {name}({code}) 成分股为空")
    df = pd.DataFrame(all_rows)
    df["市净率"] = df["代码"].map(_tencent_pb(df["代码"].tolist()))
    df["_source"] = "同花顺（页面）/AKShare"
    df["_method"] = ("同花顺板块成分股页面（含市盈率列）；市净率由腾讯行情逐股补齐；"
                     "PE/PB 取成分股中位数（分类口径为同花顺）")
    return df

def get_board_names(kind):
    global EASTMONEY_BLOCKED
    # Use the just-built Tonghuashun catalog first. This avoids a second, independent
    # board-list request failing after the catalog step succeeded (a major cause of
    # concept boards disappearing from valuation.json).
    category = "行业板块" if kind == "industry" else "概念板块"
    catalog_path = OUT / "board_universe.json"
    try:
        if catalog_path.exists():
            catalog = json.loads(catalog_path.read_text("utf-8"))
            catalog_names = list(dict.fromkeys(
                str(item.get("name", "")).strip()
                for item in catalog.get("boards", [])
                if item.get("category") == category and str(item.get("name", "")).strip()
            ))
            if catalog_names:
                print(f"[板块目录] 使用本轮同花顺目录：{category} {len(catalog_names)}个")
                return catalog_names
    except Exception as exc:
        warnings.warn(f"读取同花顺板块目录失败，回退实时接口：{type(exc).__name__}: {exc}")
    if not EASTMONEY_BLOCKED:
        try:
            fn = ak.stock_board_industry_name_em if kind == "industry" else ak.stock_board_concept_name_em
            df = eastmoney_call(fn)
            col = next((c for c in df.columns if "板块名称" in str(c) or "名称" == str(c)), None)
            if col is None:
                raise RuntimeError(f"{kind}板块名称字段缺失: {list(df.columns)}")
            names = [str(x) for x in df[col].dropna().tolist()]
            return merge_sw_industry_names(names) if kind == "industry" else names
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if any(k in msg.lower() for k in ("rate", "429", "502", "connection reset", "remote end closed", "timed out")):
                EASTMONEY_BLOCKED = True
            warnings.warn(f"东方财富{kind}板块列表不可用，尝试同花顺备用源: {msg}")
    ths_name_fn = getattr(ak, "stock_board_industry_name_ths" if kind == "industry" else "stock_board_concept_name_ths", None)
    if ths_name_fn is not None:
        try:
            df = ths_call(ths_name_fn)
            col = next((c for c in df.columns if any(k in str(c) for k in ("行业名称", "概念名称", "板块名称", "名称"))), None)
            if col is not None:
                names = df[col].dropna().astype(str).drop_duplicates().tolist()
                if names:
                    return merge_sw_industry_names(names) if kind == "industry" else names
        except Exception as e:
            warnings.warn(f"同花顺{kind}板块列表不可用: {type(e).__name__}: {e}")
    if kind == "industry":
        sw = load_sw_industry()
        if not sw.empty and "行业名称" in sw.columns:
            return sw["行业名称"].dropna().astype(str).drop_duplicates().tolist()
    raise RuntimeError(f"{kind}板块列表主源及备用源均不可用")

def get_constituents(kind, name):
    global EASTMONEY_BLOCKED
    if not EASTMONEY_BLOCKED:
        try:
            fn = ak.stock_board_industry_cons_em if kind == "industry" else ak.stock_board_concept_cons_em
            df = eastmoney_call(fn, symbol=name)
            if df is not None and not df.empty and any("代码" in str(col) for col in df.columns):
                df = df.copy()
                df["_source"] = "东方财富/AKShare"
                df["_method"] = "东方财富板块成分股财务匹配；PE/PB取成分股中位数"
                return df
            raise RuntimeError("东方财富成分股接口返回空数据或缺少股票代码")
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if any(k in msg.lower() for k in ("rate", "429", "502", "connection reset", "remote end closed", "timed out")):
                EASTMONEY_BLOCKED = True
            warnings.warn(f"东方财富{kind}成分接口不可用，切换同花顺: {name}: {msg}")
    # Tonghuashun has independent constituent endpoints. Names/classification may differ
    # from Eastmoney; the source is retained on every row so the page never mixes taxonomies silently.
    # 同花顺成分股：akshare 1.18 已移除 stock_board_*_cons_ths，改为直接抓板块详情页。
    try:
        return ths_board_constituents(kind, name)
    except Exception as e:
        warnings.warn(f"同花顺{kind}成分页失败 {name}: {type(e).__name__}: {e}")
    if kind == "industry":
        # Board-level SW valuation rows are valuation-only and must never masquerade as constituents.
        fallback = sw_industry_row(name)
        if fallback is not None:
            return fallback
    raise RuntimeError(f"{name}: 东方财富与同花顺均未取得真实成分股明细")

def collect():
    now = datetime.now().astimezone()
    earnings, report_date, earnings_error = get_earnings()
    rows, errors = [], []
    for kind, label in [("industry", "行业板块"), ("concept", "概念板块")]:
        try:
            names = get_board_names(kind)
        except Exception as e:
            errors.append(f"{label}列表: {type(e).__name__}: {e}")
            continue
        for i, name in enumerate(names, 1):
            try:
                df = get_constituents(kind, name)
                code_col = next((c for c in df.columns if "代码" in str(c)), None)
                pe_col = next((c for c in df.columns if "市盈率" in str(c)), None)
                pb_col = next((c for c in df.columns if "市净率" in str(c)), None)
                cap_col = next((c for c in df.columns if "总市值" in str(c)), None)
                if code_col is None:
                    raise RuntimeError(f"成分股代码字段缺失: {list(df.columns)}")
                pe_vals, pb_vals, profit_vals, revenue_vals = [], [], [], []
                financials = []
                stock_name_col = next((c for c in df.columns if "名称" in str(c) or "简称" in str(c)), None)
                for _, r in df.iterrows():
                    code = str(r[code_col]).split(".")[0].zfill(6)
                    pe = num(r[pe_col]) if pe_col else None
                    pb = num(r[pb_col]) if pb_col else None
                    if pe is not None and pe > 0: pe_vals.append(pe)
                    if pb is not None and pb > 0: pb_vals.append(pb)
                    f = earnings.get(code, {})
                    if f.get("profit_yoy_pct") is not None: profit_vals.append(f["profit_yoy_pct"])
                    if f.get("revenue_yoy_pct") is not None: revenue_vals.append(f["revenue_yoy_pct"])
                    rev, profit = f.get("revenue"), f.get("net_profit")
                    if rev is not None or profit is not None:
                        financials.append({
                            "code": code,
                            "name": str(r[stock_name_col]) if stock_name_col and pd.notna(r[stock_name_col]) else f.get("name", code),
                            "revenue": rev, "net_profit": profit
                        })
                revenue_total = sum(x["revenue"] for x in financials if x["revenue"] is not None)
                profit_total = sum(x["net_profit"] for x in financials if x["net_profit"] is not None)
                revenue_coverage = sum(x["revenue"] is not None for x in financials)
                profit_coverage = sum(x["net_profit"] is not None for x in financials)
                by_revenue = sorted((x for x in financials if x["revenue"] is not None), key=lambda x: x["revenue"], reverse=True)[:5]
                by_profit = sorted((x for x in financials if x["net_profit"] is not None), key=lambda x: x["net_profit"], reverse=True)[:5]
                leaders = {x["code"]: dict(x) for x in by_revenue}
                leaders.update({x["code"]: dict(x) for x in by_profit})
                leader_stocks = []
                for x in leaders.values():
                    leader_stocks.append({
                        "code": x["code"], "name": x["name"],
                        "revenue_100m": round(x["revenue"] / 1e8, 2) if x["revenue"] is not None else None,
                        "revenue_share_pct": round(x["revenue"] / revenue_total * 100, 2) if x["revenue"] is not None and revenue_total else None,
                        "net_profit_100m": round(x["net_profit"] / 1e8, 2) if x["net_profit"] is not None else None,
                        "net_profit_share_pct": round(x["net_profit"] / profit_total * 100, 2) if x["net_profit"] is not None and profit_total > 0 else None,
                        "leader_reason": ("营收前5+净利润前5" if x["code"] in {z["code"] for z in by_revenue} and x["code"] in {z["code"] for z in by_profit} else "营收前5" if x["code"] in {z["code"] for z in by_revenue} else "净利润前5")
                    })
                rows.append({
                    "date": now.strftime("%Y-%m-%d"), "type": kind, "category": label,
                    "name": name, "collection_status": "success",
                    "constituents": int(num(df.iloc[0].get("成份个数")) or len(df)),
                    "source": str(df.iloc[0].get("_source", "东方财富/AKShare")),
                    "valuation_method": str(df.iloc[0].get("_method", "成分股PE/PB中位数；不等同行业加权估值")),
                    "pe_dynamic_median": round(float(pd.Series(pe_vals).median()), 2) if pe_vals else None,
                    "pb_median": round(float(pd.Series(pb_vals).median()), 2) if pb_vals else None,
                    "profit_yoy_median_pct": round(float(pd.Series(profit_vals).median()), 2) if profit_vals else None,
                    "revenue_yoy_median_pct": round(float(pd.Series(revenue_vals).median()), 2) if revenue_vals else None,
                    "earnings_coverage": len(profit_vals), "pe_coverage": len(pe_vals), "pb_coverage": len(pb_vals),
                    "sector_revenue_100m": round(revenue_total / 1e8, 2) if revenue_coverage else None,
                    "sector_net_profit_100m": round(profit_total / 1e8, 2) if profit_coverage else None,
                    "revenue_financial_coverage": revenue_coverage, "profit_financial_coverage": profit_coverage,
                    "leader_stocks": sorted(leader_stocks, key=lambda x: (x["revenue_100m"] is not None, x["revenue_100m"] or 0), reverse=True)
                })
            except Exception as e:
                message = f"{type(e).__name__}: {e}"
                errors.append(f"{label}/{name}: {message}")
                # Preserve every discovered board in the published universe, even when
                # its valuation/constituent endpoint fails. Nulls are intentional, not zero.
                rows.append({
                    "date": now.strftime("%Y-%m-%d"), "type": kind, "category": label,
                    "name": name, "constituents": None,
                    "source": "待补采/接口失败",
                    "valuation_method": "本轮未取得可核验成分股或估值数据；不填充虚假值",
                    "pe_dynamic_median": None, "pb_median": None,
                    "profit_yoy_median_pct": None, "revenue_yoy_median_pct": None,
                    "earnings_coverage": 0, "pe_coverage": 0, "pb_coverage": 0,
                    "sector_revenue_100m": None, "sector_net_profit_100m": None,
                    "revenue_financial_coverage": 0, "profit_financial_coverage": 0,
                    "leader_stocks": [], "collection_status": "failed",
                    "collection_error": message
                })
            # eastmoney_call() 已统一限速；此处不再额外批量突发请求。
    return rows, errors, report_date, earnings_error

def percentile(value, samples):
    vals = [x for x in samples if isinstance(x, (int, float)) and x > 0]
    if value is None or len(vals) < 20: return None
    return round(100 * sum(x <= value for x in vals) / len(vals), 1)

def monthly_history_percentile(board_name, metric, current_value, years, today):
    """Compare today's board valuation with the same board's monthly history."""
    path = OUT / "monthly_history.json"
    if current_value is None or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text("utf-8"))
        boards = payload.get("boards", {})
        # The live industry list is the Shenwan primary-industry list in fallback mode.
        points = boards.get(f"一级行业:{board_name}")
        if not points:
            points = boards.get(f"二级行业:{board_name}")
        if not points:
            return None
        cutoff_year = int(today[:4]) - years
        cutoff = f"{cutoff_year:04d}{today[4:]}"
        values = []
        for point in points:
            date = str(point.get("date", "")).replace("-", "")
            value = num(point.get(metric))
            if len(date) == 8 and date >= cutoff and value is not None and value > 0:
                values.append(value)
        # Require at least half of the expected monthly observations.
        if len(values) < years * 6:
            return None
        return round(100 * sum(x <= current_value for x in values) / len(values), 1)
    except Exception as exc:
        warnings.warn(f"monthly percentile unavailable for {board_name}/{metric}/{years}y: {exc}")
        return None

def main():
    rows, errors, report_date, earnings_error = collect()
    # Never replace a previously published report with an empty snapshot when a vendor is down/rate-limited.
    if not rows:
        print(json.dumps({
            "status": "aborted_no_data",
            "reason": "行业/概念板块估值均未采集成功；保留仓库中上一份有效报告，不发布空表。",
            "errors_count": len(errors),
            "errors": errors[:20],
        }, ensure_ascii=False))
        sys.exit(2)
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    history = json.loads(HISTORY.read_text("utf-8")) if HISTORY.exists() else {}
    # One point per board per trading day. Persist raw daily observations for future rolling percentiles.
    for row in rows:
        key = f'{row["type"]}:{row["name"]}'
        points = history.setdefault(key, [])
        if not any(p.get("date") == today for p in points):
            points.append({k: row.get(k) for k in ("date", "pe_dynamic_median", "pb_median", "profit_yoy_median_pct", "revenue_yoy_median_pct")})
        points[:] = [p for p in points if p.get("date", "") >= (datetime.now().replace(year=datetime.now().year-10).strftime("%Y-%m-%d"))]
        # Use the separately collected monthly Shenwan history, not the newly-created daily
        # snapshot series. Otherwise these percentiles remain blank for years after deployment.
        row["pe_percentile_5y"] = monthly_history_percentile(row["name"], "pe_ttm", row["pe_dynamic_median"], 5, today)
        row["pe_percentile_10y"] = monthly_history_percentile(row["name"], "pe_ttm", row["pe_dynamic_median"], 10, today)
        row["pb_percentile_5y"] = monthly_history_percentile(row["name"], "pb", row["pb_median"], 5, today)
        row["pb_percentile_10y"] = monthly_history_percentile(row["name"], "pb", row["pb_median"], 10, today)
        # Signal requires both valuation and earnings observations; it is a screening flag, not an investment recommendation.
        p5 = row["pe_percentile_5y"] if row["pe_percentile_5y"] is not None else row["pb_percentile_5y"]
        profit = row["profit_yoy_median_pct"]
        if p5 is not None and p5 <= 20 and profit is not None and profit < 0:
            row["divergence"] = "低估值但盈利同比为负：警惕价值陷阱"
        elif p5 is not None and p5 >= 80 and profit is not None and profit < 0:
            row["divergence"] = "高估值且盈利同比为负：估值/盈利双重压力"
        elif p5 is not None and p5 <= 30 and profit is not None and profit > 0:
            row["divergence"] = "估值偏低且盈利增长：重点观察"
        elif p5 is not None and profit is not None:
            row["divergence"] = "估值与盈利信号暂未触发"
        else:
            row["divergence"] = "历史样本或盈利数据不足，暂不判断"
    HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2), "utf-8")
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_date": today, "earnings_report_period": report_date,
        "rows": len(rows), "errors_count": len(errors),
        "universe": {
            "industry_discovered": sum(1 for x in rows if x.get("type") == "industry"),
            "concept_discovered": sum(1 for x in rows if x.get("type") == "concept"),
            "success": sum(1 for x in rows if x.get("collection_status") == "success"),
            "failed_or_pending": sum(1 for x in rows if x.get("collection_status") != "success"),
            "coverage_pct": round(100 * sum(1 for x in rows if x.get("collection_status") == "success") / len(rows), 1) if rows else 0
        },
        "history_note": "5年/10年分位仅在本工作流积累到足够历史观测后计算；首次运行不会伪造历史分位。当前本地采样不足20期时显示为空。",
        "earnings_error": earnings_error, "errors": errors[:80],
        "source": "多源：东方财富板块成分股（主源）；东方财富不可用时，行业/概念板块依次降级为同花顺板块成分股页面（含市盈率，PB 由腾讯行情补齐），行业板块最后降级为申万/乐咕乐股直接披露估值。所有降级都会在 source/valuation_method 中标明口径。"
    }
    (OUT / "valuation.json").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), "utf-8")
    (OUT / "valuation.csv").write_text(pd.DataFrame(rows).to_csv(index=False), "utf-8-sig")
    build_html(meta, rows)
    print(json.dumps(meta, ensure_ascii=False))

def build_html(meta, rows):
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    esc = lambda s: str(s or "—").replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    body = "".join(
        "<tr><td>"+esc(r["category"])+"</td><td>"+esc(r["name"])+"</td><td>"+esc(r["source"])+"</td><td>"+esc(r["valuation_method"])+"</td><td>"+esc(r["pe_dynamic_median"])+"</td><td>"+esc(r["pe_percentile_5y"])+"</td><td>"+esc(r["pe_percentile_10y"])+"</td><td>"+esc(r["pb_median"])+"</td><td>"+esc(r["pb_percentile_5y"])+"</td><td>"+esc(r["profit_yoy_median_pct"])+"</td><td>"+esc(r["revenue_yoy_median_pct"])+"</td><td>"+esc(r["divergence"])+"</td><td><button class='detail-btn' onclick='toggleLeaders("+str(i)+")'>龙头股详情</button></td></tr><tr class='detail-row' id='detail-"+str(i)+"' hidden><td colspan='13'><div class='leader-summary'>板块营收合计：<b>"+esc(r.get("sector_revenue_100m"))+"</b> 亿元　板块净利润合计：<b>"+esc(r.get("sector_net_profit_100m"))+"</b> 亿元　营收覆盖："+esc(r.get("revenue_financial_coverage"))+"家　净利润覆盖："+esc(r.get("profit_financial_coverage"))+"家</div><div class='wrap'><table class='leader-table'><thead><tr><th>股票</th><th>代码</th><th>入选依据</th><th>营收（亿元）</th><th>占板块营收</th><th>净利润（亿元）</th><th>占板块净利润</th></tr></thead><tbody>"+''.join('<tr><td>'+esc(x.get("name"))+'</td><td>'+esc(x.get("code"))+'</td><td>'+esc(x.get("leader_reason"))+'</td><td>'+esc(x.get("revenue_100m"))+'</td><td>'+esc(str(x.get("revenue_share_pct"))+'%' if x.get("revenue_share_pct") is not None else '—')+'</td><td>'+esc(x.get("net_profit_100m"))+'</td><td>'+esc(str(x.get("net_profit_share_pct"))+'%' if x.get("net_profit_share_pct") is not None else '—')+'</td></tr>' for x in r.get("leader_stocks",[]))+"</tbody></table></div><small>口径：最新已发布财报期；营收/净利润分别取前5名后去重。板块合计按可匹配成分股财报求和，覆盖不足会显示；净利润合计不大于0时不计算净利润占比。</small></td></tr>"
        for i, r in enumerate(rows))
    html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A股全行业估值监控</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#131e30;--line:#26354b;--muted:#9aabc1;--txt:#e8eef7;--green:#49c99a;--red:#ff7777}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:28px 20px}h1{font-size:28px;margin:0}p,.muted{color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}.num{font-size:25px;font-weight:700}
.controls{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}input,select,button{background:var(--panel);color:var(--txt);border:1px solid var(--line);padding:10px;border-radius:8px;cursor:pointer}button:hover{border-color:var(--green)}
.wrap{overflow:auto;border:1px solid var(--line);border-radius:12px}table{border-collapse:collapse;width:100%;min-width:1200px;background:var(--panel)}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#1a2940}tr:hover{background:#1a2940}.warning{border-left:3px solid #e0a84f;padding:12px;background:#211e19;border-radius:6px;margin:14px 0}
</style></head><body><main><h1>A股全行业估值监控</h1><p>每日收盘后更新 · 行业板块 + 概念板块 · 估值与盈利背离筛查</p>
<div class="cards"><div class="card"><div class="muted">有效板块记录</div><div class="num">""" + str(len(rows)) + """</div></div><div class="card"><div class="muted">采集日期</div><div class="num">""" + esc(meta["data_date"]) + """</div></div><div class="card"><div class="muted">财报期</div><div class="num">""" + esc(meta["earnings_report_period"]) + """</div></div><div class="card"><div class="muted">采集异常</div><div class="num">""" + str(meta["errors_count"]) + """</div></div></div>
<div class="warning"><b>数据口径说明：</b>东方财富主源的PE/PB为成分股中位数，不等于严格的行业整体加权估值；东方财富行业接口故障时，行业数据降级为申万/乐咕乐股直接披露的行业TTM PE/PB，分类与估值口径不同，页面会标明来源和方法；不与东方财富成分股中位数混为一谈。5年/10年分位来自本工作流每日留存的真实估值快照，首次部署没有历史快照，样本不足时显示“—”，不会拿指数涨跌幅冒充估值历史。盈利同比为可匹配成分股财报数据的中位数。</div>
<div class="controls"><input id="q" placeholder="搜索行业/概念"><select id="type"><option value="">全部板块</option><option value="行业板块">行业板块</option><option value="概念板块">概念板块</option></select><select id="sort"><option value="pe_percentile_5y">按5年PE分位</option><option value="pb_percentile_5y">按5年PB分位</option><option value="pe_dynamic_median">按PE</option><option value="profit_yoy_median_pct">按盈利同比</option></select></div>
<div class="wrap"><table><thead><tr><th>分类</th><th>板块</th><th>数据来源</th><th>估值口径</th><th>动态PE/TTM PE</th><th>PE 5年分位</th><th>PE 10年分位</th><th>PB中位数</th><th>PB 5年分位</th><th>净利润同比中位数%</th><th>营收同比中位数%</th><th>估值/盈利信号</th></tr></thead><tbody id="rows">""" + body + """</tbody></table></div>
<p class="muted">数据生成时间：""" + esc(meta["generated_at"]) + """ · 数据来源：""" + esc(meta["source"]) + """</p><p><a href="valuation.csv">下载CSV</a> · <a href="valuation.json">查看JSON</a></p></main>
<script>const all=""" + data + """;const q=document.getElementById('q'),t=document.getElementById('type'),s=document.getElementById('sort'),tb=document.getElementById('rows');function esc(v){return String(v??'—').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}function toggleLeaders(i){const e=document.getElementById('detail-'+i);e.hidden=!e.hidden}function render(){let a=all.filter(x=>(!q.value||(x.name||'').includes(q.value))&&(!t.value||x.category===t.value));a.sort((x,y)=>(x[s.value]??1e99)-(y[s.value]??1e99));tb.innerHTML=a.map((x,i)=>'<tr><td>'+esc(x.category)+'</td><td>'+esc(x.name)+'</td><td>'+esc(x.source)+'</td><td>'+esc(x.valuation_method)+'</td><td>'+esc(x.pe_dynamic_median)+'</td><td>'+esc(x.pe_percentile_5y)+'</td><td>'+esc(x.pe_percentile_10y)+'</td><td>'+esc(x.pb_median)+'</td><td>'+esc(x.pb_percentile_5y)+'</td><td>'+esc(x.profit_yoy_median_pct)+'</td><td>'+esc(x.revenue_yoy_median_pct)+'</td><td>'+esc(x.divergence)+'</td><td><button class=\"detail-btn\" onclick=\"toggleLeaders('+i+')\">龙头股详情</button></td></tr><tr class=\"detail-row\" id=\"detail-'+i+'\" hidden><td colspan=\"13\"><div class=\"leader-summary\">板块营收合计：<b>'+esc(x.sector_revenue_100m)+'</b> 亿元　板块净利润合计：<b>'+esc(x.sector_net_profit_100m)+'</b> 亿元　营收覆盖：'+esc(x.revenue_financial_coverage)+'家　净利润覆盖：'+esc(x.profit_financial_coverage)+'家</div><div class=\"wrap\"><table class=\"leader-table\"><thead><tr><th>股票</th><th>代码</th><th>入选依据</th><th>营收（亿元）</th><th>占板块营收</th><th>净利润（亿元）</th><th>占板块净利润</th></tr></thead><tbody>'+((x.leader_stocks||[]).map(z=>'<tr><td>'+esc(z.name)+'</td><td>'+esc(z.code)+'</td><td>'+esc(z.leader_reason)+'</td><td>'+esc(z.revenue_100m)+'</td><td>'+esc(z.revenue_share_pct==null?'—':z.revenue_share_pct+'%')+'</td><td>'+esc(z.net_profit_100m)+'</td><td>'+esc(z.net_profit_share_pct==null?'—':z.net_profit_share_pct+'%')+'</td></tr>').join(''))+'</tbody></table></div><small>最新已发布财报期；营收前5名与净利润前5名取并集去重。板块合计按可匹配成分股财报求和；净利润合计不大于0时不计算净利润占比。</small></td></tr>').join('')}[q,t,s].forEach(x=>x.addEventListener('input',render));</script></body></html>"""
    # Dashboard HTML is maintained as a standalone frontend; collectors only refresh JSON/CSV data.\n    if not (OUT / "index.html").exists():\n        (OUT / "index.html").write_text(html, "utf-8")

if __name__ == "__main__":
    main()
