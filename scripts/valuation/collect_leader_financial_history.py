#!/usr/bin/env python3
"""Collect quarterly financial curves for the five largest-weight constituents of each Shenwan industry."""
from __future__ import annotations
import json, re, time, warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path
import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "valuation"
CACHE = ROOT / "data" / "leader_financial_cache.json"
TARGET = OUT / "leader_financial_history.json"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.parent.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

def load_json(path, default):
    try: return json.loads(path.read_text("utf-8"))
    except Exception: return default

def clean_code(v):
    raw = str(v or "").strip()
    if raw.endswith(".0"):
        raw = raw[:-2]
    s = re.sub(r"\D", "", raw)
    return s.zfill(6) if s else ""

def date_col(df):
    for c in df.columns:
        n = str(c).lower()
        if n in ("report_date", "date", "日期", "报告期", "报告日期") or "报告期" in n:
            return c
    return None

def find_col(df, aliases):
    cols = list(df.columns)
    for alias in aliases:
        for c in cols:
            if str(c).strip().lower() == alias.lower():
                return c
    for alias in aliases:
        for c in cols:
            if alias in str(c):
                return c
    return None

def to_num(v):
    try:
        x = pd.to_numeric(str(v).replace(",", "").replace("%", "").strip(), errors="coerce")
        return None if pd.isna(x) else float(x)
    except Exception: return None

def frame_map(df, aliases):
    if df is None or df.empty: return {}
    dc = date_col(df)
    vc = find_col(df, aliases)
    if dc is None or vc is None: return {}
    out = {}
    for _, row in df.iterrows():
        d = pd.to_datetime(row[dc], errors="coerce")
        v = to_num(row[vc])
        if pd.notna(d):
            key = d.strftime("%Y-%m-%d")
            out[key] = v
    return out

def stock_symbol(code):
    return code + (".SH" if code.startswith(("6", "9")) else ".SZ")

def fetch_stock(code, name):
    indicator = pd.DataFrame()
    # Prefer the single-quarter indicator table; this avoids plotting YTD cumulative profit as a quarter.
    fn = getattr(ak, "stock_financial_analysis_indicator_em", None)
    if fn:
        try: indicator = fn(symbol=stock_symbol(code), indicator="按单季度")
        except Exception:
            try: indicator = fn(symbol=stock_symbol(code), indicator="按报告期")
            except Exception: indicator = pd.DataFrame()
    if indicator is None or indicator.empty:
        fn = getattr(ak, "stock_financial_analysis_indicator", None)
        if fn:
            try: indicator = fn(symbol=code)
            except Exception: indicator = pd.DataFrame()
    balance = pd.DataFrame()
    fn = getattr(ak, "stock_balance_sheet_by_report_em", None)
    if fn:
        try: balance = fn(symbol=code)
        except Exception:
            try: balance = fn(symbol=stock_symbol(code))
            except Exception: balance = pd.DataFrame()
    profit = frame_map(indicator, [
        "扣除非经常性损益后的净利润", "扣非归母净利润", "扣非净利润", "扣非净利润(元)",
        "扣除非经常性损益后归属于母公司所有者的净利润"
    ])
    margin = frame_map(indicator, ["销售毛利率", "销售毛利率(%)", "毛利率"])
    receivables = frame_map(balance, ["应收账款", "应收账款净额", "应收账款合计"])
    dates = sorted(set(profit) | set(margin) | set(receivables))
    return {
        "code": code, "name": name, "source": "东方财富财务指标/资产负债表（AKShare）",
        "points": [{"date": d, "accounts_receivable": receivables.get(d),
                    "adjusted_net_profit": profit.get(d), "gross_margin": margin.get(d)}
                   for d in dates]
    }

def main():
    cache = load_json(CACHE, {"stocks": {}})
    stocks = cache.setdefault("stocks", {})
    boards = {}
    for level, fn_name in [("一级行业", "index_first_info_sw"), ("二级行业", "index_second_info_sw")]:
        fn = getattr(ak, fn_name, None)
        if not fn: continue
        try: info = fn()
        except Exception as exc:
            print(f"[行业列表失败] {level}: {exc}")
            continue
        code_col = find_col(info, ["行业代码", "指数代码"])
        name_col = find_col(info, ["行业名称", "指数名称"])
        if code_col is None or name_col is None: continue
        for _, row in info.iterrows():
            raw_code = str(row[code_col]).split(".")[0]
            name = str(row[name_col]).strip()
            if not raw_code or not name: continue
            try:
                members = ak.index_component_sw(symbol=raw_code)
                if members is None or members.empty: continue
                ccol = find_col(members, ["证券代码", "股票代码"])
                ncol = find_col(members, ["证券名称", "股票简称"])
                wcol = find_col(members, ["最新权重", "权重"])
                if ccol is None: continue
                members = members.copy()
                members["_code"] = members[ccol].map(clean_code)
                members["_weight"] = members[wcol].map(to_num) if wcol else 0
                members = members[members["_code"] != ""].sort_values("_weight", ascending=False)
                top = members.drop_duplicates("_code").head(5)
                leaders = []
                for _, m in top.iterrows():
                    code = m["_code"]
                    stock_name = str(m[ncol]) if ncol and pd.notna(m[ncol]) else code
                    leaders.append({"code": code, "name": stock_name, "weight_pct": to_num(m.get(wcol)) if wcol else None})
                boards[f"{level}:{name}"] = leaders
            except Exception as exc:
                print(f"[成分股失败] {level}:{name}: {type(exc).__name__}: {exc}")
            time.sleep(0.35)

    # Include all Eastmoney concept boards. For concepts, define the five leaders as
    # the largest current constituents by market capitalization when that field exists;
    # otherwise retain the source ranking and disclose that it is not a historical ranking.
    concept_fn = getattr(ak, "stock_board_concept_name_em", None)
    if concept_fn:
        try:
            concepts = concept_fn()
            concept_name_col = find_col(concepts, ["板块名称", "概念名称", "名称"])
            if concept_name_col:
                for _, row in concepts.iterrows():
                    concept_name = str(row[concept_name_col]).strip()
                    if not concept_name or concept_name == "nan": continue
                    try:
                        members = ak.stock_board_concept_cons_em(symbol=concept_name)
                        if members is None or members.empty: continue
                        ccol = find_col(members, ["代码", "证券代码", "股票代码"])
                        ncol = find_col(members, ["名称", "证券名称", "股票简称"])
                        capcol = find_col(members, ["总市值", "总市值(元)", "市值"])
                        rankcol = find_col(members, ["序号", "排名"])
                        if ccol is None: continue
                        members = members.copy()
                        members["_code"] = members[ccol].map(clean_code)
                        if capcol:
                            members["_rank"] = members[capcol].map(to_num)
                            members = members.sort_values("_rank", ascending=False, na_position="last")
                            basis = "当前成分股总市值前5名"
                        elif rankcol:
                            members["_rank"] = members[rankcol].map(to_num)
                            members = members.sort_values("_rank", ascending=True, na_position="last")
                            basis = "数据源当前排序前5名（非市值排名）"
                        else:
                            basis = "数据源返回顺序前5名（非市值排名）"
                        members = members[members["_code"] != ""].drop_duplicates("_code").head(5)
                        leaders = []
                        for _, m in members.iterrows():
                            code = m["_code"]
                            stock_name = str(m[ncol]) if ncol and pd.notna(m[ncol]) else code
                            leaders.append({"code": code, "name": stock_name, "selection_basis": basis})
                        if leaders: boards[f"概念板块:{concept_name}"] = leaders
                    except Exception as exc:
                        print(f"[概念成分股失败] {concept_name}: {type(exc).__name__}: {exc}")
                    time.sleep(0.35)
        except Exception as exc:
            print(f"[概念列表失败] {type(exc).__name__}: {exc}")
    unique = {}
    for leaders in boards.values():
        for item in leaders: unique[item["code"]] = item["name"]
    now = datetime.now(timezone.utc)
    for i, (code, name) in enumerate(unique.items(), 1):
        old = stocks.get(code, {})
        updated = old.get("updated_at")
        fresh = False
        if updated:
            try: fresh = now - datetime.fromisoformat(updated) < timedelta(days=7)
            except Exception: pass
        if fresh and old.get("points") is not None: continue
        try:
            stocks[code] = {**fetch_stock(code, name), "updated_at": now.isoformat()}
            print(f"[财务数据] {i}/{len(unique)} {code} {name}: {len(stocks[code]['points'])}期")
        except Exception as exc:
            print(f"[财务数据失败] {code}: {type(exc).__name__}: {exc}")
        time.sleep(0.8)

    result = {"meta": {
        "generated_at": now.isoformat(), "boards": len(boards), "stocks": len(unique),
        "selection": "申万行业按申万官方最新权重前5名；概念板块按当前成分股总市值前5名，市值字段缺失时按数据源排名/返回顺序。概念成分股为当前快照，不代表历史时点成分。",
        "source": "申万宏源研究行业成分股、东方财富概念成分股；东方财富财务指标及资产负债表（AKShare）",
        "note": "季度指标只取真实披露字段；缺失值留空。应收账款为报告期末余额，扣非净利润和毛利率优先取单季度指标。"
    }, "boards": {}}
    for key, leaders in boards.items():
        result["boards"][key] = {"leaders": leaders, "stocks": {x["code"]: stocks.get(x["code"], {}) for x in leaders}}
    CACHE.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")
    TARGET.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    print(json.dumps(result["meta"], ensure_ascii=False))

if __name__ == "__main__":
    main()
