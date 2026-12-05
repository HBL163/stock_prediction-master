#!/usr/bin/env python3
"""Build a source-labelled catalogue of A-share industry, concept and index boards."""
from __future__ import annotations
import json, warnings
from pathlib import Path
import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "valuation" / "board_universe.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

def txt(v):
    if pd.isna(v): return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s

def col(df, aliases):
    for a in aliases:
        for c in df.columns:
            if str(c).strip().lower() == a.lower(): return c
    for a in aliases:
        for c in df.columns:
            if a in str(c): return c
    return None

def add(out, df, category, source, names, codes=(), extra=None):
    if df is None or df.empty: return 0
    nc, cc = col(df, names), col(df, codes) if codes else None
    if nc is None:
        print(f"[目录跳过] {category}/{source}: 名称字段未识别 {list(df.columns)}")
        return 0
    n = 0
    for _, row in df.iterrows():
        name = txt(row[nc])
        if not name: continue
        item = {"category":category,"name":name,"code":txt(row[cc]) if cc else "","source":source}
        for k, aliases in (extra or {}).items():
            c = col(df, aliases)
            if c is not None: item[k] = txt(row[c])
        out.append(item); n += 1
    return n

def call(label, fn):
    try:
        df = fn()
        print(f"[目录成功] {label}: {0 if df is None else len(df)}")
        return df
    except Exception as e:
        print(f"[目录失败] {label}: {type(e).__name__}: {e}")
        return None

def main():
    items = []
    industry_sources = [
        ("stock_board_industry_summary_ths","同花顺行业",["行业名称","板块名称","名称"],["行业代码","板块代码","代码"]),
        ("stock_board_industry_name_ths","同花顺行业",["行业名称","板块名称","名称"],["行业代码","板块代码","代码"]),
        ("stock_board_industry_name_em","东方财富行业",["板块名称","行业名称","名称"],["板块代码","代码"]),
        ("index_first_info_sw","申万一级行业",["行业名称","指数名称"],["行业代码","指数代码"]),
        ("index_second_info_sw","申万二级行业",["行业名称","指数名称"],["行业代码","指数代码"]),
        ("index_third_info_sw","申万三级行业",["行业名称","指数名称"],["行业代码","指数代码"]),
    ]
    for fn_name, source, names, codes in industry_sources:
        fn = getattr(ak, fn_name, None)
        if fn: add(items, call(fn_name, fn), "行业板块", source, names, codes)
    for fn_name, source in [("stock_board_concept_name_ths","同花顺概念"),("stock_board_concept_name_em","东方财富概念")]:
        fn = getattr(ak, fn_name, None)
        if fn: add(items, call(fn_name, fn), "概念板块", source,
                    ["概念名称","板块名称","名称"], ["板块代码","概念代码","代码"])
    fn = getattr(ak, "index_stock_info", None)
    if fn:
        add(items, call("index_stock_info", fn), "指数板块", "AKShare指数列表",
            ["display_name","指数名称","名称"], ["index_code","指数代码","代码"],
            {"publish_date":["publish_date","发布日期"]})
    fn = getattr(ak, "index_all_csindex", None)
    if fn:
        add(items, call("index_all_csindex", fn), "指数板块", "中证指数公司",
            ["指数简称","指数名称","指数全称"], ["指数代码","代码"],
            {"publish_date":["发布时间","发布日期"],"series":["指数系列"],"index_type":["指数类别"],"constituent_count":["样本数量"]})
    unique = {}
    for x in items:
        unique[(x["category"],x["source"],x["code"] or x["name"])] = x
    boards = sorted(unique.values(), key=lambda x:(x["category"],x["source"],x["name"]))
    counts = {}
    for x in boards:
        k=x["category"]+"/"+x["source"]; counts[k]=counts.get(k,0)+1
    result={"meta":{"generated_at":pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
                    "total":len(boards),"counts_by_source":counts,
                    "categories":["行业板块","概念板块","指数板块"],
                    "note":"各数据源分类独立保留，同名不跨源合并。目录存在不代表已有完整历史行情或估值数据。"},
            "boards":boards}
    OUT.write_text(json.dumps(result,ensure_ascii=False),"utf-8")
    print(json.dumps(result["meta"],ensure_ascii=False))

if __name__=="__main__": main()
