#!/usr/bin/env python3
"""Incrementally collect recent daily index curves for THS industry and concept boards."""
from __future__ import annotations
import json, random, time
from datetime import date, timedelta
from pathlib import Path
import akshare as ak
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
CATALOG=ROOT/"site"/"valuation"/"board_universe.json"
CACHE=ROOT/"data"/"ths_board_history.json"
OUT=ROOT/"site"/"valuation"/"ths_board_history.json"
CACHE.parent.mkdir(parents=True,exist_ok=True);OUT.parent.mkdir(parents=True,exist_ok=True)

def load(p,d):
    try:return json.loads(p.read_text("utf-8"))
    except Exception:return d

def main():
    cat=load(CATALOG,{"boards":[]}); state=load(CACHE,{"boards":{},"meta":{"cursor":0}})
    all_boards=[b for b in cat.get("boards",[]) if b.get("source") in ("同花顺行业","同花顺概念")]
    # De-duplicate provider rows, preserving the exact THS taxonomy.
    unique={}
    for b in all_boards:
        k=(b.get("category"),b.get("source"),b.get("code") or b.get("name"))
        unique[k]=b
    candidates=list(unique.items())
    if candidates:
        cursor=int(state.get("meta",{}).get("cursor",0))%len(candidates)
        batch=candidates[cursor:cursor+35]
        if len(batch)<35:batch+=candidates[:35-len(batch)]
    else:batch=[]
    end=date.today();start=end-timedelta(days=45)
    start_s=start.strftime("%Y%m%d");end_s=end.strftime("%Y%m%d")
    boards=state.setdefault("boards",{});failures=[]
    for i,(key,b) in enumerate(batch,1):
        category,source,_=key
        fn_name="stock_board_industry_index_ths" if category=="行业板块" else "stock_board_concept_index_ths"
        fn=getattr(ak,fn_name,None)
        if fn is None:
            failures.append(f"{fn_name}: 当前AKShare无此接口");continue
        try:
            df=fn(symbol=b.get("name"),start_date=start_s,end_date=end_s)
            if df is None or df.empty:raise RuntimeError("日线返回空")
            dc=next((x for x in ["日期","date","交易日期"] if x in df.columns),None)
            cc=next((x for x in ["收盘","收盘价","close","收盘指数"] if x in df.columns),None)
            if not dc or not cc:raise RuntimeError(f"字段未识别: {list(df.columns)}")
            pts=[]
            for _,r in df.iterrows():
                dt=pd.to_datetime(r[dc],errors="coerce");v=pd.to_numeric(r[cc],errors="coerce")
                if pd.isna(dt) or pd.isna(v):continue
                pts.append({"date":dt.strftime("%Y-%m-%d"),"name":b.get("name"),"index_code":b.get("code",""),
                            "index_close":round(float(v),4),"pe_ttm":None,"pb":None,
                            "level":category,"frequency":"daily","source":source})
            if not pts:raise RuntimeError("无有效日线点")
            board_key="|".join([category,source,str(b.get("code") or ""),b.get("name","")])
            boards[board_key]={"category":category,"name":b.get("name"),"code":b.get("code",""),
                               "source":source,"points":pts,"status":"ok","updated_at":date.today().isoformat()}
            print(f"[同花顺板块日线] {i}/{len(batch)} {b.get('name')} {len(pts)}点")
        except Exception as e:
            failures.append(f'{b.get("name")}: {type(e).__name__}: {e}')
            print(f"[同花顺板块日线失败] {failures[-1]}")
        CACHE.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
        time.sleep(1.0+random.uniform(0.2,0.6))
    state["meta"]={"generated_at":pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
                   "universe":len(candidates),"processed_this_run":len(batch),
                   "cursor":(int(state.get("meta",{}).get("cursor",0))+len(batch))%max(1,len(candidates)),
                   "collected":sum(1 for x in boards.values() if x.get("status")=="ok"),
                   "window_start":start.isoformat(),"window_end":end.isoformat(),
                   "failures":failures,
                   "note":"同花顺行业/概念最近45天日频指数点位；无统一可核验PE/PB日序列时留空，按批次轮转采集。"}
    CACHE.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
    OUT.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
    print(json.dumps(state["meta"],ensure_ascii=False))

if __name__=="__main__":main()
