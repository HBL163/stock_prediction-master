#!/usr/bin/env python3
"""Incrementally collect recent daily histories for listed A-share indices."""
from __future__ import annotations
import json, random, time
from datetime import date, timedelta
from pathlib import Path
import akshare as ak
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
CATALOG=ROOT/"site"/"valuation"/"board_universe.json"
CACHE=ROOT/"data"/"index_daily_history.json"
OUT=ROOT/"site"/"valuation"/"index_history.json"
CACHE.parent.mkdir(parents=True,exist_ok=True); OUT.parent.mkdir(parents=True,exist_ok=True)

def load(path,default):
    try:return json.loads(path.read_text("utf-8"))
    except Exception:return default

def main():
    catalog=load(CATALOG,{"boards":[]})
    state=load(CACHE,{"boards":{},"meta":{"cursor":0}})
    candidates=[]
    for b in catalog.get("boards",[]):
        if b.get("category")!="指数板块":continue
        code="".join(ch for ch in str(b.get("code","")) if ch.isdigit())
        if len(code)!=6:continue
        key=f'{b.get("source","")}|{code}|{b.get("name","")}'
        if key not in {x[0] for x in candidates}:candidates.append((key,b,code))
    # Process a bounded slice per scheduled run; cursor rotates through the full index universe.
    if candidates:
        cursor=int(state.get("meta",{}).get("cursor",0))%len(candidates)
        batch=candidates[cursor:cursor+35]
        if len(batch)<35:batch+=candidates[:35-len(batch)]
    else:batch=[]
    end=date.today(); start=end-timedelta(days=45)
    start_s=start.strftime("%Y%m%d"); end_s=end.strftime("%Y%m%d")
    hist_fn=getattr(ak,"index_zh_a_hist",None)
    em_fn=getattr(ak,"stock_zh_index_daily_em",None)
    boards=state.setdefault("boards",{}); failures=[]
    if hist_fn is None and em_fn is None:
        state["meta"]={"generated_at":pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
                       "universe":len(candidates),"processed_this_run":0,
                       "cursor":int(state.get("meta",{}).get("cursor",0)),
                       "collected":sum(1 for x in boards.values() if x.get("status")=="ok"),
                       "failures":["当前AKShare未提供可用的指数历史行情接口"],
                       "note":"目录保留；指数历史行情接口不可用，本轮跳过采集。"}
        CACHE.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
        OUT.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
        print(json.dumps(state["meta"],ensure_ascii=False))
        return
    for i,(key,b,code) in enumerate(batch,1):
        try:
            if hist_fn is not None:
                df=hist_fn(symbol=code,period="daily",start_date=start_s,end_date=end_s)
            else:
                prefix="sh" if code.startswith(("5","6","9")) else ("bj" if code.startswith(("4","8")) else "sz")
                df=em_fn(symbol=prefix+code)
            if df is None or df.empty:raise RuntimeError("日线返回空")
            dc=next((x for x in ["日期","date"] if x in df.columns),None)
            cc=next((x for x in ["收盘","close","收盘价"] if x in df.columns),None)
            if dc and em_fn is not None and hist_fn is None:
                dates=pd.to_datetime(df[dc],errors="coerce")
                df=df.loc[(dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end))].copy()
            if not dc or not cc:raise RuntimeError(f"字段不完整: {list(df.columns)}")
            pts=[]
            for _,r in df.iterrows():
                dt=pd.to_datetime(r[dc],errors="coerce"); val=pd.to_numeric(r[cc],errors="coerce")
                if pd.isna(dt) or pd.isna(val):continue
                pts.append({"date":dt.strftime("%Y-%m-%d"),"name":b.get("name"),"index_code":code,
                            "index_close":round(float(val),4),"pe_ttm":None,"pb":None,
                            "level":"指数板块","frequency":"daily","source":b.get("source")})
            if not pts:raise RuntimeError("没有有效日线点")
            boards[key]={"name":b.get("name"),"code":code,"source":b.get("source"),"points":pts,
                         "updated_at":date.today().isoformat(),"status":"ok"}
            print(f"[指数日线] {i}/{len(batch)} {b.get('name')} {len(pts)}点")
        except Exception as e:
            failures.append(f'{b.get("name")}({code}): {type(e).__name__}: {e}')
            boards.setdefault(key,{"name":b.get("name"),"code":code,"source":b.get("source"),"points":[]})["status"]="failed"
            print(f"[指数日线失败] {failures[-1]}")
        CACHE.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
        time.sleep(1.0+random.uniform(0.2,0.6))
    next_cursor=(int(state.get("meta",{}).get("cursor",0))+len(batch))%max(1,len(candidates))
    state["meta"]={"generated_at":pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
                   "universe":len(candidates),"processed_this_run":len(batch),
                   "cursor":next_cursor,"collected":sum(1 for x in boards.values() if x.get("status")=="ok"),
                   "failures":failures,"window_start":start.isoformat(),"window_end":end.isoformat(),
                   "note":"仅记录源接口实际返回的指数日收盘点位；未提供PE/PB时保持空值。每次工作流轮转采集一批指数。"}
    CACHE.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
    OUT.write_text(json.dumps(state,ensure_ascii=False),"utf-8")
    print(json.dumps(state["meta"],ensure_ascii=False))

if __name__=="__main__":main()
