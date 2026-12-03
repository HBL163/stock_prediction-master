#!/usr/bin/env python3
"""Build monthly 20-year SW sector valuation history; no constituent-stock data."""
from __future__ import annotations
import json, random, sys, time
from datetime import date
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "sw_monthly_history.json"
OUT = ROOT / "site" / "valuation"
CACHE.parent.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
START_YEAR = date.today().year - 20

def load_history():
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text("utf-8"))
        except Exception:
            pass
    return {"meta": {}, "boards": {}}

def month_dates(history):
    # 申万接口偶发超时：有限重试，失败时优先使用已缓存月份，避免整条工作流中断。
    last = None
    for attempt in range(4):
        try:
            df = ak.index_analysis_week_month_sw(symbol="month")
            if df is None or df.empty or "date" not in df.columns:
                raise RuntimeError("申万月报日期列表为空")
            dates = pd.to_datetime(df["date"], errors="coerce").dropna()
            result = sorted({x.strftime("%Y%m%d") for x in dates if x.year >= START_YEAR})
            if result:
                return result
            raise RuntimeError("申万月报日期列表没有有效日期")
        except Exception as e:
            last = e
            if attempt < 3:
                delay = (8, 20, 40)[attempt] + random.uniform(0.5, 2)
                print(f"[申万日期列表重试] {e}; {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)
    cached = set()
    for months in history.get("meta", {}).get("completed_months", {}).values():
        cached.update(str(x) for x in months)
    for points in history.get("boards", {}).values():
        for point in points:
            raw = str(point.get("date", "")).replace("-", "")
            if len(raw) >= 8 and raw[:4].isdigit() and int(raw[:4]) >= START_YEAR:
                cached.add(raw[:8])
    if cached:
        print(f"[申万日期列表不可用] {last}; 使用缓存月份 {len(cached)} 个，本次跳过新增月份", file=sys.stderr)
        return sorted(cached)
    raise RuntimeError(f"申万日期列表连续失败且无可用缓存：{last}")

def fetch_month(level, yyyymmdd):
    last = None
    for attempt in range(4):
        try:
            df = ak.index_analysis_monthly_sw(symbol=level, date=yyyymmdd)
            if df is None:
                return []
            out = []
            for _, r in df.iterrows():
                name = str(r.get("指数名称", "")).strip()
                if not name or name == "nan":
                    continue
                def val(key):
                    x = pd.to_numeric(pd.Series([r.get(key)]), errors="coerce").iloc[0]
                    return None if pd.isna(x) else round(float(x), 4)
                out.append({
                    "date": str(r.get("发布日期", yyyymmdd))[:10],
                    "name": name,
                    "index_code": str(r.get("指数代码", "")),
                    "pe_ttm": val("市盈率"),
                    "pb": val("市净率"),
                    "index_close": val("收盘指数"),
                    "level": level,
                })
            return out
        except Exception as e:
            last = e
            if attempt < 3:
                delay = (5, 15, 30)[attempt] + random.uniform(0.5, 2)
                print(f"[申万月报重试] {level} {yyyymmdd}: {e}; {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)
    print(f"[申万月报失败] {level} {yyyymmdd}: {last}", file=sys.stderr)
    return None

def fetch_concepts(history):
    """Fetch monthly history for all current Eastmoney concept boards."""
    names = ak.stock_board_concept_name_em()
    if names is None or names.empty:
        raise RuntimeError("东方财富概念板块列表为空")
    name_col = next((x for x in ["板块名称", "概念名称", "名称"] if x in names.columns), None)
    code_col = next((x for x in ["板块代码", "代码"] if x in names.columns), None)
    if name_col is None:
        raise RuntimeError(f"无法识别概念名称字段：{list(names.columns)}")
    records = names[[name_col] + ([code_col] if code_col else [])].dropna(subset=[name_col])
    boards = history.setdefault("boards", {})
    failures = []
    today = date.today().strftime("%Y%m%d")
    fetched_today = history.setdefault("meta", {}).setdefault("concept_updated", {})
    for idx, row in records.iterrows():
        name = str(row[name_col]).strip()
        if not name or name == "nan": continue
        key = f"概念板块:{name}"
        if fetched_today.get(name) == date.today().isoformat(): continue
        last_error = None
        for attempt in range(3):
            try:
                df = ak.stock_board_concept_hist_em(symbol=name, period="monthly", start_date="20000101", end_date=today, adjust="")
                if df is None or df.empty: raise RuntimeError("概念历史行情为空")
                dc = next((x for x in ["日期", "date", "交易日期"] if x in df.columns), None)
                vc = next((x for x in ["收盘", "收盘价", "close"] if x in df.columns), None)
                if dc is None or vc is None: raise RuntimeError(f"概念行情字段不完整：{list(df.columns)}")
                points = []
                for _, item in df.iterrows():
                    dt = pd.to_datetime(item[dc], errors="coerce")
                    close = pd.to_numeric(item[vc], errors="coerce")
                    if pd.isna(dt) or pd.isna(close): continue
                    points.append({"date": dt.strftime("%Y-%m-%d"), "name": name, "index_code": str(row[code_col]) if code_col else "", "pe_ttm": None, "pb": None, "index_close": round(float(close), 4), "level": "概念板块", "source": "东方财富概念板块月K历史行情"})
                if not points: raise RuntimeError("概念历史行情没有有效月线")
                boards[key] = sorted(points, key=lambda x: x["date"])
                fetched_today[name] = date.today().isoformat()
                print(f"[概念月线] {name}: {len(points)}期")
                break
            except Exception as exc:
                last_error = exc
                if attempt < 2: time.sleep((3, 8)[attempt] + random.uniform(0.2, 1.2))
        else:
            failures.append(f"{name}: {type(last_error).__name__}: {last_error}")
            print(f"[概念月线失败] {failures[-1]}", file=sys.stderr)
        if (idx + 1) % 10 == 0: CACHE.write_text(json.dumps(history, ensure_ascii=False), "utf-8")
        time.sleep(0.45 + random.uniform(0.1, 0.35))
    return len(records), failures
def main():
    history = load_history()
    dates = month_dates(history)
    # Batch monthly reports return all sector rows in one call per classification/month.
    # Persist after each month so an interrupted first backfill can resume safely.
    failures = []
    for level in ("一级行业", "二级行业"):
        level_cache = history.setdefault("meta", {}).setdefault("completed_months", {}).setdefault(level, [])
        todo = [d for d in dates if d not in level_cache]
        print(f"{level}: 历史月份 {len(dates)}，待补 {len(todo)}")
        for idx, d in enumerate(todo, 1):
            records = fetch_month(level, d)
            if records is None:
                failures.append(f"{level}/{d}")
            else:
                for rec in records:
                    key = f'{level}:{rec["name"]}'
                    points = history.setdefault("boards", {}).setdefault(key, [])
                    # One row per board/month; update if source corrects a published report.
                    points[:] = [p for p in points if p.get("date") != rec["date"]]
                    points.append(rec)
                    points.sort(key=lambda p: p.get("date", ""))
                level_cache.append(d)
            if idx % 6 == 0 or idx == len(todo):
                CACHE.write_text(json.dumps(history, ensure_ascii=False), "utf-8")
                print(f"{level}: {idx}/{len(todo)} 已处理")
            time.sleep(1.1 + random.uniform(0.2, 0.7))
    CACHE.write_text(json.dumps(history, ensure_ascii=False), "utf-8")
    concept_count, concept_failures = fetch_concepts(history)
    failures.extend([f"概念/{x}" for x in concept_failures])
    CACHE.write_text(json.dumps(history, ensure_ascii=False), "utf-8")
    # Expose compact monthly chart data as a Pages asset.
    years = [p.get("date", "")[:4] for points in history["boards"].values() for p in points if p.get("date")]
    history["meta"].update({
        "requested_start_year": START_YEAR,
        "actual_first_year": min(years) if years else None,
        "actual_last_date": max((p.get("date", "") for pts in history["boards"].values() for p in pts), default=None),
        "boards_count": len(history["boards"]),
        "concept_boards_seen": concept_count,
        "concept_boards_collected": sum(1 for k in history["boards"] if k.startswith("概念板块:")),
        "failures": failures,
        "note": "申万一级/二级行业月报原始估值；概念板块不具备统一、可核验的20年历史估值序列，不以其他指数或当前成分股回填。空值代表源数据未披露。",
    })
    (OUT / "monthly_history.json").write_text(json.dumps(history, ensure_ascii=False), "utf-8")
    print(json.dumps(history["meta"], ensure_ascii=False))

    # Add a self-contained sector history chart panel to the valuation page.
    html_path = OUT / "index.html"
    if not html_path.exists():
        raise RuntimeError("找不到主估值页面 index.html")
    html = html_path.read_text("utf-8")
    html = html.replace("</main>", """
<section id="monthly-history" style="margin-top:32px;padding:18px;background:#131e30;border:1px solid #26354b;border-radius:12px">
<h2 style="margin-top:0">申万行业与概念板块历史曲线</h2>
<p style="color:#9aabc1">选择申万一级、二级行业或全部东方财富概念板块，查看月度 PE-TTM、PB 或指数收盘点位。概念板块只展示真实可得的月度指数点位；没有统一可靠历史估值的 PE/PB 留空。</p>
<div style="display:flex;gap:10px;flex-wrap:wrap;margin:12px 0">
<select id="history-board" style="background:#0b1220;color:#e8eef7;padding:9px;border:1px solid #26354b;border-radius:7px;min-width:240px"></select>
<select id="history-metric" style="background:#0b1220;color:#e8eef7;padding:9px;border:1px solid #26354b;border-radius:7px">
<option value="pe_ttm">PE-TTM</option><option value="pb">PB</option><option value="index_close">指数收盘点位</option>
</select>
</div>
<div id="history-summary" style="color:#9aabc1;margin:8px 0"></div>
<div id="history-chart" style="width:100%;overflow-x:auto"></div>
<div style="color:#9aabc1;font-size:12px;margin-top:8px">每个点代表一个月度报告；数据来源：申万宏源研究月度指数分析；概念板块月线来自东方财富。概念 PE/PB 不作虚构补齐。</div>
<div style="margin-top:28px;padding-top:18px;border-top:1px solid #26354b">
<h2>行业龙头股财务曲线</h2>
<p style="color:#9aabc1">申万行业按官方权重选前5只；概念板块按当前成分股总市值选前5只（市值缺失时标注数据源排序）。选择股票及指标查看季度变化；应收账款为期末余额，扣非净利润和毛利率优先使用单季度财务指标。缺失值不补齐。</p>
<div style="display:flex;gap:10px;flex-wrap:wrap;margin:12px 0">
<select id="leader-stock" style="background:#0b1220;color:#e8eef7;padding:9px;border:1px solid #26354b;border-radius:7px;min-width:220px"></select>
<select id="leader-metric" style="background:#0b1220;color:#e8eef7;padding:9px;border:1px solid #26354b;border-radius:7px">
<option value="accounts_receivable">应收账款</option><option value="adjusted_net_profit">扣非归母净利润</option><option value="gross_margin">毛利率</option>
</select>
</div>
<div id="leader-summary" style="color:#9aabc1;margin:8px 0"></div>
<div id="leader-chart" style="width:100%;overflow-x:auto"></div>
<div style="color:#9aabc1;font-size:12px;margin-top:8px">数据来源：申万宏源研究指数成分股、东方财富财务指标及资产负债表（AKShare）。</div>
</div>
</section>
""", 1)
    js = r"""
<script>
(async function(){
 const board=document.getElementById('history-board'), metric=document.getElementById('history-metric');
 const host=document.getElementById('history-chart'), summary=document.getElementById('history-summary');
 const stockSelect=document.getElementById('leader-stock'), leaderMetric=document.getElementById('leader-metric');
 const leaderHost=document.getElementById('leader-chart'), leaderSummary=document.getElementById('leader-summary');
 let history={}, financial={boards:{}};
 function drawLine(target, rows, field, suffix, decimals){
  const pts=rows.map(p=>({date:p.date,value:Number(p[field])})).filter(p=>Number.isFinite(p.value));
  if(!pts.length){target.textContent='该指标暂无可用数据';return null}
  const vals=pts.map(p=>p.value), min=Math.min(...vals),max=Math.max(...vals);
  const w=Math.max(900,pts.length*7),h=280,L=72,R=18,T=18,B=42,iw=w-L-R,ih=h-T-B;
  const x=i=>L+(pts.length===1?iw/2:i*iw/(pts.length-1)), y=v=>T+(max===min?0.5:(max-v)/(max-min))*ih;
  const coords=pts.map((p,i)=>x(i).toFixed(1)+','+y(p.value).toFixed(1)).join(' ');
  const grid=Array.from({length:6},(_,i)=>{const v=min+(max-min)*i/5,yy=y(v);return '<line x1="'+L+'" y1="'+yy+'" x2="'+(w-R)+'" y2="'+yy+'" stroke="#26354b"/><text x="'+(L-8)+'" y="'+(yy+4)+'" fill="#9aabc1" text-anchor="end" font-size="11">'+v.toFixed(decimals)+suffix+'</text>'}).join('');
  const step=Math.max(1,Math.floor(pts.length/8));
  const labels=pts.filter((p,i)=>i%step===0||i===pts.length-1).map(p=>{const i=pts.indexOf(p);return '<text x="'+x(i)+'" y="'+(h-12)+'" fill="#9aabc1" text-anchor="middle" font-size="11">'+String(p.date).slice(0,7)+'</text>'}).join('');
  target.innerHTML='<svg viewBox="0 0 '+w+' '+h+'" width="100%" height="'+h+'" role="img">'+grid+'<polyline fill="none" stroke="#49c99a" stroke-width="2" points="'+coords+'"/>'+pts.map((p,i)=>'<circle cx="'+x(i)+'" cy="'+y(p.value)+'" r="2.5" fill="#49c99a"><title>'+p.date+' · '+p.value.toFixed(decimals)+suffix+'</title></circle>').join('')+labels+'</svg>';
  return {pts,min,max};
 }
 function drawHistory(){
  const rows=(history.boards||{})[board.value]||[];
  const metricId=metric.value;
  if(board.value.startsWith('概念板块:') && metricId!=='index_close'){
   host.textContent='概念板块没有统一、可核验的历史 PE-TTM / PB 序列；这里只展示真实可得的指数收盘点位，不用其他口径补齐。';
   summary.textContent='概念板块历史估值：暂无统一可靠数据';
   return;
  }
  const points=rows.filter(p=>p[metricId]!==null&&p[metricId]!==undefined);
  const result=drawLine(host,points,metricId,'',2);
  if(!result){summary.textContent='';return}
  const first=result.pts[0],last=result.pts[result.pts.length-1];
  summary.textContent='有效月份：'+result.pts.length+' · 起始：'+first.date+' · 最新：'+last.date+' · 最新值：'+last.value.toFixed(2)+' · 历史区间：'+result.min.toFixed(2)+' — '+result.max.toFixed(2);
 }
 function drawLeaders(){
  const entry=(financial.boards||{})[board.value];
  const leaders=entry&&entry.leaders||[];
  stockSelect.innerHTML='';
  leaders.forEach(x=>{const o=document.createElement('option');o.value=x.code;o.textContent=x.name+'（'+x.code+'）';stockSelect.appendChild(o)});
  if(!leaders.length){leaderHost.textContent='该行业暂无可核验的龙头股财务数据';leaderSummary.textContent='';return}
  const item=(entry.stocks||{})[stockSelect.value];
  if(!item||!item.points){leaderHost.textContent='该股票暂无可用财报历史';leaderSummary.textContent='';return}
  const key=leaderMetric.value, scale=key==='gross_margin'?1:1e8;
  const rows=item.points.filter(p=>p[key]!==null&&p[key]!==undefined).map(p=>({...p,chart_value:Number(p[key])/scale}));
  const suffix=key==='gross_margin'?'%':'亿元';
  const result=drawLine(leaderHost,rows,'chart_value',suffix,2);
  if(!result){leaderSummary.textContent='';return}
  const last=result.pts[result.pts.length-1];
  const label=key==='accounts_receivable'?'应收账款期末余额':key==='adjusted_net_profit'?'扣非归母净利润（单季度）':'毛利率（单季度）';
  const unit=key==='gross_margin'?'%':'亿元';
  leaderSummary.textContent='股票：'+item.name+'（'+item.code+'） · 指标：'+label+' · 有效季度：'+result.pts.length+' · 最新报告期：'+last.date+' · 最新值：'+last.value.toLocaleString('zh-CN',{maximumFractionDigits:2})+unit;
 }
 try{
  const [hr,fr]=await Promise.all([fetch('monthly_history.json'),fetch('leader_financial_history.json')]);
  if(!hr.ok)throw new Error('申万月度历史数据文件加载失败');
  history=await hr.json(); if(fr.ok)financial=await fr.json();
  const boards=history.boards||{},names=Object.keys(boards).sort((a,b)=>a.localeCompare(b,'zh-CN'));
  names.forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=k.replace(/^一级行业:/,'申万一级 · ').replace(/^二级行业:/,'申万二级 · ').replace(/^概念板块:/,'概念 · ');board.appendChild(o)});
  board.addEventListener('change',()=>{drawHistory();drawLeaders()});
  metric.addEventListener('change',drawHistory);
  stockSelect.addEventListener('change',drawLeaders);leaderMetric.addEventListener('change',drawLeaders);
  if(names.length){drawHistory();drawLeaders()}else host.textContent='暂无申万月度历史数据';
 }catch(e){host.textContent='历史数据加载失败：'+e.message}
})();
</script>
"""
    html = html.replace("</body>", js + "\n</body>")
    html_path.write_text(html, "utf-8")
if __name__ == "__main__":
    main()
