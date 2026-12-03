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
    # Expose compact monthly chart data as a Pages asset.
    years = [p.get("date", "")[:4] for points in history["boards"].values() for p in points if p.get("date")]
    history["meta"].update({
        "requested_start_year": START_YEAR,
        "actual_first_year": min(years) if years else None,
        "actual_last_date": max((p.get("date", "") for pts in history["boards"].values() for p in pts), default=None),
        "boards_count": len(history["boards"]),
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
<h2 style="margin-top:0">行业20年历史估值（月度）</h2>
<p style="color:#9aabc1">申万一级/二级行业月报。选择板块查看 PE-TTM、PB 和指数收盘点位；下方单独筛选历史估值低于50分位的行业。概念板块没有可靠的统一20年估值历史，不做虚构补齐。</p>
<div style="display:flex;gap:10px;flex-wrap:wrap;margin:12px 0">
<select id="history-board" style="background:#0b1220;color:#e8eef7;padding:9px;border:1px solid #26354b;border-radius:7px;min-width:240px"></select>
<select id="history-metric" style="background:#0b1220;color:#e8eef7;padding:9px;border:1px solid #26354b;border-radius:7px">
<option value="pe_ttm">PE-TTM</option><option value="pb">PB</option><option value="index_close">指数收盘点位</option>
</select>
</div>
<div id="history-summary" style="color:#9aabc1;margin:8px 0"></div>
<div id="history-chart" style="width:100%;overflow-x:auto"></div>
<div style="color:#9aabc1;font-size:12px;margin-top:8px">每个点代表一个月度报告；横轴按月份排列。数据来源：申万宏源研究月度指数分析，实际可用起始年份以各板块数据为准。</div>
<div style="margin-top:28px;padding-top:18px;border-top:1px solid #26354b">
<h2>历史估值低于50分位的板块</h2>
<p style="color:#9aabc1">按各板块可获得的月度历史 PE-TTM / PB 分别计算当前值在历史分布中的百分位；只列出低于50分位的板块。历史样本不足36个月的不参与排名，实际历史长度会显示。</p>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px">
<div><h3>PE-TTM低于50分位</h3><div id="pe-cheap-list"></div></div>
<div><h3>PB低于50分位</h3><div id="pb-cheap-list"></div></div>
</div></div>
</section>
""", 1)
    js = r"""
<script>
(async function(){
 const board=document.getElementById('history-board'), metric=document.getElementById('history-metric');
 const host=document.getElementById('history-chart'), summary=document.getElementById('history-summary');
 try{
  const resp=await fetch('monthly_history.json'); if(!resp.ok) throw new Error('历史数据文件加载失败');
  const data=await resp.json(), boards=data.boards||{};
  const names=Object.keys(boards).sort((a,b)=>a.localeCompare(b,'zh-CN'));
  names.forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=k.replace(/^一级行业:/,'申万一级 · ').replace(/^二级行业:/,'申万二级 · ');board.appendChild(o)});
  function percentile(values,current){return values.filter(v=>v<=current).length/values.length*100}
  function renderCheap(metricId,targetId){
   const rows=[];
   Object.entries(boards).forEach(([name,raw])=>{
    const pts=raw.filter(p=>p[metricId]!==null&&p[metricId]!==undefined).map(p=>Number(p[metricId])).filter(v=>Number.isFinite(v)&&v>0);
    if(pts.length<36)return;
    const current=pts[pts.length-1],pct=percentile(pts,current);
    if(pct<50)rows.push({name,current,pct,n:pts.length,first:raw.find(p=>p[metricId]!==null&&p[metricId]!==undefined)?.date});
   });
   rows.sort((a,b)=>a.pct-b.pct);
   const el=document.getElementById(targetId);
   if(!rows.length){el.textContent='暂无满足条件且历史样本足够的板块';return}
   el.innerHTML='<div style="overflow:auto"><table style="width:100%;border-collapse:collapse"><thead><tr><th style="text-align:left;padding:7px">板块</th><th style="text-align:right;padding:7px">当前值</th><th style="text-align:right;padding:7px">历史分位</th><th style="text-align:right;padding:7px">有效月数</th></tr></thead><tbody>'+rows.map(r=>'<tr><td style="padding:7px;border-top:1px solid #26354b">'+r.name.replace(/^一级行业:/,'申万一级 · ').replace(/^二级行业:/,'申万二级 · ')+'</td><td style="text-align:right;padding:7px;border-top:1px solid #26354b">'+r.current.toFixed(2)+'</td><td style="text-align:right;padding:7px;border-top:1px solid #26354b">'+r.pct.toFixed(1)+'%</td><td style="text-align:right;padding:7px;border-top:1px solid #26354b">'+r.n+'</td></tr>').join('')+'</tbody></table></div>';
  }
  renderCheap('pe_ttm','pe-cheap-list');renderCheap('pb','pb-cheap-list');
  function draw(){
   const points=(boards[board.value]||[]).filter(p=>p[metric.value]!==null&&p[metric.value]!==undefined);
   if(!points.length){host.textContent='该板块该指标暂无可用月度数据';summary.textContent='';return}
   const vals=points.map(p=>Number(p[metric.value])).filter(Number.isFinite), min=Math.min(...vals),max=Math.max(...vals);
   const w=Math.max(900,points.length*5),h=280,L=58,R=18,T=18,B=42,iw=w-L-R,ih=h-T-B;
   const y=v=>T+(max===min?0.5:(max-v)/(max-min))*ih, x=i=>L+(points.length===1?iw/2:i*iw/(points.length-1));
   const coords=points.map((p,i)=>x(i).toFixed(1)+','+y(Number(p[metric.value])).toFixed(1)).join(' ');
   const ticks=5, grid=Array.from({length:ticks+1},(_,i)=>{const v=min+(max-min)*i/ticks, yy=y(v);return '<line x1="'+L+'" y1="'+yy+'" x2="'+(w-R)+'" y2="'+yy+'" stroke="#26354b"/><text x="'+(L-8)+'" y="'+(yy+4)+'" fill="#9aabc1" text-anchor="end" font-size="11">'+v.toFixed(2)+'</text>'}).join('');
   const step=Math.max(1,Math.floor(points.length/8)), labels=points.filter((p,i)=>i%step===0||i===points.length-1).map(p=>{const i=points.indexOf(p);return '<text x="'+x(i)+'" y="'+(h-12)+'" fill="#9aabc1" text-anchor="middle" font-size="11">'+String(p.date).slice(0,7)+'</text>'}).join('');
   host.innerHTML='<svg viewBox="0 0 '+w+' '+h+'" width="100%" height="'+h+'" role="img">'+grid+'<polyline fill="none" stroke="#49c99a" stroke-width="2" points="'+coords+'"/>'+points.map((p,i)=>'<circle cx="'+x(i)+'" cy="'+y(Number(p[metric.value]))+'" r="2" fill="#49c99a"><title>'+p.date+' · '+Number(p[metric.value]).toFixed(2)+'</title></circle>').join('')+labels+'</svg>';
   const latest=points[points.length-1], first=points[0];
   summary.textContent='有效月份：'+points.length+' · 起始：'+first.date+' · 最新：'+latest.date+' · 最新值：'+Number(latest[metric.value]).toFixed(2)+' · 历史区间：'+min.toFixed(2)+' — '+max.toFixed(2);
  }
  board.addEventListener('change',draw);metric.addEventListener('change',draw); if(names.length)draw();
  if(!names.length)host.textContent='暂无申万月度历史数据';
 }catch(e){host.textContent='历史数据加载失败：'+e.message}
})();
</script>
"""
    html = html.replace("</body>", js + "\n</body>")
    html_path.write_text(html, "utf-8")
if __name__ == "__main__":
    main()
