#!/usr/bin/env python3
"""A-share sector valuation monitor. Missing vendor fields stay null; never fabricate valuation history."""
from __future__ import annotations
import json, os, sys, time, warnings, random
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
        revenue_col = next((c for c in df.columns if "营业总收入同比增长" in str(c) or "营业收入同比增长" in str(c)), None)
        if code_col is None: return {}, date, "财报接口未返回股票代码字段"
        result = {}
        for _, r in df.iterrows():
            code = str(r[code_col]).zfill(6)
            result[code] = {
                "profit_yoy_pct": num(r[growth_col]) if growth_col else None,
                "revenue_yoy_pct": num(r[revenue_col]) if revenue_col else None,
            }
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
    for fn_name in ("index_first_info_sw", "index_second_info_sw"):
        fn = getattr(ak, fn_name, None)
        if fn is None:
            continue
        try:
            part = fn()
            if part is not None and not part.empty:
                part = part.copy()
                part["SW层级"] = "申万一级" if fn_name == "index_first_info_sw" else "申万二级"
                frames.append(part)
        except Exception as e:
            warnings.warn(f"{fn_name} fallback unavailable: {type(e).__name__}: {e}")
    SW_INDUSTRY = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return SW_INDUSTRY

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

def get_board_names(kind):
    global EASTMONEY_BLOCKED
    if not EASTMONEY_BLOCKED:
        try:
            fn = ak.stock_board_industry_name_em if kind == "industry" else ak.stock_board_concept_name_em
            df = eastmoney_call(fn)
            col = next((c for c in df.columns if "板块名称" in str(c) or "名称" == str(c)), None)
            if col is None:
                raise RuntimeError(f"{kind}板块名称字段缺失: {list(df.columns)}")
            return [str(x) for x in df[col].dropna().tolist()]
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if any(k in msg.lower() for k in ("rate", "429", "502", "connection reset", "remote end closed", "timed out")):
                EASTMONEY_BLOCKED = True
            if kind != "industry":
                raise RuntimeError(f"东方财富概念板块列表不可用，且暂无口径一致的概念估值备用源: {msg}") from e
            warnings.warn(f"东方财富行业列表不可用，切换申万行业估值: {msg}")
    if kind == "industry":
        sw = load_sw_industry()
        if not sw.empty and "行业名称" in sw.columns:
            return sw["行业名称"].dropna().astype(str).drop_duplicates().tolist()
    raise RuntimeError(f"{kind}板块主数据源不可用，备用数据源也未返回有效数据")

def get_constituents(kind, name):
    global EASTMONEY_BLOCKED
    if not EASTMONEY_BLOCKED:
        try:
            fn = ak.stock_board_industry_cons_em if kind == "industry" else ak.stock_board_concept_cons_em
            return eastmoney_call(fn, symbol=name)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if any(k in msg.lower() for k in ("rate", "429", "502", "connection reset", "remote end closed", "timed out")):
                EASTMONEY_BLOCKED = True
            if kind != "industry":
                raise
            warnings.warn(f"东方财富行业成分接口不可用，尝试申万行业估值: {name}: {msg}")
    if kind == "industry":
        fallback = sw_industry_row(name)
        if fallback is not None:
            return fallback
    raise RuntimeError(f"{name}: 无可用备用估值数据")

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
                def find_col(candidates):
                    return next((col for col in df.columns if any(key in str(col) for key in candidates)), None)
                name_col = find_col(["名称"])
                price_col = find_col(["最新价", "现价"])
                change_col = find_col(["涨跌幅"])
                amount_col = find_col(["成交额"])
                turnover_col = find_col(["换手率"])
                market_cap_col = find_col(["总市值"])
                volume_col = find_col(["成交量"])
                stock_details = []
                for _, r in df.iterrows():
                    code = str(r[code_col]).split(".")[0].zfill(6)
                    pe = num(r[pe_col]) if pe_col else None
                    pb = num(r[pb_col]) if pb_col else None
                    if pe is not None and pe > 0: pe_vals.append(pe)
                    if pb is not None and pb > 0: pb_vals.append(pb)
                    f = earnings.get(code, {})
                    if f.get("profit_yoy_pct") is not None: profit_vals.append(f["profit_yoy_pct"])
                    if f.get("revenue_yoy_pct") is not None: revenue_vals.append(f["revenue_yoy_pct"])
                    if not code.startswith("__SW_"):
                        stock_details.append({
                            "code": code,
                            "name": str(r[name_col]) if name_col and pd.notna(r[name_col]) else "",
                            "price": num(r[price_col]) if price_col else None,
                            "change_pct": num(r[change_col]) if change_col else None,
                            "amount": num(r[amount_col]) if amount_col else None,
                            "turnover_pct": num(r[turnover_col]) if turnover_col else None,
                            "market_cap": num(r[market_cap_col]) if market_cap_col else None,
                            "volume": num(r[volume_col]) if volume_col else None,
                            "pe": pe, "pb": pb,
                            "profit_yoy_pct": f.get("profit_yoy_pct"),
                            "revenue_yoy_pct": f.get("revenue_yoy_pct"),
                        })
                rows.append({
                    "date": now.strftime("%Y-%m-%d"), "type": kind, "category": label,
                    "name": name, "constituents": int(num(df.iloc[0].get("成份个数")) or len(df)),
                    "source": str(df.iloc[0].get("_source", "东方财富/AKShare")),
                    "valuation_method": str(df.iloc[0].get("_method", "成分股PE/PB中位数；不等同行业加权估值")),
                    "pe_dynamic_median": round(float(pd.Series(pe_vals).median()), 2) if pe_vals else None,
                    "pb_median": round(float(pd.Series(pb_vals).median()), 2) if pb_vals else None,
                    "profit_yoy_median_pct": round(float(pd.Series(profit_vals).median()), 2) if profit_vals else None,
                    "revenue_yoy_median_pct": round(float(pd.Series(revenue_vals).median()), 2) if revenue_vals else None,
                    "earnings_coverage": len(profit_vals), "pe_coverage": len(pe_vals), "pb_coverage": len(pb_vals),
                    "stocks": stock_details,
                })
            except Exception as e:
                errors.append(f"{label}/{name}: {type(e).__name__}: {e}")
            # eastmoney_call() 已统一限速；此处不再额外批量突发请求。
    return rows, errors, report_date, earnings_error

def percentile(value, samples):
    vals = [x for x in samples if isinstance(x, (int, float)) and x > 0]
    if value is None or len(vals) < 20: return None
    return round(100 * sum(x <= value for x in vals) / len(vals), 1)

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
        row["pe_percentile_5y"] = percentile(row["pe_dynamic_median"], [p.get("pe_dynamic_median") for p in points if p.get("date", "") >= f"{int(today[:4])-5}{today[4:]}"])
        row["pe_percentile_10y"] = percentile(row["pe_dynamic_median"], [p.get("pe_dynamic_median") for p in points])
        row["pb_percentile_5y"] = percentile(row["pb_median"], [p.get("pb_median") for p in points if p.get("date", "") >= f"{int(today[:4])-5}{today[4:]}"])
        row["pb_percentile_10y"] = percentile(row["pb_median"], [p.get("pb_median") for p in points])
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
        "history_note": "5年/10年分位仅在本工作流积累到足够历史观测后计算；首次运行不会伪造历史分位。当前本地采样不足20期时显示为空。",
        "earnings_error": earnings_error, "errors": errors[:80],
        "source": "多源：东方财富板块成分股（主源）；东方财富不可用时，行业板块降级为申万/乐咕乐股直接披露估值。概念板块暂无口径一致的备用估值源，失败时明确记为缺口。"
    }
    (OUT / "valuation.json").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), "utf-8")
    (OUT / "valuation.csv").write_text(pd.DataFrame([{k: v for k, v in row.items() if k != "stocks"} for row in rows]).to_csv(index=False), "utf-8-sig")
    build_html(meta, rows)
    print(json.dumps(meta, ensure_ascii=False))

def build_html(meta, rows):
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    esc = lambda s: str(s or "—").replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    body = "".join(
        "<tr><td>"+esc(r["category"])+"</td><td>"+esc(r["name"])+"</td><td>"+esc(r["source"])+"</td><td>"+esc(r["valuation_method"])+"</td><td>"+esc(r["pe_dynamic_median"])+"</td><td>"+esc(r["pe_percentile_5y"])+"</td><td>"+esc(r["pe_percentile_10y"])+"</td><td>"+esc(r["pb_median"])+"</td><td>"+esc(r["pb_percentile_5y"])+"</td><td>"+esc(r["profit_yoy_median_pct"])+"</td><td>"+esc(r["revenue_yoy_median_pct"])+"</td><td>"+esc(r["divergence"])+"</td><td><button onclick=\"showStocks("+str(i)+")\">查看成分股（"+str(len(r.get("stocks", [])))+"）</button></td></tr>"
        for i, r in enumerate(rows))
    html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A股全行业估值监控</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#131e30;--line:#26354b;--muted:#9aabc1;--txt:#e8eef7;--green:#49c99a;--red:#ff7777}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:28px 20px}h1{font-size:28px;margin:0}p,.muted{color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}.num{font-size:25px;font-weight:700}
.controls{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}input,select,button{background:var(--panel);color:var(--txt);border:1px solid var(--line);padding:10px;border-radius:8px;cursor:pointer}button:hover{border-color:var(--green)}.detail{display:none;margin:12px 0 22px;padding:14px;background:var(--panel);border:1px solid var(--line);border-radius:12px}.detail h2{font-size:18px}.detail table{min-width:1100px}
.wrap{overflow:auto;border:1px solid var(--line);border-radius:12px}table{border-collapse:collapse;width:100%;min-width:1200px;background:var(--panel)}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#1a2940}tr:hover{background:#1a2940}.warning{border-left:3px solid #e0a84f;padding:12px;background:#211e19;border-radius:6px;margin:14px 0}
</style></head><body><main><h1>A股全行业估值监控</h1><p>每日收盘后更新 · 行业板块 + 概念板块 · 估值与盈利背离筛查</p>
<div class="cards"><div class="card"><div class="muted">有效板块记录</div><div class="num">""" + str(len(rows)) + """</div></div><div class="card"><div class="muted">采集日期</div><div class="num">""" + esc(meta["data_date"]) + """</div></div><div class="card"><div class="muted">财报期</div><div class="num">""" + esc(meta["earnings_report_period"]) + """</div></div><div class="card"><div class="muted">采集异常</div><div class="num">""" + str(meta["errors_count"]) + """</div></div></div>
<div class="warning"><b>数据口径说明：</b>东方财富主源的PE/PB为成分股中位数，不等于严格的行业整体加权估值；东方财富行业接口故障时，行业数据降级为申万/乐咕乐股直接披露的行业TTM PE/PB，分类与估值口径不同，页面会标明来源和方法；不与东方财富成分股中位数混为一谈。5年/10年分位来自本工作流每日留存的真实估值快照，首次部署没有历史快照，样本不足时显示“—”，不会拿指数涨跌幅冒充估值历史。盈利同比为可匹配成分股财报数据的中位数。</div>
<div class="controls"><input id="q" placeholder="搜索行业/概念"><select id="type"><option value="">全部板块</option><option value="行业板块">行业板块</option><option value="概念板块">概念板块</option></select><select id="sort"><option value="pe_percentile_5y">按5年PE分位</option><option value="pb_percentile_5y">按5年PB分位</option><option value="pe_dynamic_median">按PE</option><option value="profit_yoy_median_pct">按盈利同比</option></select></div>
<div class="wrap"><table><thead><tr><th>分类</th><th>板块</th><th>数据来源</th><th>估值口径</th><th>动态PE/TTM PE</th><th>PE 5年分位</th><th>PE 10年分位</th><th>PB中位数</th><th>PB 5年分位</th><th>净利润同比中位数%</th><th>营收同比中位数%</th><th>估值/盈利信号</th><th>成分股明细</th></tr></thead><tbody id="rows">""" + body + """</tbody></table></div>
<p class="muted">数据生成时间：""" + esc(meta["generated_at"]) + """ · 数据来源：""" + esc(meta["source"]) + """</p><p><a href="valuation.csv">下载CSV</a> · <a href="valuation.json">查看JSON</a></p></main>
<script>const all=""" + data + """;const q=document.getElementById('q'),t=document.getElementById('type'),s=document.getElementById('sort'),tb=document.getElementById('rows');function esc(v){return String(v??'—').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}function render(){let a=all.map((x,i)=>({...x,_i:i})).filter(x=>(!q.value||(x.name||'').includes(q.value))&&(!t.value||x.category===t.value));a.sort((x,y)=>(x[s.value]??1e99)-(y[s.value]??1e99));tb.innerHTML=a.map(x=>'<tr><td>'+esc(x.category)+'</td><td>'+esc(x.name)+'</td><td>'+esc(x.source)+'</td><td>'+esc(x.valuation_method)+'</td><td>'+esc(x.pe_dynamic_median)+'</td><td>'+esc(x.pe_percentile_5y)+'</td><td>'+esc(x.pe_percentile_10y)+'</td><td>'+esc(x.pb_median)+'</td><td>'+esc(x.pb_percentile_5y)+'</td><td>'+esc(x.profit_yoy_median_pct)+'</td><td>'+esc(x.revenue_yoy_median_pct)+'</td><td>'+esc(x.divergence)+'</td><td><button onclick="showStocks('+x._i+')">查看成分股（'+((x.stocks||[]).length)+'）</button></td></tr>').join('')}function showStocks(i){const x=all[i],d=document.getElementById('stockDetail');const stocks=x.stocks||[];d.style.display='block';d.innerHTML='<h2>'+esc(x.name)+' — 成分股明细（'+stocks.length+'只）</h2><div class="wrap"><table><thead><tr><th>代码</th><th>名称</th><th>最新价</th><th>涨跌幅%</th><th>成交额</th><th>换手率%</th><th>总市值</th><th>PE</th><th>PB</th><th>净利润同比%</th><th>营收同比%</th></tr></thead><tbody>'+stocks.map(z=>'<tr><td>'+esc(z.code)+'</td><td>'+esc(z.name)+'</td><td>'+esc(z.price)+'</td><td>'+esc(z.change_pct)+'</td><td>'+esc(z.amount)+'</td><td>'+esc(z.turnover_pct)+'</td><td>'+esc(z.market_cap)+'</td><td>'+esc(z.pe)+'</td><td>'+esc(z.pb)+'</td><td>'+esc(z.profit_yoy_pct)+'</td><td>'+esc(z.revenue_yoy_pct)+'</td></tr>').join('')+'</tbody></table></div>';d.scrollIntoView({behavior:'smooth',block:'start'})}[q,t,s].forEach(x=>x.addEventListener('input',render));</script></body></html>"""
    (OUT / "index.html").write_text(html, "utf-8")

if __name__ == "__main__":
    main()
