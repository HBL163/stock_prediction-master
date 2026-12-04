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
            # 申万接口对部分早期月份会稳定抛出 KeyError('发布日期')，无需重复请求。
            if isinstance(e, KeyError) and "发布日期" in str(e):
                print(f"[申万月报跳过] {level} {yyyymmdd}: 源端缺少发布日期字段，保留为未完成月份", file=sys.stderr)
                return None
            if attempt < 3:
                delay = (5, 15, 30)[attempt] + random.uniform(0.5, 2)
                print(f"[申万月报重试] {level} {yyyymmdd}: {type(e).__name__}: {e}; {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)
    print(f"[申万月报失败] {level} {yyyymmdd}: {last}", file=sys.stderr)
    return None

def fetch_concepts(history):
    """Fetch monthly history for all current Eastmoney concept boards."""
    # 东方财富概念列表接口经常出现 502/限流。重试后优先用本地历史缓存续跑，
    # 不允许列表接口一次失败就让整段概念历史采集直接退出。
    names = None
    list_error = None
    for attempt in range(5):
        try:
            names = ak.stock_board_concept_name_em()
            if names is None or names.empty:
                raise RuntimeError("东方财富概念板块列表为空")
            break
        except Exception as exc:
            list_error = exc
            if attempt < 4:
                delay = (5, 15, 30, 60)[attempt] + random.uniform(0.5, 2)
                print(f"[概念列表重试 {attempt + 1}/5] {type(exc).__name__}: {exc}; {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)
    if names is None or names.empty:
        # 同花顺作为独立备用清单源；行情数据仍明确标注东方财富来源，不混淆口径。
        ths_fn = getattr(ak, "stock_board_concept_name_ths", None)
        if ths_fn is not None:
            try:
                ths_names = ths_fn()
                ths_col = next((x for x in ["概念名称", "板块名称", "名称"] if x in ths_names.columns), None) if ths_names is not None else None
                if ths_col:
                    values = ths_names[ths_col].dropna().astype(str).str.strip().drop_duplicates().tolist()
                    if values:
                        print(f"[概念列表备用] 使用同花顺清单 {len(values)} 个", file=sys.stderr)
                        names = pd.DataFrame({"板块名称": values})
            except Exception as exc:
                print(f"[概念列表备用失败] {type(exc).__name__}: {exc}", file=sys.stderr)
    if names is None or names.empty:
        cached_names = sorted({
            key.split(":", 1)[1] for key in history.get("boards", {})
            if key.startswith("概念板块:") and ":" in key
        })
        if cached_names:
            print(f"[概念列表降级] 使用缓存中的 {len(cached_names)} 个概念板块", file=sys.stderr)
            names = pd.DataFrame({"板块名称": cached_names})
        else:
            print(f"[概念列表不可用] 东方财富、同花顺及缓存均不可用，跳过概念更新：{list_error}", file=sys.stderr)
            return 0, [f"概念板块清单不可用：{list_error}"]
    name_col = next((x for x in ["板块名称", "概念名称", "名称"] if x in names.columns), None)
    code_col = next((x for x in ["板块代码", "代码"] if x in names.columns), None)
    if name_col is None:
        raise RuntimeError(f"无法识别概念名称字段：{list(names.columns)}")
    records = names[[name_col] + ([code_col] if code_col else [])].dropna(subset=[name_col])
    boards = history.setdefault("boards", {})
    failures = []
    today = date.today().strftime("%Y%m%d")
    fetched_today = history.setdefault("meta", {}).setdefault("concept_updated", {})
    history_source_blocked = False
    for idx, row in records.iterrows():
        if history_source_blocked:
            break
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
                # 合并增量，避免不完整响应覆盖已有历史。
                existing = {p.get("date"): p for p in boards.get(key, []) if p.get("date")}
                existing.update({p["date"]: p for p in points})
                boards[key] = sorted(existing.values(), key=lambda x: x.get("date", ""))
                fetched_today[name] = date.today().isoformat()
                print(f"[概念月线] {name}: {len(points)}期")
                break
            except Exception as exc:
                last_error = exc
                message = str(exc).lower()
                if any(token in message for token in ("502", "503", "504", "429", "timed out", "timeout", "connection reset")):
                    history_source_blocked = True
                    break
                if attempt < 2: time.sleep((3, 8)[attempt] + random.uniform(0.2, 1.2))
        else:
            failures.append(f"{name}: {type(last_error).__name__}: {last_error}")
            print(f"[概念月线失败] {failures[-1]}", file=sys.stderr)
        if history_source_blocked:
            failures.append(f"{name}: 东方财富历史行情接口触发熔断，停止本轮后续请求并保留缓存")
            print("[概念行情熔断] 检测到服务端错误/限流，停止继续请求，避免长时间重复失败。", file=sys.stderr)
            break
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

if __name__ == "__main__":
    main()
