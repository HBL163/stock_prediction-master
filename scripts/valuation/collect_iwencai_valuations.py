#!/usr/bin/env python3
"""通过同花顺问财 OpenAPI 采集全部行业/概念板块的官方估值分位与历史每日 PE/PB 序列。

特点：
- 调用带每日预算（``IWENCAI_MAX_CALLS``），额度耗尽立即停止并保留缓存，不覆盖已有数据；
- 优先尝试“批量问板块”查询（一次拿多个板块的数据），批量不可用时自动退化为逐板块轮询；
- 官方分位缓存：``data/ths_iwencai_valuation_cache.json``
- 历史每日 PE/PB 序列：``site/valuation/board_valuation/<code>.json``（每点一行，便于增量提交）
- 历史序列同时用于按同花顺官方“严格小于”口径计算近 3/5/10 年分位（derived_valuation）。
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import iwencai_data as iw  # noqa: E402
import ths_data as ths  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
CATALOG = ROOT / "site" / "valuation" / "board_universe.json"
OUT_DIR = ROOT / "site" / "valuation" / "board_valuation"
CACHE_PATH = ROOT / "data" / "ths_iwencai_valuation_cache.json"
SITE_DIR = ROOT / "site" / "valuation"
MIN_PERCENTILE_OBSERVATIONS = 20
SERIES_BATCH_SIZE = max(1, int(os.environ.get("IWENCAI_SERIES_BATCH", "5")))
PER_BOARD_OFFICIAL = os.environ.get("IWENCAI_PER_BOARD_OFFICIAL", "0") == "1"


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:
        return default


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    tmp.replace(path)


def load_series(path: Path) -> dict[str, list[float | None]]:
    """读取单板块历史序列文件，返回 {date: [pe, pb]}。"""
    if not path.exists():
        return {}
    payload = load_json(path, {})
    out: dict[str, list[float | None]] = {}
    for item in payload.get("points") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            date = item[0]
            pe = item[1] if len(item) > 1 else None
            pb = item[2] if len(item) > 2 else None
        elif isinstance(item, dict):
            date, pe, pb = item.get("date"), item.get("pe_ttm"), item.get("pb")
        else:
            continue
        if not isinstance(date, str) or len(date) != 10:
            continue
        try:
            pe_f = float(pe) if pe is not None else None
        except Exception:
            pe_f = None
        try:
            pb_f = float(pb) if pb is not None else None
        except Exception:
            pb_f = None
        if pe_f is not None and not (pe_f > 0):
            pe_f = None
        if pb_f is not None and not (pb_f > 0):
            pb_f = None
        if pe_f is None and pb_f is None:
            continue
        out[date] = [round(pe_f, 4) if pe_f is not None else None, round(pb_f, 4) if pb_f is not None else None]
    return out


def dump_series_file(board: dict, points: dict[str, list[float | None]], now: datetime) -> None:
    ordered = sorted(points.items())
    meta = {
        "code": board["code"],
        "name": board["name"],
        "category": board["category"],
        "source": "同花顺问财 OpenAPI（hithink-sector-selector）",
        "updated_at": now.isoformat(),
        "start_date": ordered[0][0] if ordered else None,
        "end_date": ordered[-1][0] if ordered else None,
        "points_count": len(ordered),
        "note": "同花顺问财板块指数近10年每日 PE(TTM) 与 PB 序列；每点为 [日期, PE(TTM), PB]。",
    }
    lines = ["{"]
    for key in (
        "code", "name", "category", "source", "updated_at", "start_date", "end_date",
        "points_count", "note",
    ):
        lines.append(f'"{key}": {json.dumps(meta[key], ensure_ascii=False)},')
    lines.append('"points": [')
    for idx, (date, values) in enumerate(ordered):
        comma = "," if idx < len(ordered) - 1 else ""
        lines.append(f'["{date}", {json.dumps(values[0])}, {json.dumps(values[1])}]{comma}')
    lines.append("]")
    lines.append("}")
    path = OUT_DIR / f'{board["code"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text("\n".join(lines) + "\n", "utf-8")
    tmp.replace(path)


def _pct_value(value: Any) -> float | None:
    try:
        v = float(value)
    except Exception:
        return None
    if v != v:
        return None
    # 问财分位返回 0~1 小数；若已给百分数（>1）则直接保留
    if 0 <= v <= 1.0000001:
        v *= 100
    return round(v, 2)


def _num_value(value: Any) -> float | None:
    try:
        v = float(str(value).replace(",", ""))
        return round(v, 4) if v == v else None
    except Exception:
        return None


def _extract_date(row: dict[str, Any]) -> str | None:
    for key in row:
        date = iw.parse_key_date(key)
        if date:
            return date
    for key in ("交易日期", "日期", "最新日期"):
        value = str(row.get(key) or "")
        m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", value)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def _row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    """从问财返回行提取 PE/PB、分位与日期。"""
    out: dict[str, Any] = {
        "date": _extract_date(row),
        "pe_ttm": None,
        "pb": None,
        "pe_pct": None,
        "pb_pct": None,
    }
    for key, value in row.items():
        k = str(key)
        if "分位" in k and not k.startswith("交易日期"):
            if "市盈率" in k or "pe" in k.lower():
                out["pe_pct"] = _pct_value(value)
            elif "市净率" in k or "pb" in k.lower():
                out["pb_pct"] = _pct_value(value)
            continue
        if "市盈率" in k or "pe,ttm" in k.lower() or "pe_ttm" in k.lower():
            if "分位" not in k and "排名" not in k:
                val = _num_value(value)
                if val is not None and val > 0 and out["pe_ttm"] is None:
                    out["pe_ttm"] = val
        elif "市净率" in k and "分位" not in k:
            val = _num_value(value)
            if val is not None and val > 0 and out["pb"] is None:
                out["pb"] = val
    return out


def _match_board(row: dict[str, Any], by_code: dict[str, dict], by_name: dict[str, dict]) -> dict | None:
    code = iw.board_code_from_row(row)
    if code and code in by_code:
        return by_code[code]
    name = iw.board_name_from_row(row)
    if name:
        cleaned = str(name).strip()
        if cleaned in by_name:
            return by_name[cleaned]
        # 容忍“证券行业”“证券板块”等后缀
        for suffix in ("行业", "板块", "概念", "指数"):
            if cleaned.endswith(suffix) and cleaned[: -len(suffix)] in by_name:
                return by_name[cleaned[: -len(suffix)]]
    return None


def _store_official(
    cache: dict,
    board: dict,
    metrics: dict[str, Any],
    window_key: str | None,
    now: datetime,
    source: str,
) -> bool:
    """把一次查询结果写入官方分位缓存；window_key 为 None 表示默认窗口。"""
    entry = cache.setdefault("boards", {}).setdefault(board["code"], {})
    entry.update({"code": board["code"], "name": board["name"], "category": board["category"]})
    off = entry.setdefault("official_valuation", {})
    off.setdefault("source", source)
    off.setdefault("index_code", f'{board["code"]}.TI')
    off.setdefault("index_name", board["name"])
    changed = False
    if metrics.get("date") and off.get("date") != metrics["date"]:
        off["date"] = metrics["date"]
        changed = True
    for metric_key, pct_key, val_key in (
        ("pe", "pe_pct", "pe_ttm"),
        ("pb", "pb_pct", "pb"),
    ):
        pct = metrics.get(pct_key)
        if pct is not None:
            field = f"{metric_key}_percentile_{window_key}_pct" if window_key else f"{metric_key}_percentile_default_pct"
            if off.get(field) != pct:
                off[field] = pct
                changed = True
        val = metrics.get(val_key)
        if val is not None and off.get(val_key) is None:
            off[val_key] = val
            changed = True
    if changed:
        off["updated_at"] = now.isoformat()
        entry["official_updated_at"] = now.isoformat()
    # 清理无有效数据的空壳
    has_any = any(
        off.get(k) is not None
        for k in (
            "pe_percentile_default_pct", "pb_percentile_default_pct",
            "pe_percentile_3y_pct", "pe_percentile_5y_pct", "pe_percentile_10y_pct",
            "pb_percentile_3y_pct", "pb_percentile_5y_pct", "pb_percentile_10y_pct",
        )
    )
    if not has_any:
        entry.pop("official_valuation", None)
        entry.pop("official_updated_at", None)
        return False
    return changed


def _query_batch_percentiles(client: iw.IwencaiClient, catalog: list[dict], cache: dict, now: datetime) -> int:
    """尝试用批量问句一次获取多个板块的官方分位。返回成功写入的板块数。"""
    by_code = {b["code"]: b for b in catalog}
    by_name = {b["name"]: b for b in catalog}
    updated_boards: set[str] = set()
    labels = {"行业板块": "行业板块", "概念板块": "概念板块"}
    windows = [("default", ""), ("3y", "近3年"), ("5y", "近5年"), ("10y", "近10年")]
    source = "同花顺问财 OpenAPI（hithink-sector-selector）"
    for category, label in labels.items():
        # 先用默认查询探测批量问法是否返回板块（而不是个股）
        matched = []
        for probe_query in (
            f"{label} 市盈率分位点 市净率分位点",
            f"全部{label} 市盈率分位点 市净率分位点",
        ):
            try:
                probe = client.query2data(probe_query, skill_id=iw.SECTOR_SKILL, limit=500)
            except iw.IwencaiError as exc:
                print(f"[问财官方分位] 批量探测失败（{category}）: {exc}", flush=True)
                break
            rows = probe.get("datas") if isinstance(probe, dict) else None
            matched = []
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                board = _match_board(row, by_code, by_name)
                if board and board["category"] == category:
                    matched.append((board, row))
            if len(matched) >= 5:
                break
        if len(matched) < 5:
            print(
                f"[问财官方分位] 批量问法未返回足量板块（{category}: {len(matched)} 个），跳过批量分位",
                flush=True,
            )
            continue
        print(f"[问财官方分位] 批量查询命中 {category} {len(matched)} 个板块", flush=True)
        for board, row in matched:
            metrics = _row_metrics(row)
            if _store_official(cache, board, metrics, None, now, source):
                updated_boards.add(board["code"])
        # 各窗口分别查询（如问财不支持窗口批量，则仅保留默认分位）
        for window_key, window_cn in windows[1:]:
            if not client.available:
                break
            query = f"{label} {window_cn}市盈率分位点 {window_cn}市净率分位点"
            try:
                data = client.query2data(query, skill_id=iw.SECTOR_SKILL, limit=500)
            except iw.IwencaiError as exc:
                print(f"[问财官方分位] 窗口批量查询失败 {query}: {exc}", flush=True)
                break
            rows = data.get("datas") if isinstance(data, dict) else None
            hit = 0
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                board = _match_board(row, by_code, by_name)
                if not board or board["category"] != category:
                    continue
                metrics = _row_metrics(row)
                if metrics.get("pe_pct") is None and metrics.get("pb_pct") is None:
                    continue
                hit += 1
                if _store_official(cache, board, metrics, window_key, now, source):
                    updated_boards.add(board["code"])
            print(f"[问财官方分位] {category} {window_cn}: 命中 {hit} 个板块", flush=True)
    return len(updated_boards)


def _parse_series_response(data: dict, boards: list[dict], metric: str) -> dict[str, list[tuple[str, float]]]:
    """解析近10年每日 PE/PB 响应，返回 {board_code: [(date, value), ...]}。"""
    rows = data.get("datas") if isinstance(data, dict) else None
    rows = [r for r in (rows or []) if isinstance(r, dict)]
    by_code = {b["code"]: b for b in boards}
    by_name = {b["name"]: b for b in boards}
    result: dict[str, list[tuple[str, float]]] = {}
    if metric == "pe":
        primary = re.compile(r"^市盈率\(pe,ttm\)\[(\d{8})\]$")
        fallback = re.compile(r"^市盈率\[(\d{8})\]$")
    else:
        primary = re.compile(r"^市净率\[(\d{8})\]$")
        fallback = primary
    expected_by_board = {b["code"]: ths.resolve_board_index_code(str(b["code"])) for b in boards}
    by_expected = {idx_code: b for b in boards for idx_code in [expected_by_board[b["code"]]]}
    for row in rows:
        row_code = iw.board_code_from_row(row)
        board = by_expected.get(row_code) if row_code else None
        if board is None:
            # 仅当返回行没有代码且名称唯一匹配时才按名称兜底；避免把同名的其他指数误当成板块指数
            name = iw.board_name_from_row(row)
            if name:
                candidates = [b for b in boards if b["name"] == name]
                if len(candidates) == 1:
                    cand = candidates[0]
                    exp = expected_by_board.get(cand["code"])
                    if not row_code or exp == row_code:
                        board = cand
        if board is None and len(rows) == 1 and len(boards) == 1 and not row_code:
            board = boards[0]
        if board is None:
            continue
        picked_keys = [k for k in row if primary.match(str(k))]
        pattern = primary
        if not picked_keys:
            picked_keys = [k for k in row if fallback.match(str(k))]
            pattern = fallback
        points: list[tuple[str, float]] = []
        for key in picked_keys:
            m = pattern.match(str(key))
            raw = m.group(1)
            try:
                val = float(row.get(key))
            except Exception:
                continue
            if not (val > 0):
                continue
            if metric == "pe" and not (val < 100000):
                continue
            points.append((f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}", round(val, 4)))
        if points:
            result[board["code"]] = points
    return result


def _compute_percentile(values: list[float], current: float, dates: list[str], years: int) -> float | None:
    if current is None or not (current > 0) or not dates:
        return None
    latest = dates[-1]
    cutoff = f"{int(latest[:4]) - years:04d}-{latest[5:]}"
    samples = [v for d, v in zip(dates, values) if d >= cutoff and v is not None and v > 0]
    if len(samples) < MIN_PERCENTILE_OBSERVATIONS:
        return None
    return round(100 * sum(1 for v in samples if v < current) / len(samples), 2)


def _derive_valuation(points: dict[str, list[float | None]]) -> dict | None:
    if not points:
        return None
    dates = sorted(points)
    # 少于20个交易日（如年度稀疏点）不足以计算可信分位与历史曲线，返回空待下轮补齐
    if len(dates) < MIN_PERCENTILE_OBSERVATIONS:
        return None
    pe_pairs = [(d, points[d][0]) for d in dates if points[d][0] is not None]
    pb_pairs = [(d, points[d][1]) for d in dates if points[d][1] is not None]
    out: dict[str, Any] = {
        "source": "同花顺问财历史每日估值序列（按官方严格小于口径计算）",
        "date": dates[-1],
        "pe_ttm": pe_pairs[-1][1] if pe_pairs else None,
        "pb": pb_pairs[-1][1] if pb_pairs else None,
    }
    if pe_pairs:
        pd = [p[0] for p in pe_pairs]
        pv = [p[1] for p in pe_pairs]
        latest_d = pd[-1]
        latest_v = pv[-1]
        for years in (3, 5, 10):
            cutoff = f"{int(latest_d[:4]) - years:04d}-{latest_d[5:]}"
            samples = [v for d, v in zip(pd, pv) if d >= cutoff and v is not None and v > 0]
            if len(samples) >= MIN_PERCENTILE_OBSERVATIONS:
                out[f"pe_percentile_{years}y_pct"] = round(
                    100 * sum(1 for v in samples if v < latest_v) / len(samples), 2
                )
    if pb_pairs:
        pd = [p[0] for p in pb_pairs]
        pv = [p[1] for p in pb_pairs]
        latest_d = pd[-1]
        latest_v = pv[-1]
        for years in (3, 5, 10):
            cutoff = f"{int(latest_d[:4]) - years:04d}-{latest_d[5:]}"
            samples = [v for d, v in zip(pd, pv) if d >= cutoff and v is not None and v > 0]
            if len(samples) >= MIN_PERCENTILE_OBSERVATIONS:
                out[f"pb_percentile_{years}y_pct"] = round(
                    100 * sum(1 for v in samples if v < latest_v) / len(samples), 2
                )
    return out


def _update_series_cache(cache: dict, board: dict, points: dict, now: datetime, attempted: bool) -> None:
    entry = cache.setdefault("boards", {}).setdefault(board["code"], {})
    entry.update({"code": board["code"], "name": board["name"], "category": board["category"]})
    if attempted:
        entry["series_attempted_at"] = now.isoformat()
    if points:
        ordered = sorted(points)
        entry["series_updated_at"] = now.isoformat()
        entry["series_start"] = ordered[0]
        entry["series_end"] = ordered[-1]
        entry["series_points"] = len(ordered)
        derived = _derive_valuation(points)
        if derived:
            entry["derived_valuation"] = derived
        else:
            entry.pop("derived_valuation", None)


def board_term(board: dict) -> str:
    """生成同花顺问财可识别的板块查询词（避免“华为概念概念”这类重复后缀）。"""
    name = str(board.get("name") or "").strip()
    if board.get("category") == "行业板块":
        return name if name.endswith(("行业", "板块")) else f"{name}行业"
    if name.endswith(("概念", "概念股", "板块", "指数")):
        return name
    return f"{name}概念"


def _merge_series_data(
    merged: dict[str, dict[str, list[float | None]]],
    parsed: dict[str, list[tuple[str, float]]],
    metric: str,
) -> None:
    col = 0 if metric == "pe" else 1
    for code, pts in parsed.items():
        bucket = merged.setdefault(code, {})
        for date, val in pts:
            entry = bucket.setdefault(date, [None, None])
            entry[col] = val


def _query_series_for_boards(
    client: iw.IwencaiClient,
    boards: list[dict],
    cache: dict,
    now: datetime,
) -> tuple[int, int, int]:
    """查询一批板块的历史序列（默认单板块：一次问句同时取 PE+PB，必要时尝试备用查询词）。"""
    if not boards:
        return 0, 0, 0
    merged: dict[str, dict[str, list[float | None]]] = {}
    calls_before = client.calls

    def fetch(query: str) -> dict | None:
        try:
            return client.query2data(query, skill_pool=iw.SERIES_SKILLS, limit=500)
        except iw.IwencaiQuotaError:
            raise
        except iw.IwencaiError as exc:
            print(f"[问财历史序列] 查询失败 {query[:90]}: {exc}", flush=True)
            return None

    def metric_present(board_code: str, metric: str) -> bool:
        col = 0 if metric == "pe" else 1
        return any(v[col] is not None for v in (merged.get(board_code) or {}).values())

    if len(boards) == 1:
        board = boards[0]
        code = board["code"]
        name = str(board.get("name") or "").strip()
        variants: list[str] = []
        for term in (board_term(board), f"{name}板块", f"{name}行业", name):
            term = term.strip()
            if term and term not in variants:
                variants.append(term)
        best: dict[str, dict[str, list[tuple[str, float]]]] = {"pe": {}, "pb": {}}

        def consider(data: dict | None) -> None:
            if not data:
                return
            for metric in ("pe", "pb"):
                parsed = _parse_series_response(data, boards, metric)
                for c, pts in parsed.items():
                    if len(pts) > len(best[metric].get(c, [])):
                        best[metric][c] = pts

        def dense(metric: str) -> bool:
            return len(best[metric].get(code, [])) >= 100

        if variants and client.available:
            term = variants[0]
            combined = fetch(f"{term} 近10年每日市盈率(pe) 近10年每日市净率")
            consider(combined)
            # 合并问句有时会返回年度稀疏点；对稀疏指标改用单指标问句补齐日频序列
            for metric, phrase in (("pe", "近10年每日市盈率(pe)"), ("pb", "近10年每日市净率")):
                if dense(metric) or not client.available:
                    continue
                data = fetch(f"{term} {phrase}")
                consider(data)
            # 主查询词全部稀疏时尝试备用查询词
            if not dense("pe") and not dense("pb"):
                for alt in variants[1:]:
                    if not client.available:
                        break
                    consider(fetch(f"{alt} 近10年每日市盈率(pe) 近10年每日市净率"))
                    for metric, phrase in (("pe", "近10年每日市盈率(pe)"), ("pb", "近10年每日市净率")):
                        if not dense(metric) and client.available:
                            consider(fetch(f"{alt} {phrase}"))
                    if dense("pe") and dense("pb"):
                        break
        # 汇总该板块的最佳 PE/PB 序列
        pe_pts = best["pe"].get(code, [])
        pb_pts = best["pb"].get(code, [])
        new_points: dict[str, list[float | None]] = {}
        for date, val in pe_pts:
            new_points.setdefault(date, [None, None])[0] = val
        for date, val in pb_pts:
            new_points.setdefault(date, [None, None])[1] = val
        if new_points:
            merged[code] = new_points
    else:
        terms = [board_term(b) for b in boards]
        joined = "、".join(terms)
        combined = fetch(f"{joined} 近10年每日市盈率(pe) 近10年每日市净率")
        if combined is not None:
            _merge_series_data(merged, _parse_series_response(combined, boards, "pe"), "pe")
            _merge_series_data(merged, _parse_series_response(combined, boards, "pb"), "pb")
        if merged:
            for metric, phrase in (("pe", "近10年每日市盈率(pe)"), ("pb", "近10年每日市净率")):
                col = 0 if metric == "pe" else 1
                have_all = all(
                    b["code"] in merged and any(v[col] is not None for v in merged[b["code"]].values())
                    for b in boards
                )
                if have_all or not client.available:
                    continue
                data = fetch(f"{joined} {phrase}")
                if data is not None:
                    _merge_series_data(merged, _parse_series_response(data, boards, metric), metric)

    written = 0
    for board in boards:
        code = board["code"]
        existing = load_series(OUT_DIR / f"{code}.json")
        new_points = merged.get(code) or {}
        # 若本次拿到的是完整 10 年序列，则以新数据替换旧数据（修正历史上可能匹配错误的序列）
        if len(new_points) >= 100:
            merged_points = {d: list(v) for d, v in new_points.items()}
        else:
            merged_points = existing
            for date, pe_pb in new_points.items():
                old = merged_points.get(date) or [None, None]
                merged_points[date] = [
                    pe_pb[0] if pe_pb[0] is not None else old[0],
                    pe_pb[1] if pe_pb[1] is not None else old[1],
                ]
        if new_points:
            dump_series_file(board, merged_points, now)
            written += 1
        _update_series_cache(cache, board, merged_points, now, attempted=True)
        print(
            f'[问财历史序列] {board["category"]}/{board["name"]}({code}) 本次 {len(new_points)} 点，累计 {len(merged_points)} 点',
            flush=True,
        )
    return written, client.calls - calls_before, len(merged)


def clean_official_cache(cache: dict, now: datetime) -> None:
    """清理批量问句产生的不可靠官方分位（窗口/日期错乱），统一改用历史序列推导分位。"""
    boards = cache.get("boards")
    if not isinstance(boards, dict):
        return
    removed = 0
    for entry in boards.values():
        if not isinstance(entry, dict):
            continue
        if entry.pop("official_valuation", None) is not None:
            removed += 1
        entry.pop("official_updated_at", None)
    if removed:
        print(f"[问财估值] 已清理 {removed} 个不可靠批量官方分位缓存，改用历史每日估值序列推导分位", flush=True)


def seed_from_existing(cache: dict, catalog_by_code: dict[str, dict], now: datetime) -> None:
    """将证券板块既有的官方分位与 10 年每日序列迁移到新缓存/新目录。"""
    sec_board = catalog_by_code.get("881157")
    if not sec_board:
        return
    sec_json = load_json(SITE_DIR / "securities_board.json", {})
    off = sec_json.get("ths_official_valuation") if isinstance(sec_json, dict) else None
    entry = cache.setdefault("boards", {}).setdefault("881157", {})
    off_keys = (
        "pe_percentile_3y_pct", "pe_percentile_5y_pct", "pe_percentile_10y_pct",
        "pb_percentile_3y_pct", "pb_percentile_5y_pct", "pb_percentile_10y_pct",
        "pe_percentile_default_pct", "pb_percentile_default_pct",
    )
    if isinstance(off, dict) and any(off.get(k) is not None for k in (*off_keys, "pe_ttm", "pb")):
        existing_off = entry.get("official_valuation")
        existing_score = sum(1 for k in off_keys if isinstance(existing_off, dict) and existing_off.get(k) is not None)
        new_score = sum(1 for k in off_keys if off.get(k) is not None)
        if not isinstance(existing_off, dict) or new_score > existing_score:
            entry.update({"code": "881157", "name": sec_board["name"], "category": sec_board["category"]})
            entry["official_valuation"] = off
            entry["official_updated_at"] = now.isoformat()
    series_path = OUT_DIR / "881157.json"
    if not series_path.exists():
        hist = load_json(SITE_DIR / "valuation_history.json", {})
        old_points = ((hist.get("boards") or {}).get("行业板块:证券") if isinstance(hist, dict) else None) or []
        points: dict[str, list[float | None]] = {}
        for p in old_points:
            if not isinstance(p, dict) or not p.get("date"):
                continue
            pe = p.get("pe_ttm")
            pb = p.get("pb")
            if pe is None and pb is None:
                continue
            points[p["date"]] = [
                round(float(pe), 4) if pe is not None and float(pe) > 0 else None,
                round(float(pb), 4) if pb is not None and float(pb) > 0 else None,
            ]
        if points:
            dump_series_file(sec_board, points, now)
            _update_series_cache(cache, sec_board, points, now, attempted=False)
            print(f"[问财历史序列] 已迁移证券板块既有序列 {len(points)} 点", flush=True)


def main() -> int:
    now = datetime.now(TZ)
    catalog_payload = load_json(CATALOG, {"boards": []})
    catalog = [
        b for b in catalog_payload.get("boards", [])
        if b.get("source") == "同花顺" and b.get("code") and b.get("name")
    ]
    if not catalog:
        print("[问财估值] 板块目录为空，跳过", flush=True)
        return 0
    by_code = {b["code"]: b for b in catalog}
    cache = load_json(CACHE_PATH, {"meta": {}, "boards": {}})
    if not isinstance(cache, dict) or not isinstance(cache.get("boards"), dict):
        cache = {"meta": {}, "boards": {}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_from_existing(cache, by_code, now)
    clean_official_cache(cache, now)

    # 已有序列文件的板块重新计算推导分位（不改变其刷新时间）
    boards_cache = cache.setdefault("boards", {})
    for board in catalog:
        code = board["code"]
        existing = load_series(OUT_DIR / f"{code}.json")
        if existing:
            entry = boards_cache.setdefault(code, {})
            entry.update({"code": code, "name": board["name"], "category": board["category"]})
            ordered = sorted(existing)
            entry["series_start"] = ordered[0]
            entry["series_end"] = ordered[-1]
            entry["series_points"] = len(ordered)
            derived = _derive_valuation(existing)
            if derived:
                entry["derived_valuation"] = derived
            else:
                entry.pop("derived_valuation", None)

    client = iw.IwencaiClient()
    if not client.api_key:
        print("[问财估值] 未配置 IWENCAI_API_KEY，保留缓存并跳过本轮", flush=True)
        cache.setdefault("meta", {}).update({"updated_at": now.isoformat(), "note": "缺少 IWENCAI_API_KEY，未调用问财接口。"})
        save_json(CACHE_PATH, cache)
        return 0

    updated_official = 0
    series_written = 0
    series_calls = 0
    try:
        # 说明：问财批量窗口分位问句会返回错乱的统计日期/窗口，已停用；
        # 统一使用历史每日 PE/PB 序列按官方严格小于口径计算 3/5/10 年分位。
        updated_official = 0

        # 历史序列轮询：缺序列/稀疏序列（<100 个交易日）最优先，其次是需要刷新到最新交易日的板块。
        boards_cache = cache.setdefault("boards", {})
        latest_trade_date = ""
        try:
            sample_index = json.loads((ROOT / "site" / "valuation" / "board_index" / "881157.json").read_text("utf-8"))
            latest_trade_date = str(sample_index.get("latest_date") or "")
        except Exception:
            latest_trade_date = ""

        def sort_key(board: dict):
            entry = boards_cache.get(board["code"], {})
            pts = int(entry.get("series_points") or 0)
            updated = entry.get("series_updated_at")
            if not updated or pts < 100:
                stale_ts = str(updated or entry.get("series_attempted_at") or "")
                missing = 0
            else:
                stale_ts = str(updated or "")
                missing = 1
            cat = 0 if board["category"] == "行业板块" else 1
            return (missing, stale_ts, cat, board["code"])

        def needs_series(board: dict) -> bool:
            entry = boards_cache.get(board["code"], {})
            pts = int(entry.get("series_points") or 0)
            if not entry.get("series_updated_at") or pts < 100:
                return True
            if latest_trade_date and str(entry.get("series_end") or "") < latest_trade_date:
                return True
            return False

        todo = sorted([b for b in catalog if needs_series(b)], key=sort_key)
        # 若已有缓存，优先刷新最久没更新的；缺失序列的排最前
        idx = 0
        # 多板块合并问句实测不可用，默认直接单板块查询（一次同时取 PE+PB）
        batch_supported: bool | None = (
            None if os.environ.get("IWENCAI_SERIES_BATCH_PROBE", "0") == "1" else False
        )
        while idx < len(todo) and client.available:
            if batch_supported is False:
                chunk = todo[idx : idx + 1]
            elif batch_supported is None:
                chunk = todo[idx : idx + min(2, len(todo) - idx)]
            else:
                chunk = todo[idx : idx + SERIES_BATCH_SIZE]
            try:
                written, used, matched = _query_series_for_boards(client, chunk, cache, now)
            except iw.IwencaiQuotaError as exc:
                print(f"[问财历史序列] 额度耗尽，停止本轮: {exc}", flush=True)
                break
            except iw.IwencaiError as exc:
                print(f"[问财历史序列] 调用失败，停止本轮: {exc}", flush=True)
                break
            series_written += written
            series_calls += used
            if batch_supported is None and len(chunk) >= 2:
                # 探测批量问法是否一次返回多个板块
                batch_supported = matched >= 2
                print(
                    f"[问财历史序列] 批量问法探测: {'支持' if batch_supported else '不支持'}（本批命中 {matched}/{len(chunk)}）",
                    flush=True,
                )
                if matched == 0:
                    # 多板块问法未命中，本次不计入进度，下一轮改用单板块查询
                    continue
            if batch_supported and len(chunk) > 1 and matched == 0:
                # 批量问法在更大批次失败：退化为单板块并重新处理当前板块
                batch_supported = False
                continue
            idx += len(chunk)
            save_json(CACHE_PATH, cache)
    except iw.IwencaiQuotaError as exc:
        print(f"[问财估值] 当日额度已用完，保留已写入的数据与缓存: {exc}", flush=True)
    except iw.IwencaiAuthError as exc:
        print(f"[问财估值] 鉴权失败，保留缓存: {exc}", flush=True)
    except Exception as exc:  # noqa: BLE001 - 问财失败不影响主估值流水线
        print(f"[问财估值] 异常，保留已写入数据: {type(exc).__name__}: {exc}", flush=True)

    cache.setdefault("meta", {}).update({
        "updated_at": now.isoformat(),
        "source": "同花顺问财 OpenAPI",
        "budget_max_calls": client.max_calls,
        "calls_this_run": client.calls,
        "quota_exhausted": client.quota_exhausted,
        "disabled_reason": client.disabled_reason,
        "skill_calls": client.skill_calls,
        "skill_quota_exhausted": sorted(client.skill_quota_exhausted),
        "boards_with_official": sum(1 for e in cache.get("boards", {}).values() if e.get("official_valuation")),
        "boards_with_series": sum(1 for e in cache.get("boards", {}).values() if e.get("series_points")),
        "note": "使用同花顺问财历史每日 PE/PB 序列，按同花顺官方“严格小于当前值样本占比”口径计算 3/5/10 年分位；多技能额度池轮询查询。",
    })
    save_json(CACHE_PATH, cache)
    print(
        json.dumps(
            {
                "updated_official_boards": updated_official,
                "series_written": series_written,
                "series_calls": series_calls,
                "total_calls": client.calls,
                "quota_exhausted": client.quota_exhausted,
                "disabled_reason": client.disabled_reason,
                "boards_with_series": cache["meta"]["boards_with_series"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
