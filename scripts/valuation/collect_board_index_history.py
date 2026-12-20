#!/usr/bin/env python3
"""采集全部同花顺行业/概念板块指数的多年日线收盘点位。

- 数据源：同花顺板块指数日线接口 ``d.10jqka.com.cn/v4/line/bk_<code>/01/<year>.js``
- 输出：``site/valuation/board_index/<code>.json``（每个板块一个文件，点按行存放，便于增量提交）
- 增量：已有文件的板块每日只刷新当年，缺失年份自动补齐；新板块首次抓取近 10 年
- 失败处理：单板块/单年份失败保留已有数据，不写入伪造点位；遇到 401/403 停止当轮请求
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ths_data as ths  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
CATALOG = ROOT / "site" / "valuation" / "board_universe.json"
OUT_DIR = ROOT / "site" / "valuation" / "board_index"
START_YEAR_OFFSET = int(os.environ.get("THS_INDEX_START_YEAR_OFFSET", "10"))
WORKERS = max(1, int(os.environ.get("THS_INDEX_WORKERS", "3")))


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:
        return default


def load_board_file(path: Path) -> tuple[dict, dict[str, float]]:
    """读取单板块指数文件，返回 (头部元数据, {date: close})。"""
    if not path.exists():
        return {}, {}
    try:
        payload = json.loads(path.read_text("utf-8"))
    except Exception:
        return {}, {}
    if not isinstance(payload, dict):
        return {}, {}
    points: dict[str, float] = {}
    for item in payload.get("points") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            date, close = item[0], item[1]
        elif isinstance(item, dict):
            date, close = item.get("date"), item.get("index_close") or item.get("close")
        else:
            continue
        try:
            close_f = float(close)
        except Exception:
            continue
        if isinstance(date, str) and len(date) == 10 and close_f > 0:
            points[date] = round(close_f, 4)
    meta = {k: v for k, v in payload.items() if k != "points"}
    return meta, points


def dump_board_file(path: Path, meta: dict, points: dict[str, float]) -> None:
    """按“每点一行”写出 JSON，保持字段稳定以便 Git 增量压缩。"""
    ordered = sorted(points.items())
    head_keys = [
        "code",
        "index_code",
        "name",
        "category",
        "source",
        "updated_at",
        "years",
        "start_year",
        "end_year",
        "latest_date",
        "latest_close",
        "prev_date",
        "prev_close",
        "change_pct",
        "points_count",
        "failed_years",
        "note",
    ]
    lines = ["{"]
    for key in head_keys:
        if key in meta:
            lines.append(f'"{key}": {json.dumps(meta[key], ensure_ascii=False)},')
    lines.append('"points": [')
    for idx, (date, close) in enumerate(ordered):
        comma = "," if idx < len(ordered) - 1 else ""
        lines.append(f'["{date}", {close}]{comma}')
    lines.append("]")
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text("\n".join(lines) + "\n", "utf-8")
    tmp.replace(path)


def _compute_summary(points: dict[str, float]) -> dict:
    dates = sorted(points)
    if not dates:
        return {
            "latest_date": None,
            "latest_close": None,
            "prev_date": None,
            "prev_close": None,
            "change_pct": None,
            "points_count": 0,
        }
    latest = dates[-1]
    latest_close = points[latest]
    change_pct = None
    prev = prev_close = None
    if len(dates) >= 2:
        prev = dates[-2]
        prev_close = points[prev]
        if prev_close:
            change_pct = round((latest_close - prev_close) / prev_close * 100, 2)
    return {
        "latest_date": latest,
        "latest_close": latest_close,
        "prev_date": prev,
        "prev_close": prev_close,
        "change_pct": change_pct,
        "points_count": len(dates),
    }


def update_board(board: dict, now: datetime, force_full: bool = False) -> tuple[str, int, list[str]]:
    code = str(board.get("code") or "").strip()
    if not code:
        return "skip", 0, ["缺少板块代码"]
    out_path = OUT_DIR / f"{code}.json"
    meta, points = load_board_file(out_path)
    index_code = ths.resolve_board_index_code(code)
    if board.get("category") == "概念板块" and index_code == code:
        return "skip", 0, ["缺少概念板块指数代码映射（需先运行 collect_board_code_map.py）"]
    end_year = now.year
    start_year = end_year - START_YEAR_OFFSET
    expected_years = list(range(start_year, end_year + 1))
    done_years = set()
    if not force_full and isinstance(meta.get("years"), list):
        done_years = {int(y) for y in meta["years"] if isinstance(y, (int, float, str)) and str(y).isdigit()}
    if force_full or not points:
        fetch_years = expected_years
    else:
        # 当年每日刷新；缺失年份自动补齐
        fetch_years = sorted(set(expected_years) - done_years | {end_year})

    errors: list[str] = []
    fetched_points = 0
    failed_years = dict(meta.get("failed_years") or {}) if isinstance(meta.get("failed_years"), dict) else {}
    today_str = now.strftime("%Y-%m-%d")
    for year in fetch_years:
        # 往年失败年份 7 天内不每日重复重试（当年始终刷新）；跨年或强制全量时重试
        failed_at = str(failed_years.get(str(year)) or "")
        if not force_full and year != end_year and failed_at and failed_at[:10] > (now - __import__("datetime").timedelta(days=7)).strftime("%Y-%m-%d"):
            continue
        try:
            year_points = ths.fetch_index_line_year(index_code, year)
            for item in year_points:
                d, c = item.get("date"), item.get("close")
                if d and c:
                    points[d] = round(float(c), 4)
                    fetched_points += 1
            done_years.add(year)
            failed_years.pop(str(year), None)
        except ths.ThsCaptchaError as exc:
            errors.append(f"{year}: {exc}")
            failed_years[str(year)] = today_str
            # 访问验证：停止该板块后续年份请求，保留已有数据
            break
        except Exception as exc:  # noqa: BLE001 - 单年失败不影响其它年份
            errors.append(f"{year}: {type(exc).__name__}: {exc}")
            failed_years[str(year)] = today_str

    cutoff = f"{start_year}-01-01"
    points = {d: c for d, c in points.items() if d >= cutoff}
    summary = _compute_summary(points)
    new_meta = {
        "code": code,
        "index_code": index_code,
        "name": board.get("name") or meta.get("name") or code,
        "category": board.get("category") or meta.get("category") or "",
        "source": "同花顺",
        "updated_at": now.isoformat(),
        "years": sorted(done_years),
        "start_year": start_year,
        "end_year": end_year,
        **summary,
        "failed_years": failed_years,
        "note": "同花顺板块指数日线收盘点位；近10年，每日刷新当年数据，缺失年份自动补齐（失败年份7天内不重复重试）。",
    }
    if points or out_path.exists():
        dump_board_file(out_path, new_meta, points)
    return ("ok" if points else "empty", fetched_points, errors)


def main() -> int:
    now = datetime.now(TZ)
    catalog = load_json(CATALOG, {"boards": []})
    boards = [
        b
        for b in catalog.get("boards", [])
        if b.get("source") == "同花顺" and b.get("code")
    ]
    if not boards:
        print("[板块指数日线] 板块目录为空，跳过", flush=True)
        return 1
    force_full = bool(os.environ.get("THS_INDEX_FULL")) or "--full" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"[板块指数日线] 开始刷新 {len(boards)} 个板块（起始年份 {now.year - START_YEAR_OFFSET}，"
        f"workers={WORKERS}，force_full={force_full}）",
        flush=True,
    )
    ok = empty = 0
    error_boards = 0
    total_points = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        future_map = {
            executor.submit(update_board, board, now, force_full): board for board in boards
        }
        done = 0
        for future in as_completed(future_map):
            board = future_map[future]
            done += 1
            try:
                status, added, errors = future.result()
            except Exception as exc:  # noqa: BLE001
                status, added, errors = "error", 0, [f"{type(exc).__name__}: {exc}"]
            if status == "ok":
                ok += 1
            elif status == "empty":
                empty += 1
            else:
                error_boards += 1
            total_points += added
            if errors:
                failures.append(f'{board.get("category")}/{board.get("name")}({board.get("code")}): ' + "; ".join(errors[:3]))
            if done % 25 == 0 or done == len(boards):
                print(
                    f"[板块指数日线] 进度 {done}/{len(boards)}，成功 {ok}，空 {empty}，异常 {error_boards}，本轮抓取 {total_points} 点",
                    flush=True,
                )
    if failures:
        print(f"[板块指数日线] 失败/警告 {len(failures)} 条，示例：", flush=True)
        for line in failures[:10]:
            print("  " + line, flush=True)
    print(
        json.dumps(
            {
                "boards": len(boards),
                "ok": ok,
                "empty": empty,
                "errors": error_boards,
                "fetched_points": total_points,
                "updated_at": now.isoformat(),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
