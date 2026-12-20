#!/usr/bin/env python3
"""采集同花顺板块龙头股的季度财务曲线。

龙头股来自 collect_valuation.py 生成的数据（同花顺板块成分股按当前流通市值前5名），
财务指标全部来自同花顺 F10 主要指标接口，并带本地缓存（默认 7 天刷新一次）。
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ths_data as ths  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LEADERS = ROOT / "data" / "ths_board_leaders.json"
CACHE = ROOT / "data" / "ths_leader_financial_cache.json"
VALUATION_CACHE = ROOT / "data" / "ths_financial_cache.json"
TARGET = ROOT / "site" / "valuation" / "leader_financial_history.json"
TARGET.parent.mkdir(parents=True, exist_ok=True)
CACHE.parent.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

CACHE_TTL = timedelta(days=7)
MAX_PERIODS = 12  # 每只龙头股保留最近 12 个报告期（约 3 年）
MAX_WORKERS = max(1, int(os.environ.get("THS_MAX_WORKERS", "8")))


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:
        return default


def save_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    tmp.replace(path)


def _fresh(updated_at: str | None, now: datetime) -> bool:
    if not updated_at:
        return False
    try:
        parsed = datetime.fromisoformat(updated_at)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return now - parsed < CACHE_TTL
    except Exception:
        return False


def build_points(reports: list[dict]) -> list[dict]:
    """把同花顺报告期指标转为前端使用的季度曲线点。"""
    return ths.build_leader_points(reports, MAX_PERIODS)

def main() -> int:
    if not LEADERS.exists():
        print(
            f"[同花顺龙头股财务] 缺少 {LEADERS}，请先运行 collect_valuation.py",
            file=sys.stderr,
        )
        return 1
    leader_payload = load_json(LEADERS, {"boards": {}})
    boards = leader_payload.get("boards", {})
    if not boards:
        print("[同花顺龙头股财务] 龙头股列表为空，跳过", file=sys.stderr)
        return 1

    cache = load_json(CACHE, {"stocks": {}})
    stocks = cache.setdefault("stocks", {})
    now = datetime.now(timezone.utc)

    unique: dict[str, str] = {}
    for board in boards.values():
        for leader in board.get("leaders", []):
            code = str(leader.get("code", "")).strip()
            if code:
                unique[code] = str(leader.get("name") or code)

    failures: list[str] = []
    fetched = 0
    used_valuation_cache = 0
    missing: list[tuple[str, str]] = []
    valuation_stocks = load_json(VALUATION_CACHE, {"stocks": {}}).get("stocks", {})
    if not isinstance(valuation_stocks, dict):
        valuation_stocks = {}

    for code, name in unique.items():
        old = stocks.get(code, {})
        if _fresh(old.get("updated_at"), now) and old.get("points") is not None:
            continue
        # 优先复用 collect_valuation.py 本轮抓取的同花顺财务报告，避免重复请求接口。
        val_entry = valuation_stocks.get(code)
        if isinstance(val_entry, dict) and val_entry.get("history"):
            stocks[code] = {
                "code": code,
                "name": name,
                "source": "同花顺F10主要指标",
                "points": val_entry["history"][-MAX_PERIODS:],
                "updated_at": val_entry.get("updated_at") or now.isoformat(),
            }
            used_valuation_cache += 1
            continue
        missing.append((code, name))

    if missing:
        def _fetch(item: tuple[str, str]):
            code, name = item
            reports = ths.fetch_financial_reports(code)
            points = build_points(reports)
            if not points:
                raise RuntimeError("同花顺财务接口未返回有效报告期")
            return code, name, points

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_map = {executor.submit(_fetch, item): item for item in missing}
            done = 0
            for future in as_completed(future_map):
                done += 1
                code, name = future_map[future]
                try:
                    code, name, points = future.result()
                    stocks[code] = {
                        "code": code,
                        "name": name,
                        "source": "同花顺F10主要指标",
                        "points": points,
                        "updated_at": now.isoformat(),
                    }
                    fetched += 1
                    print(f"[同花顺龙头股财务] {done}/{len(missing)} {code} {name}: {len(points)}期", flush=True)
                except ths.ThsCircuitOpenError as exc:
                    failures.append(f"{code} {name}: {exc}")
                    print(f"[同花顺龙头股财务熔断] {exc}", file=sys.stderr)
                    for pending in future_map:
                        pending.cancel()
                    break
                except Exception as exc:
                    failures.append(f"{code} {name}: {type(exc).__name__}: {exc}")
                    print(f"[同花顺龙头股财务失败] {failures[-1]}", file=sys.stderr)
                if fetched and fetched % 20 == 0:
                    save_json(CACHE, cache)

    save_json(CACHE, cache)

    result = {
        "meta": {
            "generated_at": now.isoformat(),
            "boards": len(boards),
            "stocks": len(unique),
            "selection": (
                "同花顺各行业/概念板块成分股按当前流通市值排序前5名；"
                "当前成分股为最新快照，不代表历史时点成分。"
            ),
            "source": "同花顺板块成分股页面、同花顺F10主要指标接口",
            "note": (
                "季度指标只取同花顺披露字段；扣非净利润与毛利率优先取单季度值，缺失时留空；"
                "同花顺轻量财务接口未提供应收账款，该字段保留为空，不作推算。"
            ),
            "failures": failures[:80],
            "used_valuation_cache": used_valuation_cache,
            "fallback_fetched": fetched,
        },
        "boards": {},
    }
    for key, board in boards.items():
        leaders = board.get("leaders", [])
        result["boards"][key] = {
            "leaders": leaders,
            "stocks": {
                str(x.get("code")): stocks.get(str(x.get("code")), {}) for x in leaders
            },
        }
    save_json(TARGET, result)
    print(json.dumps(result["meta"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
