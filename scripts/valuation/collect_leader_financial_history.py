#!/usr/bin/env python3
"""采集同花顺板块龙头股的季度财务曲线。

龙头股来自 collect_valuation.py 生成的数据（同花顺板块成分股按当前流通市值前5名），
财务指标全部来自同花顺 F10 主要指标接口，并带本地缓存（默认 7 天刷新一次）。
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ths_data as ths  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LEADERS = ROOT / "data" / "ths_board_leaders.json"
CACHE = ROOT / "data" / "ths_leader_financial_cache.json"
TARGET = ROOT / "site" / "valuation" / "leader_financial_history.json"
TARGET.parent.mkdir(parents=True, exist_ok=True)
CACHE.parent.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

CACHE_TTL = timedelta(days=7)
MAX_PERIODS = 12  # 每只龙头股保留最近 12 个报告期（约 3 年）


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
    """把同花顺报告期指标转为前端使用的季度曲线点。

    - adjusted_net_profit：扣非净利润，优先取单季度值
    - gross_margin：销售毛利率，优先取单季度值
    - accounts_receivable：同花顺该轻量接口未提供，保留空值，不伪造
    """
    points = []
    for rep in reports[-MAX_PERIODS:]:
        points.append(
            {
                "date": rep.get("date"),
                "accounts_receivable": None,
                "adjusted_net_profit": rep.get("deducted_net_profit_single")
                if rep.get("deducted_net_profit_single") is not None
                else rep.get("deducted_net_profit"),
                "gross_margin": rep.get("gross_margin_single_pct")
                if rep.get("gross_margin_single_pct") is not None
                else rep.get("gross_margin_pct"),
            }
        )
    return points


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
    for i, (code, name) in enumerate(unique.items(), 1):
        old = stocks.get(code, {})
        if _fresh(old.get("updated_at"), now) and old.get("points") is not None:
            continue
        try:
            reports = ths.fetch_financial_reports(code)
            points = build_points(reports)
            if not points:
                raise RuntimeError("同花顺财务接口未返回有效报告期")
            stocks[code] = {
                "code": code,
                "name": name,
                "source": "同花顺F10主要指标",
                "points": points,
                "updated_at": now.isoformat(),
            }
            fetched += 1
            print(f"[同花顺龙头股财务] {i}/{len(unique)} {code} {name}: {len(points)}期")
        except ths.ThsCircuitOpenError as exc:
            failures.append(f"{code} {name}: {exc}")
            print(f"[同花顺龙头股财务熔断] {exc}", file=sys.stderr)
            break
        except Exception as exc:
            failures.append(f"{code} {name}: {type(exc).__name__}: {exc}")
            print(f"[同花顺龙头股财务失败] {failures[-1]}", file=sys.stderr)
        if fetched and fetched % 20 == 0:
            save_json(CACHE, cache)
        time.sleep(0.02)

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
