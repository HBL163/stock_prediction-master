#!/usr/bin/env python3
"""建立同花顺板块目录代码 → 同花顺板块指数代码的映射。

背景：同花顺概念板块在目录页中的代码为新版 ``30xxxx`` 概念 ID（用于详情页），
而指数日线、板块成分排行等接口使用旧版 ``885xxx`` / ``886xxx`` 板块指数代码。
本脚本：
1. 行业板块代码直接使用目录代码（881xxx）；
2. 概念板块优先从同花顺概念列表页 ``q.10jqka.com.cn/gn/`` 的 ``gnSection`` 批量解析；
3. 未覆盖的概念逐个访问同花顺概念详情页，解析隐藏字段 ``clid`` / 板块标题中的指数代码，
   带缓存与限速；遇 401/403 立即停止并保留已获取进度，下一轮继续补齐。

输出：``data/ths_board_code_map.json``
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ths_data as ths  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
CATALOG = ROOT / "site" / "valuation" / "board_universe.json"
OUT = ROOT / "data" / "ths_board_code_map.json"
GN_LIST_URL = "https://q.10jqka.com.cn/gn/"
GN_DETAIL_URL = "https://q.10jqka.com.cn/gn/detail/code/{code}/"
FETCH_LIMIT = max(0, int(os.environ.get("THS_CODE_MAP_FETCH_LIMIT", "200")))
DETAIL_SLEEP = float(os.environ.get("THS_CODE_MAP_SLEEP", "0.5"))


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:
        return default


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)


def fetch_gn_section_map() -> dict[str, dict]:
    """从同花顺概念列表页解析 gnSection 隐藏字段（cid -> platecode/name）。"""
    result: dict[str, dict] = {}
    try:
        resp = requests.get(
            GN_LIST_URL,
            headers={"User-Agent": ths.THS_UA, "Referer": "https://q.10jqka.com.cn/"},
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"[板块代码映射] 概念列表页 HTTP {resp.status_code}，跳过批量映射", flush=True)
            return result
        text = resp.content.decode("gbk", errors="replace")
        match = re.search(r'id="gnSection"\s+value=\'(.*?)\'', text, re.S)
        if not match:
            return result
        data = json.loads(match.group(1))
        for item in data.values():
            if not isinstance(item, dict):
                continue
            cid = str(item.get("cid") or "").strip()
            plate = str(item.get("platecode") or "").strip()
            name = str(item.get("platename") or "").strip()
            if cid and plate:
                result[cid] = {"index_code": plate, "name": name, "mapped_from": "gnSection"}
        print(f"[板块代码映射] 概念列表页 gnSection 解析到 {len(result)} 个概念映射", flush=True)
    except Exception as exc:
        print(f"[板块代码映射] 解析概念列表页失败: {type(exc).__name__}: {exc}", flush=True)
    return result


def fetch_concept_index_code(code: str) -> str | None:
    """访问同花顺概念详情页，解析真实板块指数代码（885xxx/886xxx）。"""
    url = GN_DETAIL_URL.format(code=code)
    resp = requests.get(
        url,
        headers={"User-Agent": ths.THS_UA, "Referer": "https://q.10jqka.com.cn/gn/"},
        timeout=20,
    )
    if resp.status_code in (401, 403):
        raise ths.ThsCaptchaError(f"概念详情页 HTTP {resp.status_code}（访问验证）")
    if resp.status_code != 200:
        return None
    text = resp.content.decode("gbk", errors="replace")
    m = re.search(r'id="clid"\s+value=[\'"](\d{6})[\'"]', text)
    if m:
        return m.group(1)
    m = re.search(r'class="board-hq"[^>]*>.*?<h3>.*?<span>(\d{6})</span>', text, re.S)
    if m:
        return m.group(1)
    return None


def main() -> int:
    now = datetime.now(TZ)
    catalog = load_json(CATALOG, {"boards": []})
    boards = [
        b for b in catalog.get("boards", [])
        if b.get("source") == "同花顺" and b.get("code") and b.get("name")
    ]
    if not boards:
        print("[板块代码映射] 板块目录为空，跳过", flush=True)
        return 0
    existing = load_json(OUT, {"meta": {}, "boards": {}})
    if not isinstance(existing, dict) or not isinstance(existing.get("boards"), dict):
        existing = {"meta": {}, "boards": {}}
    mapping: dict[str, dict] = dict(existing["boards"])

    # 保留目录中仍存在的映射，清理已下架板块
    catalog_codes = {str(b["code"]) for b in boards}
    mapping = {k: v for k, v in mapping.items() if k in catalog_codes}

    gn_map = fetch_gn_section_map()
    for board in boards:
        code = str(board["code"])
        if board["category"] == "行业板块":
            mapping[code] = {
                "name": board["name"],
                "category": board["category"],
                "index_code": code,
                "mapped_from": "行业目录代码",
            }
            continue
        current = mapping.get(code)
        if current and current.get("index_code"):
            continue
        gn = gn_map.get(code)
        if gn and gn.get("index_code"):
            mapping[code] = {
                "name": board["name"],
                "category": board["category"],
                "index_code": gn["index_code"],
                "mapped_from": "gnSection",
            }

    missing = [b for b in boards if b["category"] == "概念板块" and str(b["code"]) not in mapping]
    print(
        f"[板块代码映射] 目录 {len(boards)} 个板块，已映射 {len(mapping)}，待抓取详情页 {len(missing)}（本轮上限 {FETCH_LIMIT}）",
        flush=True,
    )
    fetched = 0
    failed: list[str] = []
    for board in missing[:FETCH_LIMIT]:
        code = str(board["code"])
        try:
            index_code = fetch_concept_index_code(code)
            if index_code:
                mapping[code] = {
                    "name": board["name"],
                    "category": board["category"],
                    "index_code": index_code,
                    "mapped_from": "概念详情页 clid",
                }
                fetched += 1
                print(f'[板块代码映射] {board["name"]}({code}) → {index_code}', flush=True)
            else:
                failed.append(f'{board["name"]}({code}): 未解析到指数代码')
        except ths.ThsCaptchaError as exc:
            print(f"[板块代码映射] 同花顺访问验证，停止本轮详情页抓取: {exc}", flush=True)
            failed.append(f"访问验证中止：{exc}")
            break
        except Exception as exc:
            failed.append(f'{board["name"]}({code}): {type(exc).__name__}: {exc}')
            print(f'[板块代码映射] {board["name"]}({code}) 失败: {type(exc).__name__}: {exc}', flush=True)
        time.sleep(DETAIL_SLEEP)

    mapped_concepts = sum(1 for b in boards if b["category"] == "概念板块" and str(b["code"]) in mapping)
    concept_total = sum(1 for b in boards if b["category"] == "概念板块")
    payload = {
        "meta": {
            "generated_at": now.isoformat(),
            "source": "同花顺",
            "total": len(boards),
            "mapped": len(mapping),
            "concept_total": concept_total,
            "concept_mapped": mapped_concepts,
            "missing_concepts": [
                {"name": b["name"], "code": b["code"]}
                for b in boards
                if b["category"] == "概念板块" and str(b["code"]) not in mapping
            ],
            "note": "同花顺概念新版代码(30xxxx)→板块指数代码(885xxx/886xxx)映射；供板块指数日线与成分排行接口使用。",
            "failures": failed[:20],
        },
        "boards": mapping,
    }
    save_json(OUT, payload)
    print(
        json.dumps(
            {
                "mapped": len(mapping),
                "concept_mapped": f"{mapped_concepts}/{concept_total}",
                "fetched_this_run": fetched,
                "missing_concepts": len(payload["meta"]["missing_concepts"]),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
