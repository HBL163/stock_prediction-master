#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""采集上一交易日同花顺涨停池，生成涨停逻辑汇总、强相关板块与 LLM 深度分析。

默认不传 --date：请求同花顺涨停池最新一个交易日的数据（周末/节假日自动
回退到上一交易日）。传入 --date YYYYMMDD 可指定交易日。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR / "valuation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ths_data  # noqa: E402
from limit_up import (  # noqa: E402
    analyze_limit_up,
    build_markdown,
    load_history,
    parse_pool_rows,
    previous_day_summary,
    update_history,
    upsert_full_history,
    write_csv,
    write_json,
)
from global_news import (  # noqa: E402
    collect_global_news,
    flatten_macro_for_prompt,
    flatten_news_for_prompt,
    theme_timeline_summary,
    verification_summary,
)
from llm_analysis import build_messages, run_ai_analysis  # noqa: E402
from news_digest import run_news_digest  # noqa: E402
from news_feedback import fetch_github_feedback, load_feedback_store, merge_feedback_store  # noqa: E402
from model import append_sft_record, train_models, update_samples  # noqa: E402
from stock_history import fetch_many_histories, fetch_many_long_histories  # noqa: E402
from pattern_screen import screen_stocks, write_pattern_csv  # noqa: E402
from low_valuation import build_low_valuation_report  # noqa: E402
from related import (  # noqa: E402
    DEFAULT_CANDIDATE_TOP,
    DEFAULT_RELATED_TOP,
    LIVE_TOP_PAGES,
    attach_related_stock_history,
    build_related_report,
    enrich_related_boards,
    find_related_boards,
    write_candidates_csv,
    write_related_boards_csv,
)

LIMIT_UP_API = "https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool"
LIMIT_UP_FIELDS = "199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004"
PAGE_SIZE = 100
MAX_PAGES = 20


def load_json_file(path: Path, default: Any) -> Any:
    try:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def fetch_limit_up_pool(date: str | None = None) -> list[dict[str, Any]]:
    """分页获取同花顺涨停池原始记录；date 为空时取最新交易日。"""
    all_info: list[dict[str, Any]] = []
    total = None
    for page in range(1, MAX_PAGES + 1):
        params: dict[str, Any] = {
            "page": page,
            "limit": PAGE_SIZE,
            "field": LIMIT_UP_FIELDS,
            "filter": "HS,GEM2STAR",
            "order_field": "330324",
            "order_type": 0,
        }
        if date:
            params["date"] = date
        resp = ths_data.ths_get(
            LIMIT_UP_API,
            params=params,
            headers={"Referer": "https://data.10jqka.com.cn/"},
        )
        payload = resp.json()
        if payload.get("status_code") != 0:
            raise RuntimeError(f"同花顺涨停池接口返回异常：{payload.get('status_code')}")
        data = payload.get("data") or {}
        info = data.get("info") or []
        if total is None:
            total = int((data.get("page") or {}).get("total") or 0)
        if not info:
            break
        all_info.extend(info)
        if len(all_info) >= total:
            break
    if total is not None and len(all_info) < total:
        raise RuntimeError(f"同花顺涨停池分页不完整：期望 {total} 条，实际 {len(all_info)} 条")
    return all_info


def fetch_live_board_rows(board: dict[str, Any], max_pages: int = LIVE_TOP_PAGES) -> list[dict[str, Any]]:
    """抓取同花顺板块详情页前几页（按涨跌幅排序），失败抛异常由调用方回退缓存。"""
    kind = "concept" if "概念" in str(board.get("category") or "") else "industry"
    rows: list[dict[str, Any]] = []
    total_pages = max_pages
    for page in range(1, max_pages + 1):
        page_rows, pages = ths_data.fetch_board_page(kind, str(board["code"]), page)
        if page == 1:
            total_pages = pages
        if not page_rows:
            break
        for row in page_rows:
            row["_source"] = "ths_board_detail_page"
        rows.extend(page_rows)
        if page >= total_pages:
            break
        time.sleep(0.35 + random.random() * 0.2)
    return rows


def fallback_board_rows(
    board_key: str,
    constituents_by_key: dict[str, Any],
    stocks_data: dict[str, Any],
    limit: int = 30,
) -> list[dict[str, Any]]:
    """板块详情页不可用时，用估值快照缓存行情构造回退候选（日期以缓存为准）。"""
    entry = constituents_by_key.get(board_key) or {}
    rows: list[dict[str, Any]] = []
    for item in entry.get("constituents") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").zfill(6)
        meta = stocks_data.get(code) or {}
        cap_100m = meta.get("float_market_cap_100m")
        rows.append(
            {
                "code": code,
                "name": item.get("name") or meta.get("name") or "",
                "price": meta.get("price"),
                "change_pct": meta.get("change_pct"),
                "turnover_pct": None,
                "float_market_cap": float(cap_100m) * 1e8 if cap_100m is not None else None,
                "pe": meta.get("pe_dynamic"),
                "_source": "cached_stocks_json",
            }
        )
    rows.sort(key=lambda r: (r.get("change_pct") is None, -(r.get("change_pct") or 0), r["code"]))
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="采集上一交易日同花顺涨停池并生成涨停逻辑汇总")
    parser.add_argument("--date", default="", help="指定交易日 YYYYMMDD（默认取同花顺最新交易日）")
    parser.add_argument("--output", default=str(ROOT / "site" / "limitup"), help="输出目录（默认 site/limitup）")
    parser.add_argument(
        "--history",
        default=str(ROOT / "data" / "limitup_history.json"),
        help="历史摘要文件（默认 data/limitup_history.json）",
    )
    parser.add_argument("--related-top", type=int, default=DEFAULT_RELATED_TOP, help="强相关板块数量")
    parser.add_argument("--candidate-top", type=int, default=DEFAULT_CANDIDATE_TOP, help="观察池候选数量")
    parser.add_argument("--skip-live", action="store_true", help="跳过实时抓取板块详情页，直接用缓存行情")
    parser.add_argument("--no-llm", action="store_true", help="跳过 LLM 分析（保留复盘记忆更新）")
    parser.add_argument("--no-news", action="store_true", help="不抓取同花顺公开新闻标题")
    parser.add_argument("--skip-pattern", action="store_true", help="跳过涨停股5年日线规则筛选（低位首板放量）")
    args = parser.parse_args()

    date_arg = args.date.strip()
    if date_arg and not (date_arg.isdigit() and len(date_arg) == 8):
        raise SystemExit("--date 格式应为 YYYYMMDD，例如 20261225")

    raw_info = fetch_limit_up_pool(date_arg or None)
    trade_date, stocks = parse_pool_rows(raw_info)
    if date_arg:
        expected = f"{date_arg[:4]}-{date_arg[4:6]}-{date_arg[6:]}"
        if trade_date and trade_date != expected:
            raise RuntimeError(f"同花顺返回的数据日期 {trade_date} 与请求日期 {expected} 不一致")
        trade_date = trade_date or expected
    if not trade_date:
        raise RuntimeError("同花顺涨停池未返回有效交易日数据")
    if not stocks:
        raise RuntimeError(f"{trade_date} 同花顺涨停池无涨停个股（可能为非交易日），未生成快照")

    history_path = Path(args.history)
    history = load_history(history_path)
    prev_summary = previous_day_summary(history, trade_date)
    report = analyze_limit_up(stocks, trade_date, prev_summary=prev_summary)

    output_dir = Path(args.output)
    write_json(report, output_dir / "limitup.json")
    update_history(history, report)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------------- 强相关板块与同板块未涨停观察池 ----------------
    board_catalog = (load_json_file(ROOT / "site" / "valuation" / "board_universe.json", {}) or {}).get("boards") or []
    constituents_by_key = (load_json_file(ROOT / "data" / "ths_board_constituents.json", {}) or {}).get("boards") or {}
    valuation_payload = load_json_file(ROOT / "site" / "valuation" / "valuation.json", {}) or {}
    valuation_rows = valuation_payload.get("rows") or []
    stocks_payload = load_json_file(ROOT / "site" / "valuation" / "stocks.json", {}) or {}
    stocks_data = stocks_payload.get("stocks") if isinstance(stocks_payload.get("stocks"), dict) else {}
    stocks_meta = dict(stocks_payload.get("meta") or {})
    stocks_meta["valuation_data_date"] = (valuation_payload.get("meta") or {}).get("data_date")

    def index_loader(code: str) -> Any:
        return load_json_file(ROOT / "site" / "valuation" / "board_index" / f"{code}.json", None)

    related_preview = find_related_boards(stocks, board_catalog, constituents_by_key, top_n=args.related_top)
    enrich_related_boards(related_preview, valuation_rows, index_loader)

    rows_by_board: dict[str, list[dict[str, Any]]] = {}
    live_boards = 0
    fallback_boards = 0
    live_error = ""
    live_enabled = not args.skip_live
    for board in related_preview:
        rows: list[dict[str, Any]] = []
        if live_enabled:
            try:
                rows = fetch_live_board_rows(board)
            except (ths_data.ThsCaptchaError, ths_data.ThsCircuitOpenError) as exc:
                live_error = f"{type(exc).__name__}: {exc}"
                live_enabled = False
                rows = []
            except Exception as exc:  # noqa: BLE001 - 单个板块失败继续，后面回退缓存
                live_error = f"{type(exc).__name__}: {exc}"
                rows = []
        if rows:
            live_boards += 1
            rows_by_board[board["key"]] = rows
        else:
            fallback_boards += 1
            rows_by_board[board["key"]] = fallback_board_rows(board["key"], constituents_by_key, stocks_data)
    if fallback_boards == 0:
        live_status = "live"
        live_note = "全部强相关板块行情来自同花顺板块详情页（当日实时行情，按涨跌幅排序）"
    elif live_boards == 0:
        live_status = "fallback"
        live_note = "同花顺板块详情页不可用，观察池使用估值快照缓存行情（日期见 stocks_meta_generated_at）"
    else:
        live_status = "partial"
        live_note = "部分强相关板块行情来自同花顺板块详情页，其余使用估值快照缓存行情"
    if live_error:
        live_note += f"；最近一次抓取错误：{live_error[:200]}"

    related_report = build_related_report(
        stocks,
        trade_date,
        board_catalog,
        constituents_by_key,
        valuation_rows,
        stocks_meta,
        stocks_data,
        rows_by_board,
        index_loader=index_loader,
        live_status=live_status,
        live_note=live_note,
        top_n=args.related_top,
        candidate_top_n=args.candidate_top,
    )
    primary_board_map = {
        code: (info or {}).get("board", "")
        for code, info in (related_report.get("stock_primary_boards") or {}).items()
    }
    write_csv(stocks, output_dir / "limitup.csv", primary_boards=primary_board_map)
    attach_related_stock_history(related_report, lambda codes: fetch_many_histories(codes, days=5), days=5, limit=5)
    write_json(related_report, output_dir / "related.json")
    write_related_boards_csv(related_report["boards"], output_dir / "related_boards.csv")
    write_candidates_csv(related_report["candidates"], output_dir / "related_candidates.csv")

    # ---------------- 涨停股低位首板放量规则筛选 ----------------
    pattern_histories = {}
    if not args.skip_pattern:
        pattern_histories = fetch_many_long_histories(
            [s.get("code") for s in stocks if s.get("code")], trade_date, years=5, workers=4
        )
    pattern_report = screen_stocks(
        stocks,
        pattern_histories,
        trade_date,
        primary_boards=primary_board_map,
    )
    write_json(pattern_report, output_dir / "pattern.json")
    write_pattern_csv(pattern_report, output_dir / "pattern.csv")

    # ---------------- 近10年市盈率估值通道低位板块 Top5 ----------------
    low_val_report = build_low_valuation_report(ROOT / "site" / "valuation", top_n=5)
    write_json(low_val_report, output_dir / "low_valuation.json")

    # ---------------- 全球多源新闻线索与原因核实 ----------------
    env = dict(os.environ)
    full_history_path = ROOT / "data" / "limitup_history_full.json"
    limitup_full_history = load_json_file(full_history_path, {})
    # 先并入当日涨停池：题材活跃度（month_hits / 最强发酵点）才能包含当日涨停股
    limitup_full_history = upsert_full_history(limitup_full_history, report)
    try:
        full_history_path.parent.mkdir(parents=True, exist_ok=True)
        full_history_path.write_text(json.dumps(limitup_full_history, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as exc:  # 写盘失败不阻断主流程，内存中的数据仍用于本次统计
        print(f"[历史全量快照] 写入失败（不影响本次运行）: {type(exc).__name__}: {exc}")
    global_news_report = collect_global_news(
        trade_date, report, related_report, env=env, limitup_full_history=limitup_full_history
    )
    write_json(global_news_report, output_dir / "global_news.json")

    # ---------------- LLM 深度分析与每日复盘记忆 ----------------
    if args.no_llm:
        env["LLM_API_KEY"] = ""
        env["GITHUB_TOKEN"] = ""
    ai_result = run_ai_analysis(
        trade_date,
        report,
        related_report,
        history_path=ROOT / "data" / "limitup_ai_history.json",
        limitup_history_path=history_path,
        output_path=output_dir / "ai_analysis.json",
        env=env,
        fetch_news=not args.no_news,
        global_news=global_news_report if not args.no_news else None,
    )

    # ---------------- 用户点评反馈读取（GitHub issue → 偏好记忆 / SFT 数据） ----------------
    feedback_path = ROOT / "data" / "news_feedback.jsonl"
    feedback_records = load_feedback_store(feedback_path)
    fetched_feedback = fetch_github_feedback(env)
    if fetched_feedback:
        feedback_records = merge_feedback_store(feedback_path, fetched_feedback)

    # ---------------- 每日重大新闻 AI 摘要与总结 ----------------
    news_digest = run_news_digest(
        trade_date,
        global_news_report,
        output_dir / "news_digest.json",
        env=env,
        macro_summary=((ai_result.get("analysis") or {}).get("macro_summary") or ""),
        feedback_records=feedback_records,
        sft_path=ROOT / "data" / "news_sft.jsonl",
    )

    # ---------------- 每个交易日收盘后更新的轻量垂直模型 ----------------
    samples_path = ROOT / "data" / "limitup_model_samples.json"
    samples = load_json_file(samples_path, {"meta": {}, "days": {}})
    samples = update_samples(
        samples, trade_date, report, related_report, history, news_report=global_news_report
    )
    samples_path.write_text(json.dumps(samples, ensure_ascii=False) + "\n", encoding="utf-8")
    model_report = train_models(samples, trade_date)
    write_json(model_report, output_dir / "model.json")

    # 导出 JSONL 数据集，供后续在 GPU 环境微调垂直 LLM
    try:
        feedback = ai_result.get("feedback") or {}
        sft_messages = build_messages(
            trade_date,
            report,
            related_report,
            feedback,
            flatten_news_for_prompt(global_news_report, max_items=12),
            verification=verification_summary(global_news_report),
            macro_headlines=flatten_macro_for_prompt(global_news_report, per_category=2),
            theme_timelines=theme_timeline_summary(global_news_report, max_events=18),
        )
        if ai_result.get("analysis"):
            sft_response = json.dumps(ai_result["analysis"], ensure_ascii=False)
        else:
            sft_response = build_markdown(report)
        append_sft_record(
            ROOT / "data" / "limitup_sft.jsonl",
            trade_date,
            sft_messages,
            sft_response,
            meta={
                "llm_status": (ai_result.get("meta") or {}).get("status"),
                "model": (ai_result.get("meta") or {}).get("model"),
                "promotion_model_status": (model_report.get("promotion_model") or {}).get("status"),
            },
        )
    except Exception as exc:  # noqa: BLE001 - 数据集导出失败不阻断主流程
        print(f"[SFT 导出] 失败（不影响发布）: {type(exc).__name__}: {exc}")

    print(build_markdown(report))
    top_boards = "、".join(f"{b['name']}（评分{b['score']}）" for b in related_report["boards"][:5])
    print(f"\n## 强相关板块（Top {len(related_report['boards'])}）\n\n- {top_boards or '无'}")
    print(f"- 板块行情来源：{live_status}（实时 {live_boards} 个，缓存回退 {fallback_boards} 个）")
    print(f"- 未涨停观察池候选：{len(related_report['candidates'])} 只")
    v_ok = sum(1 for t in global_news_report.get("themes") or [] if t.get("item_count"))
    print(f"- 全球信息核实：{v_ok}/{len(global_news_report.get('themes') or [])} 个题材检索到公开信息（来源：Google News 中英文 / 同花顺新闻 / 新浪财经）")
    ai_meta = ai_result.get("meta") or {}
    print(f"- LLM 分析状态：{ai_meta.get('status')}（模型 {ai_meta.get('model')}）" + (f"，{ai_meta.get('error')}" if ai_meta.get("error") else ""))
    nd_meta = news_digest.get("meta") or {}
    nd_items = sum(len(sec.get("items") or []) for sec in (news_digest.get("sections") or []))
    print(f"- 每日重大新闻简报：{nd_meta.get('status')}（分节 {len(news_digest.get('sections') or [])} 个 / 重点 {nd_items} 条 / 用户点评 {nd_meta.get('feedback_count', 0)} 条）" + (f"，{nd_meta.get('error')}" if nd_meta.get("error") else ""))
    pm = model_report.get("promotion_model") or {}
    wm = model_report.get("watchlist_model") or {}
    print(f"- 连板晋级模型：{pm.get('status')}（已标注 {pm.get('metrics', {}).get('labeled_samples')} 条，正样本 {pm.get('metrics', {}).get('positives')} 条）")
    print(f"- 观察池模型：{wm.get('status')}（已标注 {wm.get('metrics', {}).get('labeled_samples')} 条，正样本 {wm.get('metrics', {}).get('positives')} 条）")
    lv_meta = low_val_report.get("meta") or {}
    lv_top = "、".join(
        f"{r.get('name')}（当前PE {r.get('current_pe')} / 最低线 {r.get('low_line_pe')}）"
        for r in (low_val_report.get("top") or [])
    )
    print(f"- 近10年PE估值通道低位板块 Top{lv_meta.get('top_n')}：{lv_top or '无'}（符合条件 {lv_meta.get('qualified_count')} 个）")
    pat_meta = pattern_report.get("meta") or {}
    print(f"- 低位首板放量筛选：符合 {pat_meta.get('matched_count')}/{pat_meta.get('total_limit_up')} 只（缺日线数据 {pat_meta.get('missed_data_count')} 只）")
    for r in (pattern_report.get("matched") or []):
        m = r.get("metrics") or {}
        print(f"  · {r.get('code')} {r.get('name')} 量比{m.get('volume_ratio')} 近月波动{m.get('month_avg_price_fluctuation_pct')}% 5年高点倍数{m.get('five_year_high_multiple')}")


if __name__ == "__main__":
    main()
