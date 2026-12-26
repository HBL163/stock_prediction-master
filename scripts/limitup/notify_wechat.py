#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把每日涨停复盘摘要推送到微信 / 企业微信。

支持的推送通道（按环境变量自动选择，配置任意一个即可）：
- 企业微信群机器人 Webhook：WECHAT_WEBHOOK_URL（或 WECOM_WEBHOOK_URL）
- PushPlus（个人微信，扫码关注公众号后获取 token）：PUSHPLUS_TOKEN
- Server酱（个人微信，SENDKEY）：SERVERCHAN_SENDKEY

未配置任何通道时只打印摘要并正常退出（不阻断工作流）。
同一交易日只推送一次（状态记录在 data/limitup_notify_state.json，--force 可强制重发）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

PAGE_URL = "https://hbl163.github.io/stock_prediction-master/limitup/"
MAX_MESSAGE_BYTES = 3800  # 企业微信 markdown 上限 4096 字节，留出余量


def load_json(path: Path, default: Any) -> Any:
    try:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _truncate_bytes(text: str, max_bytes: int) -> str:
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    cut = data[:max_bytes].decode("utf-8", errors="ignore")
    return cut.rstrip() + "\n…（内容过长已截断，完整内容见页面）"


def build_message(
    report: dict[str, Any] | None,
    related: dict[str, Any] | None,
    ai: dict[str, Any] | None,
    page_url: str = PAGE_URL,
) -> str:
    """根据当日产物生成适合微信推送的 Markdown 摘要。"""
    report = report or {}
    related = related or {}
    ai = ai or {}
    meta = report.get("meta") or {}
    stats = report.get("stats") or {}
    trade_date = meta.get("trade_date") or "最新交易日"
    lines = [f"## 涨停复盘 {trade_date}"]
    if not report.get("stocks"):
        lines.append("- 当日涨停数据未生成")
        lines.append(f"- 详情：{page_url}")
        return "\n".join(lines)

    total = stats.get("total", 0)
    line = f"- 涨停 {total} 只（首板 {stats.get('first_board', 0)} / 连板 {stats.get('multi_board', 0)}），最高 {stats.get('max_board', 0)} 板"
    comp = stats.get("comparison")
    if isinstance(comp, dict) and comp.get("delta") is not None:
        d = comp["delta"]
        line += f"；较 {comp.get('prev_trade_date')} {'+' if d > 0 else ''}{d} 只"
    lines.append(line)

    themes = (report.get("themes") or [])[:4]
    if themes:
        lines.append(
            "- 涨停原因：" + "、".join(f"{t['keyword']}（{t['count']}只）" for t in themes)
        )

    boards = (related.get("boards") or [])[:5]
    if boards:
        lines.append(
            "- 强相关板块："
            + "、".join(
                f"{b['name']}（评分{b['score']}，板块涨停{b['member_limitup_count']}只）"
                for b in boards
            )
        )

    primary = related.get("stock_primary_boards") or {}
    featured = []
    for s in (report.get("stocks") or [])[:6]:
        info = primary.get(s.get("code")) or {}
        if info.get("board"):
            featured.append(f"{s['name']}→{info['board']}")
    if featured:
        lines.append("- 最强相关板块（部分涨停股）：" + "；".join(featured))

    candidates = (related.get("candidates") or [])[:5]
    if candidates:
        lines.append(
            "- 未涨停观察池 Top5："
            + "、".join(
                f"{c['name']}({c.get('change_pct'):.2f}%，{c.get('primary_board')})"
                if c.get("change_pct") is not None
                else f"{c['name']}({c.get('primary_board')})"
                for c in candidates
            )
        )

    ai_meta = ai.get("meta") or {}
    analysis = ai.get("analysis") or {}
    if ai_meta.get("status") == "ok" and analysis:
        overview = (analysis.get("market_overview") or "").strip()
        if overview:
            lines.append("- AI 摘要：" + overview[:220] + ("…" if len(overview) > 220 else ""))
        picks = (analysis.get("watchlist") or [])[:3]
        if picks:
            lines.append(
                "- AI 观察名单 Top3："
                + "、".join(f"{w.get('name')}({w.get('board') or '—'})" for w in picks)
            )
    else:
        err = ai_meta.get("error") or "未生成"
        lines.append(f"- AI 深度分析：{ai_meta.get('status') or '未运行'}（{err}）")

    lines.append(f"- 详情：{page_url}")
    lines.append("- 说明：规则汇总与 LLM 整理，非预测，不构成投资建议")
    return _truncate_bytes("\n".join(lines), MAX_MESSAGE_BYTES)


def build_wecom_payload(message: str) -> dict[str, Any]:
    return {"msgtype": "markdown", "markdown": {"content": message}}


def build_pushplus_payload(token: str, title: str, message: str) -> dict[str, Any]:
    return {"token": token, "title": title, "content": message, "template": "markdown"}


def build_serverchan_payload(title: str, message: str) -> dict[str, str]:
    return {"title": title, "desp": message}


def send_wecom(webhook_url: str, message: str, timeout: float = 15) -> tuple[bool, str]:
    resp = requests.post(webhook_url, json=build_wecom_payload(message), timeout=timeout)
    if resp.status_code >= 400:
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    data = resp.json() if resp.content else {}
    if isinstance(data, dict) and data.get("errcode") not in (None, 0):
        return False, f"errcode={data.get('errcode')} {data.get('errmsg')}"
    return True, "企业微信群机器人"


def send_pushplus(token: str, title: str, message: str, timeout: float = 15) -> tuple[bool, str]:
    resp = requests.post(
        "https://www.pushplus.plus/send",
        json=build_pushplus_payload(token, title, message),
        timeout=timeout,
    )
    if resp.status_code >= 400:
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    data = resp.json() if resp.content else {}
    if isinstance(data, dict) and str(data.get("code")) not in ("200", "0", "None"):
        return False, f"code={data.get('code')} msg={data.get('msg')}"
    return True, "PushPlus"


def send_serverchan(sendkey: str, title: str, message: str, timeout: float = 15) -> tuple[bool, str]:
    resp = requests.post(
        f"https://sctapi.ftqq.com/{sendkey}.send",
        data=build_serverchan_payload(title, message),
        timeout=timeout,
    )
    if resp.status_code >= 400:
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    data = resp.json() if resp.content else {}
    if isinstance(data, dict) and int(data.get("code") or 0) != 0:
        return False, f"code={data.get('code')} message={data.get('message')}"
    return True, "Server酱"


def notify(message: str, env: dict[str, str] | None = None) -> tuple[str, bool, str]:
    """按环境变量选择通道推送；返回 (状态, 是否成功, 说明)。"""
    env = env if env is not None else os.environ
    title = "每日涨停复盘"
    first_line = message.splitlines()[0].lstrip("# ").strip() if message else title
    if first_line:
        title = first_line
    attempts = []
    webhook = (env.get("WECHAT_WEBHOOK_URL") or env.get("WECOM_WEBHOOK_URL") or "").strip()
    if webhook:
        attempts.append(("wecom", lambda: send_wecom(webhook, message)))
    token = (env.get("PUSHPLUS_TOKEN") or env.get("HBL") or "").strip()
    if token:
        attempts.append(("pushplus", lambda: send_pushplus(token, title, message)))
    sendkey = (env.get("SERVERCHAN_SENDKEY") or "").strip()
    if sendkey:
        attempts.append(("serverchan", lambda: send_serverchan(sendkey, title, message)))
    if not attempts:
        return "skipped", False, "未配置 WECHAT_WEBHOOK_URL / PUSHPLUS_TOKEN / SERVERCHAN_SENDKEY，跳过微信推送"
    errors = []
    for _name, func in attempts:
        try:
            ok, detail = func()
        except Exception as exc:  # noqa: BLE001 - 推送失败不应阻断工作流
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        if ok:
            return "sent", True, detail
        errors.append(detail)
    return "error", False, "；".join(errors)


def should_skip_send(state: dict[str, Any] | None, trade_date: str, force: bool = False) -> bool:
    """同一交易日已成功推送过则跳过。"""
    if force or not trade_date or not isinstance(state, dict):
        return False
    return state.get("last_trade_date") == trade_date and state.get("status") == "sent"


def main() -> None:
    parser = argparse.ArgumentParser(description="推送每日涨停复盘摘要到微信/企业微信")
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parents[2] / "site" / "limitup"), help="产物目录")
    parser.add_argument("--state", default=str(Path(__file__).resolve().parents[2] / "data" / "limitup_notify_state.json"))
    parser.add_argument("--page-url", default=PAGE_URL)
    parser.add_argument("--dry-run", action="store_true", help="只打印推送内容，不实际发送")
    parser.add_argument("--force", action="store_true", help="同一交易日已推送也强制重发")
    args = parser.parse_args()

    root = Path(args.dir)
    report = load_json(root / "limitup.json", {})
    related = load_json(root / "related.json", {})
    ai = load_json(root / "ai_analysis.json", {})
    trade_date = str((report.get("meta") or {}).get("trade_date") or "")
    state_path = Path(args.state)
    state = load_json(state_path, {})
    message = build_message(report, related, ai, page_url=args.page_url)
    if args.dry_run:
        print(message)
        return
    if should_skip_send(state, trade_date, force=args.force):
        print(f"[微信推送] {trade_date} 已推送过，今日不再重复推送（--force 可强制）")
        return
    status, ok, detail = notify(message)
    print(f"[微信推送] 状态={status}：{detail}")
    # 无论成功/跳过/失败都记录状态（不含任何密钥），便于在仓库中排查推送问题
    save_payload = {
        "last_trade_date": trade_date,
        "status": status,
        "detail": detail,
        "channel": detail if status == "sent" else None,
        "attempted_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(save_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = f"\n### 微信推送\n- 状态：{status}\n- 说明：{detail}\n"
    step_summary = __import__("os").environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        try:
            with open(step_summary, "a", encoding="utf-8") as fh:
                fh.write(summary)
        except OSError:
            pass
    if status == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
