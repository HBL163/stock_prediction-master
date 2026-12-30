#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把涨停追入模型每日预测 Top 榜推送到微信（复用 notify_wechat 的通道）。

通道与 notify_wechat 相同：公众号测试号模板消息 / 企业微信 Webhook /
PushPlus / Server酱，未配置时只打印不报错。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notify_wechat import notify  # noqa: E402

PAGE_URL = "https://hbl163.github.io/stock_prediction-master/limitup/"
TOP_N = 10


def build_message(data: dict) -> str:
    preds = data.get("predictions") or []
    lines = [
        f"## 涨停追入模型预测 {data.get('trade_date', '')}",
        f"模型 {data.get('model_version', '')}｜训练样本 {data.get('train_samples', '')}",
        "",
    ]
    for i, p in enumerate(preds[:TOP_N], 1):
        lines.append(
            f"{i}. **{p.get('name')}({p.get('code')})** 分数{p.get('score')} "
            f"题材:{p.get('theme')} 催化:{p.get('catalyst_type')} 梯队:{p.get('role')}"
        )
    backfill = data.get("backfill") or {}
    if backfill:
        lines.append(
            f"\n历史回补 {backfill.get('done_days')}/{backfill.get('target_days')}天"
            f"（{backfill.get('percent')}%）"
        )
    lines.append(f"\n完整榜单：{PAGE_URL}")
    lines.append("仅供研究，不构成投资建议。")
    return "\n".join(lines)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("site/chase/predictions.json")
    if not path.exists():
        print(f"预测文件不存在，跳过推送：{path}")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("predictions"):
        print("暂无预测数据，跳过推送")
        return
    if data.get("stale"):
        print(f"榜单已过期（trade_date={data.get('trade_date')} pool_latest_date={data.get('pool_latest_date')}），跳过推送，避免把旧榜推给用户")
        return
    message = build_message(data)
    print(message)
    top = "、".join(
        f"{p.get('name')}{p.get('score')}分" for p in (data.get("predictions") or [])[:5]
    )
    mp_fields = {
        "url": PAGE_URL,
        "date": str(data.get("trade_date") or ""),
        "title": "涨停追入模型预测",
        "content": f"Top5：{top}",
        "remark": "完整榜单见页面，仅供研究，不构成投资建议。",
    }
    channel, ok, detail = notify(message, mp_fields=mp_fields)
    print(f"推送通道={channel} 成功={ok} {detail}")
    if channel == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
