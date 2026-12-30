"""notify_chase 时间戳守卫测试：旧榜禁止推送。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "limitup"))
import notify_chase  # noqa: E402

TODAY = "2026-12-30"


def _data(**kw):
    base = {
        "trade_date": TODAY,
        "generated_at": "2026-12-30T16:32:35+08:00",
        "stale": False,
        "pool_latest_date": TODAY,
        "predictions": [{"name": "鼎胜新材", "code": "603876", "score": 44.4}],
    }
    base.update(kw)
    return base


def test_fresh_passes():
    assert notify_chase.validate_freshness(_data(), today=TODAY) == []


def test_old_trade_date_blocked():
    errors = notify_chase.validate_freshness(_data(trade_date="2026-12-29"), today=TODAY)
    assert any("trade_date" in e for e in errors)


def test_old_generated_at_blocked():
    errors = notify_chase.validate_freshness(
        _data(generated_at="2026-12-29T23:56:00+08:00"), today=TODAY
    )
    assert any("generated_at" in e for e in errors)


def test_stale_blocked():
    errors = notify_chase.validate_freshness(_data(stale=True), today=TODAY)
    assert any("stale" in e for e in errors)


def test_missing_fields_blocked():
    errors = notify_chase.validate_freshness({}, today=TODAY)
    assert len(errors) == 2
