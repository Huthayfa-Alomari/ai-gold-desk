from datetime import datetime, timezone

import pandas as pd
import pytest

from scanner import build_market_snapshot, facts


def sample_frame(rows=240):
    index = pd.date_range("2026-12-01", periods=rows, freq="h", tz="UTC")
    base = [2500 + i * 0.08 + ((i % 7) - 3) * 0.12 for i in range(rows)]
    return pd.DataFrame(
        {
            "open": [value - 0.15 for value in base],
            "high": [value + 0.45 for value in base],
            "low": [value - 0.50 for value in base],
            "close": base,
        },
        index=index,
    )


def test_scanner_returns_expected_feature_groups_from_closed_candles():
    result = facts(sample_frame())

    assert set(result) == {"trend", "smc", "fibonacci", "price_action", "mean_reversion"}
    assert result["trend"]["close"] is not None
    assert result["trend"]["atr14"] is not None
    assert isinstance(result["smc"]["bull_fvg_3bar"], bool)
    assert 0 <= result["price_action"]["body_pct"] <= 100
    assert result["mean_reversion"]["bb_mid"] is not None


def test_market_snapshot_contract_serializes_timezone_aware_metadata():
    snapshot = build_market_snapshot(
        {"H1": facts(sample_frame())},
        {"available": True, "rating": "neutral"},
        symbol="XAUUSD",
        as_of=datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc),
    )

    assert snapshot["symbol"] == "XAUUSD"
    assert snapshot["source"] == "MT5 closed-candle feature scan"
    assert snapshot["timeframes"]["H1"]["trend"]["close"] is not None
    assert snapshot["as_of"].endswith("+00:00")


def test_market_snapshot_rejects_naive_timestamp():
    with pytest.raises(ValueError):
        build_market_snapshot(
            {"H1": facts(sample_frame())},
            {},
            symbol="XAUUSD",
            as_of=datetime(2026, 12, 25, 12, 0),
        )
