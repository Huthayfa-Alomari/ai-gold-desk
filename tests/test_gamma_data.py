from datetime import datetime, timedelta, timezone

import pytest

from gamma_data import SnapshotError, load_snapshot\nfrom gamma_exposure import Option, black76_price


NOW = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)


def write_csv(path, rows):
    header = "snapshot_utc,expiration_utc,strike,option_type,open_interest,implied_volatility,multiplier,dealer_position,source\n"
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


def row(expiry, strike, kind="call", dealer="long", oi=100, snapshot=None):
    snapshot = snapshot or NOW.isoformat()
    return f"{snapshot},{expiry.isoformat()},{strike},{kind},{oi},0.2,100,{dealer},test-fixture"


def test_loads_fresh_single_snapshot(tmp_path):
    path = tmp_path / "chain.csv"
    expiry = NOW + timedelta(days=30)
    write_csv(path, [row(expiry, 2500 + i * 10) for i in range(6)])
    result = load_snapshot(path, 2600, now=NOW)
    assert result.contract_count == 6
    assert result.analysis["regime"] == "POSITIVE_GAMMA"
    assert result.analysis["pricing_model"] == "black76"
    assert result.to_dict()["execution_eligible"] is False


def test_spot_option_model_can_be_selected(tmp_path):
    path = tmp_path / "spot-chain.csv"
    expiry = NOW + timedelta(days=30)
    write_csv(path, [row(expiry, 2500 + i * 10) for i in range(6)])
    result = load_snapshot(path, 2600, now=NOW, pricing_model="black_scholes")
    assert result.analysis["pricing_model"] == "black_scholes"


def test_rejects_stale_snapshot(tmp_path):
    path = tmp_path / "stale.csv"
    old = NOW - timedelta(hours=2)
    expiry = NOW + timedelta(days=30)
    write_csv(path, [row(expiry, 2600, snapshot=old.isoformat()) for _ in range(5)])
    with pytest.raises(SnapshotError, match="Stale snapshot"):
        load_snapshot(path, 2600, now=NOW, max_age_seconds=1800)


def test_rejects_mixed_snapshot_times(tmp_path):
    path = tmp_path / "mixed.csv"
    expiry = NOW + timedelta(days=30)
    write_csv(path, [
        row(expiry, 2600),
        row(expiry, 2610, snapshot=(NOW - timedelta(minutes=1)).isoformat()),
    ])
    with pytest.raises(SnapshotError, match="same snapshot timestamp"):
        load_snapshot(path, 2600, now=NOW, min_contracts=1)


def test_rejects_missing_dealer_position_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "snapshot_utc,expiration_utc,strike,option_type,open_interest,implied_volatility,multiplier\n",
        encoding="utf-8",
    )
    with pytest.raises(SnapshotError, match="Missing columns"):
        load_snapshot(path, 2600, now=NOW)


def test_rejects_insufficient_contracts(tmp_path):
    path = tmp_path / "small.csv"
    expiry = NOW + timedelta(days=30)
    write_csv(path, [row(expiry, 2600)])
    with pytest.raises(SnapshotError, match="Insufficient active contracts"):
        load_snapshot(path, 2600, now=NOW, min_contracts=5)


def test_bid_ask_quotes_can_supply_iv_when_iv_column_is_absent(tmp_path):
    path = tmp_path / "quotes.csv"
    expiry = NOW + timedelta(days=30)
    option = Option(expiry, 2600, "call", 100, 0.20, 100, "long", 0.04)
    premium = black76_price(2600, option, NOW, volatility=0.20)
    header = "snapshot_utc,expiration_utc,strike,option_type,open_interest,bid_price,ask_price,multiplier,dealer_position,risk_free_rate,source\\n"
    rows = [
        f"{NOW.isoformat()},{expiry.isoformat()},2600,call,100,{premium - 0.01},{premium + 0.01},100,long,0.04,test-feed"
        for _ in range(6)
    ]
    path.write_text(header + "\\n".join(rows) + "\\n", encoding="utf-8")
    result = load_snapshot(path, 2600, now=NOW)
    assert result.contract_count == 6
    assert result.analysis["pricing_model"] == "black76"
