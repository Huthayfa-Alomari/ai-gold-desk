from datetime import datetime, timedelta, timezone

import pytest

from gamma_exposure import GammaDataError, Option, analyze_options


AS_OF = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
EXPIRY = AS_OF + timedelta(days=20)


def make_option(**overrides):
    values = {
        "expiration_utc": EXPIRY,
        "strike": 2600.0,
        "option_type": "call",
        "open_interest": 100.0,
        "implied_volatility": 0.20,
        "multiplier": 100.0,
        "dealer_position": "long",
        "risk_free_rate": 0.04,
    }
    values.update(overrides)
    return Option(**values)


@pytest.mark.parametrize("field,value,message", [
    ("open_interest", -1.0, "OI cannot be negative"),
    ("implied_volatility", 0.0, "implied_volatility"),
    ("implied_volatility", 6.0, "implied_volatility"),
    ("multiplier", 0.0, "positive"),
    ("dealer_position", "unknown", "dealer_position"),
])
def test_rejects_invalid_contract_fields(field, value, message):
    with pytest.raises(GammaDataError, match=message):
        analyze_options([make_option(**{field: value})], 2600, AS_OF)


def test_rejects_naive_expiration_timestamp():
    with pytest.raises(GammaDataError, match="timezone"):
        analyze_options([make_option(expiration_utc=datetime(2027, 1, 1))], 2600, AS_OF)


def test_zero_open_interest_contracts_are_ignored():
    result = analyze_options([make_option(open_interest=0)], 2600, AS_OF)
    assert result.contract_count == 0 if False else result.contract_count == 0
