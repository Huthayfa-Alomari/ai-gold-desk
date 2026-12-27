from datetime import datetime, timedelta, timezone

import pytest

from gamma_exposure import Option, black76_gamma


def test_black76_gamma_reference_value():
    as_of = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
    option = Option(
        expiration_utc=as_of + timedelta(days=30),
        strike=2600,
        option_type="call",
        open_interest=100,
        implied_volatility=0.20,
        multiplier=100,
        dealer_position="long",
        risk_free_rate=0.04,
    )
    assert black76_gamma(2600, option, as_of) == pytest.approx(0.0026661601, rel=1e-7)
