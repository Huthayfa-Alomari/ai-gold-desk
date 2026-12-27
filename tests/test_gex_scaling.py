from datetime import datetime, timedelta, timezone

import pytest

from gamma_exposure import Option, analyze_options


AS_OF = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
EXPIRY = AS_OF + timedelta(days=30)


def make_option(open_interest):
    return Option(EXPIRY, 2600, "call", open_interest, 0.20, 100, "short", 0.04)


def test_gex_scales_linearly_with_open_interest():
    one = analyze_options([make_option(100)], 2600, AS_OF)
    two = analyze_options([make_option(200)], 2600, AS_OF)
    assert two.net_gex_usd_per_1pct == pytest.approx(
        2 * one.net_gex_usd_per_1pct, rel=1e-8
    )
