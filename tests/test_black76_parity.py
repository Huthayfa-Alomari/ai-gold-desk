from datetime import datetime, timedelta, timezone

import pytest

from gamma_exposure import Option, black76_price


def test_black76_put_call_parity():
    now = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
    expiry = now + timedelta(days=45)
    call = Option(expiry, 2580, "call", 10, 0.25, 100, "long", 0.03)
    put = Option(expiry, 2580, "put", 10, 0.25, 100, "long", 0.03)
    call_price = black76_price(2600, call, now)
    put_price = black76_price(2600, put, now)
    discount = __import__("math").exp(-0.03 * 45 / 365)
    assert call_price - put_price == pytest.approx(discount * (2600 - 2580), abs=1e-8)
