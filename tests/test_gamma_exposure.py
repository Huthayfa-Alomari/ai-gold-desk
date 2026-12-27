from datetime import datetime, timedelta, timezone

import pytest

from gamma_exposure import (
    GammaDataError, Option, analyze_options, black76_gamma, black_scholes_gamma,\n    black76_price, implied_volatility_black76,
)


NOW = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
EXP = NOW + timedelta(days=30)


def option(kind="call", dealer="long", strike=2600, oi=100):
    return Option(EXP, strike, kind, oi, 0.20, 100, dealer, 0.04)


@pytest.mark.parametrize("model,fn", [
    ("black76", black76_gamma),
    ("black_scholes", black_scholes_gamma),
])
def test_call_and_put_gamma_are_equal(model, fn):
    assert fn(2600, option("call"), NOW) == pytest.approx(fn(2600, option("put"), NOW))
    result = analyze_options([option()], 2600, NOW, pricing_model=model)
    assert result.pricing_model == model


def test_black76_is_default_for_futures_options():
    result = analyze_options([option()], 2600, NOW)
    assert result.pricing_model == "black76"


def test_dealer_position_controls_gex_sign():
    long = analyze_options([option(dealer="long")], 2600, NOW)
    short = analyze_options([option(dealer="short")], 2600, NOW)
    assert long.net_gex_usd_per_1pct > 0
    assert short.net_gex_usd_per_1pct < 0
    assert long.regime == "POSITIVE_GAMMA"
    assert short.regime == "NEGATIVE_GAMMA"


def test_walls_are_strike_concentrations():
    rows = [
        option("call", "long", 2600, 100),
        option("call", "long", 2650, 400),
        option("put", "short", 2550, 500),
    ]
    result = analyze_options(rows, 2600, NOW)
    assert result.call_wall_strike == 2650
    assert result.put_wall_strike == 2550
    assert result.contract_count == 3


def test_missing_dealer_position_is_rejected():
    row = {
        "expiration_utc": EXP.isoformat(), "strike": 2600,
        "option_type": "call", "open_interest": 100,
        "implied_volatility": 0.2, "multiplier": 100,
    }
    with pytest.raises(GammaDataError, match="dealer_position"):
        analyze_options([row], 2600, NOW)


def test_expired_contracts_are_excluded():
    expired = Option(NOW - timedelta(days=1), 2600, "call", 100, 0.2, 100, "long")
    with pytest.raises(GammaDataError, match="No unexpired"):
        analyze_options([expired], 2600, NOW)


def test_flip_is_none_without_sign_change():
    result = analyze_options([option(dealer="long")], 2600, NOW)
    assert result.gamma_flip is None


def test_invalid_pricing_model_is_rejected():
    with pytest.raises(GammaDataError, match="pricing_model"):
        analyze_options([option()], 2600, NOW, pricing_model="unknown")


def test_non_finite_market_inputs_are_rejected():
    with pytest.raises(GammaDataError, match="Invalid underlying"):
        analyze_options([option()], float("nan"), NOW)
    invalid = Option(EXP, float("nan"), "call", 100, 0.2, 100, "long")
    with pytest.raises(GammaDataError, match="finite"):
        analyze_options([invalid], 2600, NOW)


def test_opposing_positions_net_at_same_strike_for_wall():
    rows = [
        option("call", "long", 2600, 100),
        option("call", "short", 2600, 100),
        option("call", "long", 2650, 10),
    ]
    result = analyze_options(rows, 2600, NOW)
    assert result.call_wall_strike == 2650


def test_black76_implied_volatility_round_trip():
    option_contract = option()
    premium = black76_price(2600, option_contract, NOW, volatility=0.23)
    inferred = implied_volatility_black76(premium, 2600, option_contract, NOW)
    assert inferred == pytest.approx(0.23, abs=1e-7)


def test_black76_implied_volatility_rejects_invalid_bounds():
    with pytest.raises(GammaDataError, match="bounds"):
        implied_volatility_black76(1e9, 2600, option(), NOW)
