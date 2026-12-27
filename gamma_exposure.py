"""Scenario-based options gamma exposure analytics.

For COMEX options on Gold futures, use Black-76 with the futures price as
underlying_price. Black-Scholes is available for spot-underlying options.
Dealer positioning must be explicit: open interest alone is not directional.
GEX is USD exposure for a 1% move in the supplied underlying.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import erf, exp, isfinite, log, pi, sqrt
from typing import Iterable, Mapping


class GammaDataError(ValueError):
    """Raised when an option-chain snapshot is incomplete or invalid."""


@dataclass(frozen=True)
class Option:
    expiration_utc: datetime
    strike: float
    option_type: str
    open_interest: float
    implied_volatility: float
    multiplier: float
    dealer_position: str
    risk_free_rate: float = 0.0


@dataclass(frozen=True)
class GammaResult:
    underlying_price: float
    pricing_model: str
    as_of_utc: str
    contract_count: int
    net_gex_usd_per_1pct: float
    positive_gex_usd_per_1pct: float
    negative_gex_usd_per_1pct: float
    regime: str
    gamma_flip: float | None
    call_wall_strike: float | None
    put_wall_strike: float | None
    data_quality: str
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _normal_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def _year_fraction(expiration: datetime, as_of: datetime) -> float:
    if expiration.tzinfo is None or as_of.tzinfo is None:
        raise GammaDataError("All timestamps must be timezone-aware.")
    return (expiration - as_of).total_seconds() / (365.0 * 24 * 60 * 60)


def _coerce_option(row: Option | Mapping) -> Option:
    if isinstance(row, Option):
        item = row
    else:
        try:
            expiration = row["expiration_utc"]
            if isinstance(expiration, str):
                expiration = datetime.fromisoformat(expiration.replace("Z", "+00:00"))
            item = Option(
                expiration_utc=expiration,
                strike=float(row["strike"]),
                option_type=str(row["option_type"]).lower(),
                open_interest=float(row["open_interest"]),
                implied_volatility=float(row["implied_volatility"]),
                multiplier=float(row.get("multiplier", 100)),
                dealer_position=str(row["dealer_position"]).lower(),
                risk_free_rate=float(row.get("risk_free_rate", 0.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GammaDataError(f"Invalid option row: {exc}") from exc

    if item.expiration_utc.tzinfo is None:
        raise GammaDataError("expiration_utc must include a timezone.")
    if item.option_type not in ("call", "put"):
        raise GammaDataError("option_type must be 'call' or 'put'.")
    if item.dealer_position not in ("long", "short"):
        raise GammaDataError("dealer_position must be explicitly 'long' or 'short'.")
    if not all(isfinite(x) for x in (item.strike, item.open_interest, item.multiplier,
                                     item.implied_volatility, item.risk_free_rate)):
        raise GammaDataError("All numeric option fields must be finite.")
    if item.strike <= 0 or item.open_interest < 0 or item.multiplier <= 0:
        raise GammaDataError("Strike/multiplier must be positive and OI cannot be negative.")
    if not 0 < item.implied_volatility <= 5:
        raise GammaDataError("implied_volatility must be decimal annualized volatility (0, 5].")
    if not -0.1 <= item.risk_free_rate <= 1:
        raise GammaDataError("risk_free_rate must be a decimal between -0.1 and 1.")
    return item


def black_scholes_gamma(spot: float, option: Option, as_of: datetime) -> float:
    """Black-Scholes gamma per spot-price unit for spot-underlying options."""
    if spot <= 0:
        raise GammaDataError("spot must be positive.")
    t = _year_fraction(option.expiration_utc, as_of)
    if t <= 0:
        return 0.0
    sigma = option.implied_volatility
    root_t = sqrt(t)
    d1 = (log(spot / option.strike) +
          (option.risk_free_rate + 0.5 * sigma * sigma) * t) / (sigma * root_t)
    return exp(-option.risk_free_rate * t) * _normal_pdf(d1) / (spot * sigma * root_t)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black76_price(futures_price: float, option: Option, as_of: datetime,
                  volatility: float | None = None) -> float:
    """European Black-76 option premium per underlying unit."""
    if futures_price <= 0:
        raise GammaDataError("futures_price must be positive.")
    t = _year_fraction(option.expiration_utc, as_of)
    if t <= 0:
        intrinsic = max(futures_price - option.strike, 0.0) if option.option_type == "call" else max(option.strike - futures_price, 0.0)
        return intrinsic
    sigma = volatility if volatility is not None else option.implied_volatility
    if not isfinite(sigma) or sigma <= 0:
        raise GammaDataError("volatility must be finite and positive.")
    root_t = sqrt(t)
    d1 = (log(futures_price / option.strike) + 0.5 * sigma * sigma * t) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    discount = exp(-option.risk_free_rate * t)
    if option.option_type == "call":
        return discount * (futures_price * _normal_cdf(d1) - option.strike * _normal_cdf(d2))
    return discount * (option.strike * _normal_cdf(-d2) - futures_price * _normal_cdf(-d1))


def implied_volatility_black76(
    option_price: float,
    futures_price: float,
    option: Option,
    as_of: datetime,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 120,
) -> float:
    """Infer annualized IV from a per-unit option premium using bisection."""
    if not all(isfinite(x) for x in (option_price, futures_price, tolerance)) or option_price <= 0 or futures_price <= 0 or tolerance <= 0:
        raise GammaDataError("option_price, futures_price and tolerance must be finite and positive.")
    t = _year_fraction(option.expiration_utc, as_of)
    if t <= 0:
        raise GammaDataError("Cannot infer IV for an expired option.")
    discount = exp(-option.risk_free_rate * t)
    if option.option_type == "call":
        lower, upper = discount * max(futures_price - option.strike, 0.0), discount * futures_price
    else:
        lower, upper = discount * max(option.strike - futures_price, 0.0), discount * option.strike
    if option_price <= lower + tolerance or option_price >= upper - tolerance:
        raise GammaDataError("Option premium is outside Black-76 IV bounds or too close to intrinsic/upper bound.")

    lo, hi = 1e-6, 5.0
    low_price = black76_price(futures_price, option, as_of, lo)
    high_price = black76_price(futures_price, option, as_of, hi)
    if option_price < low_price - tolerance or option_price > high_price + tolerance:
        raise GammaDataError("Option premium cannot be represented within the supported IV range.")
    for _ in range(max_iterations):
        mid = (lo + hi) / 2.0
        value = black76_price(futures_price, option, as_of, mid)
        if abs(value - option_price) <= tolerance:
            return mid
        if value < option_price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def black76_gamma(futures_price: float, option: Option, as_of: datetime) -> float:
    """Black-76 gamma per futures-price unit for options on futures contracts."""
    if futures_price <= 0:
        raise GammaDataError("futures_price must be positive.")
    t = _year_fraction(option.expiration_utc, as_of)
    if t <= 0:
        return 0.0
    sigma = option.implied_volatility
    root_t = sqrt(t)
    d1 = (log(futures_price / option.strike) + 0.5 * sigma * sigma * t) / (sigma * root_t)
    discount = exp(-option.risk_free_rate * t)
    return discount * _normal_pdf(d1) / (futures_price * sigma * root_t)


def _contract_gex(underlying_price: float, option: Option, as_of: datetime,
                  pricing_model: str) -> float:
    sign = 1.0 if option.dealer_position == "long" else -1.0
    if pricing_model == "black76":
        gamma = black76_gamma(underlying_price, option, as_of)
    else:
        gamma = black_scholes_gamma(underlying_price, option, as_of)
    return sign * gamma * option.open_interest * option.multiplier * underlying_price**2 * 0.01


def _flip_level(options: list[Option], underlying_price: float, as_of: datetime,
                range_pct: float, grid_points: int, pricing_model: str) -> float | None:
    lo, hi = underlying_price * (1 - range_pct), underlying_price * (1 + range_pct)
    xs = [lo + (hi - lo) * i / (grid_points - 1) for i in range(grid_points)]
    ys = [sum(_contract_gex(x, o, as_of, pricing_model) for o in options) for x in xs]
    crossings = []
    for i in range(len(xs) - 1):
        if ys[i] == 0:
            crossings.append(xs[i])
        elif ys[i] * ys[i + 1] < 0:
            crossings.append(xs[i] + (xs[i + 1] - xs[i]) *
                             abs(ys[i]) / (abs(ys[i]) + abs(ys[i + 1])))
    return min(crossings, key=lambda x: abs(x - underlying_price)) if crossings else None


def analyze_options(
    rows: Iterable[Option | Mapping],
    spot: float,
    as_of: datetime | None = None,
    *,
    pricing_model: str = "black76",
    flip_range_pct: float = 0.15,
    grid_points: int = 201,
) -> GammaResult:
    """Analyze a timestamped options snapshot with explicit dealer-position scenarios.

    pricing_model='black76' is the default for options on futures (e.g. COMEX OG).
    Use pricing_model='black_scholes' only for options on a spot underlying.
    """
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        raise GammaDataError("as_of must be timezone-aware.")
    if pricing_model not in ("black76", "black_scholes"):
        raise GammaDataError("pricing_model must be 'black76' or 'black_scholes'.")
    if not isfinite(spot) or not isfinite(flip_range_pct) or spot <= 0 or not 0 < flip_range_pct <= 1 or grid_points < 3:
        raise GammaDataError("Invalid underlying price, flip range, or grid resolution.")

    options = [_coerce_option(row) for row in rows]
    options = [o for o in options if o.expiration_utc > as_of and o.open_interest > 0]
    if not options:
        raise GammaDataError("No unexpired option contracts with positive open interest.")

    by_strike: dict[tuple[str, float], float] = {}
    positive = negative = 0.0
    for option in options:
        value = _contract_gex(spot, option, as_of, pricing_model)
        if value >= 0:
            positive += value
        else:
            negative += value
        key = (option.option_type, option.strike)
        by_strike[key] = by_strike.get(key, 0.0) + value

    call_strikes = [(strike, value) for (kind, strike), value in by_strike.items()
                    if kind == "call"]
    put_strikes = [(strike, value) for (kind, strike), value in by_strike.items()
                   if kind == "put"]
    call_wall = max(call_strikes, key=lambda x: abs(x[1]))[0] if call_strikes else None
    put_wall = max(put_strikes, key=lambda x: abs(x[1]))[0] if put_strikes else None
    net = positive + negative
    flip = _flip_level(options, spot, as_of, flip_range_pct, grid_points, pricing_model)
    regime = "POSITIVE_GAMMA" if net > 0 else "NEGATIVE_GAMMA" if net < 0 else "NEUTRAL_GAMMA"

    return GammaResult(
        underlying_price=round(spot, 8),
        pricing_model=pricing_model,
        as_of_utc=as_of.astimezone(timezone.utc).isoformat(),
        contract_count=len(options),
        net_gex_usd_per_1pct=round(net, 2),
        positive_gex_usd_per_1pct=round(positive, 2),
        negative_gex_usd_per_1pct=round(negative, 2),
        regime=regime,
        gamma_flip=round(flip, 8) if flip is not None else None,
        call_wall_strike=round(call_wall, 8) if call_wall is not None else None,
        put_wall_strike=round(put_wall, 8) if put_wall is not None else None,
        data_quality="SCENARIO_BASED",
        assumptions=(
            "Dealer long/short positioning is an explicit input; it is not inferred from open interest.",
            "Black-76 is used for options on futures; Black-Scholes is an alternative for spot-underlying options.",
            "American exercise, volatility skew/smile dynamics, discrete hedging and changing positions are not modeled.",
            "Call/put walls are strike-level absolute gamma concentrations, not guaranteed support/resistance.",
            "GEX is USD exposure for a 1% move in the supplied underlying using the supplied contract multiplier.",
        ),
    )
