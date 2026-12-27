"""Scenario-based options gamma exposure analytics.

This module deliberately requires dealer_position for every option row.
Open interest alone does not reveal whether dealers are long or short gamma.
Exposure is reported in USD per 1% underlying move (spot^2 * gamma * OI * multiplier * 1%).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import erf, exp, log, pi, sqrt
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
    spot: float
    as_of_utc: str
    contract_count: int
    net_gex_usd_per_1pct: float
    positive_gex_usd_per_1pct: float
    negative_gex_usd_per_1pct: float
    regime: str
    gamma_flip: float | None
    nearest_call_wall: float | None
    nearest_put_wall: float | None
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
    if item.strike <= 0 or item.open_interest < 0 or item.multiplier <= 0:
        raise GammaDataError("Strike/multiplier must be positive and OI cannot be negative.")
    if not 0 < item.implied_volatility <= 5:
        raise GammaDataError("implied_volatility must be decimal annualized volatility (0, 5].")
    if not -0.1 <= item.risk_free_rate <= 1:
        raise GammaDataError("risk_free_rate must be a decimal between -0.1 and 1.")
    return item


def black_scholes_gamma(spot: float, option: Option, as_of: datetime) -> float:
    """Return per-underlying-unit Black-Scholes gamma; calls and puts share gamma."""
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


def _contract_gex(spot: float, option: Option, as_of: datetime) -> float:
    sign = 1.0 if option.dealer_position == "long" else -1.0
    gamma = black_scholes_gamma(spot, option, as_of)
    return sign * gamma * option.open_interest * option.multiplier * spot * spot * 0.01


def _flip_level(options: list[Option], spot: float, as_of: datetime,
                range_pct: float, grid_points: int) -> float | None:
    lo, hi = spot * (1 - range_pct), spot * (1 + range_pct)
    xs = [lo + (hi - lo) * i / (grid_points - 1) for i in range(grid_points)]
    ys = [sum(_contract_gex(x, o, as_of) for o in options) for x in xs]
    crossings = []
    for i in range(len(xs) - 1):
        if ys[i] == 0:
            crossings.append(xs[i])
        elif ys[i] * ys[i + 1] < 0:
            # Linear interpolation between adjacent repriced grid points.
            crossings.append(xs[i] + (xs[i + 1] - xs[i]) *
                             abs(ys[i]) / (abs(ys[i]) + abs(ys[i + 1])))
    return min(crossings, key=lambda x: abs(x - spot)) if crossings else None


def analyze_options(
    rows: Iterable[Option | Mapping],
    spot: float,
    as_of: datetime | None = None,
    *,
    flip_range_pct: float = 0.15,
    grid_points: int = 201,
) -> GammaResult:
    """Analyze a timestamped options snapshot using explicit dealer-position scenarios."""
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        raise GammaDataError("as_of must be timezone-aware.")
    if spot <= 0 or not 0 < flip_range_pct <= 1 or grid_points < 3:
        raise GammaDataError("Invalid spot, flip range, or grid resolution.")

    options = [_coerce_option(row) for row in rows]
    options = [o for o in options if o.expiration_utc > as_of and o.open_interest > 0]
    if not options:
        raise GammaDataError("No unexpired option contracts with positive open interest.")

    by_strike: dict[tuple[str, float], float] = {}
    positive = negative = 0.0
    for option in options:
        value = _contract_gex(spot, option, as_of)
        if value >= 0:
            positive += value
        else:
            negative += value
        key = (option.option_type, option.strike)
        by_strike[key] = by_strike.get(key, 0.0) + abs(value)

    call_strikes = [(strike, value) for (kind, strike), value in by_strike.items()
                    if kind == "call"]
    put_strikes = [(strike, value) for (kind, strike), value in by_strike.items()
                   if kind == "put"]
    call_wall = max(call_strikes, key=lambda x: x[1])[0] if call_strikes else None
    put_wall = max(put_strikes, key=lambda x: x[1])[0] if put_strikes else None
    net = positive + negative
    flip = _flip_level(options, spot, as_of, flip_range_pct, grid_points)
    regime = "POSITIVE_GAMMA" if net > 0 else "NEGATIVE_GAMMA" if net < 0 else "NEUTRAL_GAMMA"

    return GammaResult(
        spot=round(spot, 8),
        as_of_utc=as_of.astimezone(timezone.utc).isoformat(),
        contract_count=len(options),
        net_gex_usd_per_1pct=round(net, 2),
        positive_gex_usd_per_1pct=round(positive, 2),
        negative_gex_usd_per_1pct=round(negative, 2),
        regime=regime,
        gamma_flip=round(flip, 8) if flip is not None else None,
        nearest_call_wall=round(call_wall, 8) if call_wall is not None else None,
        nearest_put_wall=round(put_wall, 8) if put_wall is not None else None,
        data_quality="SCENARIO_BASED",
        assumptions=(
            "Dealer long/short positioning is an explicit input; it is not inferred from open interest.",
            "Black-Scholes gamma is an approximation; American exercise, volatility skew and surface dynamics are not modeled.",
            "Walls are strike-level absolute gamma concentration, not guaranteed support/resistance.",
            "GEX is USD exposure for a 1% underlying move using the supplied contract multiplier.",
        ),
    )
