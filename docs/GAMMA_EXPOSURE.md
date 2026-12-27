# Gamma Exposure (GEX) — integration foundation

## Scope

This module provides deterministic, offline calculations for an options-chain snapshot. It does **not** fetch live options data and does not infer dealer positioning from open interest.

## Input contract

Each CSV/record row must provide:

| Field | Meaning |
|---|---|
| expiration_utc | ISO-8601 expiry timestamp with timezone |
| strike | Option strike |
| option_type | `call` or `put` |
| open_interest | Open contracts |
| implied_volatility | Annualized decimal IV (e.g. 0.20 = 20%) |
| multiplier | Contract multiplier (e.g. 100 for many equity options; use the actual contract specification) |
| dealer_position | `long` or `short`, sourced from a defensible positioning dataset or explicit scenario |
| risk_free_rate | Optional annualized decimal rate |

The caller must also supply the underlying spot and timezone-aware snapshot timestamp.

## Method

- Black-Scholes gamma is repriced at each candidate spot.
- Contract exposure is signed by the explicit dealer-position field:
  `dealer_sign × gamma × open_interest × multiplier × spot² × 0.01`.
- Net GEX is reported in USD per 1% spot move.
- Gamma flip is estimated by scanning a configurable spot range and interpolating a net-GEX zero crossing.
- Call/put walls are the strikes with the largest absolute gamma concentration within their respective option type.

## Critical limitations

1. Open interest is not directional and does not reveal dealer inventory. Never manufacture `dealer_position` from call/put labels.
2. A gamma flip is only meaningful for the supplied option universe, timestamp, IV assumptions and dealer-position scenario.
3. Black-Scholes is an approximation. It does not model American exercise, volatility skew/smile dynamics, discrete hedging, or changes in positioning.
4. Call/put walls are concentration levels, not guaranteed price barriers.
5. COMEX gold options and XAUUSD spot are related but not identical instruments. Contract multipliers, expiry conventions, settlement and underlying mapping must be verified before using GC options to contextualize broker XAUUSD.
6. No GEX value should affect trade authorization until a validated live data adapter, freshness checks, coverage checks and out-of-sample testing exist.

## Current integration status

This is an isolated analytics foundation. It is intentionally not connected to the live signal decision or MT5 order path. The repository currently has a mismatch between the flat file tree and package imports documented in README/main.py; resolve that separately before wiring this module into the runtime.

## Validation

Run:

```bash
python -m pytest tests/test_gamma_exposure.py
```
