# Gamma Exposure (GEX) — integration foundation

## Scope

This module calculates scenario-based GEX from a timestamped options-chain snapshot. It does **not** fetch live options data and does not infer dealer positioning from open interest.

## Gold instrument and pricing model

For COMEX Gold options (product code **OG**) on Gold futures, use **Black-76** and the matching Gold futures price as the underlying input. CME lists the standard Gold futures option contract unit as **100 troy ounces**; use the contract multiplier from the exact instrument specification and do not assume all related products have the same multiplier.

Do not feed XAUUSD spot directly into a GC/OG futures-options chain. Gold futures and broker XAUUSD spot are related but distinct underlyings. A future adapter must map the option series to its underlying futures contract and timestamp; any spot/futures basis conversion must be explicit and measured.

Black-Scholes remains available only for options whose underlying is spot.

## Input contract

Each CSV/record row must provide:

| Field | Meaning |
|---|---|
| snapshot_utc | ISO-8601 timestamp of the chain snapshot, with timezone |
| expiration_utc | ISO-8601 option expiry timestamp, with timezone |
| strike | Option strike in the same price units as the underlying |
| option_type | `call` or `put` |
| open_interest | Open contracts |
| implied_volatility | Optional annualized decimal IV (e.g. 0.20 = 20%); if blank/absent, both bid_price and ask_price are required and IV is inferred with Black-76 |
| multiplier | Contract multiplier from the exact instrument specification |
| dealer_position | `long` or `short`, from a defensible positioning source or explicit scenario |
| bid_price / ask_price | Optional option premiums per underlying unit; provide both when IV is absent |\n| source | Optional consistent source label |
| risk_free_rate | Optional annualized decimal rate |

The caller must also supply the matching underlying price. The CLI defaults to Black-76.

## Method

- Black-76 gamma is the default for options on futures; Black-Scholes is selectable for spot-underlying options.
- Contract exposure is signed by explicit dealer-position input:
  `dealer_sign × gamma × open_interest × multiplier × underlying² × 0.01`.
- Net GEX is reported in USD per 1% move in the supplied underlying.
- Gamma flip is estimated by scanning a configurable underlying-price range and interpolating a net-GEX zero crossing.
- Call/put walls are the strikes with the largest absolute net dealer GEX within their respective option type; opposing dealer-position inputs at the same strike offset.

## Implied volatility from quotes

If a chain provider supplies bid/ask prices but not pre-calculated IV, the CSV adapter uses the bid/ask midpoint and a Black-76 bisection solver to infer annualized IV. This is available only with `pricing_model=black76`. Reject crossed/invalid markets and premiums outside model bounds; do not substitute last-trade prices for a current two-sided quote without explicitly labeling the resulting snapshot as stale or indicative.

## Data availability

CME's official options analytics page describes Greeks/IV snapshots refreshed every five minutes and five years of historical data. However, the public page currently marks REST API access as “Coming soon”; treat it as a future provider integration, not an active free endpoint. CME public gold options quote pages show delayed market data, and volume/open-interest downloads require an account.\n\nDatabento is a viable provider candidate for COMEX options-on-futures data. Its options product page says it does not provide pre-calculated IV/Greeks, so this project must derive IV from bid/ask and calculate Greeks. Published pricing describes historical pay-as-you-go access and a Standard live plan at $199/month; pricing and exchange licensing must be rechecked before any paid connection. The current CSV adapter is intentionally provider-neutral and does not make API calls.

## Local CLI

After placing a real, timestamped chain snapshot in the CSV format, run:

```bash
python tools/analyze_gex_snapshot.py --csv data/options_snapshot.csv --underlying-price 2600 --pricing-model black76 --max-age-minutes 30 --min-contracts 5
```

Use the matching COMEX Gold futures price for an OG chain. The `--spot` flag remains as a compatibility alias, but `--underlying-price` is preferred because the default model is Black-76.

## Critical limitations

1. Open interest is not directional and does not reveal dealer inventory. Never manufacture `dealer_position` from call/put labels or OI alone.
2. A gamma flip is meaningful only for the supplied option universe, timestamp, IV assumptions, model and dealer-position scenario.
3. Black-76/Black-Scholes gamma are model outputs. American exercise, volatility surface dynamics, discrete hedging, customer/dealer inventory and changing positions are not fully modeled.
4. Call/put walls are concentration levels based on net scenario GEX, not guaranteed support/resistance.
5. COMEX options positioning cannot be treated as exact dealer positioning in OTC XAUUSD.
6. No GEX value should affect trade authorization until a validated data provider, freshness/coverage checks, underlying mapping and out-of-sample testing exist.

## Current integration status

The calculator, strict CSV snapshot loader and CLI are isolated from the live signal decision and MT5 order path. The repository's existing main.py imports package paths that do not exist in the current flat tree; reconcile that project structure before connecting GEX to the live AI meeting.

## Validation

Run:

```bash
python -m pytest tests/test_gamma_exposure.py tests/test_gamma_data.py
```


## Read-only committee integration

The optional `GEX_REPORT_PATH` setting points to a JSON report produced by `tools/analyze_gex_snapshot.py`. `gamma_integration.py` revalidates its timestamp on each research cycle, accepts only scenario-based Black-76 futures analytics, and exposes a strict whitelist of fields to the committee. Missing, stale, malformed, non-finite, or non-Black-76 reports are marked unavailable; they do not block the ordinary analysis path. Every accepted report carries `execution_eligible=false`. The GEX payload is research evidence only and is not connected to the risk manager or execution gateway. Set `GEX_MAX_AGE_SECONDS` to the maximum allowed age (default 1800 seconds).
