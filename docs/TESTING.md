# Test Suite

Run offline (no broker, no Telegram, no LLM keys):

    python -m pytest -q

## Coverage layers

1. **Unit** — settings, timezone/DST math, feature formulas, fib levels,
   message templates, dashboard rendering (incl. HTML escaping).
2. **Contracts** — typed pydantic contracts, geometry and veto invariants.
3. **Strategy** — full Silver Bullet checklist (window, bias, sweep, FVG,
   caps) and Fibonacci zone states.
4. **Risk** — daily limits, ACCOUNT-SCOPED baseline persistence and restart
   recovery (account switching, legacy migration, concurrent creation,
   corrupted state), drawdown, volume sizing, demo-only.
5. **Execution safety** — dry-run/kill-switch/signal-only/autonomous gating
   with `order_send` provably unreachable.
6. **Approval** — single use, expiry, token and hash integrity, legacy DB
   migration, tampered payloads, concurrent approval race, Telegram callback
   authorization (identity, invalid data, audit events without tokens).
7. **Data integrity** — duplicates, gaps, alignment, future bars,
   freshness with weekend/holiday awareness, symbol specs, MTF sync,
   timeframe-aware D1/W1 continuity (missing weekday/week, broker offset,
   DST flags, calendar holidays).
8. **Backtest** — no future leak, costs, partial exits, break-even, swap,
   open positions, walk-forward gates, Monte Carlo determinism.
9. **Timezone** — spring-forward/fall-back sessions, daily key resets.
10. **Router/news** — provider fallback, structured output parsing,
    calendar freshness/duplicates/windows.
11. **Integration** — orchestrator gates, dashboard refresh, daily summary.
12. **GEX** — Black-76/Black-Scholes pricing, IV inversion, snapshot validation, exposure scaling, report freshness and read-only committee integration.
13. **End-to-end safety** — mocked Paper Flow through committee, Telegram approval, RiskManager and ExecutionGateway dry-run; rejection tests assert MT5 `order_send` is not reached.

The latest fully verified integrated PR head passed 267 Python tests and 40 GEX tests. A fresh full-suite run is triggered on `main` after the merge; use the repository Actions page for its final result.

CI (`.github/workflows/tests.yml`) runs the same suite on Windows Python 3.11
on every push to `main` or `feat/**`, and every PR targeting `main`.
