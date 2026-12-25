# Test Suite

Run offline (no broker, no Telegram, no LLM keys):

    python -m pytest -q

## Coverage layers

1. **Unit** — settings, timezone/DST math, feature formulas, fib levels,
   message templates, dashboard rendering (incl. HTML escaping).
2. **Contracts** — typed pydantic contracts, geometry and veto invariants.
3. **Strategy** — full Silver Bullet checklist (window, bias, sweep, FVG,
   caps) and Fibonacci zone states.
4. **Risk** — daily limits, baseline persistence and restart recovery,
   drawdown, volume sizing, demo-only.
5. **Execution safety** — dry-run/kill-switch/signal-only/autonomous gating
   with `order_send` provably unreachable.
6. **Approval** — single use, expiry, token and hash integrity, legacy DB
   migration, tampered payloads.
7. **Data integrity** — duplicates, gaps, alignment, future bars,
   freshness with weekend awareness, symbol specs, MTF sync.
8. **Backtest** — no future leak, costs, partial exits, break-even, swap,
   open positions, walk-forward gates, Monte Carlo determinism.
9. **Timezone** — spring-forward/fall-back sessions, daily key resets.
10. **Router/news** — provider fallback, structured output parsing,
    calendar freshness/duplicates/windows.
11. **Integration** — orchestrator gates, dashboard refresh, daily summary.

CI (`.github/workflows/tests.yml`) runs the same suite on Windows Python 3.11
on every push to the feature branch and every PR.
