# AI Gold Desk — Architecture Audit

**Audit date:** 2026-12-25 (refreshed)
**Audited branch:** `feat/three-operating-modes`
**Current code line:** timezone engine, market-data integrity, feature engine, strategy framework, eight-specialist committee with research evidence, risk baselines, managed backtest lifecycle, research stack (walk-forward / Monte Carlo / Time Machine / calibration), LLM router, calendar providers, dashboard, messages, orchestrator integration
**Pull request:** [#1](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/1) — open, draft, not merged
**Delivery report:** [DELIVERY_REPORT.md](DELIVERY_REPORT.md)

## 1. Scope and safety

This is a repository/code and CI review plus offline test evidence. No connection to the user's MT5 terminal, Telegram bot, or local Ollama instance was attempted. No broker order was sent and no live-market or Demo execution test is implied.

The required operating defaults remain:

```yaml
mode: signal_only
dry_run: true
kill_switch: true
autonomous_enabled: false
demo_only: true
```

## 2. Implemented foundations

### Decision and data contracts
- `contracts.py` versioned typed contracts for MarketSnapshot, AgentReportContract, TradeProposal, RiskDecision, SimulationResult, FinalDecision with directional geometry, expiry ordering, explicit rejection reasons, and no actionable decision after a Red Team block or Risk veto.
- `committee.py` runs eight specialists + debate + Red Team + CTO; the quantitative researcher school consumes the `research` evidence dict; malformed proposals fail closed to WAIT.

### Timezone and sessions (previously a P1 gap — closed)
- `timezones.py` distinguishes UTC, broker-server time (fixed configurable offset), New York time (IANA tz database, DST-correct) and Amman display time. Silver Bullet windows and session bounds are NY-local; daily counters reset at NY midnight; broker-day alignment for the risk limits. Regression tests cover the 2026 spring-forward and fall-back transitions.

### Market-data integrity (previously P1 gaps — closed)
- Duplicate candles rejected; future timestamps rejected; intraday grid alignment enforced; continuity gaps only accepted as weekend closure; timeframe-scaled freshness with weekend relaxation; symbol specification validation at connect; reconnect recovery; multi-timeframe synchronization validated before analysis.

### Market scanner and features (previously partial — expanded)
- `scanner.py` feature formulas plus `features.py`: fractal swings, BOS/CHoCH, HH/HL/LH/LL, equal levels, liquidity sweeps, FVG zones with fill status, order blocks with mitigation, premium/discount, session statistics (PDH/PDL/PWH/PWL/Asia/London/NY), RSI/ATR-regime/momentum indicators, fib golden-pocket features. Session features are bucketed by the DST-correct NY day.

### Risk and execution controls
- `execution.py` remains the sole `mt5.order_send` caller.
- Daily limits filter by EA magic and symbol, include realized + floating P/L, count unique position IDs, fail closed on missing metadata and non-finite state.
- **New:** daily equity baseline persisted per broker day with restart recovery; conservative effective loss (deals-based or baseline-to-equity); persistent equity high-water mark with a max-drawdown veto; daily counters roll at broker midnight.
- Actual risk cash and percentage derive from `mt5.order_calc_profit`; the typed proposal↔plan binding is enforced before approval is requested.

### Strategy framework (new)
- `strategies/` typed signals with TP1/2/3, partial ratios 50/30/20, break-even rule, session binding and zone-alert semantics. Silver Bullet MGD implements the full §8A checklist; Fibonacci retracement implements §8B with D1/H4/M15 alignment. Strategies produce evidence only; they never execute.

### Backtest and research (previously P1/P2 gaps — closed)
- `engine.run_managed` models the full position lifecycle: partial exits, break-even after TP1, daily swap, per-partial commission, per-exit audit rows and position aggregation.
- `walkforward.py` (chronological folds, minimum-sample gates, Wilson CIs, overfit detection), `montecarlo.py` (seeded bootstrap, drawdown distribution, risk of ruin), `time_machine.py` (point-in-time replay with stored experiments), `performance.py` (metrics with CIs, session breakdown, committee calibration, veto quality).

### Model routing and news (new)
- `llm_router.py`: Ollama first, optional OpenAI-compatible fallback, health checks, retry/backoff, schema-validated structured output, secrets only from environment.
- `news.py`: calendar providers with freshness, duplicate and window checks; fail-closed. `main.near_news` delegates to the provider.

### Operator experience (new)
- `dashboard.py` read-only HTML status page (market, structure, liquidity, fib, FVG, news risk, agents, decision, risk state, performance, health, audit tail) refreshed every cycle; HTML-escaped, no credentials.
- `messages.py` pure templates (expiry, health alerts, daily digest) wired into the main loop; DataError-driven reconnect; daily digest once per broker day.

## 3. Current CI status and regression

- The suite grew from 61 tests (start of this work line) to **165 offline tests**, all passing locally on Python 3.12 before each push; CI runs them on Windows Python 3.11.
- Push-corruption incidents (an approval UPDATE SQL typo; a veto-quality parameter name) were caught by re-running the suite on the pushed tree, fixed immediately (`a4a41fc`, `6f593f9`), and remain covered by regression tests.
- One wall-clock-dependent test (midweek gap) was made deterministic with fixed timestamps and an explicit `now_ts`.

## 4. Remaining engineering risks

| Priority | Gap | Required work |
|---|---|---|
| P2 | Agent calibration in production | Calibration/veto-quality functions exist (`performance.py`) but need real decision/outcome records accumulated during demo forward testing before they carry weight. |
| P2 | News source | `events.txt` remains manual (fail-closed). A live economic-calendar provider can be added behind the `news.py` interface. |
| P3 | Backtest depth | Bar-based engines; no tick-level fills, order-book slippage, or broker-specific contract-cost conversion beyond the documented price-unit inputs. |
| P3 | Dashboard interactivity | Read-only by design. Any interactive control surface must keep authorization fail-closed. |
| P4 | Environment verification | Windows install, MT5 terminal, Telegram bot ownership, Ollama models and demo forward-execution remain untested in the user's environment ([DEMO_MANUAL.md](DEMO_MANUAL.md)). |

Previously open P1 items (broker-day alignment and DST, data freshness and continuity, daily loss baseline, backtest realism, out-of-sample validation, simulation uncertainty, approval token hardening) are closed by this code line; their regression tests are listed in [TESTING.md](TESTING.md).

## 5. Backtest interpretation constraints

- Stop wins same-bar stop/target ambiguity (conservative).
- Pending limit opportunities are evaluated on the current bar only.
- Spread, slippage, commission and swap are price-unit inputs; commission applies per partial exit; swap accrues daily on the open fraction.
- Open positions are reported separately and never treated as realized performance.
- Prefix-based future-leak tests are regression checks, not proof of full absence of lookahead bias; the Time Machine provides point-in-time replay for auditing past decisions.

## 6. Delivery order (status)

1. ~~Confirm the follow-up CI run after the legacy approval test fix~~ done (earlier runs).
2. ~~Token mismatch / single-use / expiry / migration / callback tests~~ done.
3. ~~Broker-day and timezone/DST semantics with deterministic fixtures~~ done (`timezones.py` + tests).
4. ~~Per-timeframe freshness and continuity validation~~ done (`market_data_engine.py` + tests).
5. ~~Daily equity baseline and restart behaviour~~ done (`store.py`, `execution.py`, tests).
6. ~~Backtest fill realism, walk-forward/out-of-sample~~ done (`engine.run_managed`, `walkforward.py`).
7. ~~Time Machine and Monte Carlo with sample sufficiency~~ done (`time_machine.py`, `montecarlo.py`).
8. Documentation suite, dashboard, router and calendar providers — done (this line).
9. Next: demo forward testing per [DEMO_MANUAL.md](DEMO_MANUAL.md) in the user's environment; only then consider (still manually, still demo-only) any execution mode beyond signal_only.

## 7. Non-negotiable safety invariants

- Do not merge PR #1 or change `main` without explicit review and prolonged Demo validation.
- Do not enable autonomous or real-money trading.
- Do not claim MT5, Telegram, or Ollama has been tested on the user's machine.
- Keep dry-run, kill switch, and Demo-only protections intact.
- Unknown account, data, approval, or execution state must fail closed.

**Audit status:** the foundations listed in section 2 are implemented with offline regression coverage; CI is green on the audit's code line pending the latest run's completion. Environment-level verification (Windows, MT5, Telegram, Ollama, demo execution) remains the user's next milestone.
