# AI Gold Desk — Engineering Delivery Report

**Branch:** `feat/three-operating-modes`
**PR:** [#1](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/1) — open, draft, not merged
**Date:** 2026-12-25
**Sandbox validation:** 165 tests passing offline on Python 3.12 before every push; CI runs the same suite on Windows Python 3.11.
**Scope disclaimer:** this is repository/code engineering with offline test evidence only. No connection was made to the user's MT5 terminal, Telegram bot, Ollama instance, or any broker. No order was ever sent. Live/real-money trading was neither enabled nor tested.

## 1. Executive summary

The system was extended from a six-specialist committee prototype into the full AI Gold Desk reference architecture: an eight-specialist committee with a quantitative researcher fed by real research evidence, a DST-correct timezone engine, market-data integrity validation across all eight timeframes, an expanded market-structure feature scanner, two fully specified plugin strategies (Silver Bullet MGD and Fibonacci retracement), a persistent daily-equity baseline with drawdown control, a full position-lifecycle backtest engine, a complete research stack (walk-forward, Monte Carlo, Time Machine, calibration), an LLM provider router (Ollama/OpenAI-compatible), a fail-closed news calendar provider, a read-only HTML dashboard, operator message templates, and a complete documentation suite.

All safety defaults remain: `signal_only`, `dry_run=true`, `kill_switch=true`, `autonomous_enabled=false`, `demo_only=true`. The execution path (`execution.py` alone) is gated by every layer above it and fails closed on unknown state.

## 2. Safety guarantees (verified by tests)

- Signal-only mode never orders: `test_execution_guards.py`.
- Dry-run revalidates risk but provably never calls `order_send`: `tests/test_execution_safety.py` (order counter stays 0).
- Kill switch blocks before revalidation and any order: same suite.
- Autonomous requires explicit flags AND demo account: `test_execution_guards.py`.
- Live accounts blocked in code at revalidation (`require_demo=True`).
- Unknown/missing/non-finite state fails closed everywhere (deals, positions, equity, calendar, approvals, data).
- No secrets in the repository; `.env.example` documents all variables without values; the dashboard renders no credentials (tested).

## 3. Typed contracts and committee

`contracts.py` (unchanged invariants, extended usage): versioned pydantic contracts; BUY/SELL requires a validated TradeProposal; Red Team block or risk veto cannot produce an executable decision. `committee.py` now runs **eight specialists** (SMC/ICT, Fibonacci, Trend, Price Action, Mean Reversion, Macro, News, Quant) plus the debate round, Red Team and CTO. The quant school receives the `research` evidence dict (structure, sessions, FVG, fib, strategy signals) via `run_committee(..., research=...)`. Malformed proposals fail closed to WAIT (`tests/test_contracts.py`, `tests/test_decision_adapter.py`, `tests/test_committee.py`, `test_phase3.py`).

## 4. Market-data integrity

`market_data_engine.py` now validates: closed candles only; duplicate candles rejected (not silently dropped); future timestamps rejected; intraday alignment to the timeframe grid; continuity gaps accepted only as weekend closure (deterministically tested); timeframe-scaled freshness with weekend relaxation; broker symbol specification validation at connect; reconnect recovery; multi-timeframe synchronization (`validate_mtf_sync`) before analysis. All failure modes raise `DataError` and every one has a regression test (`tests/test_market_data_integrity.py`, `tests/test_market_data.py`).

## 5. Market scanner and features

- `scanner.py`: deterministic feature formulas and the typed MarketSnapshot (unchanged).
- `features.py` (new): fractal swings; BOS/CHoCH events; HH/HL/LH/LL structure state; equal-highs/lows liquidity clusters; liquidity sweeps (wick beyond prior extreme, close back inside); 3-candle FVG zones with strict fill status and midpoints; order blocks with mitigation flags; premium/discount/equilibrium; session statistics (PDH/PDL, PWH/PWL, Asia/London/NY ranges keyed to the DST-correct New York day); indicators (RSI with zero-loss handling, ATR percentile regime, momentum, volume stats); Fibonacci golden-pocket features with invalid-structure flags. Every function stamps its last closed bar time and returns validity flags instead of fabricating values (`tests/test_features.py`).

## 6. Strategy framework

`strategies/` (new): typed `StrategySignal` with three take-profits, partial ratios (50/30/20), break-even rule, session binding, evidence and zone-alert semantics (never executable). `SilverBulletStrategy` implements the full §8A checklist (NY window DST-correct, M15/M5 bias agreement, liquidity sweep beyond LOD/PDL/Asia levels, unfilled post-sweep FVG, midpoint entry, stop beyond the sweep wick plus ATR buffer, 1R/2R/3R targets, BE after TP1, 5 trades/NY-day cap). `FibRetracementStrategy` implements §8B (D1/H4/M15 alignment, 0.63/0.78 entries, 0.99 invalidation stop, extension targets, zone alerts, fixed lot option). Strategies never execute; they are evidence for the committee and inputs to the backtester (`tests/test_strategies.py`, 11 tests including negative cases).

## 7. Risk management

`execution.py` RiskManager: unchanged spread/RR/ATR/volume gates, now with broker-day alignment (daily counters and baseline roll at broker midnight via `timezones.broker_day_*`), a persistent start-of-day equity baseline in SQLite (`store.get_or_create_baseline`) with restart-recovery semantics, conservative effective loss (max of deal-based P/L loss and baseline-to-equity drop), and a persistent equity high-water mark with a max-drawdown veto (`store.peak_equity`). Proposal-to-plan binding (`validate_proposal_plan_binding`) is enforced before any approval is requested (`tests/test_risk_baseline.py`, `tests/test_daily_limits.py`).

## 8. Approval security (unchanged, regression-covered)

SHA-256 canonical payload hash; 128-bit one-time opaque token; single-use within a SQLite immediate transaction; expiry; constant-time comparisons; tampered payloads audited and rejected; legacy database migration fails closed; callback authorization by chat and user id (`tests/test_store_approval.py`).

## 9. Backtest realism

`engine.py` keeps the audited single-exit `run` and adds `run_managed`: full position lifecycle with partial exits at TP1/TP2/TP3 (1R/2R/3R, 50/30/20), stop moved to entry after TP1, daily swap accrual charged to the open fraction, commission per partial exit, per-exit audit rows and `position_totals` aggregation. Conservative conventions documented: stop wins same-bar ambiguity, gap opens honoured, open positions reported never realized (`tests/test_lifecycle.py`, `test_backtest.py`). `run_backtest.py --managed` exposes the lifecycle engine with per-position CSV export.

## 10. Research stack

- `walkforward.py`: chronological folds, minimum-sample gates, Wilson CIs, parameter stability, overfit detection.
- `montecarlo.py`: seeded bootstrap of realized R sequences with optional cost jitter, net-R percentiles, drawdown distribution, risk of ruin, worst losing streak, deterministic replay by seed.
- `time_machine.py`: point-in-time slice (`time < as_of`), experiment execution, outcome grading (TP/SL within horizon, conservative same-bar rule), SQLite persistence and exact replay.
- `performance.py`: metrics with win-rate CIs in the same unit, expectancy, profit factor, drawdown, Sharpe/Sortino, hold time, long/short split; session breakdown by NY session; committee calibration (Brier, buckets); Red Team veto quality (precision, false positives).
All with minimum-sample gates so no statistic is published on thin evidence (`tests/test_research.py`, 17 tests).

## 11. Timezone/DST correctness

`timezones.py`: explicit UTC / broker-server (fixed offset, documented assumption) / New York (IANA tz database) / Amman clocks; Silver Bullet windows in NY local time; session bounds with documented spring-forward shortening and fall-back extension; daily counter keys reset at NY midnight; weekend closure heuristic for data freshness. Twelve regression tests cover the 2026 DST transitions (`tests/test_timezones.py`).

## 12. Model routing and news providers

`llm_router.py`: provider specs with env-only secrets; health check; retry with backoff (4xx final, 5xx/429 retry); fallback chain (local Ollama first, optional OpenAI-compatible endpoint); schema-validated structured output with fence stripping and JSON extraction; committee-compatible client interface. `news.py`: `ManualFileCalendar` (events.txt: freshness against the real wall clock, duplicate rejection, malformed-line rejection, no-future-events rejection, pre/post-event windows) and `StaticCalendar` for deterministic runs. Both fully tested offline (`tests/test_router_news.py`, 12 tests).

## 13. Operator experience

- `dashboard.py`: read-only Arabic RTL HTML status page with market, structure, liquidity, fib zones, FVGs, news risk, agent decisions, committee decision, risk/approval state, performance, backtest summary, system health and audit tail; HTML-escaped; no secrets; refreshed every meeting cycle (`main.update_dashboard`).
- `messages.py`: pure message templates (expiry notices, health alerts, daily digests, risk veto notices) wired into the main loop (`tests/test_dashboard_messages.py`, 9 tests).
- `main.py`: full orchestration — calendar gate → live quote → 8-timeframe fetch with MTF sync → features + strategy evidence → 8-specialist committee → risk gates → mode dispatch; daily digest once per broker day; DataError-driven reconnect; health alerts at 3/10 consecutive failures; dashboard refresh; Ollama router option via `LLM_PROVIDER=ollama` (`tests/test_main_integration.py`, 7 tests).

## 14. Test and CI evidence

- Offline suite: **165 tests**, all passing locally before every push (Python 3.12, pandas 2.2, pydantic 2.12).
- CI: `.github/workflows/tests.yml` runs `python -m pytest -q` on `windows-latest` Python 3.11 for every push to the branch and every PR. Intermediate failures (approval SQL corruption, veto parameter name, one flaky wall-clock test) were root-caused, fixed and covered by regression tests; see the commit history for the fix commits.
- Two incidents introduced by remote-push corruption were detected by re-running the suite on the pushed tree and fixed immediately (`a4a41fc`, `6f593f9`).

## Deliverable inventory

Modules (new): `timezones.py`, `features.py`, `strategies/` (package), `walkforward.py`, `montecarlo.py`, `time_machine.py`, `performance.py`, `llm_router.py`, `news.py`, `dashboard.py`, `messages.py`.
Modules (extended): `market_data_engine.py`, `engine.py`, `execution.py`, `store.py`, `committee.py`, `main.py`, `fib.py`, `run_backtest.py`, `settings.py/.yaml`, `.env.example`, `.gitignore`, `README.md`.
Tests (new suites): timezones, market-data integrity, features, strategies, risk baseline, lifecycle, research, router/news, dashboard/messages, main integration.
Docs: ARCHITECTURE, INSTALL_WINDOWS, OLLAMA_SETUP, MT5_SETUP, TELEGRAM_SETUP, SECURITY, STRATEGIES, BACKTESTING, TESTING, TROUBLESHOOTING, DEMO_MANUAL, ENV_VARS, this delivery report, and the refreshed architecture audit.

## Known limitations (unchanged boundaries)

1. Committee quality depends on the configured LLM; local Ollama meetings are slow (~18 quick + 2 deep calls).
2. events.txt remains a manual calendar; fail-closed, not a live feed.
3. Strategies are evidence producers; the committee and RiskManager remain the only decision/execution path.
4. Telegram must run on the same machine as the desk (Bot API polling).
5. Nothing here was tested against a real broker terminal, bot, or model provider — that is the demo forward-test phase ([DEMO_MANUAL.md](DEMO_MANUAL.md)).
6. Autonomy remains a manual, explicitly gated decision outside this repository's defaults.

**Non-negotiables honoured:** PR #1 kept open as draft; `main` untouched; no merge; no real orders; no credentials committed; no invented market data in tests (synthetic deterministic fixtures only, clearly labelled).
