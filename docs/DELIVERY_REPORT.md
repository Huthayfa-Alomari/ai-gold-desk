# AI Gold Desk — Engineering Delivery Report

**Branch:** `feat/three-operating-modes`
**PR:** [#1](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/1) — open, draft, not merged
**Date:** 2026-12-25 (refreshed: account isolation, D1/W1 continuity, callback authorization, account identity collision resistance)
**Pre-fix baseline commit:** `4d59dad82692c2732e84a4e3e1b8f961f31a2edb` (CI Run #99, success)
**Sandbox validation:** 220 tests passing offline on Python 3.12 (207 pre-fix + 13 new account-key regressions) before every push; CI runs the same suite on Windows Python 3.11.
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

`contracts.py` (extended with `AccountIdentity`): versioned pydantic contracts; BUY/SELL requires a validated TradeProposal; Red Team block or risk veto cannot produce an executable decision. `committee.py` runs **eight specialists** (SMC/ICT, Fibonacci, Trend, Price Action, Mean Reversion, Macro, News, Quant) plus the debate round, Red Team and CTO. The quant school receives the `research` evidence dict (structure, sessions, FVG, fib, strategy signals) via `run_committee(..., research=...)`. Malformed proposals fail closed to WAIT (`tests/test_contracts.py`, `tests/test_decision_adapter.py`, `tests/test_committee.py`, `test_phase3.py`).

## 4. Market-data integrity

`market_data_engine.py` validates: closed candles only; duplicate candles rejected (not silently dropped); future timestamps rejected; intraday alignment to the timeframe grid; D1/W1 gaps validated against explicit session rules (see §4.1); timeframe-scaled freshness with weekend and configured-holiday relaxation; broker symbol specification validation at connect; reconnect recovery; multi-timeframe synchronization (`validate_mtf_sync`) before analysis. All failure modes raise `DataError` and every one has a regression test (`tests/test_market_data_integrity.py`, `tests/test_market_data.py`, `tests/test_d1_w1_continuity.py`).

### 4.1 D1/W1 continuity (P1 fix, this cycle)

**Defect found:** the continuity rule accepted ANY integer-multiple timestamp gap on D1/W1 (`diff % timeframe == 0 → continue`), silently tolerating missing trading days, missing whole weeks and unexplained holiday-length holes.

**Fix:** explicit closure model, fail closed:
- D1: every skipped broker-server date must be a weekend day or an explicitly configured holiday (`settings.calendar_holidays`, ISO server dates); a weekday with no candle and no configured closure raises `DataError`.
- W1: a skipped week is legitimate only when ALL five of its trading weekdays are configured holidays.
- Alignment: D1/W1 stamps must hold one constant day-grid residue per broker (any fixed offset supported — the residue self-identifies the grid); a DST residue pair (exactly one hour apart) is accepted only when `settings.server_observes_dst` is explicitly set; spacing shifts beyond the DST hour are rejected.
- Freshness relaxes on weekends AND configured holidays, so legitimate closures are not misread as stale feeds.
- Documented limitations: there is no universal XAUUSD exchange calendar; the closure model is weekend + operator-configured holidays; DST-boundary day classification can fail closed (never silently pass). Operator guidance in [MT5_SETUP.md](MT5_SETUP.md).

18 deterministic fixed-clock tests cover: normal consecutive D1, missing weekday, valid weekend closure, holiday configured vs not, broker-offset residue grids, DST shift with/without the flag, DST residue pair, stale/future/duplicate/misaligned/insufficient history, missing W1 candle, full holiday week, weekly DST, holiday freshness relaxation.

## 5. Market scanner and features

- `scanner.py`: deterministic feature formulas and the typed MarketSnapshot (unchanged).
- `features.py` (new): fractal swings; BOS/CHoCH events; HH/HL/LH/LL structure state; equal-highs/lows liquidity clusters; liquidity sweeps (wick beyond prior extreme, close back inside); 3-candle FVG zones with strict fill status and midpoints; order blocks with mitigation flags; premium/discount/equilibrium; session statistics (PDH/PDL, PWH/PWL, Asia/London/NY ranges keyed to the DST-correct New York day); indicators (RSI with zero-loss handling, ATR percentile regime, momentum, volume stats); Fibonacci golden-pocket features with invalid-structure flags. Every function stamps its last closed bar time and returns validity flags instead of fabricating values (`tests/test_features.py`).

## 6. Strategy framework

`strategies/` (new): typed `StrategySignal` with three take-profits, partial ratios (50/30/20), break-even rule, session binding, evidence and zone-alert semantics (never executable). `SilverBulletStrategy` implements the full §8A checklist (NY window DST-correct, M15/M5 bias agreement, liquidity sweep beyond LOD/PDL/Asia levels, unfilled post-sweep FVG, midpoint entry, stop beyond the sweep wick plus ATR buffer, 1R/2R/3R targets, BE after TP1, 5 trades/NY-day cap). `FibRetracementStrategy` implements §8B (D1/H4/M15 alignment, 0.63/0.78 entries, 0.99 invalidation stop, extension targets, zone alerts, fixed lot option). Strategies never execute; they are evidence for the committee and inputs to the backtester (`tests/test_strategies.py`, 11 tests including negative cases).

## 7. Risk management

`execution.py` RiskManager: unchanged spread/RR/ATR/volume gates, broker-day alignment (daily counters and baseline roll at broker midnight via `timezones.broker_day_*`), a conservative effective loss (max of deal-based P/L loss and baseline-to-equity drop), and a max-drawdown veto — now all against ACCOUNT-SCOPED state (see §7.1). Proposal-to-plan binding (`validate_proposal_plan_binding`) is enforced before any approval is requested (`tests/test_risk_baseline.py`, `tests/test_daily_limits.py`, `tests/test_account_isolation.py`).

### 7.1 Account isolation (P1 fix, this cycle)

**Defect found:** `daily_baseline` was keyed by broker day only and the equity peak was one global row — a shared SQLite database mixed the daily baseline and high-water mark between MT5 accounts (account switching could import or reset another account's risk state).

**Fix:**
- Typed `AccountIdentity` contract (broker server + login + currency + trade mode; no secrets; placeholder values rejected) with a stable `account_key`.
- Schema v2 (additive): `daily_baseline_v2(account_id, day)` and `equity_state_v2(account_id, key)`; `PRAGMA user_version` stamping; migration is transactional (DDL + stamp in one SQLite transaction), restart-safe and idempotent.
- Legacy v1 rows have no identifiable ownership: preserved untouched, never imported, never trusted. A fresh account-scoped baseline is established on first use; the deal-based conservative loss signal still covers the same broker day, so no intraday loss is masked.
- RiskManager validates the connected account identity before reading/writing risk state; missing login/server/currency or invalid trade mode fails closed.
- Baseline creation and peak updates run inside `BEGIN IMMEDIATE` transactions (concurrent creators converge on one row); corrupted stored records raise instead of being silently replaced.

Verified: A (10k baseline / 11k peak) → B (5k/5k) → A restores exactly, on ONE database; same login on different servers isolated; different currency isolated; drawdown veto not inherited across switches and persisting after reconnect; restarts; concurrent creation; corrupted records; legacy migration.

### 7.2 Account identity collision resistance (P1 fix, this cycle)

**Defect found:** the v2 `account_key` was built by lossy sanitization (`[^A-Za-z0-9._-] → "_"`) with 64-character truncation. Distinct accounts collided: `"Broker A"` and `"Broker_A"` produced the SAME key (risk-state sharing between unrelated accounts); server names sharing their first 64 characters collided; different Unicode server names collapsed onto one key because non-ASCII characters were erased.

**Fix (fail-closed, no lossy identity):**
- `AccountIdentity.account_key` is now `acct_v2_` + the full SHA-256 hex digest of a canonical JSON payload containing exactly `broker_server`, `login`, `currency`, `trade_mode` — no sanitization, no truncation, no secrets in the digest.
- Normalization is minimal and total: Unicode NFC + whitespace trim (canonically equivalent names hash identically; genuinely distinct values never merge). Case and internal spacing are preserved.
- Domain separation: the digest hashes `"ai-gold-desk/account-identity/v2" + canonical JSON`, so the key cannot be confused with any other SHA-256 usage and a future format change re-hashes every identity.
- Stability: `hashlib` only (never process-randomized `hash()`), so keys are identical across restarts, Python processes and PYTHONHASHSEED values (proven by a subprocess test under three seeds).
- Account-wide scope preserved: `symbol` and `magic_number` are NOT part of the key (baseline/peak stay account-wide by design).

Migration semantics (schema v2 review before the format change): rows written under legacy-format keys are never mapped, never renamed, never read by the new-format key — the new identity requires a FRESH account-scoped baseline and peak from current equity; legacy rows remain untouched on disk for audit. Ownership is only ever established by an exact account_id match, so a migration that cannot prove ownership fails closed by not reading anything.

Verified (13 new regressions in `tests/test_account_isolation.py` + rewired seeding in `tests/test_risk_baseline.py`): `Broker A` vs `Broker_A` distinct keys AND end-to-end isolated baseline/peak on one database; 64-character shared-prefix servers distinct; five Unicode server names distinct; same login on different servers distinct; currency and trade-mode distinctions; identical metadata identical key across construction paths; cross-process/PYTHONHASHSEED stability; symbol/magic excluded; invalid fields fail closed; legacy-key state not inherited (fresh baselines, old rows preserved verbatim).

## 8. Approval security (hardened, regression-covered)

SHA-256 canonical payload hash; 128-bit one-time opaque token; single-use within a SQLite immediate transaction (a concurrent-consumer race test proves exactly one winner); expiry; constant-time comparisons; tampered payloads audited and rejected; legacy database migration fails closed (`tests/test_store_approval.py`).

Telegram callback authorization (this cycle): chat id + user id enforcement extracted into a pure decision (`telegram_bot._classify_callback`), strict callback-data parsing, and a synchronous per-update path that is unit-tested offline. Unauthorized chat/user, missing identity fields and malformed data fail closed and emit audit events (`telegram_callback_rejected` / `telegram_callback_invalid`) via an injected audit sink wired to the store audit in `main.py`; audit payloads never contain tokens (`tests/test_telegram_authorization.py`).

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

- Offline suite: **220 tests**, all passing locally before every push (Python 3.12, pandas 2.2, pydantic 2.12) — 207 pre-fix + 13 new account-identity-collision regressions (account isolation 28 total, D1/W1 continuity 18, Telegram authorization 8, concurrent approval 1).
- CI: `.github/workflows/tests.yml` runs `python -m pytest -q` on `windows-latest` Python 3.11 for every push to the branch and every PR. Run #99 was the last known success for the pre-fix commit `4d59dad`; the fix commits trigger fresh runs verified against the exact pushed head.
- Push-corruption incidents during THIS cycle: one commit transcribed the approvals INSERT with four placeholders against seven bound parameters; caught by blob-SHA comparison of the pushed tree against the local suite tree and fixed immediately. Earlier-cycle incidents remain documented (`a4a41fc`, `6f593f9`).

## 15. Fix-cycle ledger (this delivery)

| Defect | Severity | Fix | Evidence |
|---|---|---|---|
| Daily baseline / equity peak not isolated per MT5 account | P1 — capital protection | `AccountIdentity` contract + account-scoped v2 tables + identity-validated RiskManager + fail-closed migration | `tests/test_account_isolation.py` (15 tests) |
| Account key collisions from lossy sanitization/truncation ("Broker A" ≡ "Broker_A", shared 64-char prefixes, Unicode erasure) | P1 — capital protection | SHA-256 over canonical identity payload (server+login+currency+trade_mode), NFC normalization, domain separation, fresh baselines on format change with legacy rows preserved | `tests/test_account_isolation.py` (13 new collision regressions) |
| D1/W1 continuity accepted any multiple-of-timeframe gap | P1 — data integrity | Session-rule validation (weekend + configured holidays), broker-offset grids, DST flags, holiday-aware freshness | `tests/test_d1_w1_continuity.py` (18 tests) |
| Unauthorized/invalid Telegram callbacks not audited; authorization hard to test | P2 — security audit | Pure authorization decision + audit sink (no tokens in payloads) | `tests/test_telegram_authorization.py` (8 tests) + concurrent-race test |

Status classifications: **VERIFIED** — the four defect fixes above with offline regression evidence and CI on the pushed head; **IMPLEMENTED** — everything in sections 3–13 (code + offline tests, no runtime evidence against a live broker); **NOT VERIFIED** — MT5 terminal behaviour (timestamp conventions, symbol specifics, demo orders), Telegram delivery in the user's environment, Ollama/OpenAI providers, demo forward-execution; **BLOCKED** — live/real-money trading and autonomous execution (out of scope by the non-negotiable defaults).

## Deliverable inventory

Modules (new): `timezones.py`, `features.py`, `strategies/` (package), `walkforward.py`, `montecarlo.py`, `time_machine.py`, `performance.py`, `llm_router.py`, `news.py`, `dashboard.py`, `messages.py`.
Modules (extended): `market_data_engine.py`, `engine.py`, `execution.py`, `store.py`, `contracts.py`, `telegram_bot.py`, `committee.py`, `main.py`, `fib.py`, `run_backtest.py`, `settings.py/.yaml`, `.env.example`, `.gitignore`, `README.md`.
Tests (new suites): timezones, market-data integrity, features, strategies, risk baseline, account isolation, D1/W1 continuity, Telegram authorization, lifecycle, research, router/news, dashboard/messages, main integration.
Docs: ARCHITECTURE, INSTALL_WINDOWS, OLLAMA_SETUP, MT5_SETUP, TELEGRAM_SETUP, SECURITY, STRATEGIES, BACKTESTING, TESTING, TROUBLESHOOTING, DEMO_MANUAL, ENV_VARS, this delivery report, and the refreshed architecture audit.

## Known limitations (unchanged boundaries)

1. Committee quality depends on the configured LLM; local Ollama meetings are slow (~18 quick + 2 deep calls).
2. events.txt remains a manual calendar; fail-closed, not a live feed.
3. Strategies are evidence producers; the committee and RiskManager remain the only decision/execution path.
4. Telegram must run on the same machine as the desk (Bot API polling).
5. Nothing here was tested against a real broker terminal, bot, or model provider — that is the demo forward-test phase ([DEMO_MANUAL.md](DEMO_MANUAL.md)).
6. Autonomy remains a manual, explicitly gated decision outside this repository's defaults.

**Non-negotiables honoured:** PR #1 kept open as draft; `main` untouched; no merge; no real orders; no credentials committed; no invented market data in tests (synthetic deterministic fixtures only, clearly labelled).
