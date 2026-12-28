# AI Gold Desk — Architecture Audit

**Audit date:** 2026-12-28 (post-merge documentation refresh; includes GEX integration and end-to-end safety tests)
**Audited branch:** `main`
**Audited commit:** `e76ad370a5896c2e2d0279c20bb127c1340ea9dd` (merge commit for PR #3; includes PR #1 core)
**Current code line:** timezone engine, market-data integrity with D1/W1 session rules, account-scoped risk persistence, feature engine, strategy framework, eight-specialist committee with research evidence, managed backtest lifecycle, research stack (walk-forward / Monte Carlo / Time Machine / calibration), LLM router, calendar providers, dashboard, messages, orchestrator integration
**Merge history:** [PR #1](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/1) and [PR #3](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/3) merged into `main`; standalone [PR #2](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/2) closed as superseded because its GEX files are included in PR #3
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
- `contracts.py` versioned typed contracts for MarketSnapshot, AgentReportContract, TradeProposal, RiskDecision, SimulationResult, FinalDecision with directional geometry, expiry ordering, explicit rejection reasons, and no actionable decision after a Red Team block or Risk veto; plus the `AccountIdentity` contract for account-scoped risk state.
- `committee.py` runs eight specialists + debate + Red Team + CTO; the quantitative researcher school consumes the `research` evidence dict; malformed proposals fail closed to WAIT.

### Timezone and sessions (previously a P1 gap — closed)
- `timezones.py` distinguishes UTC, broker-server time (fixed configurable offset), New York time (IANA tz database, DST-correct) and Amman display time. Silver Bullet windows and session bounds are NY-local; daily counters reset at NY midnight; broker-day alignment for the risk limits. Regression tests cover the 2026 spring-forward and fall-back transitions.

### Market-data integrity (previously P1 gaps — closed, now hardened)
- Duplicate candles rejected; future timestamps rejected; intraday grid alignment enforced; timeframe-scaled freshness with weekend AND configured-holiday relaxation; symbol specification validation at connect; reconnect recovery; multi-timeframe synchronization validated before analysis.
- **New (P1 fix):** D1/W1 gaps are validated against explicit session rules. The old rule accepted any integer-multiple timestamp gap (`diff % timeframe == 0`), silently tolerating missing trading days and missing whole weeks. Now every skipped server date must be a weekend day or an explicitly configured broker holiday (`settings.calendar_holidays`, server dates); a skipped week is legitimate only when all five of its trading weekdays are configured holidays. Day/week stamp grids must hold one constant residue; a DST residue pair is accepted only when `settings.server_observes_dst` is set. Unknown gaps raise `DataError` and block analysis (fail closed). Documented limitation: no universal XAUUSD exchange calendar exists — the closure model is weekend + operator-configured holidays in broker server dates, and DST-boundary day classification can fail closed.

### Account-scoped risk state (previously P1 gap — closed)
- **Defect found:** `daily_baseline` was keyed by broker day only and the equity peak was a single global row — a shared database mixed risk state between MT5 accounts.
- **Fix:** typed `AccountIdentity` (broker server + login + currency + trade mode; no secrets) with a stable `account_key`; `daily_baseline_v2(account_id, day)` and `equity_state_v2(account_id, key)` (schema version 2, `PRAGMA user_version`); RiskManager validates identity before any risk read/write and fails closed on missing or ambiguous metadata.
- **Migration:** additive, transactional (DDL + version stamp inside one SQLite transaction), restart-safe and idempotent. Legacy v1 rows carry no identifiable ownership: they are preserved untouched but never imported or trusted; a fresh account-scoped baseline is established on first use, and the deal-based conservative loss signal still covers the same broker day.
- **Concurrency:** baseline creation and peak updates run inside `BEGIN IMMEDIATE` transactions, so concurrent creators converge on one row; corrupted stored records raise instead of being silently replaced.
- Verified by regression tests: account A↔B switching on one database (A: 10k baseline / 11k peak; B: 5k/5k — no inheritance, A restores exactly), same login on different servers, restarts, concurrent creation, legacy migration, corrupted records, drawdown non-inheritance across switches.

### Account identity collision resistance (P1 defect found this cycle — closed)
- **Defect found:** the v2 `account_key` used lossy sanitization (`[^A-Za-z0-9._-]` → `_`) with 64-character truncation, so DISTINCT accounts could hash to the SAME key: `"Broker A"` ≡ `"Broker_A"`; server names sharing their first 64 characters; different Unicode server names after non-ASCII erasure. Two colliding accounts would silently share a daily baseline and drawdown peak (the exact account-isolation breach the v2 migration was meant to close).
- **Fix:** `account_key` = `acct_v2_` + full SHA-256 hex over a canonical JSON payload of exactly `broker_server`/`login`/`currency`/`trade_mode`. No sanitization, no truncation, no secrets in the digest. Normalization is minimal and total (Unicode NFC + trim): canonically equivalent names hash identically, genuinely distinct values never merge. Domain-separated (`ai-gold-desk/account-identity/v2`) so a format bump re-hashes every identity. `hashlib` only — stable across restarts, processes and PYTHONHASHSEED (subprocess test under three seeds). Account-wide scope preserved: symbol/magic are deliberately NOT in the key.
- **Migration semantics:** legacy-format key rows are never mapped/renamed/read by the new key; the changed identity format REQUIRES a fresh account-scoped baseline and peak from current equity; old rows are preserved verbatim for audit; ownership attaches only by exact account_id match, so unprovable ownership fails closed by reading nothing.
- Verified by 13 new regressions: space-vs-underscore servers (both key-level AND end-to-end risk-state isolation of the exact colliding pair), 64-char shared prefixes, Unicode names, same login on different servers, currency/trade-mode distinctions, identical-metadata stability across construction paths, cross-process stability, symbol/magic exclusion, invalid-field fail-closed, and no-inheritance of legacy-key state.

### Market scanner and features (previously partial — expanded)
- `scanner.py` feature formulas plus `features.py`: fractal swings, BOS/CHoCH, HH/HL/LH/LL, equal levels, liquidity sweeps, FVG zones with fill status, order blocks with mitigation, premium/discount, session statistics (PDH/PDL/PWH/PWL/Asia/London/NY), RSI/ATR-regime/momentum indicators, fib golden-pocket features. Session features are bucketed by the DST-correct NY day.

### Risk and execution controls
- `execution.py` remains the sole `mt5.order_send` caller.
- Daily limits filter by EA magic and symbol, include realized + floating P/L, count unique position IDs, fail closed on missing metadata and non-finite state.
- Daily equity baseline and equity high-water mark are persisted ACCOUNT-SCOPED (validated account identity) per broker day with restart recovery; conservative effective loss (deals-based or baseline-to-equity); max-drawdown veto against the account-scoped peak; daily counters roll at broker midnight. Account switching can never import or reset another account's risk state.
- Actual risk cash and percentage derive from `mt5.order_calc_profit`; the typed proposal↔plan binding is enforced before approval is requested.

### Approval and callback security (audited, hardened)
- Approval security unchanged: SHA-256 canonical payload hash, 128-bit one-time token, single use inside a SQLite immediate transaction (a concurrent-consumer race now has a regression test), expiry, constant-time comparisons, tampered payloads audited and rejected, legacy database migration fails closed.
- **New:** Telegram callback authorization is extracted into a pure, unit-testable decision (`_classify_callback` + `_parse_callback_data`) with a synchronous per-update path. Unauthorized chat/user, missing identity fields and malformed callback data fail closed AND emit audit events (`telegram_callback_rejected` / `telegram_callback_invalid`) through an injected audit sink (wired to the store audit in `main.py`). Audit payloads contain identity fields only — never tokens.
- Chain of custody at approval time: the stored plan payload is hash-verified before consumption; the plan↔proposal binding was validated when the approval was created; execution revalidates live risk and entry drift before any order.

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

- The integrated PR #3 head passed **267 offline Python tests** on Windows Python 3.11 (GitHub Actions run 52300411490) and **40 GEX tests** plus GEX module compilation (run 52300411832). A fresh full Python suite was triggered on the merge commit `e76ad370a5896c2e2d0279c20bb127c1340ea9dd` (run 52301770412); its post-merge result must be checked before this audit is marked fully green. The GEX workflow on the merge commit passed (run 52301770418).
- The current post-merge CI links are tracked in the repository Actions page; do not treat pre-merge success as a substitute for the fresh `main` run.
- Push-corruption incidents (an approval UPDATE SQL typo; a veto-quality parameter name) were caught by re-running the suite on the pushed tree, fixed immediately (`a4a41fc`, `6f593f9`), and remain covered by regression tests. This cycle added one more incident (INSERT placeholder count) caught by blob-SHA comparison and fixed the same way.
- One wall-clock-dependent test (midweek gap) was made deterministic with fixed timestamps and an explicit `now_ts`; the D1/W1 suites use fixed 2026 fixtures throughout.

## 4. Remaining engineering risks

| Priority | Gap | Required work |
|---|---|---|
| P2 | Broker calendar completeness | `calendar_holidays` is operator-maintained; unclassified closures fail closed by design. A per-broker holiday feed could reduce operator burden but must stay explicit and auditable. |
| P2 | Agent calibration in production | Calibration/veto-quality functions exist (`performance.py`) but need real decision/outcome records accumulated during demo forward testing before they carry weight. |
| P2 | News source | `events.txt` remains manual (fail-closed). A live economic-calendar provider can be added behind the `news.py` interface. |
| P3 | Live MT5 timestamp-convention verification | Offline tests cover wall-clock stamps and true-epoch stamps with a fixed offset; the deployed broker's actual stamp convention must be confirmed during demo verification ([MT5_SETUP.md](MT5_SETUP.md) documents `server_observes_dst`). |
| P3 | Backtest depth | Bar-based engines; no tick-level fills, order-book slippage, or broker-specific contract-cost conversion beyond the documented price-unit inputs. |
| P3 | Dashboard interactivity | Read-only by design. Any interactive control surface must keep authorization fail-closed. |
| P4 | Environment verification | Windows install, MT5 terminal, Telegram bot ownership, Ollama models and demo forward-execution remain untested in the user's environment ([DEMO_MANUAL.md](DEMO_MANUAL.md)). |

Previously open P1 items (broker-day alignment and DST, data freshness and continuity, daily loss baseline, backtest realism, out-of-sample validation, simulation uncertainty, approval token hardening) are closed by this code line; account isolation and D1/W1 session-validated continuity were closed in this audit cycle. Their regression tests are listed in [TESTING.md](TESTING.md).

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
8. ~~Documentation suite, dashboard, router and calendar providers~~ done.
9. ~~Account isolation, D1/W1 session rules, callback authorization audit~~ done (this cycle; 42 new regression tests).
10. ~~Account identity collision resistance~~ done (this cycle; SHA-256 canonical identity key, 13 new regression tests).
11. Next: demo forward testing per [DEMO_MANUAL.md](DEMO_MANUAL.md) in the user's environment; only then consider (still manually, still demo-only) any execution mode beyond signal_only.

## 7. Non-negotiable safety invariants

- Changes to `main` require explicit user approval and review; merging code does not authorize execution-mode changes.
- Do not enable autonomous or real-money trading.
- Do not claim MT5, Telegram, or Ollama has been tested on the user's machine.
- Keep dry-run, kill switch, and Demo-only protections intact.
- Unknown account, data, approval, or execution state must fail closed.

**Audit status:** the merged code includes the core AI Gold Desk and read-only GEX committee evidence. The integrated PR head passed 267 Python tests and 40 GEX tests; the fresh post-merge Python CI run is pending verification. No MT5 terminal, Telegram bot, Ollama instance, live options feed, or Demo execution was tested in the user's environment. Complete the Demo forward-test checklist in `DEMO_MANUAL.md` before considering any execution mode beyond `signal_only`.
