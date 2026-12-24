# AI Gold Desk — Architecture Audit

**Audit date:** 2026-12-25  
**Audited branch:** `feat/three-operating-modes`  
**Current code line:** typed decision contracts, scanner extraction, risk controls, backtest end-of-data reporting, and hash-bound Telegram approvals  
**Pull request:** [#1](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/1) — open, draft, not merged

## 1. Scope and safety

This is a repository/code and CI review only. No connection to the user's MT5 terminal, Telegram bot, or local Ollama instance was attempted. No broker order was sent and no live-market or Demo execution test is implied.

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
- `contracts.py` defines versioned typed contracts for MarketSnapshot, AgentReportContract, TradeProposal, RiskDecision, SimulationResult, and FinalDecision.
- Validators enforce timezone-aware timestamps, directional SL/TP geometry, expiry ordering, explicit rejection reasons, and no actionable decision after Red Team block or Risk veto.
- `committee.py` adapts committee output into a validated FinalDecision and TradeProposal; invalid or incomplete price geometry fails closed to WAIT.
- `main.py` validates the final decision and RiskDecision before continuing. A risk veto cannot be overridden by a committee verdict.

### Market scanner
- `scanner.py` owns the extracted `facts` feature calculation and typed MarketSnapshot construction.
- The feature formulas were moved from `main.py`; current snapshot metadata includes symbol, timestamp, timeframe data, and source description.
- Per-timeframe freshness timestamps, continuity/gap checks, and robust stale-data policy are not yet complete. Do not describe the scanner as full data-quality validation.

### Risk and execution controls
- `execution.py` remains the sole module that calls `mt5.order_send`.
- Dry-run and kill-switch regression tests verify that protected paths do not send orders.
- Daily limits now filter by EA magic number and symbol, include realized plus floating P/L, count unique position IDs rather than deal rows, and fail closed on missing metadata or invalid numeric state.
- Actual risk cash and percentage are derived from the planned loss returned by `mt5.order_calc_profit`, rather than only a nominal configured risk budget.
- UTC-midnight day boundaries remain a limitation pending broker-server-day and DST validation; a persistent daily equity baseline is also not yet implemented.

### Telegram approvals
- SQLite approval records persist a canonical SHA-256 hash of the complete serialized plan.
- Telegram callback data carries the hash; the store compares it before consuming the approval.
- Approval remains single-use and expiry-bound. Hash mismatch is audited and does not consume the pending approval.
- Existing databases receive an additive `proposal_hash` migration. Legacy pending approvals without a hash fail closed.
- The callback token is 32 hexadecimal characters (128 random bits), while the full proposal hash remains server-side. The material plan must still be revalidated against the execution plan immediately before any execution.

### Backtest
- `engine.run(..., include_open=True)` reports a position still open at the end of the data with `status=OPEN`, `closed=None`, and `r=None`.
- `mark_to_market_R` is an indicative liquidation value and is not treated as realized performance by `metrics()`.
- `run_backtest.py` enables open-position reporting in its export.
- The engine remains bar-based. It does not yet model real tick fills, partial exits, broker-specific contract/tick-value conversion, or a full persistent order lifecycle.

## 3. Current CI status and regression

- CI run [#43](https://github.com/Huthayfa-Alomari/ai-gold-desk/actions/runs/51676585895) passed on the earlier contracts/scanner/risk implementation.
- CI run [#56](https://github.com/Huthayfa-Alomari/ai-gold-desk/actions/runs/51678264116) ran 56 tests: 55 passed, one failed. The failure was a legacy test in `test_phase3.py` calling `Store.decide_approval` without the newly required proposal hash.
- That legacy test was updated to pass the approval token returned by `create_approval`. Follow-up CI run [#58](https://github.com/Huthayfa-Alomari/ai-gold-desk/actions/runs/51679777554) passed on commit `f8992387097ded18c47b0910384ad4a97500d8ac`.
- CI currently uses Windows Python 3.11 and runs `python -m pytest -q`.

## 4. Remaining engineering risks

| Priority | Gap | Required work |
|---|---|---|
| P1 | Broker-day alignment and DST | Define broker/server timestamp semantics; test UTC offsets, New York DST transition weeks, and server-day rollovers. |
| P1 | Data freshness and continuity | Add per-timeframe last-closed-bar timestamps, age thresholds, missing-bar/gap checks, and fail-closed behavior. |
| P1 | Daily loss baseline | Persist a daily equity baseline with explicit reset/recovery semantics; test restarts and history gaps. |
| P1 | Backtest realism | Add order lifecycle/fill fixtures, partial exits, tick-aware execution, and broker contract cost conversion. |
| P1 | Out-of-sample validation | Add walk-forward splits and strict train/test separation before optimization. |
| P1 | Simulation uncertainty | Add Monte Carlo/Time Machine only after the fill model is stable, with minimum sample gates and confidence intervals. |
| P2 | Approval token hardening | Replace truncated callback hash as the sole callback binding with an opaque one-time token or stronger full-hash binding; revalidate all material fields before any execution. |
| P2 | Agent calibration | Record immutable decisions/outcomes and evaluate confidence by strategy and market regime. |
| P2 | News source | Current `events.txt` remains a manual calendar input, not a live economic-calendar feed. |
| P2 | Agent implementation | The six specialists remain role prompts in the committee, not six separately deployed autonomous services. |

## 5. Backtest interpretation constraints

- Stop wins same-bar stop/target ambiguity, a conservative convention.
- Pending limit opportunities are evaluated on the current bar only.
- Spread, slippage, and commission are currently price-unit inputs.
- An open position's mark-to-market value is indicative only; realized metrics exclude it.
- Prefix-based future-leak tests are useful regression checks, not proof of full absence of lookahead bias.

## 6. Delivery order

1. Confirm the follow-up CI run after the legacy approval test fix.
2. Add tests for token mismatch, single-use, expiry, legacy database migration, and callback parsing/authorization.
3. Define broker-day and timezone/DST semantics and add deterministic fixtures.
4. Add per-timeframe freshness and continuity validation to MarketSnapshot.
5. Persist and test daily equity baseline and restart behavior.
6. Improve backtest fill realism, then implement walk-forward/out-of-sample analysis.
7. Add Time Machine and Monte Carlo only after sample sufficiency and execution semantics are defensible.

## 7. Non-negotiable safety invariants

- Do not merge PR #1 or change `main` without explicit review and prolonged Demo validation.
- Do not enable autonomous or real-money trading.
- Do not claim MT5, Telegram, or Ollama has been tested on the user's machine.
- Keep dry-run, kill switch, and Demo-only protections intact.
- Unknown account, data, approval, or execution state must fail closed.

**Audit status:** contracts/scanner/risk/backtest/approval foundations implemented; CI #58 passed on the legacy-test fix. Subsequent 128-bit opaque-token hardening and migration-test commits are newer than that run and still require CI confirmation.  
**Next milestone:** confirm CI, then close timezone/DST and data-freshness gaps before expanding simulation complexity.
