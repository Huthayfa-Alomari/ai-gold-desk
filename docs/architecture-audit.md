# AI Gold Desk — Architecture Audit

**Audit date:** 2026-12-25  
**Audited ref:** `feat/three-operating-modes`  
**Audited commit:** `1f4321bf284065b6509d61b84466a1ce2bbd1b0b`  
**Pull request:** [#1](https://github.com/Huthayfa-Alomari/ai-gold-desk/pull/1) — open, draft, not merged

## 1. Scope and method

This is a read-only Phase 1 audit of the branch tree, project documentation, configuration, runtime modules, backtest engine, and current tests. No runtime connection to the user's MT5 terminal, Telegram bot, or local LLM was attempted. No broker order was sent. No changes were made to `main`.

## 2. Current architecture

The branch is a compact, flat Python application. Its main components are:

- `main.py`: application orchestration, feature extraction, manual news-calendar gate, macro analyst invocation, committee lifecycle, and operating-mode routing.
- `committee.py`: six role-specific prompts, structured first-round reports, peer debate, Red Team report, and CTO verdict.
- `market_data_engine.py`: MT5 connection, quote freshness checks, and closed-candle OHLC validation.
- `rules.py` / `fib.py`: seven deterministic strategy variants, including trend, reversion, price action, SMC, Silver Bullet, and two Fibonacci entries.
- `engine.py` / `run_backtest.py`: bar-based historical simulation and summary metrics.
- `execution.py`: independent code risk checks and the sole `mt5.order_send` gateway.
- `store.py`: SQLite bar claims, approvals, and audit events.
- `telegram_bot.py`: polling and inline approval callbacks.
- `settings.py` / `settings.yaml`: validated configuration and fail-safe defaults.

The current branch contains 23 tracked files and a Windows Python 3.11 CI workflow. The existing PR description reports 28 passing tests on Python 3.11; this audit did not rerun that workflow.

## 3. What is already implemented

### Working foundations visible in code

1. Six specialist roles exist as distinct mandates in `SCHOOLS`.
2. The committee performs independent first opinions and a second peer-review round.
3. Red Team and CTO use structured Pydantic output.
4. MT5 candle retrieval starts at position 1, excluding the forming candle.
5. OHLC values, positive prices, quote age, bid/ask ordering, and minimum bar count are checked.
6. SQLite approvals are single-use and expire; the decision update is transactionally guarded.
7. Telegram callbacks validate the configured chat and an allowed actor (or, when no explicit actor ID is configured, require actor ID to equal chat ID).
8. `execution.py` is documented and implemented as the only order-send module.
9. Execution revalidation requests a DEMO account before a non-dry-run order can proceed.
10. The checked-in configuration defaults to Signal Only, dry-run, kill switch on, autonomous disabled, and demo-only.
11. Existing deterministic strategy/backtest tests include a basic prefix-based future-leak regression test.

## 4. Gaps and risks

| Priority | Finding | Evidence / impact | Recommended action |
|---|---|---|---|
| P0 | The current system has no dedicated market-scanner module or typed market snapshot contract. | Feature extraction is currently a function in `main.py`; agents receive a nested dictionary. | Introduce typed, versioned market-data contracts before expanding features. |
| P0 | Agent outputs are narrower than the target specification. | `AgentReport` contains direction, confidence, thesis, evidence, invalidation, and risks; it does not contain entry/SL/TP, horizon, data freshness, or explicit abstention reason. | Extend schemas compatibly and validate provenance/freshness; do not ask agents to invent missing prices. |
| P0 | CTO verdict supports BUY/SELL/NONE only. | `ChairVerdict.direction` does not encode WAIT or REJECT distinctly. | Add explicit decision enum and deterministic mapping while preserving legacy NONE handling during migration. |
| P0 | Risk approval currently happens after the CTO verdict. | `run_committee` completes Red Team and CTO; `main.py` then calls `RiskManager.build_plan`. | Reconcile the required decision sequence. Keep Risk Manager as a hard veto and ensure CTO cannot override a rejection. |
| P1 | No Time Machine or Monte Carlo module exists. | No historical-scenario evaluator, path simulation, confidence interval, or sample-sufficiency gate is present. | Add a separate simulation package after contracts and deterministic execution semantics are defined. |
| P1 | Backtest engine is intentionally minimal. | Bar-level simulation; no tick-level fills, partial exits, persistent order states, walk-forward engine, parameter optimizer, or Monte Carlo. | Extend incrementally; preserve current engine as baseline and add deterministic fixture tests. |
| P1 | Backtest open positions at end-of-data are not reported. | `engine.run` returns closed trades only; a still-open final position is omitted. | Add explicit end-of-data policy (mark-to-market or report as open); never silently discard it. |
| P1 | Daily trade-count control is approximate. | `RiskManager._daily_limits` compares total deal count to twice the configured trade count; deal records are not equivalent to unique trades and may include unrelated activity. | Count unique strategy positions/orders using magic number, symbol, entry/exit linkage, and server-day boundaries; fail closed if history is incomplete. |
| P1 | Daily loss guard does not clearly include floating P/L. | The current calculation sums historical deal profit, swap, and commission; open-position floating P/L is not included in that sum. | Define daily equity baseline and include realized plus floating P/L consistently. |
| P1 | Session logic needs a dedicated timezone test suite. | Silver Bullet uses New York timezone conversion, while other settings retain a static server UTC offset. | Define timestamp source and UTC normalization centrally; test DST transition weeks and broker offset changes. |
| P1 | News calendar remains manual and is a hard dependency. | `events.txt` must be manually refreshed within 48 hours and contain a future event. | Keep fail-closed behavior; improve parser diagnostics and provenance. Do not imply a live economic-calendar feed exists. |
| P2 | Strategy contracts are dataclass-based and minimal. | `Signal` contains side, stop, target, optional limit; there is no standardized proposal identity, expiry, evidence, or invalidation payload. | Introduce a typed TradeProposal with a compatibility adapter for existing strategies. |
| P2 | Data validation does not establish continuity or source metadata. | OHLC integrity is checked, but gaps, broker server timestamp semantics, and data-source identity are not part of the returned contract. | Add data-quality metadata and gap checks without rejecting legitimate market closures. |
| P2 | Agent performance tracking is absent. | No immutable outcome ledger or confidence calibration by regime/strategy is visible. | Add append-only outcomes first; calculate metrics from recorded evidence, not self-reported agent claims. |
| P2 | Repository layout remains flat. | Current flat layout is small and tests import top-level modules. | Avoid a disruptive restructure now; introduce packages only when a phase requires them. |

## 5. Specific implementation notes

### Committee

- Role specialization is prompt-based, not separate executable agent modules.
- The peer-review round is sequential and each agent receives the same first-round peer set; agents do not see other agents' revised opinions until Red Team.
- The committee's evidence is serialized from supplied dictionaries. There is no independent evidence/provenance object yet.
- Red Team returns a block flag, but the CTO prompt is still asked to produce a verdict. The orchestrator must enforce the veto independently, not rely solely on model instruction-following.

### Backtesting

- The current engine uses a rolling historical window and higher-timeframe bars whose close time is no later than the decision time.
- Stop wins same-bar stop/target ambiguity, a conservative convention.
- Pending limit opportunities are evaluated on the current bar only; this behavior must be documented and tested before changing it.
- Costs are represented as price-unit spread, slippage, and commission inputs. Broker-specific contract/tick-value conversion is not part of the backtest engine.
- The current prefix regression test is useful but does not replace a full lookahead/recursive analysis.

### Execution and approvals

- The default configuration is fail-safe and must remain so.
- The dry-run branch occurs before the kill-switch branch, but it returns a dry-run message and does not call `order_send`; retain an explicit test that dry-run can never send.
- Non-dry-run execution requires a fresh revalidation and DEMO account check.
- The Telegram approval payload is single-use and expires. Later work should bind approval to a canonical proposal hash and revalidate all material fields, not merely direction/SL/TP plus current market risk.

## 6. Recommended delivery sequence

### Phase 2A — Contracts and invariant tests (next)
1. Add typed models for MarketSnapshot, AgentReport, TradeProposal, RiskDecision, SimulationResult, and FinalDecision.
2. Add schema-version fields and serialization tests.
3. Add an explicit decision enum: BUY, SELL, WAIT, REJECT.
4. Enforce Red Team veto and Risk Manager veto in orchestration code, not only in prompts.
5. Add tests proving no agent can access order execution and dry-run cannot call `mt5.order_send`.
6. Preserve existing SQLite tables and add additive migrations only.

### Phase 2B — Market scanner and strategy adapter
1. Extract market feature calculation from `main.py` without changing formulas.
2. Add multi-timeframe snapshot metadata and data freshness.
3. Introduce TradeProposal while adapting current `Signal` strategies.
4. Add Silver Bullet timezone/DST fixtures and strategy-specific regression tests.

### Phase 2C — Backtest correctness before sophistication
1. Resolve end-of-data open-position reporting.
2. Add explicit fill model and order lifecycle tests.
3. Add broker cost model inputs and document price-unit conventions.
4. Add walk-forward and out-of-sample report.
5. Only then implement Time Machine and Monte Carlo with sample-size gates and confidence intervals.

### Phase 2D — Risk and monitoring
1. Replace approximate deal counting with unique position/trade accounting.
2. Define daily equity baseline and floating-loss treatment.
3. Add persistent order lifecycle and reconciliation.
4. Add monitoring and immutable outcome records.

## 7. Safety invariants to preserve

```yaml
mode: signal_only
dry_run: true
kill_switch: true
autonomous_enabled: false
demo_only: true
```

- Do not merge PR #1.
- Do not change `main`.
- Do not send real-money orders.
- Do not enable autonomous trading.
- Do not claim MT5, Telegram, or Ollama integration has been tested on the user's machine.
- If account state, market data, approval state, or execution state is uncertain, fail closed.

## 8. Audit conclusion

The branch already has a useful safety-oriented foundation: multi-round specialist prompts, closed-candle MT5 data, a code-level risk gate, single-use Telegram approvals, SQLite audit events, and offline tests.

It is **not yet** the full architecture described in the master engineering prompt. The highest-value next step is not a large rewrite or a new execution engine. It is to formalize typed contracts and enforce decision/risk invariants, then improve backtest correctness before adding Monte Carlo complexity.

**Audit status:** Phase 1 complete.  
**Code changes in this audit:** none.  
**Next implementation milestone:** Phase 2A — typed contracts and invariant tests.
