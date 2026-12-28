# AI Gold Desk — Architecture

## Pipeline

```
events.txt ──► Calendar gate (fail-closed)
                     │
MT5 ──► MarketData (closed candles only, integrity-validated)
        │  duplicate/gap/alignment/freshness checks
        ▼
   MTF synchronization (8 timeframes: W1 D1 H4 H1 M30 M15 M5 M1)
        │
        ▼
   Feature engine (structure, sessions, liquidity, FVG, fib, indicators)
        +  Strategy plugins (Silver Bullet MGD, Fibonacci retracement)
        │                     └── research evidence
        ▼
   8-specialist committee (quick tier) ── debate round ──► Red Team (deep)
        │                                    │
        ▼                                    ▼
   CTO verdict (deep tier) ──► typed contracts (FinalDecision/TradeProposal)
        │
        ▼
   RiskManager (code-only gate: spread, RR, ATR, account-scoped daily
        │            baseline, account-scoped drawdown peak, broker volume
        │            steps, demo-only)
        ▼
   Mode dispatch: signal_only / semi_auto (Telegram approval) / autonomous
```

## Module map

| Module | Responsibility |
|---|---|
| `settings.py/.yaml` | Fail-closed configuration; safe defaults (signal_only, dry_run, kill_switch, autonomous off, demo only) |
| `timezones.py` | UTC / broker-server / New York / Amman clocks; DST-correct sessions via the IANA tz database. Never fixed offsets for NY logic |
| `market_data_engine.py` | Closed-candle MT5 adapter; integrity validation (duplicates, gaps, alignment, freshness, symbol spec, MTF sync); reconnect |
| `scanner.py` | Deterministic feature formulas; typed MarketSnapshot |
| `features.py` | Structure (BOS/CHoCH, HH/HL/LH/LL), liquidity sweeps, equal levels, FVG zones, order blocks, premium/discount, session stats, indicators |
| `fib.py` | Confirmed-swing impulse legs, retracement levels, 0.99 invalidation |
| `strategies/` | Plugin strategy framework: `SilverBulletStrategy` (spec §8A) and `FibRetracementStrategy` (spec §8B); typed signals with partial exit plans |
| `committee.py` | 8 specialist schools + debate + Red Team + CTO; typed contract enforcement; fail-closed WAIT on malformed proposals |
| `contracts.py` | Versioned pydantic contracts: MarketSnapshot, AgentReport, TradeProposal, RiskDecision, SimulationResult, FinalDecision; proposal-to-plan binding |
| `execution.py` | The ONLY module that may call `mt5.order_send`. RiskManager + ExecutionGateway with revalidation, drift, demo-only enforcement; risk state is read/written under a validated account identity (`AccountIdentity`), fail-closed on missing/ambiguous identity |
| `store.py` | SQLite (schema version 2): bar claims, hash-bound single-use approvals, ACCOUNT-SCOPED daily equity baseline and equity peak (`daily_baseline_v2`, `equity_state_v2` keyed by account identity), audit trail; legacy unowned risk rows are preserved but never trusted |
| `telegram_bot.py` | Bot API polling, inline approve/reject callbacks, chat/user authorization with fail-closed audit events for rejected/invalid callbacks, opaque one-time tokens |
| `news.py` | Calendar providers (manual events.txt); freshness, duplicates, event windows; fail-closed |
| `llm_router.py` | Ollama + OpenAI-compatible routing, quick/deep tiers, retries, fallback, schema-validated output |
| `engine.py` | Backtest engines: `run` (single exit) and `run_managed` (TP1/2/3 partials, break-even, swap, commission) |
| `walkforward.py` | Chronological splits, minimum-sample gates, Wilson CIs, stability, overfit detection |
| `montecarlo.py` | Seeded bootstrap of R sequences, drawdown distributions, risk of ruin |
| `time_machine.py` | Point-in-time replay of past decisions with stored experiments |
| `performance.py` | Metrics with CIs, session breakdown, committee calibration (Brier), veto quality |
| `dashboard.py` | Read-only HTML status page; never executes anything |
| `messages.py` | Telegram message templates (pure functions) |
| `main.py` | Orchestration: gates → data → evidence → committee → risk → mode dispatch → dashboard |

## Safety invariants

- `execution.py` is the only module that can send orders; everything else is analysis.
- Every unknown state (missing data, stale calendar, tampered approval, unsynchronized feeds, non-finite numbers) fails closed.
- Approvals are single-use, expiring, hash-bound to the exact approved payload, and revalidated with live prices before any execution.
- All timestamps are timezone-aware; UTC is the persistence and contract clock.
- Dry-run and kill-switch paths are covered by regression tests that prove `order_send` is unreachable.

## Persistence

`gold_desk.db` (SQLite, WAL, `PRAGMA user_version = 2`): `meetings` (bar claims), `approvals` (payload hash + one-time token), `audit` (append-only events), `daily_baseline_v2` (equity baseline per **(account identity, broker day)**), `equity_state_v2` (high-water mark per **(account identity, risk scope)** — equity drawdown is an ACCOUNT-WIDE scope), `experiments` (Time Machine records).

**Account isolation:** every risk-state read/write is keyed by a stable account identity (broker server + login + currency + trade mode — no secrets). Two accounts sharing one database can never mix baselines or peaks; legacy v1 rows (no identifiable ownership) are never imported and never trusted; the migration is additive, transactional and restart-safe.
