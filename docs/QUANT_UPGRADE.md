# Quant Upgrade — Development Report (dev/quant-upgrade)

This branch implements the master development prompt: evolving AI Gold Desk
from an AI-assisted gold signal platform into a research-driven quantitative
trading intelligence platform. Baseline: `main` @ `c2d6bd9` with **267
tests**. Current state: **404 offline tests** (all passing), ~5,300 added
lines, safety invariants unchanged and regression-locked.

## Safety invariants (unchanged, now regression-tested)

`mode=signal_only`, `dry_run=true`, `kill_switch=true`,
`autonomous_enabled=false`, `demo_only=true` — locked by
`tests/test_safety_invariants.py` (defaults, shipped settings.yaml, and the
signal-only execution gate). The Risk Manager remains deterministic,
independently testable, and isolated from every LLM/learning component.

## Implemented

### Phase 1 — Broker timestamp normalization (`broker_time.py`)
MT5 brokers stamp ticks/candles with the **server wall clock** (UTC+2/+3 EU
DST), not true UTC epochs — the live MetaQuotes-Demo feed read as ~2h future
data (raw tick age ≈ −7200s) and was rejected. The fix: a normalization
layer that DETECTS the convention from the live tick (candidates 0 / base /
base+3600), fails closed on ambiguity with full diagnostics, normalizes
every freshness/future/weekend check to canonical UTC, accepts any constant
broker grid residue (EET H4 bars previously rejected outright), and keeps
D1/W1 broker-local calendar semantics. `settings.timestamp_mode`
(auto|utc_epoch|server_wall_clock) forces an interpretation explicitly.
`time`/`time_msc` consistency is verified; mid-session convention flips fail
closed. 33 deterministic tests.

### Phase 2 — Decision Journal + system health
`decision_journal.py` (schema v3, additive on the Store DB): every committee
cycle is reconstructable — analyst reports, debate, Red Team, CTO verdict,
risk verdict, final signal, model/prompt identity, latency, calendar
context, evidence snapshots (market/features/macro/research/gex). Outcomes
are append-once (a prediction can never be re-graded). Payloads are
recursively scrubbed of credential-like keys. `health.py`: evidence-based
component states (HEALTHY/DEGRADED/UNAVAILABLE/NOT_CONFIGURED/BLOCKED); a
§1 violation reports BLOCKED (worst severity); crashing probes report
UNAVAILABLE instead of raising; the dashboard shows per-component evidence.

### Phase 3 — Committee parallelism + caching (§4A/§4C)
`CommitteeExecutor`: rounds 1–2 fan out on a bounded pool (8 workers / 120s
timeout / 1 retry), deterministic aggregation in submission order; ANY
failure raises `CommitteeError` → audited NO TRADE (an incomplete committee
is never silently complete). `AnalysisCache`: reuse key =
SHA-256(namespace, role, evidence, model_id, PROMPT_VERSION) — any new
candle, news, research change, model swap or prompt edit is a guaranteed
miss; bounded LRU, thread-safe.

### Phase 4 — Historical replay + ablation (§7)
`committee_replay.py` extends the Time Machine: point-in-time replay with a
no-look-ahead guard, post-window grading with conservative same-bar
semantics, and the three-arm ablation runner (rules_only / committee_only /
combined) on identical points, data and outcome definitions with Wilson CIs.

### Phase 5 — Learning, Levels 2+3 (§8)
`learning.py`: `CalibrationAdvisor` (per-analyst "you say 80%, realised 55%
at n≥20" evidence, as_of-filtered, sample-gated) and `SimilarCaseMemory`
(k-nearest same-schema historical analogues with temporal-leak protection;
<8 comparable cases → None). Injected into committee prompts, fully
failure-tolerant. Level 4 (fine-tuning) deliberately deferred per §8.
Learning touches analysis/evidence only — zero access to execution or risk.

### §4B — Three committee architectures
A (original eight, default) / B (four consolidated: technical+macro+news+
quant) / C (hybrid: technical+quant core; macro/news/smc/fib conditional on
evidence presence). `select_schools()` + `run_committee(architecture=...)`;
veto, CTO logic and contracts identical across all three.

### §12 — Silver Bullet MGD research module
`strategies/silver_bullet_mgd/` — faithful signal-only port of the supplied
EA's analytical layer (see docs/STRATEGIES.md §A2 for the full rule set).
Backtest variants registered for separate reversal/continuation/combined
statistics; committee evidence via `evaluate_frames`; a regression test
scans the package source for execution tokens and a subprocess test proves
importing it pulls in neither MT5 nor the execution layer.

### §6 — Individual agent performance
`agent_performance.py`: per-analyst directional accuracy (Wilson CIs),
calibration + Brier, session breakdowns — only for analysts whose
first-round direction matched the traded side, only decisive outcomes,
suppressed below MIN_SAMPLE_FOR_METRICS (never small-sample rankings).
Independent Red Team evaluation: veto precision, false-positive rate,
missed losing setups. Read-only dashboard section.

### Phase 6 — Economic calendar providers
`news.py`: provider factory (manual|json|mt5). `JsonFileCalendar` — external
adapter over a validated JSON file (freshness by `updated_at`, duplicate
detection, future-event requirement, fail-closed). `MT5CalendarProvider` —
probes the terminal's calendar API and fails closed with an explicit reason
when absent (never invents events). `events.txt` remains the fallback.

### §10 — Realistic execution model
`execution_model.py`: scenario presets (conservative / baseline /
optimistic; baseline reproduces the historical constants), every parameter
labelled measured/broker_spec/simulated/stress, seeded requote/rejection/
stop-level/delay/drift simulation, and `from_demo_records()` which estimates
slippage from REAL demo fills only (empty/invalid input raises).
`run_backtest.py --scenario=<name>` selects the preset.

## Deferred (and why)

- **§12.K MQL5/Python conformance report** — requires MetaTrader Strategy
  Tester on Windows with the supplied EA; the Python side is ready.
- **Phase 7 measured-slippage backtests** — requires real demo execution
  records from the user's environment; `from_demo_records()` is ready.
- **§13 local AI (qwen3:1.7b) verification** — requires the user's Ollama
  machine; no model was available in the development sandbox.
- **Level 4 fine-tuning** — per §8, until Levels 2–3 prove stable
  out-of-sample gains.
- **Windows/MT5/Telegram environment validation** — see the checklist below.

## Windows validation checklist (next session, user machine)

1. `git fetch && git checkout dev/quant-upgrade && py -3.11 -m pytest -q`
   → expect 404 passing.
2. Run against the MetaQuotes-Demo terminal and confirm the log line
   `Broker timestamp convention detected: server_wall_clock` and a
   positive tick age (< 60s) — the −7200s failure is gone.
3. Let one committee cycle complete; verify `gold_desk.db` gains `decisions`
   and `decision_snapshots` rows (schema v3) and the dashboard health
   section shows component evidence.
4. `python run_backtest.py 30000 --scenario=conservative` and compare with
   `--scenario=baseline` (identical data, stress-ladder costs).
5. Ollama with `qwen3:1.7b`: run one committee cycle and record latency +
  structured-output validity per architecture (A/B/C).

## Verification summary

- Full suite: **404 passed** (Linux/Python 3.12 sandbox; Windows 3.11 CI
  equivalent expected — the suite was green on both at baseline).
- Safety invariants: locked by `tests/test_safety_invariants.py`.
- MGD no-execution: locked by `tests/test_mgd_adapter.py` (source scan +
  import isolation).
- No MT5 terminal, Telegram bot, Ollama instance, live options feed or demo
  execution was touched during development; every such claim above is
  offline-test-backed only.
