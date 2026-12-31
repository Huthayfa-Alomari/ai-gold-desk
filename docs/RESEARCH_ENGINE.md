# AI Gold Research & Analysis Engine

This branch turns the desk into a **research and analysis engine** — not a
trading robot. Every module below produces *hypothetical research outcomes*
and *inform-only context*. Signal-only mode, dry-run, the kill switch and
every risk limit are untouched; nothing here can send an order.

## The closed loop (what changed, phase by phase)

```
                       ┌──────────────────────────────────────────────┐
                       │                CANONICAL UTC                 │
                       │  (P0 contract: broker_time normalizes once)  │
                       └──────────────────┬───────────────────────────┘
                                          │ closed candles only
   macro RSS ──► knowledge store ──► RAG ─┴─ regime + MTF context ──► committee
   (§6 provenance)   (§6 citations)       (§3 inform-only)            evidence
                                          │
                                          ▼
                                   Decision Journal
                                          │ BUY/SELL signal (as_of, entry_type)
                                          ▼
                              OUTCOME TRACKER (§5 feedback loop)
                              TP1 / SL / AMBIGUOUS / LIMIT_NOT_FILLED /
                              EXPIRED / OPEN — append-once, no look-ahead
                                          │
              ┌───────────────────────────┼─────────────────────────┐
              ▼                           ▼                         ▼
      calibration advisor         similar-case memory        agent performance
              └───────────── quant validation (§4) ─────────────────┘
                  purged walk-forward + embargo │ block Monte Carlo
                              │                 │
                              ▼                 ▼
                    benchmarking engine (§5): champion / challenger / baseline
                    leaderboard + acceptance criteria — MANUAL promotion only
```

## Modules

| Module | Phase | What it does |
|---|---|---|
| `outcome_tracker.py` | 2 | Grades every journaled BUY/SELL against post-decision closed candles. DB-derived pending set (restart-safe), idempotent via the journal's append-once outcome column. Wired into `main.meeting()`: every cycle grades pending signals with the fresh M15 window. |
| `market_regime.py` | 3 | Deterministic 11-regime classifier (ADX/DI, Kaufman efficiency, ATR percentile + trajectory, range position, TR-vs-median). Hard data-quality gate fails closed to `uncertain/0`. Drift + transitions. `regime_at()` labels any decision instant with strictly closed bars. |
| `mtf_context.py` | 3 | One alignment picture: HTF bias (D1/H4) vs LTF (H1/M15), weighted confluence, conflicts stated as explicit pairs. `inform_only: True` by construction. |
| `walkforward.py` | 4 | `purged_walk_forward()`: time-segmented folds with leakage control (train trades whose holding period crosses the test window are purged; test trades inside the embargo gap are dropped), rolling/expanding origins, per-fold regime breakdown. |
| `montecarlo.py` | 4 | `block_bootstrap()` (default 10k sims): circular block bootstrap preserving clustered win/loss structure; `StressScenario` presets (spread, slippage, delay, volatility asymmetry) applied in R units. |
| `quant_validation.py` | 4 | One report assembling sample gates + Wilson CI + purged WF + block MC + stress table, every assumption embedded for reproducibility. Verdicts: `INSUFFICIENT_DATA / REJECTED / STRESSED / PROVISIONAL`. CLI: `python quant_validation.py trades.csv [--bars m15.csv]` |
| `benchmarking.py` | 5 | Leaderboard (identical pipeline for everyone), pre-set `ACCEPTANCE_CRITERIA`, `promotion_advisory()` whose vocabulary is `MANUAL_REVIEW_*` only, and an append-only `RolesRegistry` with rollback. The code never promotes anything. |
| `knowledge_store.py` | 6 | Provenance-complete, append-only knowledge base (source, URL, both timestamps, sha256, reliability class). A/B/C kinds: dated numeric facts / educational / hypotheses-must-be-tested. Hash-based dedup. CLI: `ingest-macro / stats / search`. |
| `rag.py` | 6 | Local-Ollama-embeddings retrieval with content-hash caching (each record embeds once; cache survives restarts). `retrieve_with_citations()` renders context from the records so answers stay traceable. Unavailable Ollama fails closed; `keyword_search` is the explicit fallback. |
| `youtube_research.py` | 7 | Permission-compliant video research: public oEmbed **metadata only** (no key, no scraping, no downloads) + transcripts the operator owns. Rule-based extraction demands direction + magnitude + condition before a claim enters the store as `C_HYPOTHESIS` (COMMUNITY reliability). |
| `structured_reasoning.py` | 20.A | The auditable eight-step walk: hypotheses grouped by direction with supporting/opposing evidence ledgers, contradictions stated loudly, information quality, deterministic uncertainty score with every contribution listed. The audit payload explicitly disclaims storing any model's internal chain of thought. |
| `adversarial_critic.py` | 20.B | The six mandated challenge questions as mechanical checks: unfalsifiable analysis, opposing evidence outweighing support, conflicting indicators, weak macro evidence, unclassifiable regime, hostile market state, confirmation-bias markers — and the binding rule: a majority vote is not evidence (MAJORITY_ONLY_BASIS is a HIGH objection). |
| `research_supervisor.py` | 20.C | The final quality authority: REJECT / FORCE_WAIT / DOWNGRADE_CONFIDENCE / APPROVE by deterministic cascade. High-severity objections cannot be outvoted; the supervisor's only directional power is DOWN (it can cap confidence, never raise it). |
| `calibration_metrics.py` | 20.D | LLM confidence is an opinion, not a probability: reliability diagrams with Wilson intervals, sample-weighted ECE, calibrate_confidence() mapping stated confidence onto the empirical win rate of its bucket (None = unreliable below the minimum sample), decision-level calibration over the journal (strictly before as_of). |
| `analysis_quality.py` | 20.E | The system learns how well it ANALYZES: evidence usefulness (win rates by evidence-domain presence), analyst value-added vs the base rate, recurring errors by market context, WAIT-hindsight (losers that carried decision-time warnings), hypothesis staleness, per-decision deterministic lessons. All derived views — recomputable, never stored twice. |
| `method_governance.py` | 20.F/G | Method fingerprints journaled with every decision (§F); the change bar (§G): no change to thinking method, analyst weights or strategies without independent tests, comparison against current, and a NAMED human approval — the registry refuses engine-issued approvals by construction. |

## Live-cycle integration

- `main.meeting()` grades pending outcomes right after MTF sync validation.
- **§20 supervision pipeline** (fail-closed): after the committee and before
  journaling, `_supervise()` runs structured reasoning → adversarial critic →
  research supervisor. REJECT/FORCE_WAIT convert the decision to an honest
  WAIT (journaled with the full verdict and unaddressed objections);
  DOWNGRADE caps the stated confidence. A supervision-layer crash fails
  CLOSED to FORCE_WAIT — a supervisor that cannot run must not become a
  rubber stamp.
- The committee payload and the "reasoning" snapshot carry the complete
  §20.F audit trail: hypotheses, evidence ledgers, contradictions,
  uncertainty drivers, critic objections, supervisor verdict, the method
  fingerprint (`prompt_version` on every decision row).
- The daily digest counts supervisor blocks.

## Non-negotiable invariants

1. **Signal-only**: nothing in this engine sends, simulates sending, or
   prepares to send an order.
2. **Hypothetical outcomes only**: every tracked outcome is flagged
   `hypothetical_research_outcome: true`.
3. **No look-ahead**: grading and regime labeling use only bars that had
   closed at the decision instant.
4. **Fail closed**: bad data quality, torn reloads, unreadable registries
   and unavailable embeddings refuse to produce numbers rather than guess.
5. **Human promotion**: the benchmarking engine can only advise
   (`MANUAL_REVIEW_*`); roles change exclusively through operator action.
6. **Full provenance**: every knowledge record and every validation figure
   carries the inputs needed to reproduce it.

## Safety configuration (unchanged)

`mode: signal_only`, `dry_run: true`, `kill_switch: true`,
`autonomous_enabled: false`, `demo_only: true` — and every risk limit
(`risk_pct`, `max_lot`, `max_daily_loss_pct`, `max_drawdown_pct`,
`max_spread_points`, `min_rr`) are exactly as they were before this branch.
