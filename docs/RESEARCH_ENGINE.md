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
| `outcome_tracker.py` | 2 | Grades every journaled BUY/SELL against post-decision closed candles. **Timeline contract (PR #8 §2)**: `decision_ts` = wall-clock UTC issue instant (ceil-captured after committee + supervisor + risk, before plan journaling) is the inclusive grading boundary — a bar opening before the decision NEVER grades, even when it closes after it; `reference_bar_ts` is informational provenance; legacy `as_of` signals keep strictly-after semantics. **Lifecycle (§3)**: PENDING is not final — full horizon without TP/SL → `EXPIRED (horizon_reached)`, validity elapsed → `EXPIRED (validity_window_elapsed)`; expired windows are never rescanned; pending discovery is a dedicated paged query on `outcome_json IS NULL` (a growing history can never lose a pending signal); `history_provider` supplies deep read-only M15 history for signals older than the live window. **Ordering (§4)**: validity is checked BEFORE any TP/SL; bars overlapping the expiry are excluded; LIMIT fills only on bars entirely within validity, fill price = limit price (research assumption), fill-bar TP never credited, fill-bar SL counts, both → AMBIGUOUS. DB-derived pending set (restart-safe), idempotent via the journal's append-once outcome column. |
| `market_regime.py` | 3 | Deterministic 11-regime classifier (ADX/DI, Kaufman efficiency, ATR percentile + trajectory, range position, TR-vs-median). Hard data-quality gate fails closed to `uncertain/0`. Drift + transitions. `regime_at()` labels any decision instant with strictly closed bars. |
| `mtf_context.py` | 3 | One alignment picture: HTF bias (D1/H4) vs LTF (H1/M15), weighted confluence, conflicts stated as explicit pairs. `inform_only: True` by construction. |
| `risk_metrics.py` | PR #8 §6 | Leaf metrics module over COMPLETED trades' R multiples: `profit_factor` (with the `undefined_no_gross_loss` sentinel — never infinity — plus winning/losing counts), `max_drawdown_r` on the documented additive-R equity curve (magnitude, peak/trough, duration in trades, recovery in trades, underwater flag; no % of capital — that needs an account model), `expectancy_suite` (mean, stdev, Student-t CI, win rate + Wilson, PF, payoff ratio) — every payload carries its trade count. |
| `walkforward.py` | 4 | `purged_walk_forward()`: time-segmented folds with leakage control (train trades whose holding period crosses the test window are purged; test trades inside the embargo gap are dropped), rolling/expanding origins, per-fold regime breakdown, **per-fold metric suites (§6)** and **`pooled_oos()`** aggregating exactly the kept test trades across folds. Methodology limitations documented in the module docstring. |
| `montecarlo.py` | 4 | `block_bootstrap()` (default 10k sims): circular block bootstrap preserving clustered win/loss structure; `StressScenario` presets (spread, slippage, delay, volatility asymmetry) applied in R units. **§6 ruin semantics**: `p_drawdown_threshold` = P(max additive-R drawdown ≥ `drawdown_threshold_r`, default 10R ≈ a ~10% account drawdown at 1% risk) is NEVER called ruin; `risk_of_ruin` is computed only under an explicit `ruin_model` (compounded fractional-risk equity reaching `ruin_equity_fraction`), echoed verbatim in results, `None` otherwise. Every result embeds the actual simulation count + seed. |
| `quant_validation.py` | 4 | One report assembling sample gates + Wilson CI + the §6 metric suites (whole sample, per fold, pooled OOS) + purged WF + block MC + stress table, every assumption embedded for reproducibility (including the drawdown threshold and the ruin model). Verdicts: `INSUFFICIENT_DATA / REJECTED / STRESSED / PROVISIONAL`. CLI: `python quant_validation.py trades.csv [--bars m15.csv]` |
| `benchmarking.py` | 5 | Leaderboard (identical pipeline for everyone), pre-set `ACCEPTANCE_CRITERIA` (the drawdown bar is `max_p_drawdown_threshold` — what it always actually measured), `promotion_advisory()` whose vocabulary is `MANUAL_REVIEW_*` only, and an append-only `RolesRegistry` with rollback. The code never promotes anything. |
| `knowledge_store.py` | 6 | Provenance-complete, append-only knowledge base (source, URL, both timestamps, sha256, reliability class). A/B/C kinds: dated numeric facts / educational / hypotheses-must-be-tested. Hash-based dedup. CLI: `ingest-macro / stats / search`. |
| `rag.py` | 6 | Local-Ollama-embeddings retrieval with content-hash caching (each record embeds once; cache survives restarts). `retrieve_with_citations()` renders context from the records so answers stay traceable. Unavailable Ollama fails closed; `keyword_search` is the explicit fallback. |
| `youtube_research.py` | 7 | Permission-compliant video research: public oEmbed **metadata only** (no key, no scraping, no downloads) + transcripts the operator owns. Rule-based extraction demands direction + magnitude + condition before a claim enters the store as `C_HYPOTHESIS` (COMMUNITY reliability). |
| `structured_reasoning.py` | 20.A | The auditable eight-step walk: hypotheses grouped by direction with supporting/opposing evidence ledgers, contradictions stated loudly, information quality, deterministic uncertainty score with every contribution listed. The audit payload explicitly disclaims storing any model's internal chain of thought. Consumes the §5 unified similar-cases contract. |
| `adversarial_critic.py` | 20.B | The six mandated challenge questions as mechanical checks: unfalsifiable analysis, opposing evidence outweighing support, conflicting indicators, weak macro evidence, unclassifiable regime, hostile market state, confirmation-bias markers — and the binding rule: a majority vote is not evidence (MAJORITY_ONLY_BASIS is a HIGH objection). **§9**: a deterministic CODE-RULE layer, not an AI model — every objection is a fixed, named, reproducible rule. |
| `research_supervisor.py` | 20.C | The final quality authority: REJECT / FORCE_WAIT / DOWNGRADE_CONFIDENCE / APPROVE by deterministic cascade. High-severity objections cannot be outvoted; the supervisor's only directional power is DOWN (it can cap confidence, never raise it). **§9**: a deterministic CODE-RULE layer, not an AI model. |
| `advisory_reviewer.py` | PR #8 §9 | OPTIONAL LLM second opinion (default OFF, `ADVISORY_LLM_ENABLED`): annotates the already-recorded supervision verdict and is journaled as pure annotation. By construction it cannot remove or soften a deterministic objection, raise or set confidence, approve a strategy, or unblock a signal; the payload carries no verdict-shaped keys at all. Failures degrade to unavailable — the deterministic pipeline is exactly what it would be without this module. |
| `calibration_metrics.py` | 20.D | LLM confidence is an opinion, not a probability: reliability diagrams with Wilson intervals, sample-weighted ECE, calibrate_confidence() mapping stated confidence onto the empirical win rate of its bucket (None = unreliable below the minimum sample), decision-level calibration over the journal (strictly before as_of; grades the COMMITTEE'S final decisions — no analyst selection applies here). |
| `analysis_quality.py` | 20.E | The system learns how well it ANALYZES: evidence usefulness (win rates by evidence-domain presence), analyst value-added in TWO labelled views (§7: committee-agreement and independent), recurring errors by market context, WAIT-hindsight (losers that carried decision-time warnings), hypothesis staleness, per-decision deterministic lessons. All derived views — recomputable, never stored twice. |
| `learning.py` | 20.E/§5 | `CalibrationAdvisor` (committee-agreement calibration — selection bias documented: only analysts whose direction matched the traded side are graded, dissenters are not graded there) and `SimilarCaseMemory` under the **unified contract (§5)**: `comparable_cases`, `neighbors_used`, `decisive_cases`, `tp1_count`, `sl_count`, `win_rate` (a FRACTION 0-1, `win_rate_unit`), `sample_sufficient` — win_rate over decisive (TP1/SL) outcomes only; OPEN/AMBIGUOUS/EXPIRED/LIMIT_NOT_FILLED never enter the denominator. |
| `agent_performance.py` | 20.E/§7 | Per-analyst reports in TWO labelled views: committee-agreement accuracy (graded only on trades whose traded side the analyst endorsed; dissenters never graded there) and independent directional accuracy (the realised move grades every analyst including dissenters — approximate for them, labelled as such). Both with sample sizes, Wilson CIs and min-sample gates. |
| `method_governance.py` | 20.F/G | Method fingerprints journaled with every decision (§F); the change bar (§G): no change to thinking method, analyst weights or strategies without independent tests, comparison against current, and a NAMED human approval — the registry refuses engine-issued approvals by construction. |

## Live-cycle integration

- `main.meeting()` grades pending outcomes right after MTF sync validation —
  with `now_ts` and a read-only `history_provider` (`_m15_history_provider`,
  the same MarketData closed-candle interface the analysts use) so signals
  older than the live window still get graded from deep history.
- **§20 supervision pipeline** (fail-closed): after the committee and before
  journaling, `_supervise()` runs structured reasoning → adversarial critic →
  research supervisor. REJECT/FORCE_WAIT convert the decision to an honest
  WAIT (journaled with the full verdict and unaddressed objections);
  DOWNGRADE caps the stated confidence. A supervision-layer crash fails
  CLOSED to FORCE_WAIT — a supervisor that cannot run must not become a
  rubber stamp. The critic and supervisor are deterministic code rules
  (§9); an optional advisory-only LLM second opinion
  (`ADVISORY_LLM_ENABLED`, default off) is journaled as pure annotation and
  changes nothing.
- The committee payload and the "reasoning" snapshot carry the complete
  §20.F audit trail: hypotheses, evidence ledgers, contradictions,
  uncertainty drivers, critic objections, supervisor verdict, the method
  fingerprint (`prompt_version` on every decision row).
- The daily digest counts supervisor blocks.
- The final signal payload carries `entry_type`, `as_of`/`reference_bar_ts`
  (the last CLOSED M15 bar the analysis referenced) **and `decision_ts`**
  — the wall-clock UTC instant the signal was issued (§2), captured after
  the committee, supervisor and risk checks and recorded directly before
  the plan is journaled. Grading uses ONLY bars opening at/after
  `decision_ts`, so no candle the analysis could already have seen can
  decide a grade.
- `_research_evidence()` attaches per-TF regime evidence, the MTF context
  and the cited knowledge bundle; the knowledge retrieval **query is built
  from this cycle's decision context (§8)** — H1 regime label and drift,
  MTF alignment and HTF bias, structure trend, volatility
  expansion/compression, the macro rating and driver categories, and the
  session — never a static string, and never from retrieved text (the
  store cannot feed its own query). All of it is journaled with the cycle
  as the `features` snapshot.
- `macro_view()` is computed BEFORE the research evidence so the macro
  rating drives the knowledge query; it ingests the SAME fetched RSS items
  into the knowledge store (idempotent; store failures never block the
  macro view).
- The daily digest includes hypothetical outcome counts.

## Non-negotiable invariants

1. **Signal-only**: nothing in this engine sends, simulates sending, or
   prepares to send an order.
2. **Hypothetical outcomes only**: every tracked outcome is flagged
   `hypothetical_research_outcome: true`.
3. **No look-ahead**: grading uses ONLY bars that OPEN at/after the
   signal's `decision_ts` (the issue instant) — a bar that opened before
   the decision never grades, even when it closed after it. Regime
   labeling uses only bars that had closed at the decision instant.
4. **Fail closed**: bad data quality, torn reloads, unreadable registries
   and unavailable embeddings refuse to produce numbers rather than guess.
5. **Human promotion**: the benchmarking engine can only advise
   (`MANUAL_REVIEW_*`); roles change exclusively through operator action.
6. **Full provenance**: every knowledge record and every validation figure
   carries the inputs needed to reproduce it.
7. **Honest metrics (§6)**: profit factor is `undefined_no_gross_loss`
   when there are no losers (never infinity); drawdown-threshold
   probability is never labelled "risk of ruin" — true ruin is computed
   only under an explicit, echoed account model.
8. **Labelled analyst views (§7)**: committee-agreement performance and
   independent directional accuracy are reported separately, with sample
   sizes and CIs; dissenters are never failed for dissenting.

## Safety configuration (unchanged)

`mode: signal_only`, `dry_run: true`, `kill_switch: true`,
`autonomous_enabled: false`, `demo_only: true` — and every risk limit
(`risk_pct`, `max_lot`, `max_daily_loss_pct`, `max_drawdown_pct`,
`max_spread_points`, `min_rr`) are exactly as they were before this branch.
