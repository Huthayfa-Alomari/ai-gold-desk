# Hybrid macro-news pipeline

## Runtime selection

Set this in the local, untracked `.env` file:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_DEEP_MODEL=qwen2.5:14b-instruct
```

The configured Ollama model must already be installed and running. AI Gold Desk
does not download, install or launch Ollama. In `ollama` mode both committee
models and macro-news analysis use the local Ollama service only; configured
`OPENAI_COMPAT_*` credentials are ignored. If Ollama is unavailable, the cycle
fails closed. The existing TradingAgents workflow remains available with
`LLM_PROVIDER=tradingagents`. An explicit `LLM_PROVIDER=router` selection enables
the separate local-first compatible-provider fallback path.

## Data path

When `LLM_PROVIDER=ollama`:

1. Fetch recent RSS metadata from Federal Reserve press releases, BLS CPI,
   employment and PPI news-release feeds plus their official latest-number feeds,
   and BEA releases.
2. Normalize publication timestamps to UTC; discard undated, stale, future-dated
   and non-HTTP(S) items; deduplicate by article URL; decode HTML entities and
   remove publisher HTML tags from descriptions.
3. Apply deterministic relevance labels before the model call. Regulatory or
   non-macro items are excluded from directional analysis. GDP growth and
   personal-income/nominal-consumption releases remain activity evidence; they
   are not automatically treated as inflation or as a gold signal.
4. Require an explicit source-reported surprise versus expectations or an
   observed USD/yield move before asking the model for a directional assessment.
   Otherwise return `INSUFFICIENT_DATA` with zero confidence and preserve the
   relevant source IDs; the LLM is not asked to manufacture a direction.
5. For eligible evidence, send only relevant publisher evidence to local Ollama.
   Require JSON, citations to supplied source IDs, and valid output fields.
   Non-Ollama responses, invalid JSON, unknown IDs and invalid confidence values
   are rejected.
6. Cap the model's qualitative confidence score at 60. This is a conservative
   ceiling, not a statistically calibrated probability.
7. Preserve the full fetched evidence plus relevance labels in the macro context
   supplied to the committee. In committee architecture C, the macro specialist
   is skipped when `evidence_sufficient` is false. In other architectures, its
   mandate explicitly requires abstention when macro evidence is insufficient.

The current ingestion window is 7 days (168 hours), request timeout is 8 seconds,
and successful macro contexts are cached for 15 minutes. The macro cache version
is bumped when interpretation rules change so stale directional results are not
reused.

## Availability versus evidence sufficiency

These are separate states:

- `available=false`: all configured feeds failed, Ollama failed, or the analysis
  response was invalid. The orchestrator's existing fail-closed gate blocks the
  signal.
- `available=true` and `evidence_sufficient=false`: the data pipeline responded,
  but it could not establish a defensible macro direction. The macro rating is
  `INSUFFICIENT_DATA` with confidence 0. The macro specialist abstains; other
  committee specialists may still assess market and technical evidence.
- `available=true` and `evidence_sufficient=true`: relevant evidence includes a
  directional catalyst. Ollama may provide a qualified assessment, subject to
  the confidence ceiling and source-citation validation.

## Failure behavior and safety boundaries

- If all RSS feeds fail or return malformed XML, macro analysis is unavailable;
  the orchestrator's existing fail-closed gate blocks the signal.
- If feeds respond but no fresh or sufficiently relevant evidence exists, the
  system returns `INSUFFICIENT_DATA`; it does not invent a neutral or directional
  macro narrative.
- When `evidence_sufficient` is false, the macro specialist is deterministically
  removed from round 1 and debate in committee architectures A, B and C. This is
  a code-level omission, not merely an instruction asking the LLM to abstain.
- If Ollama is unavailable or returns invalid/unsupported output, macro analysis
  is unavailable and the signal is blocked.
- The macro-news feed does not create, update, or replace economic-calendar
  events. Calendar blackout checks remain an independent safety gate.
- RSS feeds provide publisher metadata, not necessarily full article text. A
  headline is not treated as proof of the full story or of a market reaction.
- This pipeline is research context only. It does not submit orders or change
  execution, risk-manager, or kill-switch behavior.

## Sources

- Federal Reserve all press releases RSS:
  https://www.federalreserve.gov/feeds/press_all.xml
- Federal Reserve monetary policy RSS:
  https://www.federalreserve.gov/feeds/press_monetary.xml
- BLS CPI news releases RSS:
  https://www.bls.gov/feed/cpi.rss
- BLS CPI latest numbers RSS:
  https://www.bls.gov/feed/cpi_latest.rss
- BLS Employment Situation RSS:
  https://www.bls.gov/feed/empsit.rss
- BLS Current Employment Statistics latest numbers RSS:
  https://www.bls.gov/feed/ces_latest.rss
- BLS Current Population Survey latest numbers RSS:
  https://www.bls.gov/feed/cps_latest.rss
- BLS PPI news releases RSS:
  https://www.bls.gov/feed/ppi.rss
- BLS PPI latest numbers RSS:
  https://www.bls.gov/feed/ppi_latest.rss
- BLS Principal Economic Indicators latest numbers RSS:
  https://www.bls.gov/feed/bls_latest.rss
- Bureau of Economic Analysis RSS:
  https://apps.bea.gov/rss/rss.xml

The Federal Reserve documents its public RSS feeds at
https://www.federalreserve.gov/feeds/feeds.htm.

## Validation

Run the offline suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Live validation requires a reachable network, a running local Ollama instance,
and a configured model. A successful offline test suite does not establish
source uptime, news completeness, model quality, or trading performance.
