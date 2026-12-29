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
   and non-HTTP(S) items; deduplicate by canonical article URL.
3. Pass only the source title, publisher description, timestamp and URL to the
   local Ollama deep model.
4. Require structured JSON with a constrained rating and source IDs. Reject
   invalid JSON, unknown source IDs, invalid confidence values, and any response
   returned by a non-Ollama provider. Committee prompts also remain local-only.
5. Preserve the source evidence in the macro context supplied to the committee.

The current ingestion window is 7 days (168 hours), request timeout is 8 seconds, and
successful macro summaries are cached for 15 minutes.

## Failure behavior

- If all RSS feeds fail or return malformed XML, macro analysis is unavailable;
  the orchestrator's existing fail-closed gate blocks the signal.
- If at least one feed responds but no fresh items exist, the system passes a
  neutral, zero-confidence context. It does not ask the model to invent a view.
- If Ollama is unavailable or returns invalid/unsupported output, macro analysis
  is unavailable and the signal is blocked.
- The macro-news feed does not create, update, or replace economic-calendar
  events. Calendar blackout checks remain an independent safety gate.
- RSS feeds provide metadata, not necessarily full article text. A headline is
  not treated as proof of the full story or of a market reaction.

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
