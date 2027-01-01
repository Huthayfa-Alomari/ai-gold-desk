# Tick Data Pipeline

This pipeline archives historical MT5 quote updates for research. It does not
place, modify, or close orders.

## Archive layout

A UTC calendar day is one independently verifiable gzip shard:

~~~text
data/ticks/
  XAUUSD/
    manifest.json
    2026-06/
      XAUUSD_2026-06-15.csv.gz
      XAUUSD_2026-06-15.meta.json
~~~

The default info mode (COPY_TICKS_INFO) records Bid/Ask quote updates.
The all mode (COPY_TICKS_ALL) records all terminal tick changes. Do not mix
modes in one archive. The exporter uses timezone-aware UTC boundaries and
half-open daily windows [00:00 UTC, next 00:00 UTC). It preserves source order
and same-millisecond events; it never sorts or silently deduplicates ticks.

Each shard has a SHA-256 sidecar, UTC timestamp policy, symbol point/digits,
terminal version, source mode, quote-validity counts, spread diagnostics,
and row/time coverage. Empty days are represented by valid header-only
shards, which distinguishes an exported no-tick day from a missing export.
Interrupted .partial files are not treated as complete. Existing shards are
verified and skipped on rerun; use --overwrite only when intentionally
replacing an archive.

## Export

Run from the repository root in the Windows Python environment where
MetaTrader5 is installed and the terminal is connected:

~~~powershell
.\.venv\Scripts\python.exe export_ticks.py --start-date 2026-06-15 --end-date 2026-06-15
~~~

Dates are inclusive UTC calendar dates. Start with a single known day and
inspect the shard and metadata before exporting larger ranges. A broader
range is exported one day at a time and can resume from completed shards:

~~~powershell
.\.venv\Scripts\python.exe export_ticks.py --start-date 2024-02-21 --end-date 2026-12-31
~~~

To retrieve all tick changes rather than Bid/Ask quote changes:

~~~powershell
.\.venv\Scripts\python.exe export_ticks.py --start-date 2026-06-15 --end-date 2026-06-15 --mode all
~~~

Use a separate output directory for a different symbol point or tick mode.
The data/ticks archive is intentionally ignored by Git.

## Point-in-time quote provider

Load only the date range needed for one research run:

~~~python
from tick_data import TickQuoteStore

quotes = TickQuoteStore.from_directory(
    "data/ticks", "XAUUSD", "2026-06-15", "2026-06-15", point=0.01
)
entry = quotes.execution_price(
    decision_time_ms, "BUY", max_age_ms=2_000
)
if entry is None:
    # No usable quote at or before the decision timestamp.
    pass
else:
    ask_price, quote = entry
~~~

The provider performs a strict as-of lookup: no future quote is visible. If the
latest event indicates an invalid/empty book, it blocks fallback to an older
quote. Quotes older than the caller-supplied max_age_ms are rejected. BUY
orders execute against Ask; SELL orders execute against Bid. Closing a long is
a SELL and closing a short is a BUY. Spread is already embedded in Bid/Ask and
must not be subtracted a second time.

## Current scope and limitations

- This first version exports quote updates and supports a complete tick archive
  reader. It does not yet model queue position, market impact, broker rejection,
  partial fills, or exchange order-book depth.
- COPY_TICKS_INFO records quote changes with full Bid/Ask snapshots; it is not
  a transaction tape.
- Missing daily shards fail closed when loading a date range.
- max_age_ms must be selected and tested for each strategy/timeframe; no
  universal age threshold is assumed.
- Tick history availability depends on the connected broker/terminal history.
  An empty day is recorded as empty, not automatically classified as a market
  closure.
- This pipeline is research-only and does not alter the live execution path.
