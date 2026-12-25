# MT5 and Demo Account Setup

1. Install the MT5 terminal from your broker and log in.
2. Open a **demo** account: File → Open Demo Account, or use the broker's portal.
   The execution layer independently verifies `ACCOUNT_TRADE_MODE_DEMO` before
   any order and blocks live accounts even if configuration is edited.
3. Add `XAUUSD` to Market Watch (right-click → Symbols).
4. Check the symbol specification (right-click → Specification): point size,
   volume min/step/max, contract size. The adapter rejects unusable specs
   (zero point/tick/step, inverted volume range) at connect.
5. Keep the terminal open while `python main.py` runs; the Python API talks to
   the terminal via IPC on the same machine.

## Broker server timezone

`server_utc_offset_hours` in `settings.yaml` must match your broker's fixed
UTC offset (commonly +2 or +3). It converts bar timestamps to UTC and anchors
the daily counters at broker midnight. If unsure, compare a candle's time in
the terminal with UTC.
