# Strategy Specifications

Strategies are plugins: pure functions over closed candles producing typed
`StrategySignal`s (three take-profits, partial ratios, break-even rule,
session binding, evidence). They never execute anything — they are research
evidence for the committee and the backtester. The independent RiskManager
remains the only gate to execution.

## A. Silver Bullet MGD (`strategies/silver_bullet.py`)

Checklist, every condition required, on closed candles only:

1. **Session**: the current instant is inside a New York Silver Bullet window
   — 03:00-04:00, 10:00-11:00 or 14:00-15:00 NY — DST-correct via the IANA
   tz database, never fixed UTC offsets.
2. **Direction**: M15 and M5 structural bias agree (last BOS/CHoCH side).
3. **Liquidity**: a sweep of the relevant side — for BUY a wick below prior
   lows that closes back above them — beyond a meaningful level (LOD, PDL or
   Asia low; mirrored for SELL).
4. **Entry**: an unfilled 3-candle FVG created after the sweep in the trade
   direction; limit entry at the FVG midpoint.
5. **Stop**: beyond the sweep wick extreme plus a 0.1 ATR buffer.
6. **Targets**: TP1 = 1R, TP2 = 2R, TP3 = 3R (R = entry − stop).
7. **Management**: partial exits 50% / 30% / 20% at TP1/2/3; stop moves to
   entry (break-even) after TP1.
8. **Daily cap**: at most 5 trades per New York day.

Any missing condition returns no signal — no partial setups.

## A2. Silver Bullet MGD — full research port (`strategies/silver_bullet_mgd/`)

A faithful signal-only port of the supplied `Silver_Bullet_MGD_EA.mq5`
analytical layer. Two INDEPENDENT setup models with separate statistics
(never merged):

- **Reversal** (c1..c6): inside a NY window → multi-source liquidity sweep
  (HOD/LOD, PDH/PDL, Asia, London, optional EQH/EQL) with close-back
  validation → displacement FVG after the sweep (M1 preferred) → CHoCH
  confirmed AFTER the sweep → IFVG reclaim (or entry-mid touch) → price
  back inside the entry zone.
- **Continuation** (c1c..c3c): fresh same-day 5m/15m trend → eligible
  same-direction FVG → price pulling back into it now; no FVG reuse.

Research lifecycle (nine states): IDLE → SCANNING → BUILDING → ARMED →
PENDING → RUNNING → CLOSED / INVALIDATED / EXPIRED. **ARMED is analytical
only** — it never means an order exists. One reversal per sweep;
continuation keys prevent FVG reuse; per-day (5) and per-window (2) caps.

Preserved EA rules: displacement-average excludes the displacement candle
(the 20 completed bars up to and including the pattern's oldest candle);
pivot TIME watermarks (consumed pivots never revive; newest wins); BOS/CHoCH
confirmed on closed bars with the confirmation instant; FVG states
UNT/TOU/PF/FF/INV with aging and close-beyond invalidation; sweep violation
(price accepting beyond the extreme clears the context).

The MQL5 execution layer (CTrade, limit placement, lot sizing, trade sync)
is deliberately NOT ported — sizing belongs to the independent RiskManager
and `InpLiveTrade=true` is never honoured. The module has no order API of
any kind (verified by regression tests scanning the package source).

Backtest variants registered in `rules.STRATEGIES`:
`silver_bullet_mgd`, `silver_bullet_mgd_reversal`,
`silver_bullet_mgd_continuation` — identical data, costs and outcome
definitions via the standard runner. Committee integration: the engine's
structured evidence (`state/plan/satisfied/missing`) enters the research
payload as `silver_bullet_mgd`; the committee may always reject it.

## B. Fibonacci Retracement (`strategies/fib_retracement.py`)

1. **Directional zone**: D1/H4 structure defines the impulse direction
   (`find_setup` requires M15 and H4 breaks to agree; D1 must not oppose).
2. **Setup**: confirmed impulse leg on M15 with fractal-confirmed swings;
   retracement entries at 0.63 and 0.78 of the leg.
3. **Zone states**:
   - price inside the zone without confirmation → **ZONE ALERT** only
     (never executable);
   - bounce candle closing back beyond the first entry → full signal;
   - structure broken through the 0.99 invalidation → no trade.
4. **Stop**: the 0.99 retracement (invalidation) level.
5. **Targets**: the −0.33 / −0.66 / −0.99 extensions.
6. **Options**: fixed lot, alert-only mode.

The same rules are backtested by `rules.STRATEGIES` through both engine
variants; see [BACKTESTING.md](BACKTESTING.md).
