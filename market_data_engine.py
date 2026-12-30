"""Validated closed-candle MT5 market data adapter.

Integrity guarantees (spec section 4):
- closed candles only (copy_rates_from_pos starts at position 1),
- per-timeframe bar timestamps validated for alignment and future values,
- duplicate and missing (gap) candles are detected and rejected, never
  silently dropped or fabricated,
- D1/W1 gaps are validated against explicit session rules: skipped server
  dates must be weekend closures or configured broker holidays
  (settings.calendar_holidays); anything else fails closed,
- DST-shifting broker server clocks are tolerated only when explicitly
  configured (settings.server_observes_dst),
- freshness limits are timeframe-scaled and relaxed on weekends and
  configured holidays,
- broker symbol specifications are validated at connect,
- multi-timeframe synchronization is checked before committee analysis.

Calendar limitations (documented, deliberate): there is no universal XAUUSD
exchange calendar, so the closure model is weekend + explicitly configured
holidays in BROKER SERVER dates. An unknown gap raises DataError and blocks
analysis until the operator classifies it.

All failures raise DataError so callers fail closed.

OUTPUT CONTRACT (P0): every DataFrame returned by candles() carries
canonical UTC epoch seconds in its `time` column, regardless of the broker's
raw stamp convention (utc_epoch or server_wall_clock, see broker_time).
Downstream consumers must never subtract the server offset again.
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from broker_time import BrokerClock, StampMode, TimestampAmbiguity, eu_dst_active
from timezones import market_closed

try:
    import MetaTrader5 as mt5
except ImportError:
    class _MT5Unavailable:
        TIMEFRAME_W1 = 0
        TIMEFRAME_D1 = 0
        TIMEFRAME_H4 = 0
        TIMEFRAME_H1 = 0
        TIMEFRAME_M30 = 0
        TIMEFRAME_M15 = 0
        TIMEFRAME_M5 = 0
        TIMEFRAME_M1 = 0
        def __getattr__(self, name):
            def unavailable(*args, **kwargs):
                raise RuntimeError("MetaTrader5 is unavailable. Run on Windows with MT5 installed.")
            return unavailable
    mt5 = _MT5Unavailable()

TIMEFRAMES = {
    "W1": getattr(mt5, "TIMEFRAME_W1", 0), "D1": getattr(mt5, "TIMEFRAME_D1", 0),
    "H4": getattr(mt5, "TIMEFRAME_H4", 0), "H1": getattr(mt5, "TIMEFRAME_H1", 0),
    "M30": getattr(mt5, "TIMEFRAME_M30", 0), "M15": getattr(mt5, "TIMEFRAME_M15", 0),
    "M5": getattr(mt5, "TIMEFRAME_M5", 0), "M1": getattr(mt5, "TIMEFRAME_M1", 0),
}

TF_SECONDS = {"W1": 604800, "D1": 86400, "H4": 14400, "H1": 3600,
              "M30": 1800, "M15": 900, "M5": 300, "M1": 60}

DAY_SECONDS = 86400
WEEK_SECONDS = 604800
MAX_STALE_BARS = 3          # freshness limit in bar units
FUTURE_TOLERANCE_SECONDS = 120
DST_SHIFT_SECONDS = 3600    # tolerated only when cfg.server_observes_dst
MTF_MAX_SKEW_SECONDS = 900

logger = logging.getLogger(__name__)


class DataError(RuntimeError):
    pass


class MarketData:
    def __init__(self, cfg):
        self.cfg = cfg
        self.connected = False
        self._holidays: set[date] | None = None
        # Broker timestamp normalization (Phase 1): every stamp entering the
        # validation pipeline is converted to canonical UTC first. The live
        # tick establishes the convention once; candles reuse it.
        self._clock = BrokerClock(
            base_offset_hours=getattr(cfg, "server_utc_offset_hours", 2),
            server_observes_dst=getattr(cfg, "server_observes_dst", False),
            mode=getattr(cfg, "timestamp_mode", "auto"),
            tolerance_seconds=FUTURE_TOLERANCE_SECONDS,
        )
        self._convention: StampMode | None = None

    def _offset_seconds(self) -> int:
        return round(float(self.cfg.server_utc_offset_hours) * 3600)

    def _server_date(self, ts: int) -> date:
        """Broker-server calendar date of a canonical-UTC timestamp.

        Input MUST already be canonical UTC (see broker_time). The server
        wall clock of the instant is ts + base offset (+3600 inside the EU
        DST window when the server follows EU DST), so the calendar date is
        exact for both stamp conventions across the whole year.
        """
        utc_ts = int(ts)
        offset = self._offset_seconds()
        if self._server_dst and eu_dst_active(utc_ts):
            offset += DST_SHIFT_SECONDS
        return datetime.fromtimestamp(utc_ts + offset, tz=timezone.utc).date()

    def connect(self) -> None:
        if not mt5.initialize():
            raise DataError(f"MT5 initialize failed: {mt5.last_error()}")
        if not mt5.symbol_select(self.cfg.symbol, True):
            mt5.shutdown()
            raise DataError(f"Could not select {self.cfg.symbol}: {mt5.last_error()}")
        info = mt5.symbol_info(self.cfg.symbol)
        if info is None or not info.visible:
            mt5.shutdown()
            raise DataError(f"Symbol {self.cfg.symbol} is unavailable in Market Watch")
        self._validate_symbol_spec(info)
        self.connected = True

    @staticmethod
    def _validate_symbol_spec(info) -> None:
        """Reject brokers with unusable XAUUSD contract specifications."""
        def positive(name):
            value = float(getattr(info, name, 0.0) or 0.0)
            return value > 0
        for field in ("point", "trade_tick_size", "trade_contract_size", "volume_step", "volume_min"):
            if not positive(field):
                raise DataError(f"Symbol specification field '{field}' must be positive")
        if float(getattr(info, "volume_max", 0.0) or 0.0) < float(getattr(info, "volume_min", 1.0)):
            raise DataError("Symbol volume_max below volume_min")

    def reconnect(self) -> None:
        """Broker disconnection recovery: force a clean MT5 restart."""
        try:
            mt5.shutdown()
        except Exception:
            pass
        self.connected = False
        self.connect()

    # ── timestamp convention (Phase 1) ─────────────────────────────────
    def _establish_tick_convention(self, stamp: float, now: float) -> StampMode:
        """Detect the stamp convention from a live tick, once, then verify it.

        A mid-session convention flip (broker restart with different server
        time, or a torn feed) fails closed instead of being silently
        re-interpreted.
        """
        if self._convention is not None:
            normalized = self._clock.normalize_tick(stamp, self._convention, now)
            if not (-self._clock.tol <= now - normalized
                    <= self.cfg.max_tick_age_seconds + self._clock.tol):
                raise DataError(
                    f"Tick timestamps no longer match the established convention "
                    f"({self._convention.value}); refusing to re-interpret mid-session. "
                    f"raw_stamp={float(stamp):.0f} now={now:.0f} "
                    f"configured_offset={self._offset_seconds()}s"
                )
            return self._convention
        try:
            mode, offset = self._clock.detect_tick(stamp, now, self.cfg.max_tick_age_seconds)
        except TimestampAmbiguity as exc:
            raise DataError(f"Stale or future quote under every supported timestamp "
                            f"convention: {exc}") from None
        self._convention = mode
        logger.info(
            "Broker timestamp convention detected: %s (effective offset %+ds); "
            "raw tick stamp %.0f -> canonical UTC %.0f (configured base offset %+ds)",
            mode.value, offset, float(stamp),
            self._clock.normalize_tick(stamp, mode, now), self._offset_seconds(),
        )
        return mode

    def _candle_convention(self, newest_stamp: float, now: float, tf_seconds: int) -> StampMode:
        """Convention for a candle series.

        Live path: the tick-established convention is verified against the
        newest candle (a mismatch means the feed is inconsistent -> fail
        closed). Offline path (research/backtest, no tick seen yet): prefer
        the interpretation under which the newest closed bar is plausibly
        fresh, UTC first — deterministic and backward compatible with the
        existing offline fixtures.
        """
        clock = self._clock
        if clock.mode == "utc_epoch":
            return StampMode.UTC_EPOCH
        if clock.mode == "server_wall_clock":
            return StampMode.SERVER_WALL_CLOCK
        limit = 2 * tf_seconds + clock.tol
        if self._market_closed_or_holiday(now):
            limit = 7 * DAY_SECONDS          # weekend / holiday relaxation
        if self._convention is not None:
            normalized = clock.normalize_stamp(newest_stamp, self._convention)
            age = now - normalized
            if -clock.tol <= age <= limit:
                return self._convention
            if age < -clock.tol:
                # Future under the established convention: let the strict
                # future-timestamp gate raise its established error.
                return self._convention
            raise DataError(
                f"Candle timestamps are inconsistent with the tick-established "
                f"convention ({self._convention.value}): newest raw stamp "
                f"{float(newest_stamp):.0f} -> UTC {normalized:.0f}, age "
                f"{age:.0f}s (plausible limit {limit}s). The feed may be "
                f"mixing timestamp conventions."
            )
        # Candidate plausibility windows. UTC keeps the established skew
        # tolerance; the wall-clock reading additionally requires a
        # non-negative age — a CLOSED bar cannot open in the future under
        # the true convention, and this is what disambiguates a genuinely
        # future UTC stamp from a fresh wall-clock feed.
        windows = {
            StampMode.UTC_EPOCH: (-clock.tol, limit),
            StampMode.SERVER_WALL_CLOCK: (0, limit),
        }
        matches = [
            mode for mode, (lo, hi) in windows.items()
            if lo <= now - clock.normalize_stamp(newest_stamp, mode) <= hi
        ]
        if not matches:
            # No interpretation is fresh-plausible: the newest stamp is either
            # beyond EVERY convention's future tolerance or stale under all of
            # them. Fall through in UTC so the strict future/stale gates raise
            # their established error contracts (with an offset hint appended
            # for the wall-clock broker case).
            logger.warning(
                "Candle timestamps match no fresh-plausible convention (newest raw "
                "stamp %.0f, raw age %+.0f)s; delegating to the future/stale gates "
                "in UTC interpretation", float(newest_stamp), now - float(newest_stamp))
            return StampMode.UTC_EPOCH
        mode = matches[0]                    # deterministic UTC preference
        logger.debug("Candle timestamp convention (no tick seen): %s", mode.value)
        return mode

    def tick(self):
        tick = mt5.symbol_info_tick(self.cfg.symbol)
        if tick is None:
            raise DataError("No live tick received from MT5")
        msc = getattr(tick, "time_msc", 0)
        stamp = msc / 1000 if msc else tick.time
        if msc and abs(float(tick.time) - msc / 1000.0) > 1.0:
            raise DataError(
                f"Tick time/time_msc are inconsistent: time={tick.time} "
                f"time_msc={msc} (difference >1s)"
            )
        now = time.time()
        convention = self._establish_tick_convention(float(stamp), now)
        age = now - self._clock.normalize_tick(float(stamp), convention, now)
        if age > self.cfg.max_tick_age_seconds or age < -10:
            raise DataError(f"Stale or future quote: age={age:.1f}s")
        if not (float(tick.bid) > 0 and float(tick.ask) >= float(tick.bid)):
            raise DataError("Invalid bid/ask quote")
        return tick

    def _holiday_dates(self) -> set[date]:
        """Configured broker holidays (server dates), parsed fail-closed."""
        if getattr(self, "_holidays", None) is None:
            parsed: set[date] = set()
            for raw in getattr(self.cfg, "calendar_holidays", None) or ():
                try:
                    parsed.add(date.fromisoformat(str(raw)))
                except ValueError:
                    raise DataError(f"Invalid calendar_holidays entry: {raw!r}") from None
            self._holidays = parsed
        return self._holidays

    @property
    def _server_dst(self) -> bool:
        return bool(getattr(self.cfg, "server_observes_dst", False))

    @staticmethod
    def _residues_are_dst_pair(residues: set[int], modulus: int) -> bool:
        """True when the residues are one clock plus/minus the DST hour."""
        if len(residues) != 2:
            return False
        low, high = sorted(residues)
        return (high - low) == DST_SHIFT_SECONDS or (modulus - (high - low)) == DST_SHIFT_SECONDS

    def _validate_continuity(self, df: pd.DataFrame, tf: str) -> None:
        """Intraday: gaps must be weekend closure only; D1/W1: explicit rules."""
        times = df.time.to_numpy()
        if tf in {"D1", "W1"}:
            self._validate_d1_w1_alignment(times, tf)
            if tf == "D1":
                self._validate_d1_continuity(times)
            else:
                self._validate_w1_continuity(times)
            return
        seconds = TF_SECONDS[tf]
        for prev_ts, next_ts in zip(times[:-1], times[1:]):
            diff = int(next_ts) - int(prev_ts)
            if diff == seconds:
                continue
            if diff > seconds and self._gap_is_weekend(int(prev_ts), int(next_ts), seconds):
                continue
            raise DataError(
                f"Missing or inconsistent {tf} candles between "
                f"{int(prev_ts)} and {int(next_ts)} (gap={diff}s, expected={seconds}s)"
            )

    def _validate_d1_w1_alignment(self, times, tf: str) -> None:
        """D1/W1 stamps must share one broker-day (and week) grid residue.

        Wall-clock-stamped bars (the documented default) keep a constant
        residue; a DST-shifting server clock is accepted only when explicitly
        configured, and only as two residues exactly one hour apart.
        """
        day_residues = {int(t) % DAY_SECONDS for t in times}
        if len(day_residues) > 1 and not (self._server_dst and self._residues_are_dst_pair(
                day_residues, DAY_SECONDS)):
            raise DataError(
                f"Non-aligned {tf} bar timestamps: {len(day_residues)} distinct "
                f"broker-day grid residues {sorted(day_residues)[:4]}"
            )
        if tf == "W1":
            week_residues = {int(t) % WEEK_SECONDS for t in times}
            if len(week_residues) > 1 and not (self._server_dst and self._residues_are_dst_pair(
                    week_residues, WEEK_SECONDS)):
                raise DataError(
                    f"Non-aligned W1 bar timestamps: weekly stamps must share one "
                    f"weekday grid; residues {sorted(week_residues)[:4]}"
                )

    def _validate_d1_continuity(self, times) -> None:
        """Daily candles: every skipped server day must be an explained closure.

        A weekday with no D1 candle is a missing trading day unless it is a
        configured broker holiday; weekends are legitimate closures.
        """
        holidays = self._holiday_dates()
        for prev_ts, next_ts in zip(times[:-1], times[1:]):
            diff = int(next_ts) - int(prev_ts)
            days = round(diff / DAY_SECONDS)
            residue = diff - days * DAY_SECONDS
            if days < 1:
                raise DataError(f"Non-monotonic D1 candle times at {int(prev_ts)}")
            if residue != 0 and not (self._server_dst and abs(residue) <= DST_SHIFT_SECONDS):
                raise DataError(
                    f"Missing or inconsistent D1 candles between {int(prev_ts)} and "
                    f"{int(next_ts)} (gap={diff}s, expected {days}*86400s "
                    f"+{residue}s unexplained by the configured calendar)"
                )
            if days == 1:
                continue
            skipped = [self._server_date(int(prev_ts)) + timedelta(days=n)
                       for n in range(1, days)]
            unexplained = [d for d in skipped if d.weekday() < 5 and d not in holidays]
            if unexplained:
                raise DataError(
                    f"Missing D1 candles between {int(prev_ts)} and {int(next_ts)}: "
                    f"unexplained non-trading server weekday(s) {unexplained[:3]} "
                    "(not weekend, not in calendar_holidays)"
                )

    def _validate_w1_continuity(self, times) -> None:
        """Weekly candles: a skipped week is legitimate only when the whole
        trading week (Mon-Fri in server dates) is configured as holiday."""
        holidays = self._holiday_dates()
        for prev_ts, next_ts in zip(times[:-1], times[1:]):
            diff = int(next_ts) - int(prev_ts)
            weeks = round(diff / WEEK_SECONDS)
            residue = diff - weeks * WEEK_SECONDS
            if weeks < 1:
                raise DataError(f"Non-monotonic W1 candle times at {int(prev_ts)}")
            if residue != 0 and not (self._server_dst and abs(residue) <= DST_SHIFT_SECONDS):
                raise DataError(
                    f"Missing or inconsistent W1 candles between {int(prev_ts)} and "
                    f"{int(next_ts)} (gap={diff}s, expected {weeks}*604800s "
                    f"+{residue}s unexplained by the configured calendar)"
                )
            if weeks == 1:
                continue
            prev_monday = self._server_date(int(prev_ts))
            prev_monday -= timedelta(days=prev_monday.weekday())
            next_monday = self._server_date(int(next_ts))
            next_monday -= timedelta(days=next_monday.weekday())
            missing_weeks = (next_monday - prev_monday).days // 7 - 1
            for w in range(1, missing_weeks + 1):
                week_start = prev_monday + timedelta(weeks=w)
                trading_days = [week_start + timedelta(days=i) for i in range(5)]
                unexplained = [d for d in trading_days if d not in holidays]
                if unexplained:
                    raise DataError(
                        f"Missing W1 candles between {int(prev_ts)} and {int(next_ts)}: "
                        f"week of {week_start.isoformat()} has unexplained trading "
                        f"day(s) {unexplained[:3]} not in calendar_holidays"
                    )

    @staticmethod
    def _gap_is_weekend(start_ts: int, end_ts: int, seconds: int) -> bool:
        """True only when every skipped bar timestamp falls in the closed weekend."""
        for ts in range(start_ts + seconds, end_ts, seconds):
            if not market_closed(ts):
                return False
        return True

    def _market_closed_or_holiday(self, now: float) -> bool:
        """Freshness relaxation window: weekend closure or a configured holiday."""
        if market_closed(now):
            return True
        return self._server_date(int(now)) in self._holiday_dates()

    def _validate_freshness(self, df: pd.DataFrame, tf: str, now: float) -> None:
        age = now - float(df.time.iloc[-1])
        limit = TF_SECONDS[tf] * MAX_STALE_BARS
        if age > limit and not self._market_closed_or_holiday(now):
            raise DataError(
                f"{tf} data is stale: last closed bar is {age/3600:.1f}h old "
                f"(limit {limit/3600:.1f}h) while the market is open"
            )

    def candles(self, timeframe: str, count: int | None = None, *, now_ts: float | None = None) -> pd.DataFrame:
        if timeframe not in TIMEFRAMES:
            raise DataError(f"Unsupported timeframe: {timeframe}")
        amount = count or max(self.cfg.min_bars + 20, 300)
        rates = mt5.copy_rates_from_pos(self.cfg.symbol, TIMEFRAMES[timeframe], 1, amount)
        if rates is None or len(rates) < self.cfg.min_bars:
            raise DataError(f"Not enough closed {timeframe} candles ({0 if rates is None else len(rates)})")
        df = pd.DataFrame(rates)
        required = {"time", "open", "high", "low", "close"}
        if not required.issubset(df.columns):
            raise DataError(f"MT5 response missing columns: {sorted(required - set(df.columns))}")
        df = df.sort_values("time").reset_index(drop=True)
        now = time.time() if now_ts is None else float(now_ts)
        seconds = TF_SECONDS[timeframe]
        # Intraday bars must sit on ONE constant grid of the broker's own
        # clock. Wall-clock brokers stamp on the SERVER grid, which as epoch
        # residues is offset by server_utc_offset_hours (e.g. EET H4 bars at
        # server 04:00 = 02:00 UTC = residue 7200) — so any single constant
        # residue is legitimate; more than one is misalignment, except a
        # DST hour pair on DST-following servers. D1/W1 grids are checked
        # inside _validate_continuity.
        if seconds < DAY_SECONDS:
            residues = {int(t) % seconds for t in df.time}
            if len(residues) > 1 and not (
                    self._server_dst and self._residues_are_dst_pair(residues, seconds)):
                raise DataError(
                    f"Non-aligned {timeframe} bar timestamps: {len(residues)} distinct "
                    f"grid residues {sorted(residues)[:4]} (expected one constant broker grid)"
                )
        # Normalize every stamp to canonical UTC BEFORE any time comparison:
        # wall-clock brokers stamp ~2h ahead of UTC, which previously tripped
        # the future/freshness gates (Phase 1 fix).
        convention = self._candle_convention(float(df.time.iloc[-1]), now, seconds)
        if convention is StampMode.SERVER_WALL_CLOCK:
            df["time"] = self._clock.normalize_series(df.time.tolist(), convention)
        if df.time.duplicated().any():
            raise DataError(f"Duplicate {timeframe} candles detected at bar times "
                            f"{sorted(df.time[df.time.duplicated()].unique()[:3].tolist())}")
        if int(df.time.max()) > now + FUTURE_TOLERANCE_SECONDS:
            raise DataError(
                f"Future {timeframe} bar timestamp {int(df.time.max())} > now+tolerance "
                f"(now={now:.0f}, configured server offset {self._offset_seconds()}s; if the "
                f"broker stamps server wall-clock time, check server_utc_offset_hours/"
                f"server_observes_dst, or set timestamp_mode=server_wall_clock)"
            )
        self._validate_continuity(df, timeframe)
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        valid = (
            df[["open", "high", "low", "close"]].notna().all(axis=1)
            & (df[["open", "high", "low", "close"]] > 0).all(axis=1)
            & (df.high >= df[["open", "close", "low"]].max(axis=1))
            & (df.low <= df[["open", "close", "high"]].min(axis=1))
        )
        df = df.loc[valid].reset_index(drop=True)
        if len(df) < self.cfg.min_bars:
            raise DataError(f"Invalid OHLC candles left only {len(df)} bars on {timeframe}")
        self._validate_freshness(df, timeframe, now)
        df["time"] = df["time"].astype("int64")
        if "spread" not in df.columns:
            df["spread"] = 0
        return df

    def last_bar(self, timeframe: str = "H1") -> int:
        return int(self.candles(timeframe, self.cfg.min_bars + 5).time.iloc[-1])


def validate_mtf_sync(last_bars: dict[str, int]) -> None:
    """All requested timeframes must be closed out within one own-period + skew.

    The H1 feed naturally lags M1 by up to an hour; a feed whose last closed bar
    is older than its own timeframe plus the skew budget is stale and rejected.
    """
    if not last_bars:
        raise DataError("No timeframe bars supplied for synchronization check")
    newest_tf = max(last_bars, key=lambda tf: last_bars[tf])
    newest = last_bars[newest_tf]
    for tf, ts in last_bars.items():
        allowed_lag = TF_SECONDS[tf] + MTF_MAX_SKEW_SECONDS
        if newest - int(ts) > allowed_lag:
            raise DataError(
                f"{tf} candles are unsynchronized: last closed bar {newest - int(ts)}s "
                f"older than {newest_tf} (allowed {allowed_lag}s)"
            )
