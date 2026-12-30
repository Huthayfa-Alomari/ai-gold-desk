"""Typed strategy contracts: signals, context and configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class StrategySignal:
    """A complete, executable-shaped trade plan produced by a strategy.

    Fields follow the risk engine's expectations so a signal can be routed
    through the proposal -> risk -> approval pipeline without re-derivation.
    """

    strategy: str
    side: str                                    # BUY / SELL
    entry_type: str                              # MARKET / LIMIT
    entry: float
    stop_loss: float
    take_profits: tuple[float, float, float]     # TP1 / TP2 / TP3
    partial_ratios: tuple[float, float, float] = (0.5, 0.3, 0.2)
    break_even_after_tp1: bool = True
    ny_day_key: str = ""
    session_window: str = ""
    expires_at: datetime | None = None
    reason: str = ""
    evidence: tuple[str, ...] = field(default_factory=tuple)
    zone_alert: bool = False                     # research alert only, never executes
    fixed_lot: float | None = None

    def r_multiple(self) -> float:
        risk = abs(self.entry - self.stop_loss)
        if risk <= 0:
            return 0.0
        return abs(self.take_profits[0] - self.entry) / risk

    @property
    def executable(self) -> bool:
        risk = abs(self.entry - self.stop_loss)
        if risk <= 0 or self.zone_alert:
            return False
        if self.side == "BUY":
            return (self.stop_loss < self.entry
                    and all(tp > self.entry for tp in self.take_profits))
        if self.side == "SELL":
            return (self.stop_loss > self.entry
                    and all(tp < self.entry for tp in self.take_profits))
        return False


@dataclass(frozen=True)
class StrategyContext:
    now: datetime
    # Legacy field kept for constructor compatibility. Candle timestamps are
    # canonical UTC (P0 contract): strategies must NEVER use this value to
    # shift candle timestamps — it exists only if a future display need
    # genuinely requires the broker's calendar offset.
    server_utc_offset_hours: float = 2.0
    trades_today: int = 0


@dataclass(frozen=True)
class SilverBulletConfig:
    """Silver Bullet MGD configuration (spec 8A)."""

    sweep_lookback_bars: int = 20
    fvg_lookback_bars: int = 12
    sl_buffer_atr: float = 0.1
    tp_multiples: tuple[float, float, float] = (1.0, 2.0, 3.0)
    partial_ratios: tuple[float, float, float] = (0.5, 0.3, 0.2)
    max_trades_per_ny_day: int = 5
    require_m15_m5_agreement: bool = True


@dataclass(frozen=True)
class FibRetracementConfig:
    """Fibonacci retracement strategy configuration (spec 8B)."""

    confirm_bounce: bool = True
    fixed_lot: float | None = None
    require_d1_alignment: bool = True
    zone_alert_only: bool = False
