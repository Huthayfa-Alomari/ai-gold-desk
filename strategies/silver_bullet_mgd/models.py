"""Silver Bullet MGD — typed models (§12.C).

A faithful research port of the MQL5 EA's analytical layer. ARMED is an
analytical state only: nothing here can place, approve or execute an order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class SetupKind(IntEnum):
    NONE = 0
    REVERSAL = 1
    CONTINUATION = 2


class LifecycleState(IntEnum):
    """Nine-state research lifecycle (§12.F). ARMED never means execution."""
    IDLE = 0
    SCANNING = 1
    BUILDING = 2
    ARMED = 3
    PENDING = 4
    RUNNING = 5
    CLOSED = 6
    INVALIDATED = 7
    EXPIRED = 8


class FvgState(IntEnum):
    UNT = 0    # untouched
    TOU = 1    # touched (wick reached near edge)
    PF = 2     # partially filled (past midpoint)
    FF = 3     # fully filled (wick traversed the whole gap)
    INV = 4    # invalidated (age or close beyond far edge)


@dataclass(frozen=True)
class MgdConfig:
    """Research configuration mirroring the EA's analytical inputs.

    Execution-layer inputs (lot sizing, margin caps, deviation) are
    deliberately absent: sizing belongs to the Risk Manager, not here.
    """
    # Windows (New York local). Empty string disables a window.
    windows: tuple[tuple[int, int], ...] = ((3, 4), (10, 11), (14, 15))
    asia_session: tuple[int, int] = (19, 24)     # NY hours, may cross midnight
    london_session: tuple[int, int] = (2, 5)
    # Liquidity sources
    use_hod: bool = True
    use_pd: bool = True
    use_asia: bool = True
    use_london: bool = True
    use_eq: bool = False
    require_close_back: bool = True
    eq_pivot_len: int = 8
    # Structure: swing lengths for the M1/M5/M15 engines
    swing_lens: tuple[int, int, int] = (5, 3, 3)
    # FVG
    displacement_mult: float = 1.3
    require_displacement: bool = True
    fvg_max_age_bars: int = 96                  # bars of the FVG's own TF
    ifvg_max_age_bars: int = 48
    fvg_per_tf_cap: int = 20
    # Plan levels (research metadata only)
    sl_buffer: float = 0.40                     # price units (XAUUSD ticks default 4.0*0.01... EA default 4 ticks)
    tp_multiples: tuple[float, float, float] = (1.0, 2.0, 3.0)
    partial_ratios: tuple[float, float, float] = (0.5, 0.3, 0.2)
    min_sl_distance: float = 1.50
    require_ifvg_reclaim: bool = True
    require_window_for_continuation: bool = True
    # Lifecycze budgets
    signal_valid_m1_bars: int = 30
    max_signals_per_ny_day: int = 5
    max_signals_per_window: int = 2
    used_keys_cap: int = 30


@dataclass
class FvgRecord:
    engine: int                                  # 0=M1, 1=M5, 2=M15
    direction: int                               # +1 bull / -1 bear
    top: float
    bottom: float
    t0: int                                      # open time of the OLDEST candle (UTC)
    state: FvgState = FvgState.UNT
    displacement: bool = False

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass
class IfvgZone:
    engine: int
    direction: int                               # serving direction after CHoCH
    top: float
    bottom: float
    t0: int                                      # creation (CHoCH confirmation) time
    reclaimed: bool = False


@dataclass
class SweepState:
    """One active liquidity-sweep context (as in the EA: a single context)."""
    direction: int = 0                           # -1 highs swept (SHORT ctx) / +1 lows swept (LONG ctx)
    extreme: float = 0.0
    t0: int = 0
    sources: str = ""

    @property
    def active(self) -> bool:
        return self.direction != 0


@dataclass
class PlanDraft:
    """Candidate setup levels — research metadata only (§12.G)."""
    kind: SetupKind
    direction: int
    entry: float
    stop_loss: float
    risk: float
    tp1: float
    tp2: float
    tp3: float
    zone_top: float
    zone_bottom: float
    liquidity_source: str = ""
    engine: int = 0
    key: int = 0                                 # draft identity (fvg t0)


@dataclass
class MgdSignal:
    """Full structured outcome of one evaluation (§12.H)."""
    state: LifecycleState
    kind: SetupKind = SetupKind.NONE
    direction: int = 0
    plan: PlanDraft | None = None
    satisfied: dict[str, bool] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    bar_time: int = 0

    def to_dict(self) -> dict:
        plan = None
        if self.plan is not None:
            p = self.plan
            plan = {"kind": p.kind.name, "direction": "BUY" if p.direction == 1 else "SELL",
                    "entry": p.entry, "stop_loss": p.stop_loss, "risk": p.risk,
                    "tp1": p.tp1, "tp2": p.tp2, "tp3": p.tp3,
                    "liquidity_source": p.liquidity_source}
        return {"state": self.state.name, "kind": self.kind.name,
                "direction": self.direction, "plan": plan,
                "satisfied": dict(self.satisfied), "missing": list(self.missing),
                "notes": list(self.notes), "bar_time": self.bar_time}
