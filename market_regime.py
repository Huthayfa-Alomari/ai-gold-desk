"""Market Regime Detection Engine (Phase 3).

Classifies the market into exactly ONE of eleven regimes from MEASURABLE
features only — deterministic rules, no LLM guessing, no discretionary
labels:

    strong_up_trend, strong_down_trend, sideways_range,
    high_volatility, low_volatility,
    breakout, vol_expansion, vol_compression,
    news_driven, liquidity_shock, uncertain

Every classification carries the full feature vector that produced it, a
confidence, drift (how the features are evolving) and — through
RegimeDetector — the transition from the previous state. Data quality is a
HARD gate: not-OK quality, insufficient history or torn (non-monotonic)
series classify as `uncertain` with confidence 0 and never guess.

The regime is CONTEXT for the committee and for research; it never casts a
vote and never gates a signal on its own (see mtf_context.inform_only).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REGIME_LABELS = (
    "strong_up_trend", "strong_down_trend", "sideways_range",
    "high_volatility", "low_volatility",
    "breakout", "vol_expansion", "vol_compression",
    "news_driven", "liquidity_shock", "uncertain",
)

MIN_BARS = 120                # below this the answer is "uncertain", period
_DRIFT_BARS = 20              # feature evolution window

# Thresholds are part of the auditable contract; every one is measurable.
_ADX_TREND = 25.0             # Wilder ADX: trend regime floor
_ADX_FLAT = 20.0              # below this + low ER -> sideways
_ER_TREND = 0.35              # Kaufman efficiency ratio: directional floor
_ER_FLAT = 0.25
_POS_EXTREME_UP = 0.98        # range position: 50-bar extreme escape
_POS_EXTREME_DN = 0.02
_POS_TREND_UP = 0.60          # where price sits in the 50-bar range
_POS_TREND_DN = 0.40
_SHOCK_TR_RATIO = 5.0         # last bar TR vs median of prior 50 TRs
_NEWS_DISPLACEMENT_ATR = 1.5  # |6-bar move| in ATR units for news_driven
_VOL_EXPANSION = 1.5          # ATR(5)/ATR(34)
_VOL_COMPRESSION = 0.70
_ATR_PCT_HIGH = 130.0         # ATR vs its 100-bar mean, in percent
_ATR_PCT_LOW = 70.0


@dataclass(frozen=True)
class RegimeState:
    label: str
    confidence: int                      # 0-100
    as_of_bar: int                       # last closed bar (canonical UTC)
    features: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)
    transition: dict = field(default_factory=dict)
    reasons: tuple = ()                  # the rule(s) that fired, for audit


# ── measurable features ──────────────────────────────────────────

def _true_range(df: pd.DataFrame) -> pd.Series:
    close = df.close
    return pd.concat([df.high - df.low,
                      (df.high - close.shift()).abs(),
                      (df.low - close.shift()).abs()], axis=1).max(axis=1)


def regime_features(df: pd.DataFrame) -> dict:
    """The auditable feature vector behind every regime label."""
    if len(df) < 2:
        return {}
    high, low, close = df.high, df.low, df.close
    tr = _true_range(df)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # Wilder's directional movement.
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                        index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                         index=df.index)
    atr_w = tr.ewm(alpha=1 / 14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_w
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Volatility level and its short-term trajectory.
    atr_pct = atr14 / atr14.rolling(100, min_periods=20).mean() * 100
    atr_fast = tr.rolling(5).mean()
    atr_slow = tr.rolling(34).mean()

    # Kaufman efficiency: net displacement / total path travelled.
    n = min(20, len(df) - 1)
    changes = close.diff().abs().tail(n).sum()
    net = abs(float(close.iloc[-1] - close.iloc[-1 - n]))
    er = net / changes if changes > 0 else 0.0

    # 50-bar range position of the close.
    win = df.tail(50)
    rng = float(win.high.max() - win.low.min())
    pos = (float(close.iloc[-1]) - float(win.low.min())) / rng if rng > 0 else 0.5

    prior = tr.iloc[-51:-1]
    tr_median = float(prior.median()) if len(prior) else float("nan")

    def rnd(value, digits=3):
        return round(float(value), digits) if pd.notna(value) else None

    return {
        "adx14": rnd(adx.iloc[-1]), "di_plus": rnd(plus_di.iloc[-1]),
        "di_minus": rnd(minus_di.iloc[-1]),
        "atr14": rnd(atr14.iloc[-1]),
        "atr_percentile_pct": rnd(atr_pct.iloc[-1]),
        "atr_fast_slow_ratio": rnd(atr_fast.iloc[-1] / atr_slow.iloc[-1])
            if pd.notna(atr_slow.iloc[-1]) and atr_slow.iloc[-1] > 0 else None,
        "efficiency_ratio": round(float(er), 3),
        "range_position_50": round(float(pos), 3),
        "last_bar_tr_vs_median": rnd(tr.iloc[-1] / tr_median)
            if tr_median and tr_median > 0 else None,
        "displacement_6bar_atr": rnd(
            abs(float(close.iloc[-1] - close.iloc[-7])) / atr14.iloc[-1])
            if len(df) >= 7 and atr14.iloc[-1] > 0 else None,
    }


def _drift(df: pd.DataFrame) -> dict:
    """How the features are EVOLVING (trend maturing / vol building)."""
    head = df.iloc[:-_DRIFT_BARS] if len(df) > _DRIFT_BARS else df.iloc[:1]
    now_f, then_f = regime_features(df), regime_features(head)
    out: dict = {}
    for key in ("adx14", "atr_percentile_pct", "efficiency_ratio",
                "range_position_50"):
        now_v, then_v = now_f.get(key), then_f.get(key)
        if now_v is None or then_v is None:
            continue
        delta = now_v - then_v
        out[key] = {"delta": round(delta, 3),
                    "direction": "rising" if delta > 0.05 else
                                 "falling" if delta < -0.05 else "flat"}
    out["summary"] = _drift_summary(out)
    return out


def _drift_summary(drift: dict) -> str:
    adx = drift.get("adx14", {}).get("direction", "flat")
    vol = drift.get("atr_percentile_pct", {}).get("direction", "flat")
    if adx == "rising" and vol != "falling":
        return "trend_strengthening"
    if adx == "falling":
        return "trend_weakening"
    if vol == "rising":
        return "volatility_building"
    if vol == "falling":
        return "volatility_easing"
    return "stable"


# ── the classification cascade ────────────────────────────────────

def detect_regime(df: pd.DataFrame, *, news_window_active: bool = False,
                  data_quality: str = "OK") -> RegimeState:
    """Classify ONE timeframe's series. First matching rule wins; every
    branch documents the rule that fired."""
    as_of = int(df.time.iloc[-1]) if len(df) else 0
    gated = _gated(df, data_quality)
    if gated is not None:
        return gated

    f = regime_features(df)

    # 1. liquidity shock: one bar trades a multiple of the recent median bar.
    ratio = f["last_bar_tr_vs_median"]
    if ratio is not None and ratio >= _SHOCK_TR_RATIO:
        return _state("liquidity_shock", 70 + min(30, (ratio - _SHOCK_TR_RATIO) * 10),
                      as_of, f, df, f"last bar TR = {ratio:.1f}x median of prior 50")

    # 2. news-driven: active news window AND real displacement behind it.
    if news_window_active and (f["displacement_6bar_atr"] or 0) >= _NEWS_DISPLACEMENT_ATR:
        return _state("news_driven", 60 + min(40, f["displacement_6bar_atr"] * 10),
                      as_of, f, df,
                      f"news window active with {f['displacement_6bar_atr']:.1f} ATR "
                      "displacement over 6 bars")

    # 3. breakout: escape beyond the 50-bar extreme out of a compressed box.
    box = df.iloc[-21:-1]
    box_rng = float(box.high.max() - box.low.min()) if len(box) else float("inf")
    escaped_up = f["range_position_50"] >= _POS_EXTREME_UP
    escaped_dn = f["range_position_50"] <= _POS_EXTREME_DN
    compressed = bool(f["atr14"]) and box_rng <= 8 * f["atr14"]
    if (escaped_up or escaped_dn) and compressed:
        side = "upward" if escaped_up else "downward"
        return _state("breakout",
                      65 + min(35, 100 * max(0.0, f["efficiency_ratio"])),
                      as_of, f, df,
                      f"{side} escape from a compressed 20-bar box")

    # 4. strong trend: ADX + efficiency + DI agreement + range position.
    if f["adx14"] is not None and f["adx14"] >= _ADX_TREND \
            and f["efficiency_ratio"] >= _ER_TREND:
        if f["di_plus"] > f["di_minus"] and f["range_position_50"] >= _POS_TREND_UP:
            return _state("strong_up_trend",
                          50 + min(50, (f["adx14"] - _ADX_TREND) * 2
                                   + (f["efficiency_ratio"] - _ER_TREND) * 50),
                          as_of, f, df,
                          f"ADX {f['adx14']:.0f} with ER {f['efficiency_ratio']:.2f}, "
                          "+DI dominant, price in the upper range")
        if f["di_minus"] > f["di_plus"] and f["range_position_50"] <= _POS_TREND_DN:
            return _state("strong_down_trend",
                          50 + min(50, (f["adx14"] - _ADX_TREND) * 2
                                   + (f["efficiency_ratio"] - _ER_TREND) * 50),
                          as_of, f, df,
                          f"ADX {f['adx14']:.0f} with ER {f['efficiency_ratio']:.2f}, "
                          "-DI dominant, price in the lower range")

    # 5. sideways: no direction, no efficiency, price mid-range, and the
    # volatility STABLE (level in the normal band, trajectory flat). A
    # violent, exploding or collapsing "range" is classified by the
    # volatility branches below — it is not a stable, tradeable range.
    fs_ratio = f["atr_fast_slow_ratio"]
    ratio_stable = fs_ratio is None or _VOL_COMPRESSION < fs_ratio < 1.3
    level_stable = f["atr_percentile_pct"] is None or \
        _ATR_PCT_LOW <= f["atr_percentile_pct"] <= _ATR_PCT_HIGH
    if f["adx14"] is not None and f["adx14"] <= _ADX_FLAT \
            and f["efficiency_ratio"] <= _ER_FLAT \
            and 0.2 <= f["range_position_50"] <= 0.8 \
            and ratio_stable and level_stable:
        return _state("sideways_range",
                      50 + min(50, (_ADX_FLAT - f["adx14"]) * 2
                               + (_ER_FLAT - f["efficiency_ratio"]) * 100),
                      as_of, f, df,
                      f"ADX {f['adx14']:.0f} with ER {f['efficiency_ratio']:.2f} "
                      "and price mid-range")

    # 6-7. volatility trajectory: short ATR running away from / collapsing
    # toward the slow ATR (regardless of level).
    ratio_fs = f["atr_fast_slow_ratio"]
    if ratio_fs is not None and ratio_fs >= _VOL_EXPANSION:
        return _state("vol_expansion", 50 + min(50, (ratio_fs - _VOL_EXPANSION) * 80),
                      as_of, f, df, f"ATR(5)/ATR(34) = {ratio_fs:.2f}")
    if ratio_fs is not None and ratio_fs <= _VOL_COMPRESSION:
        return _state("vol_compression", 50 + min(50, (_VOL_COMPRESSION - ratio_fs) * 100),
                      as_of, f, df, f"ATR(5)/ATR(34) = {ratio_fs:.2f}")

    # 8-9. volatility level extremes.
    if f["atr_percentile_pct"] is not None and f["atr_percentile_pct"] >= _ATR_PCT_HIGH:
        return _state("high_volatility",
                      50 + min(50, (f["atr_percentile_pct"] - _ATR_PCT_HIGH) * 0.8),
                      as_of, f, df, f"ATR at {f['atr_percentile_pct']:.0f}% of its mean")
    if f["atr_percentile_pct"] is not None and f["atr_percentile_pct"] <= _ATR_PCT_LOW:
        return _state("low_volatility",
                      50 + min(50, (_ATR_PCT_LOW - f["atr_percentile_pct"]) * 0.8),
                      as_of, f, df, f"ATR at {f['atr_percentile_pct']:.0f}% of its mean")

    # 10. nothing dominant: honest "uncertain", NOT a guess.
    return _state("uncertain", 25, as_of, f, df, "no rule dominant")


def _gated(df: pd.DataFrame, data_quality: str) -> RegimeState | None:
    """Hard data-quality gate — fail-closed to uncertain/0."""
    if str(data_quality).upper() not in {"OK", "OK_WARN"}:
        last = int(df.time.iloc[-1]) if df is not None and len(df) else 0
        return RegimeState("uncertain", 0, last,
                           reasons=(f"data_quality={data_quality}",))
    if df is None or len(df) < MIN_BARS:
        last = int(df.time.iloc[-1]) if df is not None and len(df) else 0
        return RegimeState("uncertain", 0, last,
                           reasons=(f"insufficient history ({0 if df is None else len(df)}"
                                    f" bars < {MIN_BARS})",))
    times = df.time.to_numpy()
    if (times[1:] <= times[:-1]).any():
        return RegimeState("uncertain", 0, int(times[-1]),
                           reasons=("non-monotonic time series (torn reload)",))
    return None


def _state(label: str, confidence: float, as_of: int, f: dict,
           df: pd.DataFrame, *reasons: str) -> RegimeState:
    return RegimeState(label=label, confidence=int(max(0, min(100, confidence))),
                       as_of_bar=as_of, features=f, drift=_drift(df),
                       reasons=reasons)


# ── stateful wrapper for live cycles ──────────────────────────────

class RegimeDetector:
    """Tracks the previous state to expose transitions and dwell time.

    Purely in-memory: a restart simply loses transition history (the label
    itself is recomputed from bars every cycle and never depends on it).
    """

    def __init__(self, *, news_window_active: bool = False):
        self.news_window_active = news_window_active
        self._prev: RegimeState | None = None
        self._entered_at_bar: int = 0

    def update(self, df: pd.DataFrame, *, news_window_active: bool | None = None,
               data_quality: str = "OK") -> RegimeState:
        if news_window_active is not None:
            self.news_window_active = news_window_active
        state = detect_regime(df, news_window_active=self.news_window_active,
                              data_quality=data_quality)
        if self._prev is None:
            self._entered_at_bar = state.as_of_bar
        elif state.label != self._prev.label:
            # Duration of the regime we just LEFT, measured against the bar
            # at which it was entered — before the entry point moves on.
            transition = {"from": self._prev.label, "to": state.label,
                          "prev_duration_bars": self._duration_bars(
                              df, state.as_of_bar)}
            self._entered_at_bar = state.as_of_bar
            state = replace(state, transition=transition)
        self._prev = state
        return state

    def _duration_bars(self, df: pd.DataFrame, now_bar: int) -> int:
        diffs = np.diff(df.time.to_numpy())
        step = int(np.median(diffs[diffs > 0])) if (diffs > 0).any() else 900
        return max(0, (now_bar - self._entered_at_bar) // max(1, step))


def regime_evidence(state: RegimeState) -> dict:
    """Compact, committee-facing summary (attached to research evidence)."""
    return {"label": state.label, "confidence": state.confidence,
            "as_of_bar": state.as_of_bar, "features": state.features,
            "drift": state.drift, "transition": state.transition or None,
            "reasons": list(state.reasons), "inform_only": True}


# ── point-in-time labeling (no look-ahead) ────────────────────────────

def regime_at(bars: pd.DataFrame, ts: int, *,
              news_window_active: bool = False) -> str:
    """Regime label as of a decision instant `ts` (epoch seconds).

    Strictly bars that had fully CLOSED by `ts` participate — a bar whose
    window extends past the decision instant never labels it. Below the
    minimum history the answer is `uncertain`, never a guess.
    """
    if bars is None or bars.empty:
        return "uncertain"
    diffs = np.diff(bars.time.to_numpy())
    step = int(np.median(diffs[diffs > 0])) if (diffs > 0).any() else 900
    closed = bars[bars.time + step <= int(ts)]
    if len(closed) < MIN_BARS:
        return "uncertain"
    return detect_regime(closed.tail(200),
                         news_window_active=news_window_active).label


def label_trades(trades: "pd.DataFrame", bars: pd.DataFrame, *,
                 regime_col: str = "regime") -> "pd.DataFrame":
    """Copy of `trades` carrying each decision's point-in-time regime label.

    Feeds purged_walk_forward's per-fold regime breakdown. Trades without a
    usable bar window label `uncertain` rather than dropping rows.
    """
    if trades is None or trades.empty:
        return trades.copy() if trades is not None else trades
    out = trades.copy()
    out[regime_col] = [regime_at(bars, int(ts)) for ts in out["opened"]]
    return out
