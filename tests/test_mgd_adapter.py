"""§12.I/J/L: MGD research adapters + no-execution safety verification."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import rules
from engine import run
from strategies.silver_bullet_mgd.adapter import (SilverBulletMgdAdapter,
                                                  evaluate_frames)
from tests.test_silver_bullet_mgd import _synthetic_reversal_frames

UTC = timezone.utc
PKG = Path(__file__).resolve().parent.parent / "strategies" / "silver_bullet_mgd"


# ── §12.L: the module cannot execute trades ──────────────────────────

FORBIDDEN_TOKENS = ("order_send", "CTrade", "MetaTrader5", "import mt5",
                    "from execution", "RiskManager", "order_calc", "BuyLimit",
                    "SellLimit", "PlaceLimitOrder", "CalcLots")


def test_mgd_package_contains_no_execution_capability():
    """The research port must not reference any order/execution API."""
    offenders = {}
    for path in sorted(PKG.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        hits = [token for token in FORBIDDEN_TOKENS if token in source]
        if hits:
            offenders[path.name] = hits
    assert not offenders, f"execution tokens found: {offenders}"


def test_mgd_package_imports_no_mt5_modules():
    """Importing the package must not pull in MT5 or the execution layer."""
    import subprocess
    probe = (
        "import sys\n"
        "import strategies.silver_bullet_mgd\n"
        "bad = [m for m in sys.modules if m.startswith('MetaTrader5')\n"
        "       or m == 'execution' or m == 'market_data_engine']\n"
        "assert not bad, bad\n"
        "print('clean')\n")
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, cwd=str(PKG.parent.parent))
    assert "clean" in result.stdout, result.stderr


# ── §12.J: backtest protocol integration ─────────────────────────────

def _backtest_frames():
    """Entry=M15-style bars, Higher=H4-style bars, canonical UTC."""
    start = int(datetime(2026, 6, 7, 13, 0, tzinfo=UTC).timestamp())
    entry_rows = [{"time": start + i * 900, "open": 2000.0, "high": 2001.0,
                   "low": 1999.0, "close": 2000.5} for i in range(400)]
    higher_rows = [{"time": start + i * 14400, "open": 2000.0, "high": 2010.0,
                    "low": 1990.0, "close": 2000.5} for i in range(60)]
    return pd.DataFrame(entry_rows), pd.DataFrame(higher_rows)


def test_adapter_conforms_to_backtest_protocol_and_is_incremental():
    entry, higher = _backtest_frames()
    adapter = SilverBulletMgdAdapter()
    # First call processes the warmup history; later calls only new bars.
    first = adapter(entry.iloc[:300], higher.iloc[:30])
    processed_after_first = adapter._last_entry_t
    assert processed_after_first == int(entry.time.iloc[299])
    second = adapter(entry.iloc[30:320], higher.iloc[28:34])
    assert adapter._last_entry_t == int(entry.time.iloc[319])  # only new bars
    # Either call may legitimately produce None (no setup) — the contract is
    # Signal-or-None with the right attribute shape.
    for sig in (first, second):
        if sig is not None:
            assert sig.side in {"BUY", "SELL"}
            # Valid stop/target geometry for the emitted side.
            if sig.side == "BUY":
                assert sig.stop < sig.target
            else:
                assert sig.stop > sig.target


def test_adapter_kind_filters_isolate_setup_models():
    """Reversal-only and continuation-only adapters never emit the other
    kind's plans (statistics stay separate, §12.J)."""
    frames = _synthetic_reversal_frames()      # contains a reversal arming
    h1 = pd.DataFrame([{"time": int(frames.time.iloc[0]) + i * 3600,
                        "open": 2000.0, "high": 2006.0, "low": 1994.0,
                        "close": 2000.5} for i in range(len(frames) // 12)])
    reversal = SilverBulletMgdAdapter(kinds=("REVERSAL",), entry_secs=60,
                                      higher_secs=3600)
    continuation = SilverBulletMgdAdapter(kinds=("CONTINUATION",), entry_secs=60,
                                          higher_secs=3600)
    combined = SilverBulletMgdAdapter(entry_secs=60, higher_secs=3600)
    r_sig = reversal(frames, h1)
    c_sig = continuation(frames, h1)
    a_sig = combined(frames, h1)
    assert r_sig is not None and r_sig.side == "BUY"   # the fixture arms a reversal
    assert c_sig is None                                # ...and no continuation
    assert a_sig is not None and a_sig.side == "BUY"


def test_mgd_strategies_run_through_standard_backtest_engine():
    """The registered variants replay via the EXISTING engine with identical
    costs — the §12.J identical-assumptions requirement."""
    for name in ("silver_bullet_mgd", "silver_bullet_mgd_reversal",
                 "silver_bullet_mgd_continuation"):
        assert name in rules.STRATEGIES
    entry, higher = _backtest_frames()
    results = {}
    for name in ("silver_bullet_mgd_reversal", "silver_bullet_mgd_continuation"):
        strategy = rules.STRATEGIES[name]
        trades = run(strategy, entry, higher, spread=0.3, slippage=0.05,
                     commission=0.07, window=300, entry_secs=900,
                     higher_secs=14400)
        results[name] = trades
        # The standard engine accepts every emitted signal's geometry.
        assert all(trades.r.notna()) if len(trades) else True
    assert set(results) == {"silver_bullet_mgd_reversal",
                            "silver_bullet_mgd_continuation"}


# ── §12.I: committee evidence payload ────────────────────────────────

def test_evaluate_frames_produces_committee_evidence():
    frames = {"M1": _synthetic_reversal_frames()}
    payload = evaluate_frames(frames)
    assert payload is not None
    assert payload["state"] in {"IDLE", "SCANNING", "BUILDING", "ARMED",
                                "PENDING", "RUNNING", "CLOSED", "INVALIDATED",
                                "EXPIRED"}
    assert "plan" in payload and "missing" in payload and "satisfied" in payload
    assert "cannot authorize a trade" in payload["note"]


def test_evaluate_frames_degrades_to_none_without_m1():
    assert evaluate_frames({}) is None
    assert evaluate_frames({"M5": pd.DataFrame([{"time": 1, "open": 1, "high": 1,
                                                 "low": 1, "close": 1}])}) is None


def test_committee_can_reject_mgd_evidence():
    """The payload is passive data: a committee that ignores it still runs
    (the integration can never force a trade decision)."""
    import committee
    from tests.test_committee_parallel import FakeStructured, market_ok

    llm = FakeStructured()
    result = committee.run_committee(
        market_ok(), {"available": True}, llm, llm,
        research={"silver_bullet_mgd": {"state": "ARMED", "plan": {"entry": 2000}}})
    assert result["final_decision"]["decision"] in {"BUY", "SELL", "WAIT"}
