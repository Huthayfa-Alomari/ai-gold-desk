import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).parents[0]))
from engine import metrics, run
from rules import STRATEGIES, Signal

def frame(n, secs, seed=1):
    c = 2600 + np.random.default_rng(seed).normal(0, 3, n).cumsum()
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(dict(time=np.arange(n) * secs, open=o, close=c,
                             high=np.maximum(o, c) + 2, low=np.minimum(o, c) - 2))

ENTRY, HIGHER = frame(2500, 900), frame(400, 14400, 2)
HIGHER["time"] -= 300 * 14400
COSTS = dict(spread=0.3, slippage=0.05, commission=0.07)

@pytest.mark.parametrize("name", STRATEGIES)
def test_no_future_leak(name):
    full = run(STRATEGIES[name], ENTRY, HIGHER, **COSTS)
    part = run(STRATEGIES[name], ENTRY.iloc[:1500], HIGHER, **COSTS)
    pd.testing.assert_frame_equal(part, full[full.closed <= ENTRY.time.iat[1499]], check_dtype=False)

def test_stop_wins_and_costs_count():
    df = frame(302, 900)
    df.loc[300:, ["open", "high", "low", "close"]] = [100, 120, 80, 100]
    trades = run(lambda *a: Signal("BUY", 90, 110), df, HIGHER, **COSTS)
    assert (trades.r < -1).all() and len(trades) == 2

def test_metrics():
    trades = pd.DataFrame(dict(r=[-1, -1, 3.0], planned_rr=[2, 2, 2]))
    result = metrics(trades)
    assert (result["net_R"], result["max_dd_R"], result["max_losses_in_row"], result["profit_factor"]) == (1, 2, 2, 1.5)


def test_end_of_data_reports_open_position_without_realizing_it():
    df = frame(302, 900)
    df.loc[300:, ["open", "high", "low", "close"]] = [100, 101, 99, 100.5]
    trades = run(lambda *a: Signal("BUY", 90, 110), df, HIGHER,
                 include_open=True, **COSTS)
    opened = trades[trades.status == "OPEN"]
    assert len(opened) == 1
    assert pd.isna(opened.iloc[0].closed)
    assert pd.isna(opened.iloc[0].r)
    assert opened.iloc[0].mark_to_market_R > 0
    assert metrics(trades)["trades"] == len(trades[trades.status == "CLOSED"])
