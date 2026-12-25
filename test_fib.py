import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).parents[0]))
from fib import find_setup, level

def test_levels_match_the_chart():
    zero, one = 3802.046, 3754.396
    for ratio, price in [(0.63, 3772.026), (0.78, 3764.879), (0.99, 3754.872),
                         (-0.33, 3817.770), (-0.66, 3833.494), (-0.99, 3849.219)]:
        assert level(zero, one, ratio) == pytest.approx(price, abs=0.002)

PATH = [104, 106, 110, 106, 104, 100, 103, 107, 112, 116, 120, 117, 115]
def frame(path):
    return pd.DataFrame([dict(high=p + .5, low=p - .5, close=p) for p in path])
def mirror(path):
    return [220 - p for p in path]

@pytest.mark.parametrize("side,path", [("BUY", PATH), ("SELL", mirror(PATH))])
def test_setup(side, path):
    setup = find_setup(frame(path), frame(path))
    assert setup.side == side

def test_against_higher_trend():
    assert find_setup(frame(PATH), frame(mirror(PATH))) is None

def test_entry_already_touched():
    assert find_setup(frame(PATH + [106]), frame(PATH)) is None
