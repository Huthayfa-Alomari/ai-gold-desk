import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).parents[1]))
from strategies.fib import find_setup, level

def test_levels_match_the_chart():
    zero, one = 3802.046, 3754.396
    for r, price in [(0.63, 3772.026), (0.78, 3764.879), (0.99, 3754.872),
                     (-0.33, 3817.770), (-0.66, 3833.494), (-0.99, 3849.219)]:
        assert level(zero, one, r) == pytest.approx(price, abs=0.002)

# swing high 110, pullback to 100, close above 110, top 120, small pullback
PATH = [104, 106, 110, 106, 104, 100, 103, 107, 112, 116, 120, 117, 115]

def frame(path):
    return pd.DataFrame([dict(high=p + .5, low=p - .5, close=p) for p in path])

def mirror(path):
    return [220 - p for p in path]

@pytest.mark.parametrize("side,path", [("BUY", PATH), ("SELL", mirror(PATH))])
def test_setup(side, path):
    s = find_setup(frame(path), frame(path))
    assert s.side == side
    assert {s.zero, s.one} == ({120.5, 99.5} if side == "BUY" else {99.5, 120.5})
    assert (s.stop < s.entries[1] < s.entries[0] < s.targets[0]) == (side == "BUY")

def test_against_higher_trend():
    assert find_setup(frame(PATH), frame(mirror(PATH))) is None

def test_entry_already_touched():
    late = PATH + [106]
    assert find_setup(frame(late), frame(PATH)) is None
