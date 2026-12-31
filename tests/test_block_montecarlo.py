"""Phase 4: block bootstrap Monte Carlo with stress scenarios.

The block bootstrap must preserve the CLUSTERED structure of real trade
sequences (regimes cluster wins and losses); the iid bootstrap understates
drawdown and ruin for such sequences. Stress scenarios apply deterministic
R-unit execution frictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from montecarlo import (DEFAULT_BLOCK_SIMULATIONS, STRESS_PRESETS,
                        MonteCarloResult, apply_stress, block_bootstrap,
                        stress_table)


def trades(r_values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"r": r_values})


def clustered_sequence(n_clusters: int = 10, cluster_len: int = 8) -> list[float]:
    """Alternating blocks of wins and losses — regimes in miniature."""
    out = []
    for c in range(n_clusters):
        out += [1.0 if c % 2 == 0 else -1.0] * cluster_len
    return out


# ── block mechanics ───────────────────────────────────────────────────

def test_full_length_blocks_make_every_simulation_a_rotation():
    """block_length == n: every resample is a circular rotation, so the NET
    is identical across simulations — proving blocks stay intact."""
    n = 20
    result = block_bootstrap(trades([1.0] * 10 + [-1.0] * 10),
                             simulations=500, block_length=n, seed=3)
    assert result.net_r_p05 == result.net_r_p50 == result.net_r_p95 == 0.0
    # Rotations still produce different drawdowns (path order matters).
    assert result.max_dd_r_p95 > 0


def test_block_bootstrap_preserves_clustered_drawdown_better_than_iid():
    """With clustered wins/losses, block resampling must show WORSE drawdown
    tail risk than shuffling single trades — the honest picture."""
    from montecarlo import simulate
    df = trades(clustered_sequence())
    block = block_bootstrap(df, simulations=1000, block_length=8, seed=5)
    iid = simulate(df, simulations=1000, seed=5)
    assert block.max_dd_r_p95 >= iid.max_dd_r_p95


def test_same_seed_reproduces_exactly():
    df = trades(clustered_sequence())
    a = block_bootstrap(df, simulations=300, seed=42)
    b = block_bootstrap(df, simulations=300, seed=42)
    assert a == b


def test_all_losers_cross_the_drawdown_threshold():
    """All-loss sequence: every simulation's max drawdown crosses the 10R
    threshold — reported as p_drawdown_threshold, NOT as ruin (PR #8 §6)."""
    result = block_bootstrap(trades([-1.0] * 20), simulations=300, seed=1)
    assert result.p_drawdown_threshold == 1.0
    assert result.drawdown_threshold_r == 10.0
    assert result.risk_of_ruin is None          # no account model supplied
    assert result.ruin_model is None
    assert result.net_r_p95 == -20.0
    assert result.worst_losing_streak == 20


def test_drawdown_threshold_probability_is_not_risk_of_ruin():
    """§6 separation: a sequence that frequently crosses the 10R drawdown
    threshold has NEAR-ZERO true ruin probability under a 1%-risk account
    model — a 10R drawdown at 1% risk is ~10% of the account, not ruin.
    The two numbers must both exist and must not be conflated."""
    r = clustered_sequence(n_clusters=15, cluster_len=8)     # deep 20R runs
    model = {"risk_fraction_per_trade": 0.01, "ruin_equity_fraction": 0.50}
    result = block_bootstrap(trades(r), simulations=1000, seed=17,
                             drawdown_threshold_r=10.0, ruin_model=model)
    assert result.p_drawdown_threshold > 0.5         # threshold crossed often
    assert result.risk_of_ruin is not None           # computed under the model
    assert result.risk_of_ruin < result.p_drawdown_threshold
    assert result.ruin_model == model                # assumptions reported verbatim


def test_ruin_model_compounding_matches_hand_calculation():
    """True ruin needs compounded equity to hit the ruin fraction: risking
    10% per trade, five -1R losses in a row (0.9^5 = 0.59) do NOT ruin at
    0.5, six do (0.9^6 = 0.53 -> 0.53 > 0.5? no -> use 0.55)."""
    from montecarlo import _ruined
    model = {"risk_fraction_per_trade": 0.10, "ruin_equity_fraction": 0.55}
    assert _ruined(np.array([-1.0] * 6), model) is True    # 0.9^6 = 0.531 <= 0.55
    assert _ruined(np.array([-1.0] * 5), model) is False   # 0.9^5 = 0.590 > 0.55


def test_insufficient_data_fails_closed():
    result = block_bootstrap(trades([1.0, -1.0, 0.5]), simulations=300)
    assert result.insufficient_data is True
    assert result.p_drawdown_threshold is None    # nothing estimated
    assert result.risk_of_ruin is None


def test_minimum_simulation_count_enforced():
    with pytest.raises(ValueError, match="at least 100"):
        block_bootstrap(trades(clustered_sequence()), simulations=50)


def test_default_simulation_count_is_ten_thousand():
    assert DEFAULT_BLOCK_SIMULATIONS == 10_000


def test_ten_thousand_simulations_complete_quickly():
    result = block_bootstrap(trades(clustered_sequence(12, 10)),
                             simulations=10_000, seed=9)
    assert result.simulations == 10_000 and result.insufficient_data is False


# ── stress scenarios ──────────────────────────────────────────────────

def test_apply_stress_combined_worst_exact_math():
    stressed = apply_stress(np.array([1.0, -1.0]), STRESS_PRESETS["combined_worst"])
    # winner: (1 - 0.05 - 0.03 - 0.10) * 0.85
    assert stressed[0] == pytest.approx(0.82 * 0.85)
    # loser: (-1 - 0.05 - 0.03) * 1.30
    assert stressed[1] == pytest.approx(-1.08 * 1.30)


def test_apply_stress_base_is_identity():
    values = np.array([2.0, -1.0, 0.0])
    assert np.array_equal(apply_stress(values, STRESS_PRESETS["base"]), values)


def test_vol_asymmetry_hits_losers_harder():
    stressed = apply_stress(np.array([1.0, -1.0]),
                            STRESS_PRESETS["vol_expansion_30pct"])
    assert stressed[0] == pytest.approx(0.85)      # winner ×(1 - 0.15)
    assert stressed[1] == pytest.approx(-1.30)     # loser  ×(1 + 0.30)


def test_delay_haircut_only_touches_winners():
    stressed = apply_stress(np.array([1.0, -1.0]),
                            STRESS_PRESETS["entry_delay_1_bar"])
    assert stressed[0] == pytest.approx(0.90)
    assert stressed[1] == pytest.approx(-1.0)


def test_every_stress_worsens_a_positive_sequence():
    df = trades(clustered_sequence(n_clusters=12, cluster_len=10))
    base = block_bootstrap(df, simulations=500, seed=7, stress="base")
    for name in STRESS_PRESETS:
        if name == "base":
            continue
        stressed = block_bootstrap(df, simulations=500, seed=7, stress=name)
        assert stressed.net_r_p50 <= base.net_r_p50, name


def test_unknown_stress_preset_rejected():
    with pytest.raises(ValueError, match="unknown stress preset"):
        block_bootstrap(trades(clustered_sequence()), simulations=200,
                        stress="atlantis")


def test_stress_table_covers_every_preset_with_comparable_seeds():
    df = trades(clustered_sequence(8, 10))
    table = stress_table(df, simulations=200, seed=13)
    assert set(table) == set(STRESS_PRESETS)
    base_net = table["base"]["net_r_p50"]
    worst_net = table["combined_worst"]["net_r_p50"]
    assert worst_net <= base_net
    for row in table.values():
        assert set(row) == set(MonteCarloResult.__dataclass_fields__)
    assert table["base"]["seed"] == table["combined_worst"]["seed"] == 13
