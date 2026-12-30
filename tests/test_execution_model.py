"""§10: realistic execution model — scenarios, provenance, measurement."""
from __future__ import annotations

import random

import pytest

from execution_model import (SCENARIOS, CostSpec, ExecutionModel, SimulatedTrade,
                             apply_to_trade, from_demo_records, measured_model)


def trade(side="BUY", entry=2000.0, stop=1995.0, target=2010.0):
    return SimulatedTrade(side=side, entry=entry, stop=stop, target=target)


def test_baseline_scenario_matches_historical_constants():
    baseline = SCENARIOS["baseline"]
    assert baseline.spread.value == pytest.approx(0.30)
    assert baseline.slippage.value == pytest.approx(0.05)
    assert baseline.commission.value == pytest.approx(0.07)


def test_scenarios_form_a_stress_ladder():
    assert (SCENARIOS["optimistic"].slippage.value
            < SCENARIOS["baseline"].slippage.value
            < SCENARIOS["conservative"].slippage.value)


def test_every_parameter_carries_provenance():
    for name, model in SCENARIOS.items():
        provenance = model.provenance()
        assert provenance and all(v for v in provenance.values()), name


def test_invalid_models_are_rejected_never_run():
    with pytest.raises(ValueError, match="provenance"):
        CostSpec(0.1, "vibes")
    with pytest.raises(ValueError, match="non-negative"):
        CostSpec(-1.0, "measured")
    with pytest.raises(ValueError, match="probabilities"):
        ExecutionModel(CostSpec(0.3, "broker_spec"), CostSpec(0.1, "measured"),
                       CostSpec(0.07, "simulated"), rejection_probability=1.5)
    with pytest.raises(ValueError, match="delay_bars"):
        ExecutionModel(CostSpec(0.3, "broker_spec"), CostSpec(0.1, "measured"),
                       CostSpec(0.07, "simulated"), delay_bars=-2)


def test_apply_to_trade_adverse_costs_and_determinism():
    model = SCENARIOS["conservative"]
    # Force no random events for the pure-cost check.
    rng = random.Random(0)
    first = apply_to_trade(trade(), model, random.Random(42))
    second = apply_to_trade(trade(), model, random.Random(42))
    assert first.entry == second.entry            # deterministic under a seed
    assert first.entry > 2000.0                   # BUY entry moves against us
    short = apply_to_trade(trade("SELL", 2000.0, 2005.0, 1990.0), model,
                           random.Random(42))
    assert short.entry < 2000.0                   # SELL entry moves against us


def test_rejection_and_requote_paths():
    always_reject = ExecutionModel(CostSpec(0.3, "broker_spec"),
                                   CostSpec(0.05, "simulated"),
                                   CostSpec(0.07, "simulated"),
                                   rejection_probability=1.0, name="reject")
    result = apply_to_trade(trade(), always_reject, random.Random(1))
    assert result.filled is False and "rejected" in result.events

    always_requote = ExecutionModel(CostSpec(0.3, "broker_spec"),
                                    CostSpec(0.10, "measured"),
                                    CostSpec(0.07, "simulated"),
                                    requote_probability=1.0, name="requote")
    result = apply_to_trade(trade(), always_requote, random.Random(1))
    assert "requoted" in result.events
    assert result.entry == pytest.approx(2000.0 + 2 * 0.10)  # slippage twice


def test_stop_level_floor_pushes_tight_stops():
    model = ExecutionModel(CostSpec(0.3, "broker_spec"), CostSpec(0.0, "measured"),
                           CostSpec(0.0, "simulated"),
                           stop_level_floor=CostSpec(5.0, "broker_spec"),
                           name="floor")
    tight = apply_to_trade(trade("BUY", 2000.0, 1999.0, 2010.0), model,
                           random.Random(1))
    assert "stop_level_adjusted" in tight.events
    assert tight.stop == pytest.approx(1995.0)    # pushed to entry - 5.0


def test_demo_slippage_measurement_never_invents():
    records = [
        {"side": "BUY", "requested_price": 2000.0, "filled_price": 2000.20},
        {"side": "BUY", "requested_price": 2000.0, "filled_price": 2000.10},
        {"side": "SELL", "requested_price": 2000.0, "filled_price": 1999.90},
        {"side": "BUY", "requested_price": 2000.0, "filled_price": 2000.0},
    ]
    measured = from_demo_records(records)
    assert measured["sample"] == 4 and measured["source"] == "measured"
    assert measured["max"] == pytest.approx(0.2)
    assert 0.0 <= measured["median"] <= 0.2
    with pytest.raises(ValueError, match="refusing"):
        from_demo_records([])
    with pytest.raises(ValueError, match="requested/filled"):
        from_demo_records([{"side": "BUY"}])
    with pytest.raises(ValueError, match="unknown side"):
        from_demo_records([{"side": "HOLD", "requested_price": 1,
                            "filled_price": 1}])


def test_measured_model_labels_its_sources():
    model = measured_model([{"side": "BUY", "requested_price": 2000.0,
                             "filled_price": 2000.15}])
    assert model.slippage.source == "measured"
    assert model.slippage.value == pytest.approx(0.15)
    assert model.provenance()["spread"] == "broker_spec"
    assert model.name == "measured"
