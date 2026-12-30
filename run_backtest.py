"""python run_backtest.py [number_of_M15_bars] [--managed] (Windows + MT5 terminal).

--managed runs the full position lifecycle engine: partial exits at
TP1/TP2/TP3 (1R/2R/3R, 50/30/20), break-even after TP1 and daily swap.
"""
import sys
import MetaTrader5 as mt5
import pandas as pd
from engine import metrics, position_totals, run, run_managed
from settings import load
from market_data_engine import MarketData
from rules import STRATEGIES

SLIPPAGE, COMMISSION, SWAP_PER_DAY = 0.05, 0.07, 0.0

argv = [a for a in sys.argv[1:] if not a.startswith("--")]
managed = "--managed" in sys.argv
# Execution scenario (§10): baseline reproduces the historical constants;
# conservative/optimistic form the stress ladder. All from execution_model.
scenario_name = "baseline"
for arg in sys.argv[1:]:
    if arg.startswith("--scenario="):
        scenario_name = arg.split("=", 1)[1]
from execution_model import SCENARIOS
if scenario_name not in SCENARIOS:
    raise SystemExit(f"unknown scenario {scenario_name!r}; "
                     f"choose from {sorted(SCENARIOS)}")
scenario = SCENARIOS[scenario_name]
SLIPPAGE = scenario.slippage.value
COMMISSION = scenario.commission.value
cfg = load()
bars = int(argv[0]) if argv else 30000
data = MarketData(cfg)
data.connect()
try:
    entry = data.candles("M15", bars)
    higher = data.candles("H4", bars // 16 + 400)
    info = mt5.symbol_info(cfg.symbol)
    if info is None:
        raise RuntimeError("Symbol info unavailable")
    point = info.point
    spread = float(entry.spread.median()) * point
finally:
    mt5.shutdown()

rows = []
for name, strategy in STRATEGIES.items():
    if managed:
        trades = run_managed(strategy, entry, higher, spread=spread,
                             slippage=SLIPPAGE, commission=COMMISSION,
                             swap_per_day=SWAP_PER_DAY,
                             offset=cfg.server_utc_offset_hours, include_open=True)
        trades.to_csv(f"trades_{name}.csv", index=False)
        totals = position_totals(trades[trades.level != "OPEN"])
        totals.to_csv(f"positions_{name}.csv", index=False)
        realized = pd.DataFrame({"r": totals.r.values,
                                 "planned_rr": [2.0] * len(totals)})
        opened = totals.opened.values
    else:
        trades = run(strategy, entry, higher, spread=spread, slippage=SLIPPAGE,
                    commission=COMMISSION, offset=cfg.server_utc_offset_hours,
                    include_open=True)
        trades.to_csv(f"trades_{name}.csv", index=False)
        closed = trades[trades.status == "CLOSED"] if "status" in trades.columns else trades
        realized = closed[["r", "planned_rr"]].reset_index(drop=True)
        opened = trades.opened.to_numpy()
    cut = entry.time.iat[int(len(entry) * 0.7)]
    for period, sample in (("first_70%", realized[opened < cut]),
                           ("last_30%", realized[opened >= cut])):
        rows.append({"strategy": name, "period": period, **metrics(sample)})
    print(name, "done")
summary = pd.DataFrame(rows)
summary.to_csv("backtest_summary.csv", index=False)
print(f"spread={spread:.2f} managed={managed} scenario={scenario_name} "
      f"(slippage={SLIPPAGE:.2f} commission={COMMISSION:.2f} "
      f"provenance={scenario.provenance()})\n{summary.to_string(index=False)}")
