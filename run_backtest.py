"""python run_backtest.py [number_of_M15_bars] (Windows + MT5 terminal required)."""
import sys
import MetaTrader5 as mt5
import pandas as pd
from engine import metrics, run
from settings import load
from market_data_engine import MarketData
from rules import STRATEGIES

SLIPPAGE, COMMISSION = 0.05, 0.07
cfg = load()
bars = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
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
    trades = run(strategy, entry, higher, spread=spread, slippage=SLIPPAGE,
                 commission=COMMISSION, offset=cfg.server_utc_offset_hours,\n                 include_open=True)
    trades.to_csv(f"trades_{name}.csv", index=False)
    cut = entry.time.iat[int(len(entry) * 0.7)]
    for period, sample in (("first_70%", trades[trades.opened < cut]),
                           ("last_30%", trades[trades.opened >= cut])):
        rows.append({"strategy": name, "period": period, **metrics(sample)})
    print(name, "done")
summary = pd.DataFrame(rows)
summary.to_csv("backtest_summary.csv", index=False)
print(f"spread={spread:.2f}\n{summary.to_string(index=False)}")
