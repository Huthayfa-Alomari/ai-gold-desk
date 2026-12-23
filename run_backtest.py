"""python run_backtest.py [M15 bars]  (MT5 must be open)"""
import sys
import MetaTrader5 as mt5
import pandas as pd
from backtesting.engine import metrics, run
from config.settings import load
from market_data.engine import MarketData
from strategies.rules import STRATEGIES

SLIPPAGE, COMMISSION = 0.05, 0.07   # USD per ounce, set to your broker's

cfg, bars = load(), int(sys.argv[1]) if len(sys.argv) > 1 else 30000
data = MarketData(cfg)
data.connect()
entry = data.candles("M15", bars)
higher = data.candles("H4", bars // 16 + 400)
point = mt5.symbol_info(cfg.symbol).point
spread = float(entry.spread.median()) * point
mt5.shutdown()

rows = []
for name, strategy in STRATEGIES.items():
    t = run(strategy, entry, higher, spread=spread, slippage=SLIPPAGE,
            commission=COMMISSION, offset=cfg.server_utc_offset_hours)
    t.to_csv(f"trades_{name}.csv", index=False)
    cut = entry.time.iat[int(len(entry) * 0.7)]
    for part, x in (("first_70%", t[t.opened < cut]), ("last_30%", t[t.opened >= cut])):
        rows.append({"strategy": name, "period": part, **metrics(x)})
    print(name, "done")
result = pd.DataFrame(rows)
result.to_csv("backtest_summary.csv", index=False)
print(f"spread={spread:.2f}\n{result.to_string(index=False)}")
