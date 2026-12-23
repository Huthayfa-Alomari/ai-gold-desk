"""Prints Fibonacci setups for comparison with your drawing. Not a trade signal."""
import time
import MetaTrader5 as mt5
from config.settings import load
from market_data.engine import MarketData
from strategies.fib import find_setup

data = MarketData(load())
data.connect()
seen = None
try:
    while True:
        try:
            bar = data.last_bar("M15")
            if bar != seen:
                s = find_setup(data.candles("M15"), data.candles("H4"))
                if s:
                    print(f"{s.side} ({s.kind})  0={s.zero:.2f}  1={s.one:.2f}")
                    print("دخول:", [round(x, 2) for x in s.entries], "وقف:", round(s.stop, 2))
                    print("أهداف:", [round(x, 2) for x in s.targets])
                else:
                    print("ما في إعداد")
                seen = bar
        except Exception as e:
            print("خطأ:", e)
        time.sleep(30)
finally:
    mt5.shutdown()
