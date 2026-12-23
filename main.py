"""Gold signal desk on top of TradingAgents v0.7.1. Sends signals only, never orders.
Needs: Windows + open MT5 terminal. Run: python main.py
"""
import csv, json, logging, math, os, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
load_dotenv()

import MetaTrader5 as mt5
import pandas as pd
import requests
from pydantic import BaseModel, Field
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.llm_clients.factory import create_tier_client
from config.settings import load
from database.store import Store
from market_data.engine import TIMEFRAMES, DataError, MarketData

CFG = load()
SYMBOL, RISK_PCT, MAX_LOT = CFG.symbol, CFG.risk_pct, CFG.max_lot
MAX_SPREAD, BLACKOUT_MIN = CFG.max_spread_points, CFG.blackout_minutes
DATA = MarketData(CFG)
CONFIG = DEFAULT_CONFIG.copy()

class View(BaseModel):
    direction: Literal["BUY", "SELL", "NONE"]
    confidence: int = Field(ge=0, le=100)
    reason: str = Field(description="Two sentences, in Arabic")

class Verdict(View):
    stop_loss: float = Field(description="Price; 0 if NONE")
    take_profit: float = Field(description="Price; 0 if NONE")

# ---------- indicators ----------
def facts(df):
    h, l, o, c = df.high, df.low, df.open, df.close
    prev = c.shift()
    atr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1).rolling(14).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    # fractal swings: confirmed only after 2 later candles
    sh = h.iloc[:-2][h.iloc[:-2] == h.rolling(5, center=True).max().iloc[:-2]]
    sl = l.iloc[:-2][l.iloc[:-2] == l.rolling(5, center=True).min().iloc[:-2]]
    fvg = []
    for i in range(len(df) - 30, len(df)):
        if l[i] > h[i - 2] and l[i:].min() > h[i - 2]:
            fvg.append(("bull", round(h[i - 2], 2), round(l[i], 2)))
        if h[i] < l[i - 2] and h[i:].max() < l[i - 2]:
            fvg.append(("bear", round(h[i], 2), round(l[i - 2], 2)))
    rng = max(h.iloc[-1] - l.iloc[-1], 1e-9)
    f = lambda x: round(float(x), 2)
    return {
        "trend": {"close": f(c.iloc[-1]), "ema50": f(c.ewm(span=50).mean().iloc[-1]),
                  "ema200": f(c.ewm(span=200).mean().iloc[-1]), "atr": f(atr.iloc[-1]),
                  "donchian_high": f(h.iloc[-21:-1].max()), "donchian_low": f(l.iloc[-21:-1].min())},
        "smc": {"close": f(c.iloc[-1]), "swing_highs": [f(x) for x in sh.tail(4)],
                "swing_lows": [f(x) for x in sl.tail(4)],
                "closed_above_last_swing_high": bool(c.iloc[-1] > sh.iloc[-1]),
                "closed_below_last_swing_low": bool(c.iloc[-1] < sl.iloc[-1]),
                "unfilled_fvg": fvg[-4:]},
        "reversion": {"close": f(c.iloc[-1]), "bb_upper": f(mid.iloc[-1] + 2 * sd.iloc[-1]),
                      "bb_mid": f(mid.iloc[-1]), "bb_lower": f(mid.iloc[-1] - 2 * sd.iloc[-1]),
                      "upper_wick_pct": round((h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])) / rng * 100),
                      "lower_wick_pct": round((min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]) / rng * 100)},
    }

# ---------- agents ----------
SCHOOLS = {
    "smc": "SMC/ICT: structure, BOS/CHoCH, FVG, liquidity. W1/D1/H4 bias, H1/M30/M15 setup, M5/M1 confirmation.",
    "trend": "Trend following and Donchian breakout, filtered by volatility.",
    "reversion": "Bollinger mean reversion with wick rejection, only with the higher timeframe trend.",
}

def ask(llm, schema, prompt):
    return llm.with_structured_output(schema).invoke(prompt)

def macro_view(day):
    """TradingAgents news desk + bull/bear + risk debate. Cached once per day."""
    cache = Path(f"macro_{day}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    graph = TradingAgentsGraph(selected_analysts=("news",), config=CONFIG)
    state, rating = graph.propagate("XAUUSD", day)
    out = {"rating": str(rating), "decision": str(state.get("final_trade_decision", ""))[:3000]}
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out

# ---------- code-only risk guard ----------
def near_news(now):
    """None only if the calendar is present, readable, up to date and quiet."""
    try:
        lines = Path("events.txt").read_text(encoding="utf-8-sig").splitlines()
        events = [(datetime.strptime(x[:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc), x[17:])
                  for x in lines if x.strip() and not x.startswith("#")]
    except (OSError, ValueError) as e:
        return f"NO TRADE: تقويم الأخبار غير متاح ({type(e).__name__})"
    if not any(t > now for t, _ in events):
        return "NO TRADE: تقويم الأخبار قديم، ما فيه أي حدث قادم"
    for t, name in events:
        if abs(now - t) <= timedelta(minutes=BLACKOUT_MIN):
            return f"NO TRADE: خبر قريب {name}"
    return None

def guard(v, views, atr):
    if v.direction == "NONE":
        return None, "القاضي: ولا إشي"
    if sum(x.direction == v.direction for x in views.values()) < 2:
        return None, "أقل من مدرستين متفقين"
    info = mt5.symbol_info(SYMBOL)
    if info is None or mt5.account_info() is None:
        return None, "مواصفات الرمز أو الحساب غير متاحة"
    try:
        tick = DATA.tick()
    except DataError as e:
        return None, str(e)
    spread = (tick.ask - tick.bid) / info.point
    if spread > MAX_SPREAD:
        return None, f"السبريد عالي: {spread:.0f}"
    buy = v.direction == "BUY"
    entry = tick.ask if buy else tick.bid
    sign = 1 if buy else -1
    risk, reward = (entry - v.stop_loss) * sign, (v.take_profit - entry) * sign
    if risk <= 0 or reward <= 0:
        return None, "SL/TP بالجهة الغلط"
    if not 0.8 * atr <= risk <= 3 * atr:
        return None, "مسافة الـSL خارج 0.8 إلى 3 ATR"
    if reward / risk < 1.5:
        return None, "العائد للمخاطرة أقل من 1.5"
    kind = mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL
    loss = mt5.order_calc_profit(kind, SYMBOL, 1.0, entry, v.stop_loss)
    if not loss:
        return None, "تعذر حساب الخسارة من البروكر"
    raw = mt5.account_info().equity * RISK_PCT / 100 / abs(loss)
    lot = round(math.floor(min(raw, MAX_LOT) / info.volume_step) * info.volume_step, 2)
    if lot < info.volume_min:
        return None, "اللوت المطلوب أقل من الحد الأدنى"
    return {"side": v.direction, "entry": entry, "sl": v.stop_loss, "tp": v.take_profit, "lot": lot}, "مقبولة"

def telegram(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        try:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text}, timeout=15).raise_for_status()
        except requests.RequestException as e:
            print("Telegram failed:", type(e).__name__)

# ---------- one meeting ----------
def meeting():
    now = datetime.now(timezone.utc)
    blocked = near_news(now)
    if blocked:
        print(blocked)
        return
    DATA.tick()  # fail before spending on LLM calls
    data = {tf: facts(DATA.candles(tf)) for tf in TIMEFRAMES}
    for tf, d in data.items():
        higher = {h: data[h]["trend"] for h in ("D1", "H4") if h != tf}
        d["reversion"]["higher_tf_trend"] = higher
    quick = create_tier_client(CONFIG, "quick").get_llm()
    deep = create_tier_client(CONFIG, "deep").get_llm()
    views = {k: ask(quick, View, f"You analyse gold using only this school: {rule}\n"
                    f"Use only these numbers. NONE is a valid answer.\n"
                    f"{json.dumps({tf: d[k] for tf, d in data.items()})}")
             for k, rule in SCHOOLS.items()}
    macro = macro_view(now.strftime("%Y-%m-%d"))
    case = json.dumps({"schools": {k: v.model_dump() for k, v in views.items()},
                       "macro": macro, "H1": data["H1"], "M15": data["M15"]}, ensure_ascii=False)
    critic = deep.invoke(f"Argue why a gold trade now would be wrong. Be specific.\n{case}").content
    verdict = ask(deep, Verdict, "You are the head of the desk. Weigh the schools, macro and critic. "
                  "Prefer NONE when unclear. SL 0.8-3 H1 ATR, reward/risk >= 1.5.\n"
                  f"{case}\nCRITIC: {critic}")
    signal, why = guard(verdict, views, data["H1"]["trend"]["atr"])
    votes = " | ".join(f"{k}: {v.direction}" for k, v in views.items())
    msg = f"الذهب {now:%Y-%m-%d %H:%M} UTC\n{votes}\nالماكرو: {macro['rating']}\n{why}\n{verdict.reason}"
    if signal:
        msg += "\n{side} {lot} lot @ {entry}\nSL {sl}  TP {tp}".format(**signal)
    print(msg)
    telegram(msg)
    new = not Path("signals.csv").exists()
    with open("signals.csv", "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "verdict", "result", "lot", "entry", "sl", "tp"])
        s = signal or {}
        w.writerow([now.isoformat(), verdict.direction, why] + [s.get(k) for k in ("lot", "entry", "sl", "tp")])

def run_once(store):
    bar = DATA.last_bar("H1")
    if store.claim(SYMBOL, bar, CFG.max_attempts_per_bar):
        meeting()
        store.done(SYMBOL, bar)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    DATA.connect()
    store = Store()
    try:
        while True:
            try:
                run_once(store)
            except Exception:
                logging.exception("Meeting failed")
            time.sleep(60)
    finally:
        mt5.shutdown()
