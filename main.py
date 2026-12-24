"""AI Gold Desk: collaborative committee, Telegram approvals and guarded MT5 execution."""
from __future__ import annotations
import json
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from committee import run_committee
from contracts import FinalDecision, RiskDecision
from execution import ExecutionGateway, RiskManager, RiskRejected
from market_data_engine import DataError, MarketData, TIMEFRAMES, mt5
from settings import load
from store import Store
from telegram_bot import TelegramBot

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
CFG = load()
SYMBOL = CFG.symbol
DATA = MarketData(CFG)
STORE = Store()
TELEGRAM = TelegramBot()
RISK = RiskManager(CFG, DATA)
GATEWAY = ExecutionGateway(CFG, RISK, STORE, TELEGRAM)


def facts(df: pd.DataFrame) -> dict:
    """Feature set from fully closed candles only."""
    h, l, o, c = df.high, df.low, df.open, df.close
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    swing_highs = h.iloc[:-2][h.iloc[:-2] == h.rolling(5, center=True).max().iloc[:-2]].tail(5)
    swing_lows = l.iloc[:-2][l.iloc[:-2] == l.rolling(5, center=True).min().iloc[:-2]].tail(5)
    last = df.iloc[-1]
    candle_range = max(float(last.high - last.low), 1e-9)
    close = float(last.close)

    def fmt(value):
        return round(float(value), 3) if pd.notna(value) else None

    return {
        "trend": {
            "close": fmt(close), "ema20": fmt(c.ewm(span=20).mean().iloc[-1]),
            "ema50": fmt(c.ewm(span=50).mean().iloc[-1]),
            "ema200": fmt(c.ewm(span=200).mean().iloc[-1]), "atr14": fmt(atr.iloc[-1]),
            "prior_20_high": fmt(h.iloc[-21:-1].max()), "prior_20_low": fmt(l.iloc[-21:-1].min()),
        },
        "smc": {
            "swing_highs_confirmed": [fmt(x) for x in swing_highs],
            "swing_lows_confirmed": [fmt(x) for x in swing_lows],
            "close_above_last_swing": bool(len(swing_highs) and close > float(swing_highs.iloc[-1])),
            "close_below_last_swing": bool(len(swing_lows) and close < float(swing_lows.iloc[-1])),
            "bull_fvg_3bar": bool(float(df.low.iloc[-1]) > float(df.high.iloc[-3])),
            "bear_fvg_3bar": bool(float(df.high.iloc[-1]) < float(df.low.iloc[-3])),
        },
        "fibonacci": {
            "last_confirmed_swing_high": fmt(swing_highs.iloc[-1]) if len(swing_highs) else None,
            "last_confirmed_swing_low": fmt(swing_lows.iloc[-1]) if len(swing_lows) else None,
            "atr14": fmt(atr.iloc[-1]),
            "note": "Swings are confirmed fractals; impulse direction still requires validation.",
        },
        "price_action": {
            "open": fmt(last.open), "high": fmt(last.high), "low": fmt(last.low), "close": fmt(last.close),
            "body_pct": round(abs(float(last.close - last.open)) / candle_range * 100, 1),
            "upper_wick_pct": round((float(last.high) - max(float(last.open), float(last.close))) / candle_range * 100, 1),
            "lower_wick_pct": round((min(float(last.open), float(last.close)) - float(last.low)) / candle_range * 100, 1),
        },
        "mean_reversion": {
            "bb_upper": fmt(mid.iloc[-1] + 2 * sd.iloc[-1]), "bb_mid": fmt(mid.iloc[-1]),
            "bb_lower": fmt(mid.iloc[-1] - 2 * sd.iloc[-1]), "close": fmt(close), "atr14": fmt(atr.iloc[-1]),
        },
    }


def near_news(now: datetime):
    """Manual high-impact calendar; fail closed if absent, malformed or stale."""
    path = Path("events.txt")
    try:
        if not path.exists():
            return "NO TRADE: events.txt is missing"
        age_hours = (time.time() - path.stat().st_mtime) / 3600
        if age_hours > 48 or age_hours < -1:
            return f"NO TRADE: news calendar is stale ({age_hours:.1f} hours old)"
        events = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            stamp, name = line[:16], line[17:].strip()
            event_time = datetime.strptime(stamp, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            events.append((event_time, name))
        if not any(event_time > now for event_time, _ in events):
            return "NO TRADE: no future events in maintained calendar"
        for event_time, name in events:
            if abs(now - event_time) <= timedelta(minutes=CFG.blackout_minutes):
                return f"NO TRADE: high-impact event window — {name}"
    except (OSError, ValueError, IndexError) as exc:
        return f"NO TRADE: invalid news calendar ({type(exc).__name__})"
    return None


def macro_view(day: str) -> dict:
    cache = Path(f"macro_{day}.json")
    if cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached.get("available"):
                return cached
        except (OSError, json.JSONDecodeError):
            cache.unlink(missing_ok=True)
    try:
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph
        graph = TradingAgentsGraph(selected_analysts=("news",), config=DEFAULT_CONFIG.copy())
        state, rating = graph.propagate("XAUUSD", day)
        result = {"available": True, "rating": str(rating),
                  "decision": str(state.get("final_trade_decision", ""))[:2500]}
        cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result
    except Exception as exc:
        logging.exception("Macro/news analyst failed")
        return {"available": False, "rating": "UNAVAILABLE", "error": type(exc).__name__}


def llm_clients():
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.llm_clients.factory import create_tier_client
    cfg = DEFAULT_CONFIG.copy()
    return create_tier_client(cfg, "quick").get_llm(), create_tier_client(cfg, "deep").get_llm()


def committee_summary(result: dict) -> str:
    verdict, first, revised = result["verdict"], result["initial"], result["debate"]
    final = result.get("final_decision") or {}
    direction = final.get("decision", verdict["direction"])
    rationale = final.get("rationale", verdict["rationale"])
    lines = [
        f"{role}: {first[role]['direction']}({first[role]['confidence']}%) → "
        f"{revised[role]['direction']}({revised[role]['confidence']}%)"
        for role in first
    ]
    red = result["red_team"]
    return (
        f"لجنة الذهب — {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC\n"
        + "\n".join(lines)
        + f"\nRed Team block: {red['should_block']}\n"
        + f"الخلاصة: {direction} | ثقة {verdict['confidence']}%\n"
        + rationale[:1200]
        + (f"\nاعتراضات: {verdict['dissent'][:600]}" if verdict.get("dissent") else "")
    )


def _telegram_callback(action: str, approval_id: str, actor: str) -> None:
    decision = "APPROVED" if action == "approve" else "REJECTED"
    saved = STORE.decide_approval(approval_id, decision, actor)
    if saved is None:
        TELEGRAM.send_text(f"الطلب {approval_id} منتهي أو سبق استخدامه. لن يتم تنفيذ أي أمر.")
        return
    if decision == "REJECTED":
        TELEGRAM.send_text(f"تم رفض الإشارة {approval_id}. لم يتم إرسال أمر.")
        return
    try:
        result = GATEWAY.execute(saved["payload"], approved=True)
        TELEGRAM.send_text(f"تم تسجيل الموافقة للإشارة {approval_id}.\n{result}")
    except (RiskRejected, DataError, RuntimeError) as exc:
        STORE.append_event("approval_execution_blocked", {"approval_id": approval_id, "reason": str(exc)})
        TELEGRAM.send_text(f"تم تسجيل الموافقة، لكن فحص المخاطر منع التنفيذ:\n{exc}")


def meeting() -> bool:
    now = datetime.now(timezone.utc)
    blocked = near_news(now)
    if blocked:
        logging.warning(blocked)
        if TELEGRAM.configured:
            TELEGRAM.send_text(blocked)
        STORE.append_event("calendar_block", {"reason": blocked})
        return True

    DATA.tick()  # verify live quote before paying for LLM calls
    market = {tf: facts(DATA.candles(tf)) for tf in TIMEFRAMES}
    macro = macro_view(now.strftime("%Y-%m-%d"))
    if not macro.get("available"):
        message = "NO TRADE: macro/news analyst unavailable; no execution allowed."
        logging.warning(message)
        if TELEGRAM.configured:
            TELEGRAM.send_text(message)
        STORE.append_event("macro_block", {"macro": macro})
        return True

    quick, deep = llm_clients()
    result = run_committee(market, macro, quick, deep)
    message = committee_summary(result)
    verdict = result["verdict"]
    final_decision = FinalDecision.model_validate(result["final_decision"])
    STORE.append_event("committee_meeting", result)
    STORE.append_event("final_decision", final_decision.model_dump(mode="json"))

    # The typed decision contract is the orchestrator's executable gate.
    if final_decision.decision not in {"BUY", "SELL"} or final_decision.proposal is None:
        reason = (
            "Red Team blocked setup" if final_decision.red_team_blocked
            else "Committee abstained or proposal failed validation"
        )
        if TELEGRAM.configured:
            TELEGRAM.send_text(message + f"\nNO TRADE — {reason}")
        logging.info("NO TRADE — %s", reason)
        return True

    try:
        atr = float(market["H1"]["trend"]["atr14"])
        plan = RISK.build_plan(verdict, atr)
    except (RiskRejected, DataError, TypeError, ValueError) as exc:
        risk_decision = RiskDecision(
            approved=False, reasons=[str(exc)[:500]], checked_at=datetime.now(timezone.utc)
        )
        rejected_data = final_decision.model_dump(mode="python")
        rejected_data.update({
            "decision": "WAIT",
            "risk_approved": False,
            "rationale": f"Risk Manager veto: {exc}",
        })
        rejected_final = FinalDecision.model_validate(rejected_data)
        STORE.append_event("risk_decision", risk_decision.model_dump(mode="json"))
        STORE.append_event("final_decision", rejected_final.model_dump(mode="json"))
        logging.warning("Risk Manager veto: %s", exc)
        STORE.append_event("risk_veto", {"reason": str(exc), "verdict": verdict})
        if TELEGRAM.configured:
            TELEGRAM.send_text(message + f"\nNO TRADE — Risk Manager veto: {exc}")
        return True

    risk_decision = RiskDecision(
        approved=True,
        reasons=["risk_limits_passed"],
        risk_cash=float(plan["equity_snapshot"]) * CFG.risk_pct / 100,
        risk_pct=CFG.risk_pct,
        approved_volume=float(plan["volume"]),
        checked_at=datetime.now(timezone.utc),
    )
    approved_data = final_decision.model_dump(mode="python")
    approved_data["risk_approved"] = True
    final_decision = FinalDecision.model_validate(approved_data)
    result["final_decision"] = final_decision.model_dump(mode="json")
    STORE.append_event("risk_decision", risk_decision.model_dump(mode="json"))
    STORE.append_event("final_decision", result["final_decision"])

    signal_id = uuid.uuid4().hex[:16]
    plan["signal_id"] = signal_id
    text = (
        message + f"\n\nالخطة: {plan['direction']} {plan['volume']} lot"
        + f"\nمرجع الدخول: {plan['entry_reference']:.3f}"
        + f"\nSL: {plan['stop_loss']:.3f} | TP: {plan['take_profit']:.3f}"
        + f"\nRR: {plan['rr']:.2f} | spread: {plan['spread_points']:.1f} points"
    )

    if CFG.mode == "signal_only":
        if TELEGRAM.configured:
            TELEGRAM.send_text(text + "\nMODE: SIGNAL ONLY — لا يتم إرسال أوامر.")
        logging.info("Signal only: %s", signal_id)
        return True

    if CFG.mode == "autonomous":
        if not CFG.autonomous_enabled or CFG.dry_run or CFG.kill_switch:
            if TELEGRAM.configured:
                TELEGRAM.send_text(text + "\nAUTONOMOUS BLOCKED — settings do not permit execution.")
            return True
        try:
            outcome = GATEWAY.execute(plan, approved=False, autonomous=True)
        except (RiskRejected, DataError, RuntimeError) as exc:
            outcome = f"Autonomous execution blocked: {exc}"
        if TELEGRAM.configured:
            TELEGRAM.send_text(text + "\n" + outcome)
        return True

    if CFG.mode == "semi_auto":
        if not TELEGRAM.configured:
            STORE.append_event("semi_auto_blocked", {"reason": "Telegram not configured"})
            logging.error("Semi-Auto blocked: Telegram credentials are missing")
            return True
        if STORE.pending_count() >= CFG.max_open_positions:
            TELEGRAM.send_text(text + "\nلم تُرسل أزرار موافقة: يوجد طلب معلق.")
            return True
        STORE.create_approval(signal_id, plan, CFG.approval_ttl_seconds)
        try:
            TELEGRAM.send_approval(
                text + f"\n\nتنتهي الموافقة خلال {CFG.approval_ttl_seconds} ثانية. سيعاد فحص السعر والمخاطر.",
                signal_id,
            )
        except Exception as exc:
            STORE.append_event("telegram_approval_send_failed",
                               {"signal_id": signal_id, "error": type(exc).__name__})
        return True

    raise RuntimeError(f"Unsupported mode: {CFG.mode}")


def run_once() -> None:
    bar = DATA.last_bar("H1")
    if not STORE.claim(SYMBOL, bar, CFG.max_attempts_per_bar):
        return
    if meeting():
        STORE.done(SYMBOL, bar)


def main() -> None:
    DATA.connect()
    TELEGRAM.start(_telegram_callback)
    logging.info("Started | symbol=%s mode=%s dry_run=%s kill_switch=%s",
                 CFG.symbol, CFG.mode, CFG.dry_run, CFG.kill_switch)
    try:
        while True:
            try:
                run_once()
            except Exception:
                logging.exception("Meeting failed; retry cap applies to this H1 bar")
            STORE.expire_pending()
            time.sleep(15)
    finally:
        TELEGRAM.stop()
        mt5.shutdown()


if __name__ == "__main__":
    main()
