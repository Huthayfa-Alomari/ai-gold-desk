"""AI Gold Desk: collaborative committee, Telegram approvals and guarded MT5 execution."""
from __future__ import annotations
import json
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from committee import run_committee
from contracts import FinalDecision, RiskDecision, validate_proposal_plan_binding
from scanner import build_market_snapshot, facts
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


def _telegram_callback(action: str, approval_id: str, actor: str, approval_token: str) -> None:
    decision = "APPROVED" if action == "approve" else "REJECTED"
    saved = STORE.decide_approval(approval_id, decision, actor, approval_token)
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

    try:
        market_snapshot = build_market_snapshot(
            market, macro, symbol=SYMBOL, as_of=now
        )
    except (TypeError, ValueError) as exc:
        message = f"NO TRADE: market snapshot contract failed ({type(exc).__name__})"
        logging.error(message)
        STORE.append_event("market_snapshot_block", {"reason": str(exc)})
        if TELEGRAM.configured:
            TELEGRAM.send_text(message)
        return True

    quick, deep = llm_clients()
    result = run_committee(market, macro, quick, deep)
    result["market_snapshot"] = market_snapshot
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
        validate_proposal_plan_binding(
            final_decision.proposal,
            plan,
            max_entry_drift_atr=CFG.max_entry_drift_atr,
        )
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
        risk_cash=float(plan["risk_cash"]),
        risk_pct=float(plan["risk_pct"]),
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
        approval_token = STORE.create_approval(signal_id, plan, CFG.approval_ttl_seconds)
        try:
            TELEGRAM.send_approval(
                text + f"\n\nتنتهي الموافقة خلال {CFG.approval_ttl_seconds} ثانية. سيعاد فحص السعر والمخاطر.",
                signal_id,
                approval_token,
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
