"""AI Gold Desk: collaborative committee, Telegram approvals and guarded MT5 execution.

Orchestration order per meeting cycle:
1. News-calendar gate (fail-closed) and live-quote verification.
2. Closed-candle fetch for all eight timeframes with multi-timeframe
   synchronization validation.
3. Feature extraction (structure, sessions, liquidity, FVG, fib) plus the two
   plugin strategies, assembled as research evidence for the committee.
4. Eight-specialist committee debate with Red Team veto and CTO verdict.
5. Independent code risk manager (daily baseline, drawdown, spread, RR) with
   proposal-to-plan binding.
6. Mode dispatch: signal_only / semi_auto (Telegram approval) / autonomous
   (blocked by default). A read-only HTML dashboard is refreshed every cycle.
"""
from __future__ import annotations
import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from adversarial_critic import AdversarialCritic
from advisory_reviewer import advisory_review
from calibration_metrics import decision_calibration
from committee import (AnalysisCache, CommitteeError, CommitteeExecutor,
                       CommitteeExecutorConfig, run_committee)
from decision_journal import DecisionJournal, JournalError
from learning import CalibrationAdvisor, SimilarCaseMemory
from agent_performance import AgentPerformance
from contracts import FinalDecision, RiskDecision, validate_proposal_plan_binding
from dashboard import write_dashboard
import health
from features import (canonical_bar_display, fvg_zones, fib_features,
                      session_stats, structure_state)
from gamma_integration import GammaReportError, load_gamma_report
from market_data_engine import DataError, MarketData, TIMEFRAMES, mt5, validate_mtf_sync
from messages import daily_summary, expiry_notice, health_alert
from news import CalendarError, build_calendar
from llm_router import ModelRouter, default_providers
from macro_news import MacroNewsError, analyze_macro_news, fetch_macro_news
from market_regime import RegimeDetector, regime_evidence
from method_governance import (current_method_signature,
                               method_fingerprint)
from mtf_context import build_mtf_context
from outcome_tracker import OutcomeTracker, outcome_summary
from research_supervisor import (CalibrationState, ResearchSupervisor,
                                 SupervisionVerdict)
from scanner import build_market_snapshot, facts
from structured_reasoning import build_reasoning_summary
from execution import ExecutionGateway, RiskManager, RiskRejected
from knowledge_store import KnowledgeStore, keyword_search
from rag import RAGIndex, RAGUnavailable
from settings import load
from store import Store
from strategies import build_default_strategies
from strategies.base import StrategyContext
from telegram_bot import TelegramBot
from timezones import broker_day_key, broker_day_start_utc, in_session

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
CFG = load()
SYMBOL = CFG.symbol
DATA = MarketData(CFG)
STORE = Store()
JOURNAL = DecisionJournal()
OUTCOME_TRACKER = OutcomeTracker(JOURNAL)
REGIME_DETECTORS: dict[str, RegimeDetector] = {}   # per-TF, live transitions
KNOWLEDGE = KnowledgeStore()
_RAG_INDEX: RAGIndex | None = None                 # lazy: needs local Ollama
ADVERSARIAL_CRITIC = AdversarialCritic()
RESEARCH_SUPERVISOR = ResearchSupervisor()
EXECUTOR = CommitteeExecutor(CommitteeExecutorConfig(
    max_workers=CFG.committee_max_workers,
    per_call_timeout_seconds=CFG.committee_call_timeout_seconds,
    max_retries=CFG.committee_retries))
ANALYSIS_CACHE = AnalysisCache()
CALIBRATION = CalibrationAdvisor(JOURNAL)
CASE_MEMORY = SimilarCaseMemory(JOURNAL)
AGENT_PERF = AgentPerformance(JOURNAL)
TELEGRAM = TelegramBot(audit=STORE.append_event)
RISK = RiskManager(CFG, DATA, STORE)
GATEWAY = ExecutionGateway(CFG, RISK, STORE, TELEGRAM)
CALENDAR = (build_calendar("json", path=CFG.calendar_json_path)
            if CFG.calendar_provider == "json"
            else build_calendar(CFG.calendar_provider))
STRATEGIES = build_default_strategies()
# §20.F: the thinking apparatus behind every journaled decision.
METHOD_SIGNATURE = current_method_signature(CFG, STRATEGIES)
METHOD_FINGERPRINT = method_fingerprint(METHOD_SIGNATURE)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "tradingagents").lower()
DASHBOARD_PATH = Path(os.getenv("DASHBOARD_PATH", "dashboard.html"))
DASHBOARD_STATE: dict = {}
HEALTH_FAILURES = 0
LAST_SUMMARY_DAY: str | None = None


def near_news(now: datetime):
    """Configured high-impact calendar; fail closed if absent, malformed or stale."""
    try:
        return CALENDAR.risk_window(now, CFG.blackout_minutes)
    except CalendarError as exc:
        return str(exc)


def news_just_released(now: datetime, minutes: int = 120) -> bool:
    """A high-impact event was RELEASED within the last `minutes`.

    Best-effort regime CONTEXT (labels the market news_driven when
    displacement confirms it); never a gate, and calendar failures simply
    return False.
    """
    try:
        events = CALENDAR.load(now)
    except CalendarError:
        return False
    return any(
        0 <= (now - event.time_utc).total_seconds() <= minutes * 60
        for event in events if event.impact == "high")


def macro_view(day: str) -> dict:
    """Source-backed macro context; Ollama summarizes official RSS evidence locally."""
    cache = Path(f"macro_{day}_{LLM_PROVIDER}_v4.json")
    try:
        if cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8"))
            generated = datetime.fromisoformat(cached.get("generated_at", ""))
            age = (datetime.now(timezone.utc) - generated).total_seconds()
            if cached.get("available") and 0 <= age <= 900:
                return cached
    except (OSError, ValueError, TypeError):
        pass

    try:
        if LLM_PROVIDER in {"ollama", "router"}:
            items = fetch_macro_news()
            # §6: the SAME fetched items enter the provenance-carrying
            # knowledge store (idempotent, best-effort — store problems
            # must never block the macro view).
            try:
                ingested = KNOWLEDGE.ingest_items(items)
                if ingested["ingested"]:
                    logging.info("knowledge store: +%d records (%s)",
                                 ingested["ingested"], ingested["by_kind"])
            except Exception as exc:                # noqa: BLE001 — resilience
                logging.error("knowledge ingestion failed: %s", exc)
            if not items:
                # Sources responded, but there is no fresh evidence to support
                # a macro direction. The rest of the committee may still assess
                # technical evidence; the macro specialist must abstain.
                result = {
                    "available": True, "provider": "official_rss",
                    "rating": "INSUFFICIENT_DATA",
                    "decision": "No fresh official macro evidence is available; no macro direction can be established.",
                    "confidence": 0, "confidence_method": "not_assessed_insufficient_evidence",
                    "drivers": [], "risks": ["No fresh macro evidence in the lookback window."],
                    "source_ids": [], "sources": [], "source_count": 0,
                    "relevant_source_count": 0, "relevant_source_ids": [],
                    "excluded_source_ids": [], "evidence_sufficient": False,
                    "uncertainty": "No recent source items were available.",
                }
            else:
                local_specs = [spec for spec in default_providers()
                               if spec.name == "ollama"]
                if not local_specs:
                    raise MacroNewsError("Local Ollama provider is not configured")
                result = analyze_macro_news(
                    items, ModelRouter(providers=local_specs))
        else:
            # Preserve the existing TradingAgents path when explicitly selected.
            from tradingagents.default_config import DEFAULT_CONFIG
            from tradingagents.graph.trading_graph import TradingAgentsGraph
            graph = TradingAgentsGraph(selected_analysts=("news",),
                                        config=DEFAULT_CONFIG.copy())
            state, rating = graph.propagate("XAUUSD", day)
            result = {
                "available": True, "provider": "tradingagents",
                "rating": str(rating),
                "decision": str(state.get("final_trade_decision", ""))[:2500],
            }

        result["generated_at"] = datetime.now(timezone.utc).isoformat()
        result["day"] = day
        cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result
    except Exception as exc:
        logging.exception("Macro/news analyst failed")
        return {"available": False, "rating": "UNAVAILABLE",
                "provider": LLM_PROVIDER, "error": type(exc).__name__}


def llm_clients():
    """Build committee clients; 'ollama' is local-only, 'router' may fall back."""
    if LLM_PROVIDER == "ollama":
        from llm_router import ModelRouter, default_providers
        # Strict local mode: never send committee prompts to a hosted endpoint.
        providers = [spec for spec in default_providers()
                     if spec.name == "ollama"]
        if not providers:
            raise RuntimeError("local Ollama provider is not configured")
        router = ModelRouter(providers=providers)
        return router.client("quick"), router.client("deep")
    if LLM_PROVIDER == "router":
        from llm_router import ModelRouter
        router = ModelRouter()
        return router.client("quick"), router.client("deep")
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


def update_dashboard(**partial) -> None:
    """Merge partial state and refresh the read-only dashboard file."""
    DASHBOARD_STATE.update(partial)
    DASHBOARD_STATE.setdefault("risk", {}).update({
        "mode": CFG.mode, "dry_run": CFG.dry_run, "kill_switch": CFG.kill_switch,
        "pending_approvals": STORE.pending_count(),
        "max_daily_loss_pct": CFG.max_daily_loss_pct,
        "max_drawdown_pct": CFG.max_drawdown_pct,
    })
    DASHBOARD_STATE["health"] = {
        "mt5": "connected" if DATA.connected else "disconnected",
        "telegram": "configured" if TELEGRAM.configured else "not configured",
        "llm": LLM_PROVIDER,
        "last_error": DASHBOARD_STATE.get("last_error", "none"),
        "probes": health.collect({
            "risk_config": lambda: health.check_risk_config(CFG),
            "database": lambda: health.check_database(STORE.path),
            "decision_journal": lambda: health.check_decision_journal(JOURNAL),
            "market_data": lambda: health.check_market_data(DATA),
            "calendar": lambda: health.check_calendar(CALENDAR),
        }),
    }
    # Read-only per-analyst performance (§6): suppressed below the sample
    # gate, so an empty fragment simply hides the section.
    try:
        DASHBOARD_STATE["agent_performance_html"] = AGENT_PERF.render_html()
    except Exception as exc:                                   # noqa: BLE001 - guard
        logging.warning("agent performance report failed: %s", exc)
        DASHBOARD_STATE.pop("agent_performance_html", None)
    try:
        write_dashboard(DASHBOARD_PATH, DASHBOARD_STATE)
    except OSError as exc:
        logging.warning("Dashboard refresh failed: %s", exc)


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


def _learning_evidence(features: dict, as_of_ts: float) -> dict:
    """Levels 2+3 (§8): calibration and analogue evidence for the committee.

    Strictly read-only research input. Any failure degrades to an empty
    dict — learning can never break the trading cycle — and the evidence
    always carries its sample sizes and 'weigh, do not obey' framing.
    """
    try:
        payload: dict = {}
        calibration = CALIBRATION.evidence(as_of_ts)
        if calibration.get("agents"):
            payload["calibration"] = calibration
        analogues = CASE_MEMORY.recall(features, as_of_ts)
        if analogues is not None:
            payload["similar_cases"] = analogues
        return payload
    except Exception as exc:                                   # noqa: BLE001 - guard
        logging.warning("learning evidence unavailable: %s", exc)
        return {}


def _research_evidence(frames: dict, now: datetime, macro: dict | None = None) -> dict:
    """Feature + strategy evidence handed to the committee's quant school."""
    m15, h1, h4 = frames.get("M15"), frames.get("H1"), frames.get("H4")
    evidence: dict = {"generated_at": now.isoformat(timespec="seconds")}
    if h1 is not None:
        evidence["structure_h1"] = structure_state(h1)
    if m15 is not None:
        evidence["structure_m15"] = structure_state(m15)
        evidence["sessions"] = session_stats(m15)   # canonical UTC (P0)
        evidence["fvg_m15"] = fvg_zones(m15)
        if h4 is not None:
            evidence["fib_m15"] = fib_features(m15, h4)

    # Phase 3: per-timeframe market regime + multi-timeframe alignment.
    # Both are INFORM-ONLY evidence for the committee — never a vote, never
    # a standalone gate (mtf_context exports inform_only=True).
    news_active = news_just_released(now)
    regime_states = {}
    for tf in ("M15", "H1", "H4", "D1"):
        frame = frames.get(tf)
        if frame is None or frame.empty:
            continue
        detector = REGIME_DETECTORS.setdefault(tf, RegimeDetector())
        regime_states[tf] = detector.update(frame, news_window_active=news_active)
    if regime_states:
        evidence["regime"] = {tf: regime_evidence(state)
                              for tf, state in regime_states.items()}
        evidence["mtf_context"] = build_mtf_context(frames, regime_states)

    # §6/§8: retrieved knowledge with citations — local Ollama RAG over the
    # provenance-carrying store, keyword fallback, always best-effort. The
    # QUERY is built from this cycle's decision context (regime, MTF,
    # volatility, macro, session) BEFORE any retrieval runs, so retrieval
    # can never feed its own query (no circular dependency).
    knowledge = _knowledge_context(
        _knowledge_query(evidence, macro or {}, now))
    if knowledge:
        evidence["knowledge"] = knowledge

    ctx = StrategyContext(now=now, server_utc_offset_hours=CFG.server_utc_offset_hours)
    signals = []
    for name, strategy in STRATEGIES.items():
        signal = strategy.evaluate(ctx, frames)
        if signal is not None:
            signals.append({"strategy": name, "side": signal.side,
                            "entry": signal.entry, "stop_loss": signal.stop_loss,
                            "take_profits": list(signal.take_profits),
                            "zone_alert": signal.zone_alert,
                            "reason": signal.reason})
    evidence["strategy_signals"] = signals

    # Optional, read-only options analytics. A bad/stale report is omitted and
    # never blocks the ordinary analysis path or changes the risk decision.
    gex_path = os.getenv("GEX_REPORT_PATH", "").strip()
    if gex_path:
        try:
            max_age = int(os.getenv("GEX_MAX_AGE_SECONDS", "1800"))
            evidence["gamma_exposure"] = load_gamma_report(
                gex_path, now=now, max_age_seconds=max_age
            )
        except (GammaReportError, ValueError):
            evidence["gamma_exposure"] = {
                "available": False,
                "execution_eligible": False,
                "reason": "report_unavailable_or_invalid",
            }

    # Silver Bullet MGD structured evidence (§12.I): analytical setup state
    # the committee may weigh or reject; it can never authorize a trade.
    try:
        from strategies.silver_bullet_mgd.adapter import evaluate_frames
        mgd = evaluate_frames(frames)
        if mgd is not None:
            evidence["silver_bullet_mgd"] = mgd
    except Exception as exc:                                   # noqa: BLE001 - guard
        logging.warning("silver bullet mgd evidence unavailable: %s", exc)

    # Levels 2+3 learning evidence (§8): analyst calibration history and
    # similar historical cases. Read-only, sample-gated, failure-tolerant.
    evidence["learning"] = _learning_evidence(evidence, now.timestamp())
    return evidence


def _knowledge_query(evidence: dict, macro: dict, now: datetime) -> str:
    """§8: build the retrieval query FROM this cycle's decision context.

    Deterministic keywords from the H1 regime (label + drift), MTF
    alignment and HTF bias, H1 structure, the volatility state, the macro
    rating/drivers and the trading session — instead of one static string
    that asked the same question every cycle.

    Inputs are ONLY decision-time market/regime/calendar facts collected
    BEFORE retrieval: the knowledge store itself can never influence its
    own query (no circular dependency), and an empty context degrades to
    a plain "gold XAUUSD" query rather than failing.
    """
    terms: list[str] = ["gold", "XAUUSD"]
    regime_h1 = (evidence.get("regime") or {}).get("H1") or {}
    label = str(regime_h1.get("label") or "").strip()
    if label and label != "uncertain":
        terms.append(label.replace("_", " "))
    drift = ((regime_h1.get("drift") or {}).get("summary") or "").strip()
    if drift:
        terms.append(drift)
    mtf = evidence.get("mtf_context") or {}
    alignment = str(mtf.get("alignment") or "").strip()
    if alignment:
        terms.append({
            "ALIGNED_BUY": "bullish multi-timeframe alignment",
            "ALIGNED_SELL": "bearish multi-timeframe alignment",
        }.get(alignment, f"{alignment.replace('_', ' ')} timeframes"))
    htf_bias = str(((mtf.get("htf_bias") or {}).get("direction")) or "").strip()
    if htf_bias:
        terms.append(f"{htf_bias} higher timeframe bias")
    structure_trend = str(((evidence.get("structure_h1") or {})
                           .get("trend")) or "").strip()
    if structure_trend:
        terms.append(f"{structure_trend} trend structure")
    # Volatility state: the regime label carries it when it matters, and
    # the auditable feature vector quantifies it.
    features = regime_h1.get("features") or {}
    atr_pct = features.get("atr_pct")
    if isinstance(atr_pct, (int, float)):
        if atr_pct >= 130:
            terms.append("high volatility expansion")
        elif atr_pct <= 75:
            terms.append("low volatility compression")
    # Macro context: the calendar-driven rating and its top drivers.
    rating = str(macro.get("rating") or "").strip().lower()
    if rating and rating != "insufficient_data":
        terms.append(f"macro {rating}")
    for driver in (macro.get("drivers") or [])[:3]:
        category = str(driver).split(":", 1)[0].strip().replace("_", " ")
        if category:
            terms.append(category)
    session_label = next((name for name in ("asia", "london", "newyork_am",
                                            "newyork_pm")
                          if in_session(now, name)), "")
    if session_label:
        terms.append(f"{session_label.replace('_', ' ')} session")
    return " ".join(dict.fromkeys(terms))       # order-preserving dedupe


def _knowledge_context(query: str = "gold XAUUSD") -> dict:
    """Cited knowledge retrieval for the committee (never a vote).

    Local Ollama embeddings first; when they are unavailable the EXPLICIT
    keyword fallback runs; every record keeps its full provenance.
    """
    global _RAG_INDEX
    try:
        if not KNOWLEDGE.search(limit=1):
            return {}
        if _RAG_INDEX is None:
            _RAG_INDEX = RAGIndex(KNOWLEDGE)
        bundle = _RAG_INDEX.retrieve_with_citations(query, k=4)
    except RAGUnavailable:
        hits = keyword_search(KNOWLEDGE, query, limit=4)
        if not hits:
            return {}
        bundle = {"question": query,
                  "answer_context": "\n\n".join(
                      f"{i+1}. ({h.kind}, {h.reliability}) {h.source}: "
                      f"{h.title}\n{h.content}\nsource: {h.url}"
                      for i, h in enumerate(hits)),
                  "citations": [{"record_id": h.record_id, "kind": h.kind,
                                 "source": h.source, "url": h.url,
                                 "reliability": h.reliability}
                                for h in hits],
                  "retrieval": "keyword_fallback"}
    except Exception as exc:                        # noqa: BLE001 — resilience
        logging.error("knowledge retrieval failed: %s", exc)
        return {}
    bundle["inform_only"] = True
    bundle["note"] = ("retrieved research knowledge with citations; "
                      "hypotheses (C_HYPOTHESIS) require validation before "
                      "influencing decisions")
    return bundle


def _supervise(result: dict, research: dict, macro: dict, now: datetime,
               stated_confidence: int):
    """§20.A/B/C pipeline: reasoning summary -> critic -> supervisor.

    Returns (supervision, critic_report, reasoning_summary, advisory).
    Any internal failure fails CLOSED to FORCE_WAIT — a supervision layer
    that cannot run must not become a rubber stamp.

    §9: the deterministic layers (critic + supervisor) are CODE RULES,
    not AI models. When ADVISORY_LLM_ENABLED is set, an optional LLM
    second opinion (advisory_reviewer) ANNOTATES the already-recorded
    verdict; it is returned as pure annotation and can never override an
    objection, raise confidence, or approve anything.
    """
    try:
        calibration = decision_calibration(JOURNAL, now.timestamp(),
                                           stated_confidence)
        summary = build_reasoning_summary(result, research, macro, calibration)
        critic = ADVERSARIAL_CRITIC.critique(summary, result, research)
        state = CalibrationState(
            reliable=calibration["reliable"],
            calibrated_probability=calibration["calibrated_probability"],
            basis=calibration["basis"])
        supervision = RESEARCH_SUPERVISOR.review(summary, critic,
                                                 stated_confidence, state)
        advisory = _advisory_annotation(summary, critic, supervision)
        return supervision, critic, summary, advisory
    except Exception as exc:                    # noqa: BLE001 — fail closed
        logging.error("supervision layer failed (failing closed): %s", exc)
        return (SupervisionVerdict(
            "FORCE_WAIT", (f"supervision unavailable: {exc}",)),
            None, None, None)


def _advisory_annotation(summary, critic, supervision):
    """§9: optional advisory-only LLM second opinion, default OFF.

    Pure annotation attached to the journal — nothing downstream reads it,
    and its payload carries explicit non-authority markers.
    """
    if os.getenv("ADVISORY_LLM_ENABLED", "").strip().lower() \
            not in {"1", "true", "yes", "on"}:
        return None
    try:
        _quick, deep = llm_clients()
        return advisory_review(
            summary.audit_payload() if summary is not None else {},
            critic.audit() if critic is not None else {},
            supervision.audit(), llm=deep)
    except Exception as exc:                    # noqa: BLE001 — advisory only
        logging.warning("advisory reviewer unavailable: %s", exc)
        return None


def _m15_history_provider(symbol: str, count: int):
    """Deep read-only M15 history for outcome tracking (PR #8 §3).

    Goes through the same MarketData interface the analysts use — closed
    candles only, zero execution authority — so the tracker can reach back
    to signals older than the live window without assuming the default
    ~300 bars cover every pending signal. Any failure (or a symbol this
    engine does not trade) returns None: the signal simply stays PENDING
    instead of being guessed.
    """
    if symbol != SYMBOL:
        return None
    try:
        requested = max(1, int(count))
        frame = DATA.candles("M15", requested)
        if len(frame) < requested:
            logging.warning(
                "m15 history incomplete for %s: requested %s closed bars, received %s",
                symbol, requested, len(frame))
            return None
        return frame
    except Exception as exc:            # noqa: BLE001 — PENDING, never a guess
        logging.warning("m15 history provider failed for %s: %s", symbol, exc)
        return None


def meeting() -> bool:
    now = datetime.now(timezone.utc)
    blocked = near_news(now)
    if blocked:
        logging.warning(blocked)
        update_dashboard(news_blocked=True, news_status=blocked,
                         generated_at=now.isoformat(timespec="seconds"))
        if TELEGRAM.configured:
            TELEGRAM.send_text(blocked)
        STORE.append_event("calendar_block", {"reason": blocked})
        return True

    DATA.tick()  # verify live quote before paying for LLM calls
    frames = {tf: DATA.candles(tf) for tf in TIMEFRAMES}
    try:
        validate_mtf_sync({tf: int(frame.time.iloc[-1]) for tf, frame in frames.items()})
    except DataError as exc:
        message = f"NO TRADE: multi-timeframe data unsynchronized ({exc})"
        logging.error(message)
        STORE.append_event("mtf_sync_block", {"reason": str(exc)})
        if TELEGRAM.configured:
            TELEGRAM.send_text(message)
        return True

    # §5 feedback loop: grade pending research signals against the fresh
    # canonical-UTC M15 window (bars that OPENED at/after each signal's
    # decision instant only). Tracking failures must never block the live
    # cycle — grading is idempotent and resumable. Signals older than the
    # live window get deeper read-only history via MarketData.
    try:
        graded = OUTCOME_TRACKER.run(
            {SYMBOL: frames["M15"]}, now_ts=time.time(),
            history_provider=_m15_history_provider)
        if graded["graded"]:
            STORE.append_event("outcome_tracker", dict(graded))
            logging.info("outcome tracker: %s graded, %s open (journal: %s)",
                         graded["graded"], outcome_summary(JOURNAL)["OPEN"],
                         {k: v for k, v in graded.items()
                          if k not in {"graded", "already_recorded", "still_open"}})
    except Exception as exc:  # noqa: BLE001 — resilience: journal stays usable
        logging.error("Outcome tracking failed: %s", exc)

    # Macro context is computed BEFORE the research evidence so the §8
    # knowledge-retrieval query can carry this cycle's macro rating and
    # drivers (decision-time calendar facts only — never retrieved text).
    macro = macro_view(now.strftime("%Y-%m-%d"))
    if not macro.get("available"):
        message = "NO TRADE: macro/news analyst unavailable; no execution allowed."
        logging.warning(message)
        update_dashboard(news_status=message, generated_at=now.isoformat(timespec="seconds"))
        if TELEGRAM.configured:
            TELEGRAM.send_text(message)
        STORE.append_event("macro_block", {"macro": macro})
        return True

    market = {tf: facts(frame) for tf, frame in frames.items()}
    research = _research_evidence(frames, now, macro)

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
    try:
        result = run_committee(market, macro, quick, deep, research=research,
                               executor=EXECUTOR, cache=ANALYSIS_CACHE,
                               model_id=LLM_PROVIDER,
                               architecture=CFG.committee_architecture)
    except CommitteeError as exc:
        message = f"NO TRADE: committee incomplete — {exc}"
        logging.error(message)
        STORE.append_event("committee_failure", {"reason": str(exc)[:500]})
        update_dashboard(news_status="لجنة غير مكتملة — لا تداول",
                         generated_at=now.isoformat(timespec="seconds"))
        if TELEGRAM.configured:
            TELEGRAM.send_text(message)
        return True
    result["market_snapshot"] = market_snapshot
    message = committee_summary(result)
    verdict = result["verdict"]
    final_decision = FinalDecision.model_validate(result["final_decision"])

    # §20 meta-intelligence: structured reasoning -> adversarial critic ->
    # research supervisor. The supervisor may reject the analysis, force
    # WAIT, or cap the stated confidence; it can only REDUCE confidence,
    # never inflate it. Fail-closed: if the supervision layer itself fails,
    # no signal leaves this cycle.
    supervision, critic_report, reasoning_summary, advisory = _supervise(
        result, research, macro, now, final_decision.confidence)
    if final_decision.decision in {"BUY", "SELL"}:
        if supervision.blocks_signal:
            blocked = final_decision.model_dump(mode="python")
            blocked.update({
                "decision": "WAIT",
                "rationale": (f"Research Supervisor {supervision.verdict}: "
                              + "; ".join(supervision.reasons))[:1500],
            })
            final_decision = FinalDecision.model_validate(blocked)
            result["final_decision"] = final_decision.model_dump(mode="json")
            STORE.append_event("supervisor_block", {
                "verdict": supervision.verdict,
                "unaddressed": list(supervision.unaddressed)[:5],
                "reasons": [r[:300] for r in supervision.reasons[:5]]})
            logging.warning("Research Supervisor %s: %s", supervision.verdict,
                            "; ".join(supervision.reasons)[:400])
        elif supervision.verdict == "DOWNGRADE_CONFIDENCE":
            original_confidence = final_decision.confidence
            downgraded = final_decision.model_dump(mode="python")
            downgraded["confidence"] = supervision.confidence_cap
            final_decision = FinalDecision.model_validate(downgraded)
            result["final_decision"] = final_decision.model_dump(mode="json")
            result["supervisor_downgrade"] = {
                "original_confidence": original_confidence,
                "capped_at": supervision.confidence_cap,
                "reasons": [r[:300] for r in supervision.reasons[:5]]}
            STORE.append_event("supervisor_downgrade", dict(
                result["supervisor_downgrade"]))
    message += f"\nالمشرف البحثي: {supervision.verdict}"

    STORE.append_event("committee_meeting", result)
    STORE.append_event("final_decision", final_decision.model_dump(mode="json"))
    session_label = next((name for name in ("asia", "london", "newyork_am", "newyork_pm")
                          if in_session(now, name)), "other")
    decision_id = None
    try:
        decision_id = JOURNAL.record_cycle(
            symbol=SYMBOL, session=session_label,
            bar_ts=int(frames["H1"].time.iloc[-1]), data_quality="OK",
            committee={"initial": result["initial"], "debate": result["debate"],
                       "red_team": result["red_team"],
                       "chair_verdict": result["chair_verdict"],
                       "final_decision": result["final_decision"],
                       "adversarial_critic": critic_report.audit()
                       if critic_report else {"error": "unavailable"},
                       "research_supervisor": supervision.audit(),
                       # §9: optional LLM second opinion — journaled as pure
                       # annotation; nothing downstream reads it.
                       **({"advisory_reviewer": advisory}
                          if advisory is not None else {})},
            model_provider=LLM_PROVIDER,
            prompt_version=METHOD_FINGERPRINT,
            calendar_context=macro,
        )
        JOURNAL.attach_snapshot(decision_id, "market", market)
        JOURNAL.attach_snapshot(decision_id, "features", research)
        JOURNAL.attach_snapshot(decision_id, "macro", macro)
        if reasoning_summary is not None:
            # §20.F: the auditable reasoning record — hypotheses, evidence
            # ledgers, contradictions, uncertainty drivers, critic and
            # supervisor verdicts, the method that produced it, all
            # reconstructable from this payload.
            JOURNAL.attach_snapshot(decision_id, "reasoning", {
                **reasoning_summary.audit_payload(),
                "method": METHOD_SIGNATURE,
                "adversarial_critic": critic_report.audit()
                if critic_report else {"error": "unavailable"},
                "research_supervisor": supervision.audit()})
    except JournalError as exc:
        logging.error("Decision journal record failed: %s", exc)

    # Dashboard: agents, decision, structure and liquidity from the evidence.
    sessions = research.get("sessions") or {}
    prior_day = sessions.get("prior_day") or {}
    asia = sessions.get("asia_session") or {}
    h1_structure = research.get("structure_h1") or {}
    fib_evidence = research.get("fib_m15") or {}
    regime_evidence_map = research.get("regime") or {}
    mtf = research.get("mtf_context") or {}
    update_dashboard(
        generated_at=now.isoformat(timespec="seconds"),
        market={"symbol": SYMBOL,
                "last_closed_bar": canonical_bar_display(
                    int(frames["H1"].time.iloc[-1])),
                "atr_h1": market["H1"]["trend"]["atr14"]},
        regime={"label": (regime_evidence_map.get("H1") or {}).get("label"),
                "confidence": (regime_evidence_map.get("H1") or {}).get("confidence"),
                "drift_summary": ((regime_evidence_map.get("H1") or {})
                                  .get("drift") or {}).get("summary"),
                "mtf_alignment": mtf.get("alignment"),
                "confluence_score": mtf.get("confluence_score"),
                "inform_only": True},
        structure={"trend": h1_structure.get("trend"),
                   "premium_discount": None,
                   "liquidity": {"pdh": prior_day.get("high"),
                                  "pdl": prior_day.get("low"),
                                  "asia_high": asia.get("high"),
                                  "asia_low": asia.get("low")}},
        fib_zones=[{"side": fib_evidence.get("side"),
                    "entry": (fib_evidence.get("entries") or [None])[0],
                    "description": "golden pocket zone"}]
        if fib_evidence.get("valid") else [],
        fvg_zones=research.get("fvg_m15") or [],
        news_status="سليم",
        agents=[{"agent": role, "direction": row["direction"],
                 "confidence": row["confidence"]}
                for role, row in result["initial"].items()],
        decision={"decision": final_decision.decision,
                  "confidence": final_decision.confidence,
                  "red_team_blocked": final_decision.red_team_blocked,
                  "risk_approved": final_decision.risk_approved,
                  "rationale": final_decision.rationale},
    )

    # The typed decision contract is the orchestrator's executable gate.
    if final_decision.decision not in {"BUY", "SELL"} or final_decision.proposal is None:
        reason = (
            "Red Team blocked setup" if final_decision.red_team_blocked
            else "Committee abstained or proposal failed validation"
        )
        if TELEGRAM.configured:
            TELEGRAM.send_text(message + f"\nNO TRADE — {reason}")
        logging.info("NO TRADE — %s", reason)
        if decision_id:
            try:
                JOURNAL.finalize_cycle(decision_id, risk={}, signal={"decision": "WAIT", "reason": reason})
            except JournalError as exc:
                logging.error("Decision journal finalize failed: %s", exc)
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
        if decision_id:
            try:
                JOURNAL.finalize_cycle(
                    decision_id, risk=risk_decision.model_dump(mode="json"),
                    signal={"decision": "WAIT", "reason": f"Risk Manager veto: {exc}"})
            except JournalError as exc:
                logging.error("Decision journal finalize failed: %s", exc)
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

    # §2 P0 (no look-ahead): decision_ts is the wall-clock UTC instant the
    # signal is ISSUED — captured here, after the committee, the research
    # supervisor and the Risk Manager checks have all completed, directly
    # before the final plan is journaled. The outcome tracker grades ONLY
    # bars opening at/after this instant, so no candle the analysis could
    # have already seen can ever decide a grade. ceil() keeps a bar opening
    # in the same second from leaking sub-second pre-decision movement.
    # reference_bar_ts (and legacy as_of) stay separate: they record the
    # last M15 bar CLOSED when the committee ANALYSED the market — the
    # analysis instant and the issue instant can diverge.
    decision_ts = int(math.ceil(time.time()))
    reference_bar_ts = int(frames["M15"].time.iloc[-1])
    signal_id = uuid.uuid4().hex[:16]
    plan["signal_id"] = signal_id
    if decision_id:
        try:
            JOURNAL.finalize_cycle(
                decision_id, risk=risk_decision.model_dump(mode="json"),
                signal={"decision": final_decision.decision, "signal_id": signal_id,
                        "volume": float(plan["volume"]),
                        "entry_reference": float(plan["entry_reference"]),
                        "stop_loss": float(plan["stop_loss"]),
                        "take_profit": float(plan["take_profit"]),
                        "entry_type": "MARKET",
                        # Provenance pair (kept separate by contract):
                        # as_of/reference_bar_ts = last CLOSED M15 bar the
                        # analysis referenced; decision_ts = issue instant,
                        # the grading boundary for outcome tracking.
                        "as_of": reference_bar_ts,
                        "decision_ts": decision_ts,
                        "reference_bar_ts": reference_bar_ts,
                        "supervisor_verdict": supervision.verdict,
                        **({"supervisor_confidence_cap":
                            supervision.confidence_cap}
                           if supervision.confidence_cap is not None else {})})
        except JournalError as exc:
            logging.error("Decision journal finalize failed: %s", exc)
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


def _maybe_send_daily_summary() -> None:
    """Send the end-of-day digest once per broker day."""
    global LAST_SUMMARY_DAY
    now = datetime.now(timezone.utc)
    day_key = broker_day_key(now, CFG.server_utc_offset_hours)
    if LAST_SUMMARY_DAY == day_key:
        return
    day_start = broker_day_start_utc(now, CFG.server_utc_offset_hours).timestamp()
    counts = {"meetings": 0, "no_trade_events": 0, "risk_vetoes": 0,
               "expired_approvals": 0, "orders_sent": 0, "errors": 0}
    for event in STORE.recent_events(300):
        if float(event["created_at"]) < day_start:
            continue
        name = event["event"]
        if name == "committee_meeting":
            counts["meetings"] += 1
        elif name in {"calendar_block", "macro_block", "mtf_sync_block",
                      "market_snapshot_block", "supervisor_block"}:
            counts["no_trade_events"] += 1
        elif name == "risk_veto":
            counts["risk_vetoes"] += 1
        elif name.startswith("approval_") and name.endswith(("expired",)):
            counts["expired_approvals"] += 1
        elif name == "order_sent":
            counts["orders_sent"] += 1
    try:
        counts["outcomes"] = outcome_summary(JOURNAL)
    except Exception as exc:                        # noqa: BLE001 — digest only
        logging.error("outcome summary failed: %s", exc)
    if TELEGRAM.configured:
        TELEGRAM.send_text(daily_summary(counts))
    LAST_SUMMARY_DAY = day_key


def run_once() -> None:
    bar = DATA.last_bar("H1")
    if not STORE.claim(SYMBOL, bar, CFG.max_attempts_per_bar):
        return
    if meeting():
        STORE.done(SYMBOL, bar)


def main() -> None:
    global HEALTH_FAILURES
    DATA.connect()
    TELEGRAM.start(_telegram_callback)
    logging.info("Started | symbol=%s mode=%s dry_run=%s kill_switch=%s llm_provider=%s",
                 CFG.symbol, CFG.mode, CFG.dry_run, CFG.kill_switch, LLM_PROVIDER)
    try:
        while True:
            try:
                run_once()
                HEALTH_FAILURES = 0
            except DataError as exc:
                HEALTH_FAILURES += 1
                DASHBOARD_STATE["last_error"] = str(exc)
                logging.error("Market data failure (%d consecutive): %s",
                              HEALTH_FAILURES, exc)
                try:
                    DATA.reconnect()
                except (DataError, RuntimeError) as reconnect_exc:
                    logging.error("Reconnect failed: %s", reconnect_exc)
                if TELEGRAM.configured and HEALTH_FAILURES in {3, 10}:
                    TELEGRAM.send_text(health_alert(HEALTH_FAILURES, str(exc)))
            except Exception as exc:
                HEALTH_FAILURES += 1
                DASHBOARD_STATE["last_error"] = str(exc)
                logging.exception("Meeting failed; retry cap applies to this H1 bar")
                if TELEGRAM.configured and HEALTH_FAILURES in {3, 10}:
                    TELEGRAM.send_text(health_alert(HEALTH_FAILURES, str(exc)))
            expired = STORE.expire_pending()
            if expired and TELEGRAM.configured:
                TELEGRAM.send_text(expiry_notice(expired))
            _maybe_send_daily_summary()
            time.sleep(15)
    finally:
        TELEGRAM.stop()
        mt5.shutdown()


if __name__ == "__main__":
    main()
