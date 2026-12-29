"""Multi-round AI trading committee with typed contracts and hard veto enforcement."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from contracts import AgentReportContract, FinalDecision, TradeProposal

Direction = Literal["BUY", "SELL", "NONE"]

# Bump when any committee prompt changes: cached analyses are keyed on it,
# so a prompt edit invalidates every cached report automatically.
PROMPT_VERSION = "committee-v1"


class CommitteeError(RuntimeError):
    """A committee round could not be completed. Fails the cycle (no trade)."""


# ─────────────────────────── parallel execution (§4A) ───────────────────────────

@dataclass(frozen=True)
class CommitteeExecutorConfig:
    max_workers: int = 8
    per_call_timeout_seconds: float = 120.0
    max_retries: int = 1                      # extra attempts after a failure
    retry_backoff_seconds: float = 2.0


class CommitteeExecutor:
    """Bounded-parallel, timeout-guarded LLM fan-out.

    - Independent calls run on a shared thread pool (configurable width).
    - The whole fan-out must finish within per_call_timeout_seconds
      (wall clock, retries included); stragglers are cancelled best-effort
      and reported as timeouts. Python threads cannot be force-interrupted,
      so a straggler may finish in the background; its result is discarded.
    - Each call retries provider failures (rate limits, transport errors)
      up to max_retries with a short backoff.
    - Aggregation is deterministic: results come back keyed in submission
      order, and ANY failure (exception or timeout) raises CommitteeError
      listing every failed key — an incomplete committee is never silently
      treated as complete.
    """

    def __init__(self, config: CommitteeExecutorConfig | None = None):
        self.config = config or CommitteeExecutorConfig()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, self.config.max_workers),
            thread_name_prefix="committee")

    def _invoke_with_retries(self, fn: Callable[[], Any]) -> Any:
        last: Exception | None = None
        for attempt in range(1 + max(0, self.config.max_retries)):
            if attempt:
                time.sleep(self.config.retry_backoff_seconds)
            try:
                return fn()
            except Exception as exc:                        # noqa: BLE001 - retried
                last = exc
        raise last if last else RuntimeError("committee call failed")

    def invoke_all(self, calls: list[tuple[str, Callable[[], Any]]]) -> dict[str, Any]:
        if not calls:
            return {}
        futures = {self._pool.submit(self._invoke_with_retries, fn): key
                   for key, fn in calls}
        done, not_done = concurrent.futures.wait(
            futures, timeout=max(0.01, self.config.per_call_timeout_seconds))
        results: dict[str, Any] = {}
        failures: dict[str, str] = {}
        for future in done:
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as exc:                        # noqa: BLE001 - reported
                failures[key] = f"{type(exc).__name__}: {exc}"
        for future in not_done:
            future.cancel()
            failures[futures[future]] = (
                f"timeout after {self.config.per_call_timeout_seconds:g}s")
        if failures:
            detail = "; ".join(f"{key} -> {reason}" for key, reason in sorted(failures.items()))
            raise CommitteeError(f"committee fan-out incomplete: {detail}")
        return {key: results[key] for key, _ in calls}     # submission order

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


# ─────────────────────────── analysis caching (§4C) ───────────────────────────

class AnalysisCache:
    """Reuse an analyst report only when NOTHING it read has changed.

    The cache key is a SHA-256 over (namespace, role, evidence, model id,
    prompt version). Any new closed candle, market-structure change, news
    or macro change, research-feature change, model swap or prompt edit
    alters the evidence or a key component, so stale reuse is structurally
    impossible — a miss, not a stale hit. Bounded LRU.
    """

    def __init__(self, max_entries: int = 128):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max = max_entries
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _digest(*parts: Any) -> str:
        canonical = json.dumps(parts, sort_keys=True, ensure_ascii=False,
                               default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def lookup(self, namespace: str, *key_parts: Any) -> dict[str, Any] | None:
        key = self._digest(namespace, *key_parts)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries[key] = self._entries.pop(key)    # refresh LRU position
            self.hits += 1
            return entry

    def store(self, namespace: str, report: dict[str, Any], *key_parts: Any) -> None:
        key = self._digest(namespace, *key_parts)
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = report
            while len(self._entries) > self._max:
                self._entries.pop(next(iter(self._entries)))


class AgentReport(BaseModel):
    direction: Direction
    confidence: int = Field(ge=0, le=100)
    thesis: str
    evidence: list[str] = Field(default_factory=list, max_length=8)
    invalidation: str
    risks: list[str] = Field(default_factory=list, max_length=6)


class DebateReport(BaseModel):
    direction: Direction
    confidence: int = Field(ge=0, le=100)
    strongest_counterargument: str
    response_to_peers: str
    changed_mind: bool
    reason_for_change: str = ""


class RedTeamReport(BaseModel):
    should_block: bool
    failure_modes: list[str] = Field(default_factory=list, max_length=8)
    missing_evidence: list[str] = Field(default_factory=list, max_length=6)
    conclusion: str


class ChairVerdict(BaseModel):
    direction: Direction
    confidence: int = Field(ge=0, le=100)
    entry_reference: float = Field(default=0, ge=0)
    stop_loss: float = Field(default=0, ge=0)
    take_profit: float = Field(default=0, ge=0)
    rationale: str
    dissent: str = ""


SCHOOLS = {
    "smc_ict": "You are the SMC/ICT specialist. Assess structure, confirmed BOS/CHoCH, liquidity, displacement and unfilled FVG.",
    "fibonacci": "You are the Fibonacci specialist. Assess confirmed impulse legs, 0.618/0.63/0.786/0.99 retracements and extensions. Never invent swings.",
    "trend": "You are the trend specialist. Assess W1/D1/H4/H1 alignment, EMA structure, volatility and breakouts.",
    "price_action": "You are the price-action specialist. Assess closed-candle structure, rejection, engulfing and wick/body proportions.",
    "mean_reversion": "You are the mean-reversion specialist. Assess statistical stretch, Bollinger location and volatility/trend regime.",
    "macro": "You are the macro analyst. Assess USD, yields, real rates, central-bank stance and macro regimes from supplied evidence only. If macro.evidence_sufficient is false or macro.rating is INSUFFICIENT_DATA, abstain with NONE and 0% confidence; do not infer a gold direction from GDP growth, nominal income, or consumption spending alone.",
    "news": "You are the news analyst. Assess the supplied high-impact calendar and event evidence. Never invent headlines; without news say NONE.",
    "quant": "You are the quantitative researcher. Assess statistical edge, sample sizes, expectancy, drawdown and backtest validity from supplied research evidence. Distrust small samples and in-sample-only results.",
}


# ── Committee architectures (§4B) ─────────────────────────────────────
# A: the original eight specialists (preserved until comparative testing
#    proves a different design performs better).
# B: four consolidated specialists, one per genuinely distinct evidence
#    domain (the five candle-reading roles merge into one technical chair).
# C: hybrid — a core always runs; conditionals run only when their
#    evidence domain is present.
CONSOLIDATED_SCHOOLS = {
    "technical": ("You are the technical and market-structure specialist. Assess "
                  "structure, confirmed BOS/CHoCH, liquidity, displacement, unfilled "
                  "FVG, confirmed Fibonacci levels, multi-timeframe alignment, "
                  "closed-candle price action and mean-reversion stretch as one "
                  "integrated technical view. Never invent swings or levels."),
    "macro": SCHOOLS["macro"],
    "news": SCHOOLS["news"],
    "quant": SCHOOLS["quant"],
}

HYBRID_CORE = {
    "technical": CONSOLIDATED_SCHOOLS["technical"],
    "quant": SCHOOLS["quant"],
}
HYBRID_CONDITIONAL = {
    "macro": SCHOOLS["macro"],
    "news": SCHOOLS["news"],
    "smc_ict": SCHOOLS["smc_ict"],          # depth on demand: original specialist
    "fibonacci": SCHOOLS["fibonacci"],
}


def _conditional_relevant(role: str, macro: dict, research: dict | None) -> bool:
    """A conditional specialist runs only when its evidence domain exists."""
    research = research or {}
    if role == "macro":
        return bool(macro.get("available") and macro.get("evidence_sufficient", True))
    if role == "news":
        return bool(research.get("news") or research.get("calendar"))
    if role == "smc_ict":
        return bool(research.get("structure_h1") or research.get("fvg_m15"))
    if role == "fibonacci":
        return bool(research.get("fib_m15"))
    return False


def select_schools(architecture: str, macro: dict,
                   research: dict | None = None) -> dict[str, str]:
    """Select specialists; omit macro from every architecture when evidence is insufficient."""
    if architecture == "A":
        schools = dict(SCHOOLS)
    elif architecture == "B":
        schools = dict(CONSOLIDATED_SCHOOLS)
    elif architecture == "C":
        schools = dict(HYBRID_CORE)
        for role, mandate in HYBRID_CONDITIONAL.items():
            if role != "macro" and _conditional_relevant(role, macro, research):
                schools[role] = mandate
    else:
        raise ValueError(f"unknown committee architecture: {architecture!r}")

    # This is a deterministic gate, not an instruction delegated to the LLM.
    # Legacy macro payloads without the field retain prior behavior; explicit
    # insufficiency removes the specialist from round 1 and debate in A/B/C.
    if not _conditional_relevant("macro", macro, research):
        schools.pop("macro", None)
    return schools



def _dump(value):
    return value.model_dump() if hasattr(value, "model_dump") else dict(value)


def enforce_red_team_veto(verdict: dict, red_team: dict) -> dict:
    """Make every Red Team hard block non-executable before downstream use."""
    effective = dict(verdict)
    if red_team.get("should_block") is True:
        effective.update({
            "direction": "NONE",
            "entry_reference": 0,
            "stop_loss": 0,
            "take_profit": 0,
            "rationale": (
                f"RED TEAM VETO: {red_team.get('conclusion', 'Material risk identified')}. "
                f"Original chair rationale: {verdict.get('rationale', '')}"
            ),
        })
    return effective


def build_final_decision(verdict: dict, red_team: dict, *, ttl_seconds: int = 90) -> dict:
    """Adapt the legacy chair output into the versioned, validated decision contract.

    Any malformed or incomplete trade proposal is downgraded to WAIT. This
    function never fabricates missing prices or silently repairs bad geometry.
    """
    blocked = red_team.get("should_block") is True
    if blocked or verdict.get("direction") not in {"BUY", "SELL"}:
        return FinalDecision(
            decision="WAIT",
            confidence=int(verdict.get("confidence", 0)),
            rationale=verdict.get("rationale", "Committee abstained"),
            red_team_blocked=blocked,
            dissent=[verdict["dissent"]] if verdict.get("dissent") else [],
        ).model_dump(mode="json")

    now = datetime.now(timezone.utc)
    try:
        proposal = TradeProposal(
            proposal_id=uuid.uuid4().hex[:16],
            symbol="XAUUSD",
            strategy="multi_agent_committee",
            direction=verdict["direction"],
            created_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
            entry=float(verdict["entry_reference"]),
            stop_loss=float(verdict["stop_loss"]),
            take_profit=[float(verdict["take_profit"])],
        )
        decision = FinalDecision(
            decision=verdict["direction"],
            confidence=int(verdict["confidence"]),
            rationale=verdict["rationale"],
            proposal=proposal,
            red_team_blocked=False,
            dissent=[verdict["dissent"]] if verdict.get("dissent") else [],
        )
        return decision.model_dump(mode="json")
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        return FinalDecision(
            decision="WAIT",
            confidence=int(verdict.get("confidence", 0)),
            rationale=f"Proposal validation failed; fail-closed: {type(exc).__name__}",
            red_team_blocked=False,
            dissent=[verdict["dissent"]] if verdict.get("dissent") else [],
        ).model_dump(mode="json")


def run_committee(data: dict, macro: dict, quick_llm, deep_llm, research: dict | None = None,
                  *, executor: CommitteeExecutor | None = None,
                  cache: AnalysisCache | None = None, model_id: str = "",
                  architecture: str = "A") -> dict:
    """Run the committee; research evidence is shared with specialists and Red Team.

    executor=None keeps the legacy sequential behaviour. With an executor,
    the two independent analyst rounds fan out in parallel under a shared
    timeout; any failed or timed-out analyst raises CommitteeError (the
    cycle must not trade on an incomplete committee). cache reuses an
    analyst's previous report only when the evidence, model and prompt are
    byte-identical — any changed input is a guaranteed miss.
    """
    schools = select_schools(architecture, macro, research)
    evidence = json.dumps({"market": data, "macro": macro,
                           "research": research or {}},
                          ensure_ascii=False, default=str)

    def round_one_call(role: str, mandate: str) -> Callable[[], dict]:
        def call() -> dict:
            prompt = (f"{mandate}\nAnalyse XAUUSD using ONLY the evidence below. NONE is valid. "
                      "State concrete values in evidence; separate facts from assumptions. Do not propose prices yet.\n"
                      f"EVIDENCE:\n{evidence}")
            return _dump(quick_llm.with_structured_output(AgentReport).invoke(prompt))
        return call

    def debate_call(role: str, mandate: str, first_dump: str, peers_dump: str) -> Callable[[], dict]:
        def call() -> dict:
            prompt = (f"{mandate}\nYou are in a collaborative committee debate. Inspect the other specialists' "
                      "actual claims, provide your strongest counterargument, answer their objections with evidence, "
                      "and revise your stance only if persuaded. Do not conform just to create consensus. "
                      "Use NONE if uncertain.\n"
                      f"YOUR FIRST VIEW: {first_dump}\n"
                      f"PEER VIEWS: {peers_dump}\n"
                      f"MARKET EVIDENCE: {evidence}")
            return _dump(quick_llm.with_structured_output(DebateReport).invoke(prompt))
        return call

    def fan_out(namespace: str, calls: list[tuple[str, Callable[[], dict]]],
                key_parts_for) -> dict[str, dict]:
        """Sequential legacy path or parallel executor path, with optional cache."""
        if executor is None and cache is None:
            return {key: call() for key, call in calls}
        raw: dict[str, dict] = {}
        to_invoke: list[tuple[str, Callable[[], dict]]] = []
        for role, call in calls:
            if cache is not None:
                hit = cache.lookup(namespace, role, *key_parts_for(role))
                if hit is not None:
                    raw[role] = hit
                    continue
            to_invoke.append((role, call))
        if to_invoke:
            invoked = (executor.invoke_all(to_invoke) if executor is not None
                       else {key: call() for key, call in to_invoke})
            if cache is not None:
                for role, _ in to_invoke:
                    cache.store(namespace, invoked[role], role, *key_parts_for(role))
            raw.update(invoked)
        # Deterministic aggregation in submission (SCHOOLS) order.
        return {role: raw[role] for role, _ in calls}

    # Round 1: independent specialist assessments, validated against shared contracts.
    round_one = fan_out(
        "round1",
        [(role, round_one_call(role, mandate)) for role, mandate in schools.items()],
        key_parts_for=lambda role: (evidence, model_id, PROMPT_VERSION))
    initial = {}
    for role in schools:
        raw = round_one[role]
        initial[role] = AgentReportContract(
            agent=role,
            direction=raw["direction"],
            confidence=raw["confidence"],
            thesis=raw["thesis"],
            evidence=raw.get("evidence", []),
            invalidation=raw.get("invalidation", ""),
            risks=raw.get("risks", []),
        ).model_dump(mode="json")
    first = initial

    # Round 2: every specialist challenges peers and records whether its view changed.
    first_json = {role: json.dumps(first[role], ensure_ascii=False) for role in first}
    round_two = fan_out(
        "round2",
        [(role, debate_call(role, mandate, first_json[role],
                            json.dumps({name: first[name] for name in first if name != role},
                                       ensure_ascii=False)))
         for role, mandate in schools.items()],
        key_parts_for=lambda role: (first_json[role], evidence, model_id, PROMPT_VERSION))
    second = {role: round_two[role] for role in schools}

    red_prompt = ("You are the independent Red Team / devil's advocate. Find specific reasons the gold setup "
                  "will fail. Inspect first-round and revised views, contradictions, stale data and missing evidence. "
                  "Do not support a trade unless the evidence survives scrutiny.\n"
                  f"FIRST VIEWS: {json.dumps(first, ensure_ascii=False)}\n"
                  f"REVISED VIEWS: {json.dumps(second, ensure_ascii=False)}\n"
                  f"MACRO: {json.dumps(macro, ensure_ascii=False)}\n"
                  f"FULL RESEARCH EVIDENCE (including optional GEX): {evidence}")
    red = deep_llm.with_structured_output(RedTeamReport).invoke(red_prompt)

    chair_prompt = ("You are the Chief Trading Officer. Weigh evidence quality, multi-timeframe alignment, revisions "
                    "and dissent; do not count votes mechanically. Red Team must block if it finds a material "
                    "unresolved failure mode or missing critical evidence. If uncertain or news data is unavailable, "
                    "choose NONE. If NONE, set all prices to 0. Otherwise propose entry reference, stop and target "
                    "using supplied market evidence only. The independent code risk manager may still veto you.\n"
                    f"FIRST VIEWS: {json.dumps(first, ensure_ascii=False)}\n"
                    f"DEBATE ROUND: {json.dumps(second, ensure_ascii=False)}\n"
                    f"RED TEAM: {json.dumps(_dump(red), ensure_ascii=False)}\n"
                    f"EVIDENCE: {evidence}")
    chair_verdict = _dump(deep_llm.with_structured_output(ChairVerdict).invoke(chair_prompt))
    red_report = _dump(red)
    effective_verdict = enforce_red_team_veto(chair_verdict, red_report)
    final_decision = build_final_decision(
        effective_verdict, red_report,
        ttl_seconds=int(data.get("approval_ttl_seconds", 90)),
    )
    return {
        "initial": first,
        "debate": second,
        "red_team": red_report,
        "chair_verdict": chair_verdict,
        "verdict": effective_verdict,
        "final_decision": final_decision,
    }
