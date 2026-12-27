""""Multi-round AI trading committee with typed contracts and hard veto enforcement."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from contracts import AgentReportContract, FinalDecision, TradeProposal

Direction = Literal["BUY", "SELL", "NONE"]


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
    "macro": "You are the macro analyst. Assess USD, yields, real rates, central-bank stance and macro regimes from supplied evidence only.",
    "news": "You are the news analyst. Assess the supplied high-impact calendar and event evidence. Never invent headlines; without news say NONE.",
    "quant": "You are the quantitative researcher. Assess statistical edge, sample sizes, expectancy, drawdown and backtest validity from supplied research evidence. Distrust small samples and in-sample-only results.",
}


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


def run_committee(data: dict, macro: dict, quick_llm, deep_llm, research: dict | None = None) -> dict:
    """Run the committee; research evidence is shared with specialists and Red Team."""
    evidence = json.dumps({"market": data, "macro": macro,
                           "research": research or {}},
                          ensure_ascii=False, default=str)
    initial = {}
    # Round 1: independent specialist assessments, validated against shared contracts.
    for role, mandate in SCHOOLS.items():
        prompt = (f"{mandate}\\nAnalyse XAUUSD using ONLY the evidence below. NONE is valid. "
                  "State concrete values in evidence; separate facts from assumptions. Do not propose prices yet.\\n"
                  f"EVIDENCE:\\n{evidence}")
        raw = _dump(quick_llm.with_structured_output(AgentReport).invoke(prompt))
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
    debated = {}
    for role, mandate in SCHOOLS.items():
        peers = {name: report for name, report in first.items() if name != role}
        prompt = (f"{mandate}\\nYou are in a collaborative committee debate. Inspect the other specialists' "
                  "actual claims, provide your strongest counterargument, answer their objections with evidence, "
                  "and revise your stance only if persuaded. Do not conform just to create consensus. "
                  "Use NONE if uncertain.\\n"
                  f"YOUR FIRST VIEW: {json.dumps(first[role], ensure_ascii=False)}\\n"
                  f"PEER VIEWS: {json.dumps(peers, ensure_ascii=False)}\\n"
                  f"MARKET EVIDENCE: {evidence}")
        debated[role] = quick_llm.with_structured_output(DebateReport).invoke(prompt)
    second = {name: _dump(report) for name, report in debated.items()}

    red_prompt = ("You are the independent Red Team / devil's advocate. Find specific reasons the gold setup "
                  "will fail. Inspect first-round and revised views, contradictions, stale data and missing evidence. "
                  "Do not support a trade unless the evidence survives scrutiny.\\n"
                  f"FIRST VIEWS: {json.dumps(first, ensure_ascii=False)}\\n"
                  f"REVISED VIEWS: {json.dumps(second, ensure_ascii=False)}\\n"
                  f"MACRO: {json.dumps(macro, ensure_ascii=False)}\\n"
                  f"FULL RESEARCH EVIDENCE (including optional GEX): {evidence}")
    red = deep_llm.with_structured_output(RedTeamReport).invoke(red_prompt)

    chair_prompt = ("You are the Chief Trading Officer. Weigh evidence quality, multi-timeframe alignment, revisions "
                    "and dissent; do not count votes mechanically. Red Team must block if it finds a material "
                    "unresolved failure mode or missing critical evidence. If uncertain or news data is unavailable, "
                    "choose NONE. If NONE, set all prices to 0. Otherwise propose entry reference, stop and target "
                    "using supplied market evidence only. The independent code risk manager may still veto you.\\n"
                    f"FIRST VIEWS: {json.dumps(first, ensure_ascii=False)}\\n"
                    f"DEBATE ROUND: {json.dumps(second, ensure_ascii=False)}\\n"
                    f"RED TEAM: {json.dumps(_dump(red), ensure_ascii=False)}\\n"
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
}
