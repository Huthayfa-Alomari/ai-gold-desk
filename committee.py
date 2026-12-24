"""Multi-round AI trading committee: specialists analyse, challenge peers and revise."""
from __future__ import annotations
import json
from typing import Literal
from pydantic import BaseModel, Field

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
    "news_macro": "You are the news/macro specialist. Assess only supplied event, news, USD/yield and risk-sentiment evidence. Never invent headlines.",
}

def _dump(value):
    return value.model_dump() if hasattr(value, "model_dump") else dict(value)


def enforce_red_team_veto(verdict: dict, red_team: dict) -> dict:
    """Return a non-executable verdict whenever Red Team raises a hard block.

    Keep the original chair verdict separately for audit; downstream consumers
    receive this effective verdict so a blocked BUY/SELL cannot leak onward.
    """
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


def run_committee(data: dict, macro: dict, quick_llm, deep_llm) -> dict:
    evidence = json.dumps({"market": data, "macro": macro}, ensure_ascii=False, default=str)
    initial = {}
    # Round 1: every specialist makes an independent evidence-based assessment.
    for role, mandate in SCHOOLS.items():
        prompt = (f"{mandate}\nAnalyse XAUUSD using ONLY the evidence below. NONE is valid. "
                  "State concrete values in evidence; separate facts from assumptions. Do not propose prices yet.\n"
                  f"EVIDENCE:\n{evidence}")
        initial[role] = quick_llm.with_structured_output(AgentReport).invoke(prompt)
    first = {name: _dump(report) for name, report in initial.items()}

    # Round 2: each specialist reads all peers, challenges them, and revises its view.
    debated = {}
    for role, mandate in SCHOOLS.items():
        peers = {name: report for name, report in first.items() if name != role}
        prompt = (f"{mandate}\nYou are in a collaborative committee debate. Inspect the other specialists' "
                  "actual claims, provide your strongest counterargument, answer their objections with evidence, "
                  "and revise your stance only if persuaded. Do not conform just to create consensus. "
                  "Use NONE if uncertain.\n"
                  f"YOUR FIRST VIEW: {json.dumps(first[role], ensure_ascii=False)}\n"
                  f"PEER VIEWS: {json.dumps(peers, ensure_ascii=False)}\n"
                  f"MARKET EVIDENCE: {evidence}")
        debated[role] = quick_llm.with_structured_output(DebateReport).invoke(prompt)
    second = {name: _dump(report) for name, report in debated.items()}

    red_prompt = ("You are the independent Red Team / devil's advocate. Find specific reasons the gold setup "
                  "will fail. Inspect first-round and revised views, contradictions, stale data and missing evidence. "
                  "Do not support a trade unless the evidence survives scrutiny.\n"
                  f"FIRST VIEWS: {json.dumps(first, ensure_ascii=False)}\n"
                  f"REVISED VIEWS: {json.dumps(second, ensure_ascii=False)}\n"
                  f"MACRO: {json.dumps(macro, ensure_ascii=False)}")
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
    return {
        "initial": first,
        "debate": second,
        "red_team": red_report,
        "chair_verdict": chair_verdict,
        "verdict": effective_verdict,
    }
