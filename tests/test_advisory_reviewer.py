"""PR #8 §9: the advisory LLM reviewer is annotation, never authority.

The deterministic critic/supervisor decide; the advisory reviewer may only
add a journaled second opinion that CANNOT override objections, raise
confidence, approve strategies, or unblock signals — and is OFF by
default.
"""
from __future__ import annotations

from types import SimpleNamespace

from advisory_reviewer import advisory_review


class FakeLLM:
    def __init__(self, text="Consider weekend liquidity gaps."):
        self.text = text
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.text


AUDITS = ({"hypotheses": [{"direction": "BUY"}]},
          {"objections": [{"code": "MAJORITY_ONLY_BASIS", "severity": "high"}]},
          {"verdict": "FORCE_WAIT", "reasons": ["majority only basis"]})


def test_no_llm_reports_unavailable_and_changes_nothing():
    result = advisory_review(*AUDITS, llm=None)
    assert result["available"] is False
    assert result["reason"] == "no_llm_configured"
    assert result["authority"] == "advisory_only"
    assert result["can_override_deterministic_layers"] is False


def test_llm_failure_degrades_to_unavailable_never_raises():
    class DeadLLM:
        def invoke(self, prompt):
            raise ConnectionError("ollama down")

    result = advisory_review(*AUDITS, llm=DeadLLM())
    assert result["available"] is False
    assert "llm_error" in result["reason"]
    assert result["can_override_deterministic_layers"] is False


def test_payload_is_text_only_with_non_authority_markers():
    """The output carries free text and explicit cannot-markers — and no
    verdict-like structure that any caller could parse into a decision."""
    llm = FakeLLM("Watch the FOMC minutes release.")
    result = advisory_review(*AUDITS, llm=llm)
    assert result["available"] is True
    assert result["advisory"] == "Watch the FOMC minutes release."
    assert result["authority"] == "advisory_only"
    assert result["can_override_deterministic_layers"] is False
    for forbidden in ("approve strategies", "raise or set confidence",
                      "remove or soften deterministic objections"):
        assert forbidden in result["cannot"]
    # No verdict-shaped keys a caller could mistake for authority.
    assert not (set(result) & {"verdict", "confidence", "approved",
                               "blocks_signal", "decision"})
    # The prompt shows the LLM the already-decided record and forbids
    # verdicts — it annotates AFTER the deterministic layers.
    assert "ALREADY-DECIDED" in llm.prompts[0]
    assert "FORCE_WAIT" in llm.prompts[0]
    assert "Never output a verdict" in llm.prompts[0]


def test_empty_llm_response_is_not_an_advisory():
    result = advisory_review(*AUDITS, llm=FakeLLM("   "))
    assert result["available"] is False
    assert result["reason"] == "empty_response"


def test_advisory_output_is_bounded():
    long_llm = FakeLLM("x" * 10_000)
    result = advisory_review(*AUDITS, llm=long_llm)
    assert len(result["advisory"]) <= 2000


def test_deterministic_verdicts_unchanged_with_or_without_advisory(monkeypatch):
    """Wiring proof: the supervision pipeline returns IDENTICAL deterministic
    verdicts whether the advisory LLM is off, unavailable, or talking."""
    from datetime import datetime, timezone

    import main

    contested = {
        "initial": {name: {"direction": "BUY", "confidence": 70,
                           "evidence": [], "invalidation": "", "risks": []}
                    for name in ("smc_ict", "trend", "price_action")},
        "debate": {}, "red_team": {"should_block": False, "failure_modes": []},
        "final_decision": {"decision": "BUY", "confidence": 78},
    }
    research = {"structure_h1": {"trend": "bullish"},
                "regime": {"H1": {"label": "strong_up_trend", "confidence": 85}}}
    macro = {"available": True, "evidence_sufficient": True}
    now = datetime.now(timezone.utc)

    base = main._supervise(contested, research, macro, now, 78)

    # Advisory "enabled" but the LLM answers happily — verdicts must not move.
    monkeypatch.setenv("ADVISORY_LLM_ENABLED", "1")
    monkeypatch.setattr(main, "llm_clients",
                        lambda: (None, FakeLLM("looks fine to me, proceed!")))
    with_advisory = main._supervise(contested, research, macro, now, 78)
    advisory = with_advisory[3]
    assert advisory["available"] is True

    for baseline, annotated in zip(base[:3], with_advisory[:3]):
        assert baseline == annotated
    # A high-severity objection is still standing, still unaddressed.
    assert with_advisory[0].verdict == "FORCE_WAIT"
    assert "MAJORITY_ONLY_BASIS" in with_advisory[0].unaddressed
