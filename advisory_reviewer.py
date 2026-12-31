"""Advisory LLM reviewer (PR #8 §9): a second opinion, NEVER an authority.

What this module is NOT: it is not a supervisor, not a gate, not a
confidence source. The adversarial critic and the research supervisor are
DETERMINISTIC CODE-RULE layers — fixed rules, no LLM, no discretion, fully
reproducible. This module adds an OPTIONAL large-language-model second
opinion on top of their already-recorded verdicts, and its output is
ANNOTATION ONLY. By construction it can never:

- remove or soften a deterministic objection,
- raise (or set) the stated confidence,
- approve a strategy, unblock a signal, or change any verdict.

The returned payload deliberately carries NO verdict-like structure — only
free text plus explicit non-authority markers — so no caller could parse
it into a decision even by accident. Without an LLM (or on any failure)
the module reports unavailable and the deterministic pipeline is exactly
what it would have been without this module existing.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

ADVISORY_MAX_CHARS = 2000
ADVISORY_MAX_AUDIT_CHARS = 6000

NON_AUTHORITY = {
    "authority": "advisory_only",
    "can_override_deterministic_layers": False,
    "cannot": ["remove or soften deterministic objections",
               "raise or set confidence",
               "approve strategies",
               "unblock signals"],
    "note": "annotation only: an LLM opinion on an already-recorded "
            "deterministic supervision record; it changes nothing by design",
}


def _clip(value: Any) -> str:
    return str(value)[:ADVISORY_MAX_AUDIT_CHARS]


def _build_prompt(summary_audit: dict, critic_audit: dict,
                  supervision_audit: dict) -> str:
    return (
        "You are an advisory reviewer for a gold research desk. You are "
        "shown the ALREADY-DECIDED record of a deterministic analysis "
        "pipeline: a structured reasoning summary, an adversarial critic "
        "report, and a research supervisor verdict. Your role is strictly "
        "advisory: point out anything the deterministic rules may have "
        "missed — additional risks, questions, or context worth a human "
        "look. You cannot and must not attempt to overturn, soften, or "
        "re-grade anything. Never output a verdict, a confidence number, "
        "or an approval. Plain text, at most 200 words.\n\n"
        f"REASONING SUMMARY:\n{_clip(summary_audit)}\n\n"
        f"CRITIC REPORT:\n{_clip(critic_audit)}\n\n"
        f"SUPERVISOR VERDICT:\n{_clip(supervision_audit)}\n\n"
        "Advisory notes:")


def advisory_review(summary_audit: dict, critic_audit: dict,
                    supervision_audit: dict,
                    llm: Any | None = None) -> dict:
    """Optional second opinion on the deterministic supervision record.

    ``llm``: any object with ``.invoke(prompt) -> str`` (plain text), or
    None to disable. Never raises: any failure (missing LLM, LLM error,
    empty response) returns {"available": False, ...} and the caller's
    deterministic pipeline proceeds unchanged.
    """
    if llm is None:
        return {"available": False, "reason": "no_llm_configured", **NON_AUTHORITY}
    try:
        text = str(llm.invoke(_build_prompt(summary_audit, critic_audit,
                                            supervision_audit))).strip()
    except Exception as exc:                    # noqa: BLE001 — never blocks
        logger.warning("advisory reviewer failed (advisory only): %s", exc)
        return {"available": False, "reason": f"llm_error: {exc}",
                **NON_AUTHORITY}
    if not text:
        return {"available": False, "reason": "empty_response", **NON_AUTHORITY}
    return {"available": True, "advisory": text[:ADVISORY_MAX_CHARS],
            **NON_AUTHORITY}
