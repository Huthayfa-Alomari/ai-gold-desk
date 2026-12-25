"""Versioned, typed contracts shared by the AI Gold Desk pipeline.

These models are additive: existing flat-module payloads remain supported until
individual components are migrated to these contracts.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import datetime, timezone
from enum import Enum
from math import isclose, isfinite
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


CONTRACT_VERSION = "1.0"


class ContractModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        use_enum_values=True,
        str_strip_whitespace=True,
    )

    schema_version: str = CONTRACT_VERSION


class AccountIdentity(ContractModel):
    """Stable identity of the connected MT5 account for account-scoped risk state.

    Identity components (no secrets): broker server, login, currency and trade
    mode. The equity baseline and equity peak are ACCOUNT-WIDE risk state, so
    symbol/magic are not part of the persistence key; they remain available for
    future strategy-scoped state. Legacy rows without identifiable ownership
    are never mapped onto an identity (fail-closed migration).
    """

    login: int = Field(gt=0)
    broker_server: str = Field(min_length=1, max_length=128)
    currency: str = Field(min_length=1, max_length=16)
    trade_mode: int = Field(ge=0, le=2)
    symbol: str = "XAUUSD"
    magic_number: int = Field(default=0, ge=0)

    @field_validator("broker_server", "currency")
    @classmethod
    def no_placeholder_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"unknown", "none", "n/a", "null", "-"}:
            raise ValueError("account identity field is a placeholder, not a real value")
        return cleaned

    @classmethod
    def from_account_info(cls, account: Any) -> "AccountIdentity":
        """Build and validate identity from an MT5 account_info-like object.

        Every required field must exist and be valid; missing or ambiguous
        metadata raises (callers fail closed).
        """
        missing = [name for name in ("login", "server", "currency", "trade_mode")
                   if getattr(account, name, None) is None]
        if missing:
            raise ValueError(f"account is missing identity fields: {missing}")
        return cls(
            login=int(account.login),
            broker_server=str(account.server),
            currency=str(account.currency),
            trade_mode=int(account.trade_mode),
        )

    #: Domain-separation tag baked into every account key digest. Bumping the
    #: version deliberately re-hashes every account identity: no legacy state
    #: may silently carry over to the new keys (fail-closed migration).
    ACCOUNT_KEY_DOMAIN: ClassVar[str] = "ai-gold-desk/account-identity/v2"

    @property
    def account_key(self) -> str:
        """Collision-resistant deterministic key for account-scoped risk state.

        The key is ``acct_v2_`` plus the SHA-256 hex digest of a canonical JSON
        payload containing exactly the four identity fields (broker_server,
        login, currency, trade_mode) -- no secrets, no sanitization, no
        truncation. Normalization is deliberately minimal (Unicode NFC plus
        whitespace trimming) so that canonically equivalent server names hash
        identically while genuinely distinct values -- ``Broker A`` vs
        ``Broker_A``, server names sharing a long prefix, different Unicode
        names -- never collide. Case and internal spacing are preserved.

        The digest is produced by hashlib alone (never the process-randomized
        ``hash()``), so the key is stable across restarts, Python processes
        and PYTHONHASHSEED values. Invalid or empty fields fail closed here
        as well as at model validation time.
        """
        fields = {
            "broker_server": unicodedata.normalize("NFC", self.broker_server).strip(),
            "login": int(self.login),
            "currency": unicodedata.normalize("NFC", self.currency).strip(),
            "trade_mode": int(self.trade_mode),
        }
        missing = [name for name, value in fields.items()
                   if isinstance(value, str) and not value]
        if missing:
            raise ValueError(f"account identity fields are missing: {missing}")
        canonical = json.dumps(
            fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        )
        digest = hashlib.sha256(
            f"{self.ACCOUNT_KEY_DOMAIN}\n{canonical}".encode("utf-8")
        ).hexdigest()
        return f"acct_v2_{digest}"


class TradeDirection(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NONE = "NONE"


class FinalDecisionType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    WAIT = "WAIT"
    REJECT = "REJECT"


class PriceZone(ContractModel):
    low: float = Field(gt=0)
    high: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered_bounds(self):
        if self.low > self.high:
            raise ValueError("PriceZone.low must be <= PriceZone.high")
        return self


class MarketSnapshot(ContractModel):
    symbol: str = "XAUUSD"
    as_of: datetime
    timeframes: dict[str, dict[str, Any]]
    macro: dict[str, Any] = Field(default_factory=dict)
    source: str = "MT5"

    @field_validator("as_of")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("MarketSnapshot.as_of must be timezone-aware")
        return value.astimezone(timezone.utc)


class AgentReportContract(ContractModel):
    """Structured specialist result; optional plan fields preserve analysis-only agents."""

    agent: str
    direction: TradeDirection
    confidence: int = Field(ge=0, le=100)
    thesis: str
    evidence: list[str] = Field(default_factory=list, max_length=8)
    contradicting_evidence: list[str] = Field(default_factory=list, max_length=8)
    invalidation: str = ""
    risks: list[str] = Field(default_factory=list, max_length=6)
    entry_zone: PriceZone | None = None
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: list[float] = Field(default_factory=list, max_length=5)
    time_horizon: str | None = None
    data_as_of: datetime | None = None
    abstention_reason: str | None = None

    @field_validator("data_as_of")
    @classmethod
    def validate_data_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("AgentReportContract.data_as_of must be timezone-aware")
        return value.astimezone(timezone.utc) if value is not None else None


class TradeProposal(ContractModel):
    proposal_id: str = Field(min_length=8, max_length=64)
    symbol: str = "XAUUSD"
    strategy: str = Field(min_length=1, max_length=80)
    direction: Literal["BUY", "SELL"]
    created_at: datetime
    expires_at: datetime
    entry: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    take_profit: list[float] = Field(min_length=1, max_length=5)
    volume: float | None = Field(default=None, gt=0)
    risk_pct: float | None = Field(default=None, gt=0, le=2)
    source_bar_time: int | None = Field(default=None, gt=0)
    evidence_refs: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("created_at", "expires_at")
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("TradeProposal timestamps must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_geometry(self):
        if self.expires_at <= self.created_at:
            raise ValueError("TradeProposal.expires_at must be after created_at")
        if self.direction == "BUY":
            if not self.stop_loss < self.entry:
                raise ValueError("BUY stop_loss must be below entry")
            if any(target <= self.entry for target in self.take_profit):
                raise ValueError("BUY take_profit levels must be above entry")
        else:
            if not self.stop_loss > self.entry:
                raise ValueError("SELL stop_loss must be above entry")
            if any(target >= self.entry for target in self.take_profit):
                raise ValueError("SELL take_profit levels must be below entry")
        return self


def validate_proposal_plan_binding(
    proposal: TradeProposal,
    plan: dict[str, Any],
    *,
    max_entry_drift_atr: float,
) -> None:
    """Reject execution plans that materially differ from the approved committee proposal."""
    if datetime.now(timezone.utc) >= proposal.expires_at:
        raise ValueError("Trade proposal expired before plan approval")
    if plan.get("symbol") != proposal.symbol:
        raise ValueError("Execution symbol differs from approved proposal")
    if plan.get("direction") != proposal.direction:
        raise ValueError("Execution direction differs from approved proposal")

    for plan_key, proposal_value in (
        ("stop_loss", proposal.stop_loss),
        ("take_profit", proposal.take_profit[0]),
    ):
        try:
            plan_value = float(plan[plan_key])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Execution plan is missing valid {plan_key}") from None
        if not isfinite(plan_value) or not isclose(plan_value, proposal_value, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"Execution {plan_key} differs from approved proposal")

    try:
        entry = float(plan["entry_reference"])
        atr = float(plan["atr"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Execution plan is missing valid entry or ATR") from None
    if not isfinite(entry) or not isfinite(atr) or atr <= 0:
        raise ValueError("Execution entry or ATR is invalid")
    if abs(entry - proposal.entry) > max_entry_drift_atr * atr:
        raise ValueError("Live entry is too far from approved proposal entry")


class RiskDecision(ContractModel):
    approved: bool
    reasons: list[str] = Field(default_factory=list, max_length=20)
    risk_cash: float | None = Field(default=None, ge=0)
    risk_pct: float | None = Field(default=None, ge=0)
    approved_volume: float | None = Field(default=None, gt=0)
    checked_at: datetime

    @field_validator("checked_at")
    @classmethod
    def normalize_checked_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("RiskDecision.checked_at must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def rejected_must_explain(self):
        if not self.approved and not self.reasons:
            raise ValueError("A rejected risk decision must include at least one reason")
        return self


class SimulationResult(ContractModel):
    status: Literal["SUFFICIENT_DATA", "INSUFFICIENT_DATA"]
    sample_size: int = Field(ge=0)
    simulation_paths: int = Field(default=0, ge=0)
    probability_tp1_before_sl: float | None = Field(default=None, ge=0, le=1)
    probability_tp2_before_sl: float | None = Field(default=None, ge=0, le=1)
    probability_tp3_before_sl: float | None = Field(default=None, ge=0, le=1)
    expectancy_r: float | None = None
    confidence_interval: tuple[float, float] | None = None
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("expectancy_r")
    @classmethod
    def finite_expectancy(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("expectancy_r must be finite")
        return value

    @model_validator(mode="after")
    def enforce_sample_sufficiency(self):
        if self.status == "INSUFFICIENT_DATA":
            probabilities = (
                self.probability_tp1_before_sl,
                self.probability_tp2_before_sl,
                self.probability_tp3_before_sl,
            )
            if any(value is not None for value in probabilities):
                raise ValueError("Insufficient data must not report TP probabilities")
        elif self.sample_size < 1:
            raise ValueError("Sufficient data requires at least one observation")
        if self.confidence_interval is not None:
            low, high = self.confidence_interval
            if low > high:
                raise ValueError("confidence_interval lower bound must not exceed upper bound")
        return self


class FinalDecision(ContractModel):
    decision: FinalDecisionType
    confidence: int = Field(ge=0, le=100)
    rationale: str
    proposal: TradeProposal | None = None
    red_team_blocked: bool = False
    risk_approved: bool | None = None
    dissent: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def enforce_vetoes(self):
        if self.red_team_blocked and self.decision in {"BUY", "SELL"}:
            raise ValueError("A Red Team block cannot produce an executable decision")
        if self.risk_approved is False and self.decision in {"BUY", "SELL"}:
            raise ValueError("A rejected risk decision cannot produce an executable decision")
        if self.decision in {"BUY", "SELL"} and self.proposal is None:
            raise ValueError("BUY/SELL decisions require a validated TradeProposal")
        return self
