from datetime import date as _date
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbol: str = "XAUUSD"
    server_utc_offset_hours: float = Field(default=2, ge=-12, le=14)
    # Broker calendar assumptions for D1/W1 continuity validation.
    # server_observes_dst: true when the broker server clock shifts with DST
    # (EET-style brokers); D1/W1 spacings then tolerate the +/-3600s shift.
    server_observes_dst: bool = False
    # How MT5 tick/candle timestamps are interpreted (Phase 1 broker-time
    # normalization). "auto" detects the convention from the live tick and
    # fails closed when ambiguous; the explicit values force one
    # interpretation (still freshness-validated).
    timestamp_mode: Literal["auto", "utc_epoch", "server_wall_clock"] = "auto"
    # Broker-closed server dates (YYYY-MM-DD) that are NOT weekends, e.g.
    # Christmas/New Year closures. Unknown gaps fail closed (DataError).
    calendar_holidays: list[str] = Field(default_factory=list)
    # Economic calendar source. MT5 requires an already-connected terminal.
    calendar_provider: Literal["manual", "json", "mt5"] = "manual"
    calendar_json_path: str = "calendar.json"
    max_tick_age_seconds: int = Field(default=60, gt=0)
    min_bars: int = Field(default=220, ge=200)
    risk_pct: float = Field(default=0.5, gt=0, le=2)
    max_lot: float = Field(default=0.5, gt=0)
    max_spread_points: int = Field(default=50, gt=0)
    blackout_minutes: int = Field(default=45, ge=0)
    max_attempts_per_bar: int = Field(default=3, ge=1)
    # Committee execution (§4): parallel analyst fan-out and call budget.
    committee_max_workers: int = Field(default=8, ge=1, le=16)
    committee_call_timeout_seconds: float = Field(default=120, gt=0, le=1800)
    committee_retries: int = Field(default=1, ge=0, le=3)
    # Committee architecture (§4B): A = eight original specialists,
    # B = four consolidated, C = hybrid (core + conditional). The
    # comparison experiments select this per run; production default A.
    committee_architecture: Literal["A", "B", "C"] = "A"
    mode: Literal["signal_only", "semi_auto", "autonomous"] = "signal_only"
    dry_run: bool = True
    kill_switch: bool = True
    autonomous_enabled: bool = False
    demo_only: bool = True
    max_daily_loss_pct: float = Field(default=2.0, gt=0, le=10)
    max_drawdown_pct: float = Field(default=5.0, gt=0, le=50)
    max_open_positions: int = Field(default=1, ge=1)
    max_trades_per_day: int = Field(default=5, ge=1)
    approval_ttl_seconds: int = Field(default=90, ge=15, le=900)
    max_entry_drift_atr: float = Field(default=0.25, gt=0, le=1)
    min_rr: float = Field(default=1.5, ge=1)
    min_sl_atr: float = Field(default=0.8, gt=0)
    max_sl_atr: float = Field(default=3.0, gt=0)
    magic_number: int = Field(default=20251218, ge=1)
    deviation_points: int = Field(default=20, ge=0)

    @field_validator("calendar_holidays")
    @classmethod
    def validate_holiday_dates(cls, values: list[str]) -> list[str]:
        for entry in values:
            try:
                _date.fromisoformat(str(entry))
            except ValueError:
                raise ValueError(
                    f"calendar_holidays entries must be ISO dates (YYYY-MM-DD): {entry!r}"
                ) from None
        return values

def load(path: Path = Path(__file__).with_name("settings.yaml")) -> Settings:
    return Settings(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))
