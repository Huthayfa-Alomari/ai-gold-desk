from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field

class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbol: str = "XAUUSD"
    server_utc_offset_hours: float = Field(ge=-12, le=14)
    max_tick_age_seconds: int = Field(gt=0)
    min_bars: int = Field(ge=220)
    risk_pct: float = Field(gt=0, le=2)
    max_lot: float = Field(gt=0)
    max_spread_points: int = Field(gt=0)
    blackout_minutes: int = Field(ge=0)
    max_attempts_per_bar: int = Field(ge=1)

def load(path: Path = Path(__file__).with_name("settings.yaml")) -> Settings:
    return Settings(**yaml.safe_load(path.read_text(encoding="utf-8")))
