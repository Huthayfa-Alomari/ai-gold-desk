"""Silver Bullet MGD — research strategy package (§12).

A signal-only Python port of the supplied MQL5 EA's analytical layer:
multi-source liquidity sweeps, displacement FVGs (1m/5m/15m), BOS/CHoCH
with pivot watermarks, IFVG reclaims, two independent setup models
(reversal / continuation) and the nine-state research lifecycle.

It produces structured evidence for the committee and research pipelines.
It has NO order-execution capability of any kind.
"""
from .engine import SilverBulletMgdEngine, WARMUP_M1_BARS
from .models import (LifecycleState, MgdConfig, MgdSignal, PlanDraft,
                     SetupKind, SweepState)

__all__ = ["SilverBulletMgdEngine", "WARMUP_M1_BARS", "MgdConfig", "MgdSignal",
           "PlanDraft", "SetupKind", "LifecycleState", "SweepState"]
