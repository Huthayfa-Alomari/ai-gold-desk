"""Plugin strategy framework for AI Gold Desk.

Strategies are pure, deterministic functions over closed-candle frames that
produce typed, fully-specified trade plans (three take-profits, partial exit
ratios, break-even rule, session binding and evidence references). They never
place orders: the Risk Manager and ExecutionGateway remain the only execution
path. Signals feed the committee as research evidence and the backtester.
"""
from strategies.base import (
    FibRetracementConfig,
    SilverBulletConfig,
    StrategyContext,
    StrategySignal,
)
from strategies.silver_bullet import SilverBulletStrategy
from strategies.fib_retracement import FibRetracementStrategy


def build_default_strategies() -> dict:
    return {
        "silver_bullet": SilverBulletStrategy(SilverBulletConfig()),
        "fib_retracement": FibRetracementStrategy(FibRetracementConfig()),
    }


__all__ = [
    "SilverBulletStrategy", "FibRetracementStrategy",
    "SilverBulletConfig", "FibRetracementConfig",
    "StrategyContext", "StrategySignal", "build_default_strategies",
]
