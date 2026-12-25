from types import SimpleNamespace

import pytest

import execution
from execution import RiskManager, RiskRejected


class FakeMT5:
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_INOUT = 2

    def __init__(self, deals=None, positions=None):
        self.deals = [] if deals is None else deals
        self.positions = [] if positions is None else positions

    def history_deals_get(self, start, end):
        return self.deals

    def positions_get(self, symbol):
        return self.positions


def deal(position_id, *, magic=20251218, symbol="XAUUSD", entry=0,
         profit=0.0, swap=0.0, commission=0.0):
    return SimpleNamespace(
        position_id=position_id,
        magic=magic,
        symbol=symbol,
        entry=entry,
        profit=profit,
        swap=swap,
        commission=commission,
    )


def position(*, magic=20251218, profit=0.0, swap=0.0):
    return SimpleNamespace(magic=magic, profit=profit, swap=swap)


def account(equity=10_000.0):
    return SimpleNamespace(equity=equity, login=10001, server="Demo-Server",
                           currency="USD", trade_mode=0)


def manager():
    cfg = SimpleNamespace(
        symbol="XAUUSD",
        magic_number=20251218,
        server_utc_offset_hours=2,
        max_daily_loss_pct=2.0,
        max_drawdown_pct=5.0,
        max_open_positions=1,
        max_trades_per_day=5,
    )
    return RiskManager(cfg, market_data=None)


def test_partial_exit_deals_count_as_one_trade_and_manual_deals_are_ignored(monkeypatch):
    fake = FakeMT5(
        deals=[
            deal(100, entry=FakeMT5.DEAL_ENTRY_IN),
            deal(100, entry=FakeMT5.DEAL_ENTRY_OUT, commission=-1.0),
            deal(200, magic=999, entry=FakeMT5.DEAL_ENTRY_IN, profit=-500),
        ],
        positions=[],
    )
    monkeypatch.setattr(execution, "mt5", fake)

    manager()._daily_limits(account())


def test_daily_trade_limit_counts_unique_ea_positions_not_deal_rows(monkeypatch):
    fake = FakeMT5(
        deals=[
            deal(100, entry=FakeMT5.DEAL_ENTRY_IN),
            deal(100, entry=FakeMT5.DEAL_ENTRY_OUT),
            deal(101, entry=FakeMT5.DEAL_ENTRY_IN),
        ],
        positions=[],
    )
    monkeypatch.setattr(execution, "mt5", fake)
    risk = manager()
    risk.cfg.max_trades_per_day = 2

    with pytest.raises(RiskRejected, match="Daily trade limit"):
        risk._daily_limits(account())


def test_daily_loss_includes_realized_and_open_floating_pnl(monkeypatch):
    fake = FakeMT5(
        deals=[deal(100, entry=FakeMT5.DEAL_ENTRY_IN, profit=-80, commission=-2)],
        positions=[position(profit=-130)],
    )
    monkeypatch.setattr(execution, "mt5", fake)

    with pytest.raises(RiskRejected, match="Daily loss limit"):
        manager()._daily_limits(account())


def test_max_open_positions_counts_only_this_ea(monkeypatch):
    fake = FakeMT5(
        deals=[],
        positions=[
            position(magic=999),
            position(magic=20251218),
        ],
    )
    monkeypatch.setattr(execution, "mt5", fake)

    with pytest.raises(RiskRejected, match="Maximum open positions"):
        manager()._daily_limits(account())


def test_missing_deal_metadata_fails_closed(monkeypatch):
    fake = FakeMT5(deals=[SimpleNamespace(profit=0)], positions=[])
    monkeypatch.setattr(execution, "mt5", fake)

    with pytest.raises(RiskRejected, match="Deal metadata"):
        manager()._daily_limits(account())



def test_non_finite_daily_pnl_fails_closed(monkeypatch):
    fake = FakeMT5(
        deals=[deal(100, entry=FakeMT5.DEAL_ENTRY_IN, profit=float("nan"))],
        positions=[],
    )
    monkeypatch.setattr(execution, "mt5", fake)

    with pytest.raises(RiskRejected, match="invalid"):
        manager()._daily_limits(account())
