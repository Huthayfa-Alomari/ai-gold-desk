"""Code-only risk gate. This is the only module allowed to call mt5.order_send."""
from __future__ import annotations
import math
import time
from datetime import datetime, timezone
from market_data_engine import mt5

class RiskRejected(RuntimeError):
    pass

class RiskManager:
    def __init__(self, cfg, market_data):
        self.cfg, self.data = cfg, market_data

    def _account(self, require_demo=False):
        account = mt5.account_info()
        if account is None:
            raise RiskRejected("Broker account information is unavailable")
        # All order approvals are DEMO-only, regardless of a local config edit.
        if require_demo and account.trade_mode != getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0):
            raise RiskRejected("Execution is DEMO-only; live accounts are blocked in this build")
        return account

    def _daily_limits(self, account):
        now = datetime.now(timezone.utc)
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        deals = mt5.history_deals_get(start, now)
        if deals is None:
            raise RiskRejected("Daily deal history unavailable; fail-closed")
        pnl = sum(float(getattr(d, "profit", 0)) + float(getattr(d, "swap", 0))
                  + float(getattr(d, "commission", 0)) for d in deals)
        if pnl <= -(float(account.equity) * self.cfg.max_daily_loss_pct / 100):
            raise RiskRejected(f"Daily loss limit reached ({pnl:.2f})")
        positions = mt5.positions_get(symbol=self.cfg.symbol)
        if positions is None:
            raise RiskRejected("Open positions cannot be verified")
        if len(positions) >= self.cfg.max_open_positions:
            raise RiskRejected("Maximum open positions reached")
        if len(deals) >= self.cfg.max_trades_per_day * 2:
            raise RiskRejected("Daily trade activity limit reached")

    @staticmethod
    def _volume_digits(step):
        text = f"{step:.8f}".rstrip("0").rstrip(".")
        return len(text.split(".")[1]) if "." in text else 0

    def build_plan(self, verdict, atr, require_demo=False):
        side = verdict.get("direction")
        if side not in {"BUY", "SELL"}:
            raise RiskRejected("Committee did not issue a trade direction")
        if atr <= 0 or not math.isfinite(atr):
            raise RiskRejected("ATR unavailable")
        info = mt5.symbol_info(self.cfg.symbol)
        if info is None or info.point <= 0:
            raise RiskRejected("Broker symbol specification unavailable")
        tick = self.data.tick()
        spread = (tick.ask - tick.bid) / info.point
        if spread > self.cfg.max_spread_points:
            raise RiskRejected(f"Spread too high: {spread:.1f} points")
        buy = side == "BUY"
        entry = float(tick.ask if buy else tick.bid)
        sl, tp = float(verdict.get("stop_loss", 0)), float(verdict.get("take_profit", 0))
        risk = entry - sl if buy else sl - entry
        reward = tp - entry if buy else entry - tp
        if risk <= 0 or reward <= 0:
            raise RiskRejected("SL/TP are on the wrong side of live quote")
        if not self.cfg.min_sl_atr * atr <= risk <= self.cfg.max_sl_atr * atr:
            raise RiskRejected("Stop distance outside configured ATR limits")
        rr = reward / risk
        if rr < self.cfg.min_rr:
            raise RiskRejected(f"Risk/reward below {self.cfg.min_rr:.2f}")
        account = self._account(require_demo=require_demo)
        self._daily_limits(account)
        order_type = mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL
        one_lot_loss = mt5.order_calc_profit(order_type, self.cfg.symbol, 1.0, entry, sl)
        if one_lot_loss is None or float(one_lot_loss) >= 0:
            raise RiskRejected("Broker could not calculate stop-loss amount")
        budget = float(account.equity) * self.cfg.risk_pct / 100
        step = float(info.volume_step)
        if step <= 0:
            raise RiskRejected("Broker volume step invalid")
        raw_volume = budget / abs(float(one_lot_loss))
        volume = math.floor((min(raw_volume, self.cfg.max_lot, float(info.volume_max)) / step) + 1e-10) * step
        volume = round(volume, self._volume_digits(step))
        if volume < float(info.volume_min):
            raise RiskRejected("Risk-based volume below broker minimum")
        actual_loss = mt5.order_calc_profit(order_type, self.cfg.symbol, volume, entry, sl)
        if actual_loss is None or abs(float(actual_loss)) > budget * 1.005:
            raise RiskRejected("Volume exceeds cash risk budget")
        return {"symbol": self.cfg.symbol, "direction": side, "entry_reference": entry,
                "stop_loss": sl, "take_profit": tp, "volume": volume, "atr": float(atr),
                "spread_points": float(spread), "rr": float(rr),
                "equity_snapshot": float(account.equity), "created_at": time.time()}

    def revalidate(self, plan):
        if time.time() - float(plan["created_at"]) > self.cfg.approval_ttl_seconds:
            raise RiskRejected("Approval expired")
        refreshed = self.build_plan(
            {"direction": plan["direction"], "stop_loss": plan["stop_loss"], "take_profit": plan["take_profit"]},
            float(plan["atr"]), require_demo=True,
        )
        drift = abs(refreshed["entry_reference"] - float(plan["entry_reference"]))
        if drift > self.cfg.max_entry_drift_atr * float(plan["atr"]):
            raise RiskRejected("Price moved too far since approval request")
        return refreshed

class ExecutionGateway:
    def __init__(self, cfg, risk_manager, store, telegram):
        self.cfg, self.risk, self.store, self.telegram = cfg, risk_manager, store, telegram

    def _send_market_order(self, plan):
        tick = self.risk.data.tick()
        info = mt5.symbol_info(plan["symbol"])
        if info is None:
            raise RiskRejected("Symbol specification disappeared before order send")
        fill_flags = int(getattr(info, "filling_mode", 0))
        if fill_flags & int(getattr(mt5, "SYMBOL_FILLING_IOC", 2)):
            filling = mt5.ORDER_FILLING_IOC
        elif fill_flags & int(getattr(mt5, "SYMBOL_FILLING_FOK", 1)):
            filling = mt5.ORDER_FILLING_FOK
        else:
            filling = mt5.ORDER_FILLING_RETURN
        buy = plan["direction"] == "BUY"
        request = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": plan["symbol"],
            "volume": float(plan["volume"]),
            "type": mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL,
            "price": float(tick.ask if buy else tick.bid),
            "sl": float(plan["stop_loss"]), "tp": float(plan["take_profit"]),
            "deviation": int(self.cfg.deviation_points), "magic": int(self.cfg.magic_number),
            "comment": "AI_GOLD_DESK", "type_time": mt5.ORDER_TIME_GTC, "type_filling": filling,
        }
        result = mt5.order_send(request)
        if result is None:
            raise RiskRejected(f"Broker returned no order result: {mt5.last_error()}")
        accepted = {getattr(mt5, "TRADE_RETCODE_DONE", 10009), getattr(mt5, "TRADE_RETCODE_PLACED", 10008)}
        if result.retcode not in accepted:
            raise RiskRejected(f"Broker rejected order: retcode={result.retcode}, comment={result.comment}")
        return f"Order accepted: ticket={getattr(result, 'order', 0)} retcode={result.retcode}"

    def execute(self, original_plan, *, approved, autonomous=False):
        if self.cfg.mode == "signal_only":
            raise RiskRejected("Signal Only mode never places orders")
        if self.cfg.dry_run:
            refreshed = self.risk.revalidate(original_plan)
            result = f"DRY RUN only — no order sent. {refreshed['direction']} {refreshed['volume']} lot"
            self.store.append_event("dry_run", {"plan": refreshed, "approved": approved})
            return result
        if self.cfg.kill_switch:
            raise RiskRejected("Kill switch is ON")
        if autonomous:
            if self.cfg.mode != "autonomous" or not self.cfg.autonomous_enabled:
                raise RiskRejected("Autonomous execution not explicitly enabled")
            if not self.cfg.demo_only:
                raise RiskRejected("Autonomous mode requires demo_only=true")
        elif self.cfg.mode != "semi_auto" or not approved:
            raise RiskRejected("Semi-Auto requires Telegram approval")
        refreshed = self.risk.revalidate(original_plan)
        result = self._send_market_order(refreshed)
        self.store.append_event("order_sent", {"plan": refreshed, "result": result, "autonomous": autonomous})
        return result
