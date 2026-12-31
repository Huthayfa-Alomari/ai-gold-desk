"""Operator-facing message templates for Telegram.

Pure formatting functions: no network, no side effects, deterministic output —
so every message shape is unit-testable without a bot token.
"""
from __future__ import annotations

from datetime import datetime, timezone


def expiry_notice(count: int) -> str:
    if count <= 0:
        return ""
    plural = "طلب" if count == 1 else "طلبات"
    return f"انتهت صلاحية {count} {plural} موافقة دون قرار. لن يُنفَّذ أي أمر."


def health_alert(consecutive_failures: int, last_error: str) -> str:
    if consecutive_failures <= 0:
        return ""
    return (f"تنبيه صحة النظام: {consecutive_failures} إخفاقات متتالية "
            f"في اجتماعات اللجنة. آخر خطأ: {last_error[:200]}")


def daily_summary(stats: dict) -> str:
    """End-of-day digest: decisions, blocks, approvals and data health."""
    decisions = stats.get("meetings", 0)
    trades = stats.get("no_trade_events", 0)
    blocks = stats.get("risk_vetoes", 0)
    expired = stats.get("expired_approvals", 0)
    sent = stats.get("orders_sent", 0)
    lines = [
        f"الملخص اليومي — {datetime.now(timezone.utc):%Y-%m-%d} UTC",
        f"اجتماعات: {decisions} | إشارات NO TRADE: {trades}",
        f"استُنكارات مخاطر: {blocks} | موافقات منتهية: {expired}",
        f"أوامر مُرسلة: {sent} (المتوقع: 0 في الوضع الآمن)",
    ]
    errors = stats.get("errors", 0)
    if errors:
        lines.append(f"أخطاء وقت التشغيل: {errors}")
    outcomes = stats.get("outcomes") or {}
    if outcomes.get("total"):
        # Hypothetical research outcomes only — never executed trades.
        lines.append(
            f"نتائج بحثية افتراضية: TP1 {outcomes.get('TP1', 0)} | "
            f"SL {outcomes.get('SL', 0)} | مفتوحة {outcomes.get('OPEN', 0)}"
        )
    return "\n".join(lines)


def risk_veto_notice(reason: str) -> str:
    return f"استُنكار مدير المخاطر: {reason[:300]}"


def session_report(now_utc: datetime, mode: str, spread_points: float) -> str:
    return (f"وضع النظام: {mode} | {now_utc:%Y-%m-%d %H:%M} UTC\n"
            f"السبريد الحالي: {spread_points:.1f} نقطة")


def truncate_for_telegram(text: str, limit: int = 3900) -> str:
    if len(text) <= limit:
        return text
    return text[:limit - 20] + "\n…(اقتطاع)"
