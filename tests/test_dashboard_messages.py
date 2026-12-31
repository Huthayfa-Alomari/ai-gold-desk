"""Dashboard rendering and Telegram message template tests."""
from datetime import datetime, timezone

from dashboard import SECTION_TITLES, render_html, write_dashboard
from messages import (
    daily_summary,
    expiry_notice,
    health_alert,
    risk_veto_notice,
    session_report,
    truncate_for_telegram,
)

UTC = timezone.utc


def sample_state():
    return {
        "generated_at": "2026-06-10T12:00:00+00:00",
        "market": {"symbol": "XAUUSD", "price": 2345.6, "spread_points": 32,
                   "last_closed_bar": "2026-06-10 11:00", "atr_h1": 12.4},
        "regime": {"label": "strong_up_trend", "confidence": 88,
                   "drift_summary": "trend_strengthening",
                   "mtf_alignment": "ALIGNED_BUY", "confluence_score": 100,
                   "inform_only": True},
        "structure": {"trend": "bullish", "premium_discount": "discount",
                       "liquidity": {"pdh": 2360.0, "pdl": 2330.5,
                                      "asia_high": 2348.2, "asia_low": 2341.0}},
        "fib_zones": [{"side": "BUY", "entry": 2340.2, "description": "0.63 golden pocket"}],
        "fvg_zones": [{"kind": "bullish", "low": 2344.0, "high": 2346.0,
                        "midpoint": 2345.0, "filled": False}],
        "news_blocked": False,
        "news_status": "التقويم سليم",
        "agents": [{"agent": "smc_ict", "direction": "BUY", "confidence": 72},
                   {"agent": "quant", "direction": "NONE", "confidence": 40}],
        "decision": {"decision": "WAIT", "confidence": 45, "red_team_blocked": False,
                      "risk_approved": None, "rationale": "Awaiting confirmation."},
        "risk": {"mode": "signal_only", "dry_run": True, "kill_switch": True,
                 "pending_approvals": 0, "max_daily_loss_pct": 2.0,
                 "max_drawdown_pct": 5.0},
        "performance": {"trades": 120, "win_rate": 58.3, "expectancy_r": 0.31,
                        "profit_factor": 1.6, "max_dd_r": 4.2, "sufficient": True},
        "backtest_summary": "silver_bullet: 1.7R mean, 41 trades (OOS)",
        "health": {"mt5": "connected", "telegram": "configured", "llm": "ollama",
                    "last_error": "none"},
        "audit_tail": [{"created_at": "2026-06-10 11:59", "event": "committee_meeting"}],
    }


def test_dashboard_renders_every_required_section():
    html = render_html(sample_state())
    for title in SECTION_TITLES.values():
        assert title in html
    assert "2,345.60" in html        # price formatted with thousands separator
    assert "signal_only" in html      # operating mode
    assert "1.6" in html              # profit factor
    assert "لا يُنفِّذ أوامر" in html  # read-only notice


def test_dashboard_escapes_html_and_handles_empty_state():
    hostile = {"news_status": "<script>alert(1)</script>",
               "decision": {"rationale": "<img src=x onerror=alert(2)>"}}
    html = render_html(hostile)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    empty = render_html({})
    assert "—" in empty
    for title in SECTION_TITLES.values():
        assert title in empty


def test_dashboard_never_mentions_secrets():
    html = render_html({**sample_state(),
                        "health": {"llm": "ollama", "api_key": "sk-SECRET"}}
                       | {"market": {}})
    assert "sk-SECRET" not in html


def test_write_dashboard_creates_file(tmp_path):
    path = write_dashboard(tmp_path / "dashboard.html", sample_state())
    assert path.exists()
    content = path.read_text(encoding="utf-8")
    assert content.startswith("<!DOCTYPE html>")
    assert "السوق الحالي" in content


def test_expiry_notice_only_for_positive_counts():
    assert expiry_notice(0) == ""
    assert expiry_notice(1).count("1") == 1
    assert "لن يُنفَّذ" in expiry_notice(3)


def test_health_alert_requires_failures():
    assert health_alert(0, "x") == ""
    text = health_alert(3, "DataError: stale feed")
    assert "3" in text and "DataError" in text


def test_daily_summary_lists_core_counters():
    summary = daily_summary({"meetings": 5, "no_trade_events": 3, "risk_vetoes": 1,
                            "expired_approvals": 2, "orders_sent": 0})
    assert "5" in summary and "3" in summary and "1" in summary and "2" in summary
    assert "0" in summary
    with_errors = daily_summary({"errors": 4})
    assert "4" in with_errors


def test_risk_veto_and_session_report():
    veto = risk_veto_notice("Spread too high: 80.1 points")
    assert "Spread too high" in veto
    report = session_report(datetime(2026, 6, 10, 12, 0, tzinfo=UTC),
                             "signal_only", 32.5)
    assert "signal_only" in report and "32.5" in report


def test_truncate_for_telegram_bounds_length():
    long_text = "x" * 5000
    short = truncate_for_telegram(long_text)
    assert len(short) <= 3900
    assert truncate_for_telegram("short") == "short"


def test_dashboard_renders_regime_context_section():
    """Phase 3: the regime section shows label, drift and MTF alignment."""
    html = render_html(sample_state())
    assert "strong_up_trend" in html
    assert "88%" in html
    assert "trend_strengthening" in html
    assert "ALIGNED_BUY" in html
    assert "100%" in html
    # The section title states its non-voting role explicitly.
    assert SECTION_TITLES["regime"] in html
