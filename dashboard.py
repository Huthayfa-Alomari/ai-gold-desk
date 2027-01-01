"""Read-only HTML status dashboard for AI Gold Desk.

Renders the system's state (price, market structure, liquidity, fib zones,
FVGs, news risk, agent decisions, committee verdict, risk state, performance,
mode and health) as a static HTML file. It never triggers execution, exposes no
credentials, and is regenerated on each meeting cycle. Open dashboard.html in
any browser; no server is run by this module.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path

SECTION_TITLES = {
    "market": "السوق الحالي",
    "regime": "نظام السوق (سياق فقط — لا تصويت)",
    "structure": "بنية السوق وسيولة",
    "fib": "مناطق فيبوناتشي",
    "fvg": "فجوات القيمة العادلة",
    "news": "مخاطر الأخبار",
    "agents": "قرارات الوكلاء",
    "decision": "قرار اللجنة",
    "risk": "حالة الموافقة والمخاطر",
    "performance": "الأداء التاريخي",
    "agent_performance": "أداء الوكلاء الأفراد",
    "backtest": "نتائج الباك-تست",
    "health": "صحة النظام",
    "audit": "سجل التدقيق",
}

_STYLE = """
body { background:#0f1419; color:#e6edf3; font-family:'Segoe UI',Tahoma,sans-serif; margin:0; padding:20px; }
h1 { color:#d4a017; font-size:1.4rem; margin-bottom:4px; }
.sub { color:#8b98a5; font-size:0.85rem; margin-bottom:18px; }
section { background:#1b232e; border:1px solid #2d3640; border-radius:10px; padding:14px 16px; margin-bottom:14px; }
h2 { font-size:1.05rem; color:#d4a017; margin:0 0 10px 0; }
table { width:100%; border-collapse:collapse; font-size:0.85rem; }
th, td { padding:6px 8px; border-bottom:1px solid #2d3640; text-align:right; }
th { color:#8b98a5; font-weight:600; }
.kv-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:8px; }
.kv { display:flex; justify-content:space-between; gap:10px; padding:6px 8px; background:#131a22; border-radius:6px; font-size:0.85rem; }
.kv span { color:#8b98a5; }
.muted { color:#8b98a5; font-size:0.85rem; }
.good { color:#3fb950; } .bad { color:#f85149; }
"""


def _section(title: str, body_html: str) -> str:
    return f"<section><h2>{escape(title)}</h2>{body_html}</section>"


def _table(rows: list[list[str]]) -> str:
    if not rows:
        return "<p class='muted'>لا توجد بيانات.</p>"
    head, *body = rows
    cells = "".join(f"<th>{escape(str(c))}</th>" for c in head)
    body_rows = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>"
        for row in body)
    return f"<table><thead><tr>{cells}</tr></thead><tbody>{body_rows}</tbody></table>"


def _kv(pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return "<p class='muted'>لا توجد بيانات.</p>"
    items = "".join(
        f"<div class='kv'><span>{escape(str(k))}</span><b>{escape(str(v))}</b></div>"
        for k, v in pairs)
    return f"<div class='kv-grid'>{items}</div>"


def _price(level) -> str:
    if isinstance(level, (int, float)):
        return f"{level:,.2f}"
    return "—"


def _fmt(value, fallback="—") -> str:
    return fallback if value is None else str(value)


def _pct(value) -> str:
    return f"{value}%" if isinstance(value, (int, float)) else "—"


def render_html(state: dict) -> str:
    """state is a plain dict assembled by the orchestrator; every field optional."""
    generated = escape(state.get("generated_at",
                                  datetime.now(timezone.utc).isoformat(timespec="seconds")))
    parts = [
        "<!DOCTYPE html>",
        '<html lang="ar" dir="rtl">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>AI Gold Desk — لوحة الحالة</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        "<h1>AI Gold Desk — لوحة الحالة</h1>",
        f'<div class="sub">مولَّد تلقائياً {generated} · للقراءة فقط · لا يُنفِّذ أوامر</div>',
    ]

    market = state.get("market") or {}
    parts.append(_section(SECTION_TITLES["market"], _kv([
        ("الرمز", _fmt(market.get("symbol"), "XAUUSD")),
        ("آخر سعر", _price(market.get("price"))),
        ("السبريد (نقطة)", _fmt(market.get("spread_points"))),
        ("آخر شمعة مغلقة", _fmt(market.get("last_closed_bar"))),
        ("ATR H1", _price(market.get("atr_h1"))),
    ])))

    regime = state.get("regime") or {}
    parts.append(_section(SECTION_TITLES["regime"], _kv([
        ("نظام السوق (H1)", _fmt(regime.get("label"))),
        ("الثقة", _pct(regime.get("confidence"))),
        ("مسار الملامح", _fmt(regime.get("drift_summary"))),
        ("توافق الأطر الزمنية", _fmt(regime.get("mtf_alignment"))),
        ("درجة التوافق", _pct(regime.get("confluence_score"))),
    ])))

    structure = state.get("structure") or {}
    liquidity = structure.get("liquidity") or {}
    asia = f"{_price(liquidity.get('asia_high'))} / {_price(liquidity.get('asia_low'))}"
    parts.append(_section(SECTION_TITLES["structure"], _table([
        ["المستوى", "القيمة"],
        ["الاتجاه الهيكلي", _fmt(structure.get("trend"))],
        ["أعلى قمة سابقة (PDH)", _price(liquidity.get("pdh"))],
        ["أدنى قاع سابق (PDL)", _price(liquidity.get("pdl"))],
        ["نطاق آسيا (عالي/منخفض)", asia],
        ["منطقة السعر", _fmt(structure.get("premium_discount"))],
    ])))

    fib_rows = [["الجانب", "المستوى", "الوصف"]]
    fib_zones = state.get("fib_zones") or []
    if fib_zones:
        for row in fib_zones:
            fib_rows.append(["شراء" if row.get("side") == "BUY" else "بيع",
                             _price(row.get("entry")), _fmt(row.get("description"))])
    else:
        fib_rows.append(["—", "—", "لا توجد مناطق مؤكدة"])
    parts.append(_section(SECTION_TITLES["fib"], _table(fib_rows)))

    fvg_rows = [["النوع", "المدى", "المنتصف", "الحالة"]]
    fvgs = state.get("fvg_zones") or []
    if fvgs:
        for row in fvgs:
            fvg_rows.append([
                _fmt(row.get("kind")),
                f"{_price(row.get('low'))} – {_price(row.get('high'))}",
                _price(row.get("midpoint")),
                "ممتلئة" if row.get("filled") else "سارية",
            ])
    else:
        fvg_rows.append(["—", "—", "—", "لا توجد فجوات"])
    parts.append(_section(SECTION_TITLES["fvg"], _table(fvg_rows)))

    news_blocked = bool(state.get("news_blocked"))
    news_status = str(state.get("news_status", "التقويم سليم"))
    news_class = "bad" if news_blocked else "good"
    parts.append(_section(
        SECTION_TITLES["news"],
        f"<p class='{news_class}'>{escape(news_status)}</p>"))

    agent_rows = [["الوكيل", "الاتجاه", "الثقة"]]
    agents = state.get("agents") or []
    if agents:
        for row in agents:
            agent_rows.append([_fmt(row.get("agent")), _fmt(row.get("direction")),
                               f"{row.get('confidence', 0)}%"])
    else:
        agent_rows.append(["—", "—", "—"])
    parts.append(_section(SECTION_TITLES["agents"], _table(agent_rows)))

    decision = state.get("decision") or {}
    parts.append(_section(SECTION_TITLES["decision"], _kv([
        ("القرار النهائي", _fmt(decision.get("decision"))),
        ("الثقة", f"{decision.get('confidence', 0)}%"),
        ("حجب Red Team", str(decision.get("red_team_blocked", False))),
        ("موافقة المخاطر", str(decision.get("risk_approved", "—"))),
    ]) + f"<p>{escape(str(decision.get('rationale', ''))[:500])}</p>"))

    risk = state.get("risk") or {}
    parts.append(_section(SECTION_TITLES["risk"], _kv([
        ("الوضع", _fmt(risk.get("mode"))),
        ("Dry run", str(risk.get("dry_run", True))),
        ("Kill switch", str(risk.get("kill_switch", True))),
        ("موافقات معلّقة", str(risk.get("pending_approvals", 0))),
        ("أقصى خسارة يومية", _fmt(risk.get("max_daily_loss_pct"))),
        ("أقصى تراجع", _fmt(risk.get("max_drawdown_pct"))),
    ])))

    perf = state.get("performance") or {}
    parts.append(_section(SECTION_TITLES["performance"], _table([
        ["المقياس", "القيمة"],
        ["عدد الصفقات", _fmt(perf.get("trades"))],
        ["معدل الفوز (%)", _fmt(perf.get("win_rate"))],
        ["التوقع (R)", _fmt(perf.get("expectancy_r"))],
        ["معامل الربح", _fmt(perf.get("profit_factor"))],
        ["أقصى تراجع (R)", _fmt(perf.get("max_dd_r"))],
        ["حجم العينة كافٍ", str(perf.get("sufficient", False))],
    ])))

    agent_perf_html = str(state.get("agent_performance_html") or "")
    if not agent_perf_html:
        agent_perf_html = ("<p class='muted'>لا توجد عينات كافية بعد "
                           "(الحد الأدنى 20 قراراً حاسماً لكل محلل).</p>")
    parts.append(_section(SECTION_TITLES["agent_performance"],
                          agent_perf_html))

    backtest = str(state.get("backtest_summary", "لا توجد نتائج باك-تست محفوظة."))
    parts.append(_section(
        SECTION_TITLES["backtest"], f"<p class='muted'>{escape(backtest)}</p>"))

    health = state.get("health") or {}
    probe_rows = []
    probes = health.get("probes") or {}
    if isinstance(probes, dict):
        for name, comp in sorted((probes.get("components") or {}).items()):
            probe_rows.append((f"فحص {name}",
                               f"{comp.get('state', '—')} — {str(comp.get('evidence', ''))[:90]}"))
    parts.append(_section(SECTION_TITLES["health"], _kv([
        ("الحالة العامة", _fmt((probes or {}).get("overall", "—"))),
        ("حالة MT5", _fmt(health.get("mt5"))),
        ("حالة Telegram", _fmt(health.get("telegram"))),
        ("مزود النماذج", _fmt(health.get("llm"))),
        ("آخر خطأ", str(health.get("last_error", "—"))[:120]),
        *probe_rows,
    ])))

    audit_rows = [["الوقت (UTC)", "الحدث"]]
    audit = state.get("audit_tail") or []
    for row in audit[:12]:
        audit_rows.append([_fmt(row.get("created_at")), _fmt(row.get("event"))])
    if len(audit_rows) == 1:
        audit_rows.append(["—", "—"])
    parts.append(_section(SECTION_TITLES["audit"], _table(audit_rows)))

    parts.append("</body></html>")
    return "\n".join(parts)


def write_dashboard(path: Path | str, state: dict) -> Path:
    path = Path(path)
    path.write_text(render_html(state), encoding="utf-8")
    return path
