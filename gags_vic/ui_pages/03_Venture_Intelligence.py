"""GAGS-VIC Phase 1 — venture economics workbench (standards-aligned).

Aligned to:
  • ICAEW Financial Modelling Code (inputs separated from outputs)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • ISO 4217 + BCP 47 locale-aware formatting
  • Stage-gate investment screening (NPV, IRR, payback, cash runway)

Design system: imported from gags_ui_styles. Page-specific CSS covers only
the decision-gate badge and chart sub-labels.

Drop-in replacement for pages/03_Venture_Intelligence.py.
"""
from __future__ import annotations

import html
import json
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from gags_ui_styles import (
    chip_row, empty_state, group, hero, inject, kpi_card, rule,
)
from gags_venture_viability import (
    VentureInputs, EVIDENCE_FIELDS, EVIDENCE_LEVELS,
    evaluate_venture, sensitivity_analysis, export_report_json,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="GAGS | Venture Intelligence", layout="wide")

# Workflow integration — imported after set_page_config so picker renders correctly
from gags_vic.workflow.project_context import project_picker, save_current_button
from gags_vic.workflow.report_service import current_reports
from gags_vic.workflow.financial_context import (
    financial_defaults, project_changed, report_belongs_to_project,
)

_vic_db, _vic_project_id = project_picker()
inject()  # shared design system: tokens, hero, cards, widget overrides


# ══════════════════════════════════════════════════════════════════════════════
# Optional Babel with graceful fallback (locale-aware number formatting)
# ══════════════════════════════════════════════════════════════════════════════
try:
    from babel.numbers import format_currency as _babel_currency
    _HAS_BABEL = True
except ImportError:  # pragma: no cover
    _babel_currency = None
    _HAS_BABEL = False


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SPECIFIC CSS — decision gate badge + chart labels only.
# Everything else comes from inject().
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Decision gate badge ───────────────────────────────────────────────── */
.vic-gate {
  display: inline-flex; align-items: center; gap: 12px;
  padding: 13px 20px; border-radius: 14px;
  font-weight: 700; font-size: 1rem;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  margin: .3rem 0 .8rem;
}
.vic-gate .dot {
  width: 10px; height: 10px; border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 0 4px rgba(148,163,184,.20);
}
.vic-gate .label {
  font-size: .68rem; letter-spacing: .11em; text-transform: uppercase;
  opacity: .72; font-weight: 700;
}
.vic-gate .value { font-size: 1rem; font-weight: 800; }
.vic-gate.good {
  color: var(--vic-good);
  border-color: rgba(5,150,105,.42);
  background: rgba(5,150,105,.10);
}
.vic-gate.warn {
  color: var(--vic-warn);
  border-color: rgba(217,119,6,.42);
  background: rgba(217,119,6,.10);
}
.vic-gate.bad {
  color: var(--vic-bad);
  border-color: rgba(220,38,38,.42);
  background: rgba(220,38,38,.10);
}

/* ── Chart labels ──────────────────────────────────────────────────────── */
.vic-chart-title {
  font-size: .72rem; font-weight: 700; letter-spacing: .09em;
  text-transform: uppercase; opacity: .72; margin: .35rem 0 .35rem;
}
.vic-hint {
  font-size: .76rem; opacity: .64;
  margin-top: -.05rem; margin-bottom: .55rem;
}

/* ── Saved-model banner ────────────────────────────────────────────────── */
.vic-saved-banner {
  display: flex; align-items: center; gap: 14px;
  padding: 14px 18px; border-radius: 14px;
  border: 1px solid rgba(5,150,105,.32);
  background: rgba(5,150,105,.07);
  margin-bottom: 14px;
}
.vic-saved-banner .icon {
  width: 34px; height: 34px; border-radius: 9px; flex-shrink: 0;
  background: rgba(5,150,105,.18);
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem; color: var(--vic-good);
}
.vic-saved-banner .body { flex: 1; min-width: 0; }
.vic-saved-banner .title {
  font-weight: 700; font-size: .9rem; margin-bottom: 2px;
}
.vic-saved-banner .sub {
  font-size: .76rem; opacity: .72;
}

/* ── Weak-evidence list ────────────────────────────────────────────────── */
.vic-lim {
  position: relative; padding-left: 18px; margin-bottom: 6px;
  font-size: .84rem; opacity: .82; line-height: 1.5;
}
.vic-lim::before {
  content: "•"; position: absolute; left: 2px;
  color: var(--vic-teal); font-weight: 700;
}
</style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL HELPERS — formatting + page-specific components
# ══════════════════════════════════════════════════════════════════════════════
def fmt_money(value, currency: str) -> str:
    if value is None:
        return "—"
    if _HAS_BABEL:
        try:
            return _babel_currency(float(value), currency, locale="en_US")
        except Exception:
            pass
    return f"{currency} {float(value):,.0f}"


def fmt_int(value) -> str:
    return f"{int(value):,}" if value is not None else "—"


def fmt_pct(value) -> str:
    return f"{value:.1f}%" if value is not None else "—"


def fmt_date(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y · %H:%M UTC")
    except (ValueError, TypeError):
        return str(iso)


def section(number: str, title: str, subtitle: str = "") -> None:
    """Section label + optional caption (compatible with vic_ui_theme.section)."""
    group(f"{number} · {title}")
    if subtitle:
        st.caption(subtitle)


def decision_gate_badge(text: str) -> None:
    t = (text or "").lower()
    if any(k in t for k in ("stop", "reject", "fail", "not viable", "no-go",
                            "unviable", "insufficient")):
        cls = "bad"
    elif any(k in t for k in ("proceed", "viable", "pass", "strong", "green")):
        cls = "good"
    else:
        cls = "warn"
    st.markdown(
        f'<div class="vic-gate {cls}">'
        f'<span class="dot"></span>'
        f'<span class="label">Decision gate</span>'
        f'<span class="value">{html.escape(str(text))}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def chart_label(title: str, hint: str = "") -> None:
    st.markdown(f'<div class="vic-chart-title">{html.escape(title)}</div>',
                unsafe_allow_html=True)
    if hint:
        st.markdown(f'<div class="vic-hint">{html.escape(hint)}</div>',
                    unsafe_allow_html=True)


def zero_rule() -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(color="rgba(148,163,184,0.55)", strokeDash=[4, 4])
        .encode(y="y:Q")
    )


# ══════════════════════════════════════════════════════════════════════════════
# SENSITIVITY CHART BUILDERS — schema-tolerant
# ══════════════════════════════════════════════════════════════════════════════
def _detect_sens_cols(df: pd.DataFrame):
    lower = {c.lower().strip().replace(" ", "_"): c for c in df.columns}
    def pick(*names):
        for n in names:
            if n in lower:
                return lower[n]
        return None
    return {
        "label": pick("parameter", "factor", "variable", "input", "name",
                      "assumption", "driver") or df.columns[0],
        "low": pick("low", "downside", "low_value", "min_value", "min",
                    "low_npv", "downside_npv", "npv_low", "value_low",
                    "low_case", "worst_case"),
        "high": pick("high", "upside", "high_value", "max_value", "max",
                     "high_npv", "upside_npv", "npv_high", "value_high",
                     "high_case", "best_case"),
        "base": pick("base", "base_value", "baseline", "central",
                     "base_npv", "npv_base", "value_base"),
        "delta": pick("delta", "impact", "change", "delta_npv",
                      "npv_delta", "swing", "range", "spread"),
    }


def build_tornado(df: pd.DataFrame):
    cols = _detect_sens_cols(df)
    label, low, high, base = cols["label"], cols["low"], cols["high"], cols["base"]
    if not (low and high):
        return None
    d = df.copy()
    d["_swing"] = (d[high] - d[low]).abs()
    sort_by = d.sort_values("_swing", ascending=False)[label].tolist()

    bars = (
        alt.Chart(d)
        .mark_bar(cornerRadiusEnd=4, opacity=0.92)
        .encode(
            y=alt.Y(f"{label}:N", sort=sort_by, title=None,
                    axis=alt.Axis(labelLimit=260, labelFontWeight=600)),
            x=alt.X(f"{low}:Q", title="Metric value (low → high)"),
            x2=alt.X2(f"{high}:Q"),
            color=alt.Color("_swing:Q", scale=alt.Scale(scheme="tealblues"),
                            legend=None),
            tooltip=[
                alt.Tooltip(f"{label}:N", title="Driver"),
                alt.Tooltip(f"{low}:Q", title="Low", format=",.0f"),
                alt.Tooltip(f"{high}:Q", title="High", format=",.0f"),
            ],
        )
    )
    layers = [bars, zero_rule()]
    if base:
        layers.append(
            alt.Chart(d)
            .mark_tick(color="#e2e8f0", thickness=2, size=22)
            .encode(
                y=alt.Y(f"{label}:N", sort=sort_by),
                x=alt.X(f"{base}:Q"),
                tooltip=[alt.Tooltip(f"{base}:Q", title="Base case", format=",.0f")],
            )
        )
    return (
        alt.layer(*layers)
        .properties(height=max(220, 42 * len(d) + 60),
                    title="Sensitivity tornado · white tick = base case")
        .configure_view(strokeOpacity=0)
    )


def build_impact_ranking(df: pd.DataFrame):
    cols = _detect_sens_cols(df)
    label, low, high, base, delta = (
        cols["label"], cols["low"], cols["high"], cols["base"], cols["delta"]
    )
    d = df.copy()
    if low and high:
        d["_swing"] = (d[high] - d[low]).abs()
        d["_dir"] = d[high] - (d[base] if base else d[low])
    elif delta:
        d["_swing"] = d[delta].abs()
        d["_dir"] = d[delta]
    else:
        numeric = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
        if not numeric:
            return None
        d["_swing"] = d[numeric[0]].abs()
        d["_dir"] = d[numeric[0]]
    sort_by = d.sort_values("_swing", ascending=False)[label].tolist()
    return (
        alt.Chart(d)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y(f"{label}:N", sort=sort_by, title=None,
                    axis=alt.Axis(labelLimit=260, labelFontWeight=600)),
            x=alt.X("_swing:Q", title="Absolute impact on outcome"),
            color=alt.Color("_dir:Q", scale=alt.Scale(scheme="redyellowgreen"),
                            legend=alt.Legend(title="Direction", orient="bottom",
                                              format=".0f")),
            tooltip=[
                alt.Tooltip(f"{label}:N", title="Driver"),
                alt.Tooltip("_swing:Q", title="|Swing|", format=",.0f"),
                alt.Tooltip("_dir:Q", title="Direction", format=",.0f"),
            ],
        )
        .properties(height=max(220, 42 * len(d) + 60),
                    title="Impact ranking · absolute swing")
        .configure_view(strokeOpacity=0)
    )


def build_evidence_chart(evidence: dict):
    if not evidence:
        return None
    levels = list(EVIDENCE_LEVELS)
    rows = []
    for k, v in evidence.items():
        try:
            rank = levels.index(v)
        except ValueError:
            rank = 0
        rows.append({
            "field": k.replace("_", " ").title(),
            "level": str(v),
            "rank": rank,
        })
    d = pd.DataFrame(rows).sort_values("rank", ascending=True)
    return (
        alt.Chart(d)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("field:N", sort=d["field"].tolist(), title=None,
                    axis=alt.Axis(labelLimit=280, labelFontWeight=600)),
            x=alt.X("rank:Q", title="Evidence strength (rank in hierarchy)",
                    axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("rank:Q",
                            scale=alt.Scale(
                                domain=[0, max(len(levels) - 1, 1)],
                                scheme="redyellowgreen"),
                            legend=None),
            tooltip=[
                alt.Tooltip("field:N", title="Field"),
                alt.Tooltip("level:N", title="Declared level"),
                alt.Tooltip("rank:Q", title="Rank"),
            ],
        )
        .properties(height=max(200, 32 * len(d) + 60),
                    title="Self-declared evidence confidence")
        .configure_view(strokeOpacity=0)
    )


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT — never let one venture's results show under another
# ══════════════════════════════════════════════════════════════════════════════
if project_changed(st.session_state.get("vic_fin_project"), _vic_project_id):
    for key in ("vic_report", "vic_sensitivity", "vic_fin_evaluated_project",
                "vic_evidence"):
        st.session_state.pop(key, None)
    st.session_state["vic_fin_project"] = _vic_project_id
    st.session_state.pop("vic_fin_defaults", None)

if _vic_project_id:
    saved = current_reports(_vic_db, _vic_project_id).get("financial")
    if "vic_fin_defaults" not in st.session_state:
        try:
            st.session_state["vic_fin_defaults"] = financial_defaults(saved)
        except (ValueError, TypeError) as exc:
            st.warning(f"Could not restore saved inputs: {exc}")
            st.session_state["vic_fin_defaults"] = financial_defaults(
                project_name="New venture"
            )
    if saved:
        # Styled banner replacing the plain st.info
        st.markdown(
            '<div class="vic-saved-banner">'
            '<div class="icon">✓</div>'
            '<div class="body">'
            '<div class="title">Saved financial model exists for this venture</div>'
            '<div class="sub">Inputs are pre-loaded below. Evaluate again to '
            'create a new version — earlier versions are never overwritten.</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("Reload last saved financial assumptions", key="vic_reload_fin"):
            st.session_state["vic_fin_defaults"] = financial_defaults(saved)
            st.rerun()
else:
    st.warning(
        "Select a venture in the Active venture panel before evaluating or "
        "saving financial results."
    )
    st.session_state["vic_fin_defaults"] = financial_defaults()

_fin = st.session_state["vic_fin_defaults"]


# ══════════════════════════════════════════════════════════════════════════════
# HERO + CHIPS
# ══════════════════════════════════════════════════════════════════════════════
hero(
    "GAGS-VIC · Phase 1",
    "Venture economics",
    "Build a transparent operating model, inspect cash flow and stress-test the "
    "assumptions behind your commercial case.",
)

chip_row(
    "Phase 1 · screening gate",
    "Transparent model",
    "Self-declared evidence",
    "ISO 4217 · BCP 47",
    "WCAG 2.2 AA aligned",
)


# ══════════════════════════════════════════════════════════════════════════════
# 01 · INPUTS
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Configure your commercial model",
    "Edit operating assumptions and evidence confidence before running the "
    "assessment. Inputs, calculations, and outputs are separated to support "
    "review and audit.",
)

with st.form("vic_inputs"):
    f1, f2, f3 = st.columns([2, 1, 1.2])
    with f1:
        name = st.text_input("Product name", value=_fin["name"])
    with f2:
        currency = st.text_input(
            "Currency code", value=_fin["currency"], max_chars=3,
            help="Three-letter ISO 4217 code (e.g. NGN, USD, EUR, GBP).",
        ).upper()
    with f3:
        _pt_options = ["software", "hardware", "service", "research innovation", "other"]
        _pt_default = (
            _pt_options.index(_fin["product_type"])
            if _fin["product_type"] in _pt_options else 0
        )
        product_type = st.selectbox(
            "Product type", _pt_options, index=_pt_default,
        )

    a, b, c = st.columns(3)
    with a:
        price = st.number_input(
            "Price per active customer / month",
            min_value=0.0, value=float(_fin["price"]), step=1000.0,
        )
        variable_cost = st.number_input(
            "Variable cost per active customer / month",
            min_value=0.0, value=float(_fin["variable_cost"]), step=1000.0,
        )
        fixed_cost = st.number_input(
            "Fixed operating cost / month",
            min_value=0.0, value=float(_fin["fixed_monthly_cost"]), step=10000.0,
        )
    with b:
        starting = st.number_input(
            "Starting active customers",
            min_value=0, value=int(_fin["starting_customers"]),
        )
        new = st.number_input(
            "New customers acquired / month",
            min_value=0, value=int(_fin["monthly_new_customers"]),
        )
        churn = st.number_input(
            "Monthly customer churn (%)",
            min_value=0.0, max_value=100.0,
            value=float(_fin["monthly_churn_rate"] * 100),
        )
        cac = st.number_input(
            "Acquisition cost per new customer",
            min_value=0.0, value=float(_fin["acquisition_cost_per_new_customer"]),
        )
    with c:
        investment = st.number_input(
            "Initial investment at month 0",
            min_value=0.0, value=float(_fin["initial_investment"]),
        )
        cash = st.number_input(
            "Initial available cash before investment",
            min_value=0.0, value=float(_fin["initial_cash"]),
        )
        months = st.number_input(
            "Forecast months",
            min_value=1, max_value=120, value=int(_fin["forecast_months"]),
        )
        discount = st.number_input(
            "Annual discount rate (%)",
            min_value=0.0, max_value=1000.0,
            value=float(_fin["annual_discount_rate"] * 100),
        )
        tax = st.number_input(
            "Illustrative positive-surplus tax (%)",
            min_value=0.0, max_value=100.0,
            value=float(_fin["tax_rate"] * 100),
        )

    group("Evidence confidence")
    st.caption(
        "Select evidence quality honestly. These are self-declared and not "
        "independently verified. Evidence quality is shown alongside results "
        "in the evidence tab."
    )
    evidence = {}
    ecols = st.columns(2)
    for i, key in enumerate(EVIDENCE_FIELDS):
        with ecols[i % 2]:
            _ev_default = (_fin.get("evidence") or {}).get(key, "unverified")
            if _ev_default not in EVIDENCE_LEVELS:
                _ev_default = "unverified"
            evidence[key] = st.selectbox(
                key.replace("_", " ").title(),
                EVIDENCE_LEVELS,
                index=EVIDENCE_LEVELS.index(_ev_default),
                key=f"vic_fin_{_vic_project_id}_{key}",
            )

    submitted = st.form_submit_button(
        "Evaluate venture", type="primary", use_container_width=True,
    )

if submitted:
    if not _vic_project_id:
        st.error(
            "Select or create a venture first. No financial assessment was saved."
        )
        st.stop()
    try:
        inputs = VentureInputs(
            name=name, currency=currency, product_type=product_type,
            price=price, variable_cost=variable_cost, fixed_monthly_cost=fixed_cost,
            starting_customers=int(starting),
            monthly_new_customers=int(new),
            monthly_churn_rate=churn / 100,
            acquisition_cost_per_new_customer=cac,
            initial_investment=investment, initial_cash=cash,
            forecast_months=int(months),
            annual_discount_rate=discount / 100, tax_rate=tax / 100,
            evidence=evidence,
        )
        st.session_state["vic_report"] = evaluate_venture(inputs)
        st.session_state["vic_fin_evaluated_project"] = _vic_project_id
        st.session_state["vic_sensitivity"] = sensitivity_analysis(inputs)
        st.session_state["vic_evidence"] = dict(evidence)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS — gated by report_belongs_to_project so results never leak
# ══════════════════════════════════════════════════════════════════════════════
if report_belongs_to_project(
    st.session_state.get("vic_report"),
    _vic_project_id,
    st.session_state.get("vic_fin_evaluated_project"),
):
    report = st.session_state["vic_report"]
    m = report["metrics"]
    forecast = pd.DataFrame(report["monthly_forecast"])
    report_currency = report["currency"]

    # ── 02 · Snapshot ──────────────────────────────────────────────────────
    section(
        "02",
        "Stage 1 viability snapshot",
        "Screening results are conditional on the inputs and evidence declared "
        "above. They are not forecasts of actual sales and do not constitute "
        "investment approval.",
    )

    decision_gate_badge(report["decision_gate"])
    st.info(
        "Decision gates are **Stage 1 screening rules**, not investment approval "
        "or an estimated probability of success. Standard investment criteria "
        "(NPV, IRR, discounted payback, cash runway) are shown for committee review."
    )

    npv = m["npv"]
    min_cash = m["minimum_cash_balance"]
    break_even = m["break_even_customers_excluding_acquisition"]
    irr = m.get("irr") if isinstance(m, dict) else None
    payback = m.get("discounted_payback_months") if isinstance(m, dict) else None
    runway = m.get("cash_runway_months") if isinstance(m, dict) else None

    r1 = st.columns(4)
    with r1[0]:
        kpi_card(
            "Net present value (NPV)",
            fmt_money(npv, report_currency),
            "Discounted at the stated annual rate",
            tone="good" if npv > 0 else "bad",
        )
    with r1[1]:
        kpi_card(
            "Internal rate of return (IRR)",
            fmt_pct(irr) if irr is not None else "—",
            "Discount rate at which NPV = 0",
            tone="good" if (irr is not None and irr > discount) else "warn",
        )
    with r1[2]:
        kpi_card(
            "Discounted payback",
            f"{payback:.0f} mo" if payback else "—",
            "Time to recover the initial investment",
        )
    with r1[3]:
        kpi_card(
            "Contribution / customer",
            fmt_money(m["contribution_per_customer"], report_currency),
            "Price less variable cost",
        )

    r2 = st.columns(3)
    with r2[0]:
        kpi_card(
            "Break-even customers",
            fmt_int(break_even) if break_even is not None else "Not attainable",
            "Excludes acquisition, tax, and investment",
            tone="neutral" if break_even is not None else "bad",
        )
    with r2[1]:
        kpi_card(
            "Minimum cash balance",
            fmt_money(min_cash, report_currency),
            "Lowest projected liquidity point",
            tone="bad" if min_cash < 0 else "good",
        )
    with r2[2]:
        kpi_card(
            "Cash runway",
            f"{runway:.0f} mo" if runway else "—",
            "Months before cash turns negative",
            tone="warn" if runway and runway < 12 else "good",
        )

    st.caption(
        "Break-even excludes acquisition spending, taxes, and the initial "
        "investment. IRR and discounted payback follow standard discounted-cash-flow "
        "conventions; see the limitations panel for modelling caveats."
    )

    # ── Tabs for detailed views ────────────────────────────────────────────
    tab_flow, tab_sens, tab_evidence = st.tabs(
        ["📈 Operating trajectory", "🎯 Sensitivity & uncertainty",
         "🧾 Evidence & exports"]
    )

    # ── 03 · Operating trajectory ──────────────────────────────────────────
    with tab_flow:
        section(
            "03",
            "Operating trajectory",
            "Compare monthly revenue, operating cash generation, and liquidity. "
            "A tabular equivalent follows each chart for non-visual access.",
        )
        left, right = st.columns(2)

        with left:
            flow_cols = [
                c for c in ["revenue", "net_operating_cash_flow"]
                if c in forecast.columns
            ]
            if flow_cols:
                label_map = {
                    "revenue": "Revenue",
                    "net_operating_cash_flow": "Operating cash flow",
                }
                long_df = forecast.melt(
                    id_vars="month", value_vars=flow_cols,
                    var_name="series", value_name="amount",
                )
                long_df["series"] = (
                    long_df["series"].map(label_map).fillna(long_df["series"])
                )
                domain = [label_map[c] for c in flow_cols]
                palette = ["#0072B2", "#D55E00"][: len(domain)]
                chart = (
                    alt.Chart(long_df)
                    .mark_line(
                        strokeWidth=2.4,
                        point=alt.OverlayMarkDef(size=34, filled=True),
                    )
                    .encode(
                        x=alt.X("month:Q", title="Month",
                                axis=alt.Axis(tickMinStep=1, gridDash=[3, 3])),
                        y=alt.Y("amount:Q", title="Amount",
                                axis=alt.Axis(format="~s", gridDash=[3, 3])),
                        color=alt.Color("series:N",
                                        scale=alt.Scale(domain=domain,
                                                        range=palette),
                                        legend=alt.Legend(title=None,
                                                          orient="top")),
                        strokeDash=alt.StrokeDash(
                            "series:N",
                            scale=alt.Scale(
                                domain=domain,
                                range=[[1, 0], [5, 3]][: len(domain)],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("month:Q", title="Month"),
                            alt.Tooltip("series:N", title="Series"),
                            alt.Tooltip("amount:Q", title="Amount",
                                        format=",.0f"),
                        ],
                    )
                    .properties(height=300,
                                title="Revenue vs operating cash flow")
                )
                st.altair_chart(
                    (chart + zero_rule()).configure_view(strokeOpacity=0),
                    use_container_width=True,
                )
                with st.expander("View revenue & operating cash flow table"):
                    st.dataframe(
                        long_df.pivot(index="month", columns="series",
                                      values="amount"),
                        use_container_width=True,
                    )

        with right:
            if "ending_cash" in forecast.columns:
                base = alt.Chart(forecast).encode(
                    x=alt.X("month:Q", title="Month",
                            axis=alt.Axis(tickMinStep=1, gridDash=[3, 3]))
                )
                area = base.mark_area(opacity=0.22, color="#0072B2").encode(
                    y=alt.Y("ending_cash:Q", title="Cash",
                            axis=alt.Axis(format="~s", gridDash=[3, 3])),
                    tooltip=[
                        alt.Tooltip("month:Q", title="Month"),
                        alt.Tooltip("ending_cash:Q", title="Cash",
                                    format=",.0f"),
                    ],
                )
                line = base.mark_line(color="#0072B2",
                                      strokeWidth=2.4).encode(y="ending_cash:Q")
                st.altair_chart(
                    (area + line + zero_rule())
                    .properties(height=300,
                                title="Projected cash position")
                    .configure_view(strokeOpacity=0),
                    use_container_width=True,
                )
                with st.expander("View projected cash table"):
                    st.dataframe(
                        forecast[["month", "ending_cash"]].rename(
                            columns={"ending_cash": "Ending cash"}
                        ),
                        use_container_width=True, hide_index=True,
                    )

        with st.expander("View full monthly forecast table"):
            st.dataframe(forecast, use_container_width=True, hide_index=True)

    # ── 04 · Sensitivity ───────────────────────────────────────────────────
    with tab_sens:
        section(
            "04",
            "Sensitivity and uncertainty",
            "One-factor-at-a-time changes; interactions are not represented. "
            "The tornado shows each driver at its low and high case; the ranking "
            "shows absolute swing and direction.",
        )
        sens_df = pd.DataFrame(st.session_state.get("vic_sensitivity") or [])
        if sens_df.empty:
            empty_state(
                "No sensitivity rows returned",
                "The sensitivity analysis produced no rows for this "
                "configuration.",
            )
        else:
            c1, c2 = st.columns([1.15, 1])
            with c1:
                chart_label(
                    "Tornado chart",
                    "White tick = base case · bar span = low to high",
                )
                tornado = build_tornado(sens_df)
                if tornado is not None:
                    st.altair_chart(tornado, use_container_width=True)
                else:
                    st.caption(
                        "Tornado unavailable — schema does not expose low/high "
                        "columns."
                    )
            with c2:
                chart_label(
                    "Impact ranking",
                    "Colour indicates direction · bar length = absolute swing",
                )
                ranking = build_impact_ranking(sens_df)
                if ranking is not None:
                    st.altair_chart(ranking, use_container_width=True)
                else:
                    st.caption(
                        "Ranking unavailable — no numeric columns detected."
                    )
            rule()
            with st.expander("View sensitivity table", expanded=True):
                st.dataframe(sens_df, use_container_width=True, hide_index=True)

    # ── 05 · Evidence & exports ────────────────────────────────────────────
    with tab_evidence:
        section("05", "Evidence gaps and exports")

        evidence_snapshot = st.session_state.get("vic_evidence") or {}
        ev_chart = (
            build_evidence_chart(evidence_snapshot) if evidence_snapshot else None
        )

        ev_col, txt_col = st.columns([1.15, 1])

        with ev_col:
            chart_label(
                "Evidence confidence profile",
                "Bars ranked by declared strength · red = weakest, green = strongest",
            )
            if ev_chart is not None:
                st.altair_chart(ev_chart, use_container_width=True)
            else:
                st.caption(
                    "Evidence profile unavailable — re-run evaluation to populate."
                )

        with txt_col:
            weak = report.get("weak_evidence_fields") or []
            st.markdown(
                '<div class="vic-chart-title">Weak or missing evidence</div>',
                unsafe_allow_html=True,
            )
            if weak:
                st.markdown(
                    '<div class="vic-strip" style="margin-top:.2rem;">'
                    + "".join(
                        f'<span class="vic-chip">{html.escape(str(w).replace("_", " ").title())}</span>'
                        for w in weak
                    )
                    + "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No weak evidence self-reported.")

            limitations = report.get("limitations") or []
            if limitations:
                st.markdown(
                    '<div class="vic-chart-title" style="margin-top:1rem;">'
                    'Limitations</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "".join(
                        f'<div class="vic-lim">{html.escape(str(item))}</div>'
                        for item in limitations
                    ),
                    unsafe_allow_html=True,
                )

        rule()
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "⬇  Download reproducible JSON report",
                export_report_json(report),
                file_name="gags_vic_assessment.json",
                mime="application/json",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "⬇  Download monthly forecast CSV",
                forecast.to_csv(index=False),
                file_name="gags_vic_forecast.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # ── Save current report ────────────────────────────────────────────────
    rule()
    group("Save results to the venture workspace")
    st.caption(
        "Saves a new versioned financial report against the selected venture. "
        "Earlier versions are retained and never overwritten."
    )
    save_current_button(
        _vic_db, _vic_project_id, "financial",
        st.session_state["vic_report"], "vic_save_fin",
    )