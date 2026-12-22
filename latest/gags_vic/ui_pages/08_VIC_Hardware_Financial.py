"""GAGS-VIC — hardware & one-time product economics workbench.

Aligned to:
  • ICAEW Financial Modelling Code (inputs separated from outputs)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • ISO 4217 + BCP 47 locale-aware formatting
  • Working-capital aware cash modelling (collection / payment timing)

Design system: imported from gags_ui_styles. Page-specific CSS covers only
scope guards, chart sub-labels, saved-model banner, and limitations list.

Drop-in replacement for pages/08_VIC_Hardware_Financial.py.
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
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.profile_assessment import load_profile_context
from gags_vic.engines.hardware_financial import HardwareInputs, evaluate_hardware
from gags_vic.workflow.hardware_reports import (
    save_hardware_report, latest_hardware_report,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="GAGS | Hardware Unit Economics", layout="wide")
inject()  # shared design system: tokens, hero, cards, widget overrides


# ══════════════════════════════════════════════════════════════════════════════
# Optional Babel with graceful fallback
# ══════════════════════════════════════════════════════════════════════════════
try:
    from babel.numbers import format_currency as _babel_currency
    _HAS_BABEL = True
except ImportError:  # pragma: no cover
    _babel_currency = None
    _HAS_BABEL = False


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SPECIFIC CSS — scope guards, saved banner, chart labels, limits list.
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Scope guard (blocker) ─────────────────────────────────────────────── */
.vic-scope-blocker {
  display: flex; align-items: flex-start; gap: 14px;
  padding: 16px 20px; border-radius: 14px;
  border: 1px solid rgba(220,38,38,.42);
  background: rgba(220,38,38,.06);
  margin: 6px 0 14px;
}
.vic-scope-blocker .icon {
  width: 34px; height: 34px; border-radius: 9px; flex-shrink: 0;
  background: rgba(220,38,38,.18);
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem; color: var(--vic-bad); font-weight: 800;
}
.vic-scope-blocker .body { flex: 1; min-width: 0; }
.vic-scope-blocker .title {
  font-weight: 800; font-size: .94rem; margin-bottom: 4px;
  color: var(--vic-bad);
}
.vic-scope-blocker .sub {
  font-size: .82rem; opacity: .82; line-height: 1.5;
}
.vic-scope-blocker code {
  background: rgba(15,23,42,.08); padding: 1px 6px; border-radius: 5px;
  font-size: .84em;
}

/* ── Scope warning (advisory) ──────────────────────────────────────────── */
.vic-scope-warning {
  display: flex; align-items: flex-start; gap: 14px;
  padding: 14px 18px; border-radius: 12px;
  border: 1px solid rgba(217,119,6,.42);
  background: rgba(217,119,6,.06);
  margin: 6px 0 14px;
}
.vic-scope-warning .icon {
  width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
  background: rgba(217,119,6,.18);
  display: flex; align-items: center; justify-content: center;
  font-size: .9rem; color: var(--vic-warn); font-weight: 800;
}
.vic-scope-warning .body { flex: 1; min-width: 0; }
.vic-scope-warning .title {
  font-weight: 700; font-size: .88rem; margin-bottom: 2px;
  color: var(--vic-warn);
}
.vic-scope-warning .sub {
  font-size: .78rem; opacity: .82; line-height: 1.5;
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

/* ── Chart labels ──────────────────────────────────────────────────────── */
.vic-chart-title {
  font-size: .72rem; font-weight: 700; letter-spacing: .09em;
  text-transform: uppercase; opacity: .72; margin: .35rem 0 .35rem;
}
.vic-hint {
  font-size: .76rem; opacity: .64;
  margin-top: -.05rem; margin-bottom: .55rem;
}

/* ── Limitations list ──────────────────────────────────────────────────── */
.vic-lim {
  position: relative; padding-left: 18px; margin-bottom: 6px;
  font-size: .84rem; opacity: .82; line-height: 1.5;
}
.vic-lim::before {
  content: "•"; position: absolute; left: 2px;
  color: var(--vic-teal); font-weight: 700;
}

/* ── Compact context card (business model + product type) ──────────────── */
.vic-ctx {
  display: flex; flex-wrap: wrap; gap: 10px;
  padding: 12px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  margin-bottom: 14px;
  font-size: .8rem;
}
.vic-ctx .ctx-item { display: flex; gap: 6px; align-items: baseline; }
.vic-ctx .ctx-lbl {
  font-weight: 700; font-size: .68rem; letter-spacing: .08em;
  text-transform: uppercase; opacity: .68;
}
.vic-ctx .ctx-val { font-weight: 600; }
</style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL HELPERS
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


def fmt_date(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y · %H:%M UTC")
    except (ValueError, TypeError):
        return str(iso)


def section(number: str, title: str, subtitle: str = "") -> None:
    group(f"{number} · {title}")
    if subtitle:
        st.caption(subtitle)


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


def scope_blocker(title: str, body_html: str) -> None:
    st.markdown(
        f'<div class="vic-scope-blocker">'
        f'<div class="icon">!</div>'
        f'<div class="body">'
        f'<div class="title">{html.escape(title)}</div>'
        f'<div class="sub">{body_html}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def scope_warning(title: str, body_html: str) -> None:
    st.markdown(
        f'<div class="vic-scope-warning">'
        f'<div class="icon">!</div>'
        f'<div class="body">'
        f'<div class="title">{html.escape(title)}</div>'
        f'<div class="sub">{body_html}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT
# ══════════════════════════════════════════════════════════════════════════════
db, pid = project_picker()

hero(
    "GAGS-VIC · Hardware economics",
    "Hardware & one-time product economics",
    "Model unit-level contribution, inventory-constrained cash flow, and "
    "working-capital timing for hardware and one-time product sales.",
)

chip_row(
    "Hardware unit economics",
    "Cash-flow focused",
    "Inventory-constrained",
    "WCAG 2.2 AA aligned",
)

if not pid:
    st.warning(
        "Select an active venture in the sidebar before evaluating hardware "
        "economics."
    )
    st.stop()

context = load_profile_context(db, pid)
profile = context["profile"]

# ── Compact context card ───────────────────────────────────────────────────
business_model = profile.get("business_model") or "Not set"
product_type = profile.get("product_type") or "Not set"
st.markdown(
    f'<div class="vic-ctx">'
    f'<div class="ctx-item"><span class="ctx-lbl">Business model</span>'
    f'<span class="ctx-val">{html.escape(business_model)}</span></div>'
    f'<div class="ctx-item"><span class="ctx-lbl">Product type</span>'
    f'<span class="ctx-val">{html.escape(product_type)}</span></div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ── Scope guard: wrong business model for this workbench ──────────────────
ALLOWED_MODELS = ("One-time product sales", "Hardware + recurring service")
ALLOWED_TYPES = ("Hardware", "Hybrid hardware and software")
if (
    profile.get("business_model") not in ALLOWED_MODELS
    and profile.get("product_type") not in ALLOWED_TYPES
):
    scope_blocker(
        "This workbench is for hardware and one-time product sales",
        "The selected venture's profile does not match the hardware commercial "
        "model. Update the <code>business model</code> or "
        "<code>product type</code> in the Venture Profile, then return here. "
        "Subscription and recurring-revenue ventures should use "
        "<strong>Financial Viability · Subscriptions</strong>.",
    )
    st.stop()

# ── Scope warning: recurring revenue excluded ─────────────────────────────
if profile.get("business_model") == "Hardware + recurring service":
    scope_warning(
        "This model covers hardware sales only",
        "Recurring service income and its associated costs are excluded. "
        "Combine this output with the subscription workbench results to build "
        "a full hardware + service commercial case.",
    )


# ══════════════════════════════════════════════════════════════════════════════
# PRIOR SAVED ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════════
prior = latest_hardware_report(db, pid)
if prior:
    st.markdown(
        f'<div class="vic-saved-banner">'
        f'<div class="icon">✓</div>'
        f'<div class="body">'
        f'<div class="title">Latest saved hardware assessment exists</div>'
        f'<div class="sub">Saved {fmt_date(prior["created_at"])} · '
        f'Load its inputs below to iterate, or evaluate fresh assumptions.</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if st.button("Load latest saved assumptions", key=f"hw_load_{pid}"):
        st.session_state[f"hw_loaded_{pid}"] = prior["report"]["inputs"]
        st.session_state.pop(f"hw_result_{pid}", None)
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 01 · INPUTS
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Configure hardware model",
    "Declare unit economics, inventory assumptions, and working-capital timing "
    "before evaluating. Inputs, calculations, and outputs are separated to "
    "support review and audit.",
)

defaults = {
    **HardwareInputs().__dict__,
    **st.session_state.get(f"hw_loaded_{pid}", {}),
}

with st.form(f"hw_form_{pid}"):
    a, b, c = st.columns(3)
    with a:
        currency = st.text_input(
            "ISO 4217 currency code",
            value=defaults["currency"],
            max_chars=3,
            help="Three-letter ISO 4217 code (e.g. NGN, USD, EUR, GBP).",
        ).upper()
        months = st.number_input(
            "Forecast months", 1, 120, int(defaults["months"]),
        )
        unit_price = st.number_input(
            "Selling price / unit",
            min_value=0.0, value=float(defaults["unit_price"]),
        )
        unit_cost = st.number_input(
            "Supplier / production cost per unit",
            min_value=0.0, value=float(defaults["unit_cost"]),
        )
        other_variable_cost_per_unit = st.number_input(
            "Other variable cost per unit",
            min_value=0.0, value=float(defaults["other_variable_cost_per_unit"]),
        )
    with b:
        units_sold_monthly = st.number_input(
            "Expected monthly unit demand",
            min_value=0, value=int(defaults["units_sold_monthly"]),
        )
        units_purchased_monthly = st.number_input(
            "Monthly units purchased",
            min_value=0, value=int(defaults["units_purchased_monthly"]),
        )
        initial_inventory_units = st.number_input(
            "Opening inventory units (already paid)",
            min_value=0, value=int(defaults["initial_inventory_units"]),
        )
        fixed_cost_monthly = st.number_input(
            "Fixed operating cost / month",
            min_value=0.0, value=float(defaults["fixed_cost_monthly"]),
        )
        marketing_monthly = st.number_input(
            "Marketing spend / month",
            min_value=0.0, value=float(defaults["marketing_monthly"]),
        )
    with c:
        opening_cash = st.number_input(
            "Opening cash before capex",
            min_value=0.0, value=float(defaults["opening_cash"]),
        )
        initial_capex = st.number_input(
            "Initial capital expenditure",
            min_value=0.0, value=float(defaults["initial_capex"]),
        )
        collection_same_month_fraction = st.slider(
            "Customer payment collected same month (%)",
            0, 100,
            int(defaults["collection_same_month_fraction"] * 100),
        ) / 100
        supplier_payment_same_month_fraction = st.slider(
            "Supplier purchases paid same month (%)",
            0, 100,
            int(defaults["supplier_payment_same_month_fraction"] * 100),
        ) / 100
        annual_discount_rate = st.number_input(
            "Annual discount rate (%)",
            min_value=0.0,
            value=float(defaults["annual_discount_rate"] * 100),
        ) / 100

    submitted = st.form_submit_button(
        "Evaluate hardware venture", type="primary", use_container_width=True,
    )

if submitted:
    try:
        v = HardwareInputs(
            currency=currency,
            months=months,
            unit_price=unit_price,
            unit_cost=unit_cost,
            units_sold_monthly=units_sold_monthly,
            units_purchased_monthly=units_purchased_monthly,
            initial_inventory_units=initial_inventory_units,
            opening_cash=opening_cash,
            initial_capex=initial_capex,
            fixed_cost_monthly=fixed_cost_monthly,
            marketing_monthly=marketing_monthly,
            other_variable_cost_per_unit=other_variable_cost_per_unit,
            collection_same_month_fraction=collection_same_month_fraction,
            supplier_payment_same_month_fraction=supplier_payment_same_month_fraction,
            annual_discount_rate=annual_discount_rate,
        )
        st.session_state[f"hw_result_{pid}"] = evaluate_hardware(v)
    except ValueError as exc:
        st.error(str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
report = st.session_state.get(f"hw_result_{pid}")

if not report:
    st.markdown(
        '<div class="vic-empty" style="margin-top:1rem;">'
        '<h4>No scenario evaluated yet</h4>'
        '<p>Complete the assumptions above and select '
        '<strong>Evaluate hardware venture</strong> to generate the model.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

m = report["metrics"]
df = pd.DataFrame(report["months"])
report_currency = report["currency"]


# ══════════════════════════════════════════════════════════════════════════════
# 02 · SCENARIO RESULTS
# ══════════════════════════════════════════════════════════════════════════════
section(
    "02",
    "Scenario results",
    "Screening results are conditional on the inputs declared above. They are "
    "not forecasts of actual sales and do not constitute investment approval.",
)

npv = m["npv"]
min_cash = m["minimum_cash"]
contribution = m["contribution_per_unit"]
break_even = m["monthly_break_even_units"]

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
        "Minimum cash",
        fmt_money(min_cash, report_currency),
        "Lowest projected liquidity point",
        tone="bad" if min_cash < 0 else "good",
    )
with r1[2]:
    kpi_card(
        "Unit contribution",
        fmt_money(contribution, report_currency),
        "Selling price less variable costs",
    )
with r1[3]:
    kpi_card(
        "Monthly break-even units",
        fmt_int(break_even) if break_even is not None else "Not attainable",
        "Excludes initial capex and inventory build",
        tone="neutral" if break_even is not None else "bad",
    )

# ── Alerts (preserved from original, styled by shared CSS) ────────────────
if min_cash < 0:
    st.error(
        "Projected cash shortfall. The scenario requires additional liquidity "
        "or revised assumptions."
    )
if m.get("unmet_demand_units"):
    st.warning(
        f"Unfilled demand: {m['unmet_demand_units']:,} units due to inventory "
        f"constraints. Increase opening inventory or monthly purchases to capture "
        f"the modeled demand."
    )


# ══════════════════════════════════════════════════════════════════════════════
# TABS — trajectory, monthly forecast, limitations & exports
# ══════════════════════════════════════════════════════════════════════════════
tab_flow, tab_table, tab_export = st.tabs(
    ["📈 Operating trajectory", "📊 Monthly forecast",
     "🧾 Limitations & exports"]
)


# ══════════════════════════════════════════════════════════════════════════════
# 03 · TRAJECTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_flow:
    section(
        "03",
        "Operating trajectory",
        "Compare monthly revenue, operating cash flow, and projected cash "
        "balance. A tabular equivalent follows each chart.",
    )
    left, right = st.columns(2)

    with left:
        flow_cols = [
            c for c in ["revenue", "operating_cash_flow"] if c in df.columns
        ]
        if flow_cols:
            label_map = {
                "revenue": "Revenue",
                "operating_cash_flow": "Operating cash flow",
            }
            long_df = df.melt(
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
                    color=alt.Color(
                        "series:N",
                        scale=alt.Scale(domain=domain, range=palette),
                        legend=alt.Legend(title=None, orient="top"),
                    ),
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
                        alt.Tooltip("amount:Q", title="Amount", format=",.0f"),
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
        if "closing_cash" in df.columns:
            base = alt.Chart(df).encode(
                x=alt.X("month:Q", title="Month",
                        axis=alt.Axis(tickMinStep=1, gridDash=[3, 3]))
            )
            area = base.mark_area(opacity=0.22, color="#0072B2").encode(
                y=alt.Y("closing_cash:Q", title="Cash",
                        axis=alt.Axis(format="~s", gridDash=[3, 3])),
                tooltip=[
                    alt.Tooltip("month:Q", title="Month"),
                    alt.Tooltip("closing_cash:Q", title="Closing cash",
                                format=",.0f"),
                ],
            )
            line = base.mark_line(color="#0072B2",
                                  strokeWidth=2.4).encode(y="closing_cash:Q")
            st.altair_chart(
                (area + line + zero_rule())
                .properties(height=300, title="Projected closing cash")
                .configure_view(strokeOpacity=0),
                use_container_width=True,
            )
            with st.expander("View projected cash table"):
                st.dataframe(
                    df[["month", "closing_cash"]].rename(
                        columns={"closing_cash": "Closing cash"}
                    ),
                    use_container_width=True, hide_index=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# 04 · MONTHLY FORECAST TABLE
# ══════════════════════════════════════════════════════════════════════════════
with tab_table:
    section(
        "04",
        "Full monthly forecast",
        "Complete month-by-month projections including inventory, working "
        "capital, and cash movement.",
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# 05 · LIMITATIONS & EXPORTS
# ══════════════════════════════════════════════════════════════════════════════
with tab_export:
    section("05", "Model limitations and exports")

    limitations = report.get("limitations") or []
    if limitations:
        st.markdown(
            '<div class="vic-chart-title">Limitations of this model</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "".join(
                f'<div class="vic-lim">{html.escape(str(item))}</div>'
                for item in limitations
            ),
            unsafe_allow_html=True,
        )
    else:
        st.caption("No limitations reported for this scenario.")

    rule()
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇  Download reproducible JSON scenario",
            json.dumps(report, indent=2),
            file_name="hardware_scenario.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "⬇  Download forecast CSV",
            df.to_csv(index=False),
            file_name="hardware_forecast.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SAVE ACTION
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Save scenario to the venture workspace")
st.caption(
    "Saves a new versioned hardware assessment against the selected venture. "
    "Earlier versions are retained and never overwritten."
)

if st.button(
    "Save assessment to selected venture",
    type="primary",
    use_container_width=True,
    key=f"hw_save_{pid}",
):
    try:
        rid = save_hardware_report(db, pid, report)
        st.success(f"Saved to venture. Assessment ID: {rid}")
    except ValueError as exc:
        st.error(str(exc))