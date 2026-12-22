"""GAGS-VIC Phase 4 — competitive landscape evidence workspace.

Aligned to:
  • ICAEW Financial Modelling Code (evidence separated from derived output)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • Source-traceable evidence provenance
  • Explicit verification-status labelling (no unverified claims rendered as facts)

Design system: imported from gags_ui_styles. Page-specific CSS covers only
the decision-gate badge, discovery-leads card, evidence-register hint,
coverage container, styled warnings, and the limitations list.

Drop-in replacement for pages/06_VIC_Competitive_Intelligence.py.
"""
from __future__ import annotations

import html
import os

import altair as alt
import pandas as pd
import streamlit as st

from gags_ui_styles import (
    chip_row, empty_state, group, hero, inject, kpi_card, rule,
)
from gags_vic_competitive_intelligence import (
    CompetitorEvidence,
    analyze_competitors,
    discover_competitor_leads,
    export_competitive_json,
    KINDS,
    STATUSES,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="GAGS | Competitive Intelligence", layout="wide")
inject()  # shared design system: tokens, hero, cards, widget overrides

# Workflow integration — imported after set_page_config
from gags_vic.workflow.project_context import project_picker, save_current_button
from gags_vic.workflow.report_service import current_reports
from gags_vic.workflow.assessment_context import (
    switched, belongs, product_for_project,
)
from gags_platform.workspace import get_project


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SPECIFIC CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Compact context card ──────────────────────────────────────────────── */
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

/* ── Discovery leads card ──────────────────────────────────────────────── */
.vic-discovery {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid rgba(99,102,241,.32);
  background: rgba(99,102,241,.05);
  margin: 6px 0 14px;
  display: flex; align-items: flex-start; gap: 12px;
}
.vic-discovery .icon {
  width: 32px; height: 32px; border-radius: 9px; flex-shrink: 0;
  background: rgba(99,102,241,.18); color: var(--vic-indigo);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .9rem;
}
.vic-discovery .body { flex: 1; min-width: 0; }
.vic-discovery .title {
  font-weight: 700; font-size: .88rem; margin-bottom: 3px;
  color: var(--vic-indigo);
}
.vic-discovery .sub {
  font-size: .78rem; opacity: .8; line-height: 1.5;
}

/* ── Evidence-register hint card ───────────────────────────────────────── */
.vic-registry-hint {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line);
  background: var(--vic-soft);
  margin: 8px 0 14px;
  display: flex; flex-direction: column; gap: 8px;
}
.vic-registry-hint .rh-row {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline;
}
.vic-registry-hint .rh-lbl {
  font-size: .68rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; opacity: .68;
  min-width: 90px; flex-shrink: 0;
}
.vic-registry-hint .rh-vals {
  font-size: .82rem; opacity: .86; line-height: 1.5;
}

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

/* ── Warnings list ─────────────────────────────────────────────────────── */
.vic-warn {
  position: relative; padding: 12px 16px 12px 42px;
  border-radius: 10px;
  border: 1px solid rgba(217,119,6,.32);
  background: rgba(217,119,6,.06);
  font-size: .86rem; line-height: 1.5;
  margin-bottom: 8px;
}
.vic-warn::before {
  content: "!";
  position: absolute; left: 14px; top: 12px;
  width: 20px; height: 20px; border-radius: 50%;
  background: rgba(217,119,6,.20); color: var(--vic-warn);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .8rem;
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

/* ── Success card ──────────────────────────────────────────────────────── */
.vic-success {
  display: flex; align-items: center; gap: 12px;
  padding: 13px 18px; border-radius: 12px;
  border: 1px solid rgba(5,150,105,.32);
  background: rgba(5,150,105,.07);
  margin: 10px 0;
}
.vic-success .icon {
  width: 28px; height: 28px; border-radius: 8px; flex-shrink: 0;
  background: rgba(5,150,105,.18); color: var(--vic-good);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .9rem;
}
.vic-success .body {
  font-size: .86rem; font-weight: 600; opacity: .92;
}

/* ── Coverage JSON container ───────────────────────────────────────────── */
.vic-json-wrap {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  margin: 10px 0 14px;
}
.vic-json-wrap .json-lbl {
  font-size: .68rem; letter-spacing: .1em; text-transform: uppercase;
  font-weight: 700; opacity: .68; margin-bottom: 8px;
}
</style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════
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


def decision_gate_badge(text: str) -> None:
    t = (text or "").lower()
    if any(k in t for k in ("stop", "reject", "fail", "not viable", "no-go",
                            "unviable", "insufficient", "conflict", "blocked")):
        cls = "bad"
    elif any(k in t for k in ("proceed", "viable", "pass", "strong",
                              "green", "clear")):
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


def build_comparisons_chart(comparisons: list[dict]) -> alt.Chart | None:
    """Bar chart of price comparisons by competitor. Schema-tolerant."""
    if not comparisons:
        return None
    df = pd.DataFrame(comparisons)
    # Find a competitor-like label column
    label_col = None
    for cand in ("competitor", "competitor_name", "name", "evidence_id"):
        if cand in df.columns:
            label_col = cand
            break
    if label_col is None:
        return None

    # Find a numeric price-like column
    numeric_candidates = [
        c for c in df.columns
        if c != label_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not numeric_candidates:
        return None
    value_col = next(
        (c for c in numeric_candidates if "price" in c.lower()),
        numeric_candidates[0],
    )

    chart_df = df[[label_col, value_col]].dropna()
    if chart_df.empty:
        return None

    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4, color="#14b8a6")
        .encode(
            y=alt.Y(f"{label_col}:N", title=None,
                    sort="-x",
                    axis=alt.Axis(labelLimit=260, labelFontWeight=600)),
            x=alt.X(f"{value_col}:Q", title=value_col.replace("_", " ").title(),
                    axis=alt.Axis(format="~s")),
            tooltip=[
                alt.Tooltip(f"{label_col}:N", title="Competitor"),
                alt.Tooltip(f"{value_col}:Q", title=value_col.replace("_", " ").title(),
                            format=",.0f"),
            ],
        )
        .properties(
            height=max(220, 34 * chart_df[label_col].nunique() + 60),
            title="Price comparison by competitor",
        )
        .configure_view(strokeOpacity=0)
    )


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT — scope in-memory results to the selected venture
# ══════════════════════════════════════════════════════════════════════════════
_vic_db, _vic_project_id = project_picker()

if switched(st.session_state.get("vic_competition_active_project"), _vic_project_id):
    st.session_state.pop("vic_competitive_report", None)
    st.session_state.pop("vic_competition_result_project", None)
    st.session_state.pop("vic_competition_editor", None)
    st.session_state["vic_competition_active_project"] = _vic_project_id

_vic_saved = (
    current_reports(_vic_db, _vic_project_id) if _vic_project_id else {}
)
_vic_project = (
    get_project(_vic_db, _vic_project_id) if _vic_project_id else None
)


# ══════════════════════════════════════════════════════════════════════════════
# HERO + CHIPS
# ══════════════════════════════════════════════════════════════════════════════
hero(
    "GAGS-VIC · Phase 4",
    "Competitive landscape",
    "Compare competitor claims and pricing with explicit source provenance, "
    "comparability rules, and review controls.",
)

chip_row(
    "Competitor register",
    "Source-traceable",
    "Verification-labelled",
    "WCAG 2.2 AA aligned",
)

# ── Advisory: snippets and analyst claims are not verified facts ──────────
st.warning(
    "Search snippets and analyst-entered claims are **not verified facts**. "
    "Never infer market size or commercial viability from competitor lists."
)

# ── Active venture context card ────────────────────────────────────────────
if not _vic_project_id:
    st.warning(
        "Create or select a venture in GAGS Workspace. Assessment actions are "
        "disabled until a venture is selected."
    )
else:
    st.markdown(
        f'<div class="vic-ctx">'
        f'<div class="ctx-item">'
        f'<span class="ctx-lbl">Active venture</span>'
        f'<span class="ctx-val">{html.escape(_vic_project["name"])}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 01 · RESEARCH SCOPE
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Research scope",
    "Define the product and optionally collect unverified discovery leads.",
)

product = st.text_input(
    "Product name",
    value=product_for_project(
        _vic_saved, _vic_project["name"] if _vic_project else ""
    ),
)

# ── Optional live competitor discovery ────────────────────────────────────
with st.expander(
    "🔍 Optional live competitor discovery (Brave Search API)",
    expanded=False,
):
    st.markdown(
        '<div class="vic-discovery">'
        '<div class="icon">i</div>'
        '<div class="body">'
        '<div class="title">Requires your own Brave Search API key</div>'
        '<div class="sub">Search results are <strong>leads for manual '
        'verification</strong>, not evidence records. Every claim you adopt '
        'must be verified against a primary source before it appears in the '
        'competitor register below.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    key = st.text_input(
        "Brave Search API key",
        value=os.environ.get("BRAVE_SEARCH_API_KEY", ""),
        type="password",
    )
    query = st.text_input(
        "Search query",
        value="agricultural advisory app Nigeria competitors pricing",
    )
    if st.button("Discover competitor leads", key="vic_discover_leads"):
        try:
            st.session_state["vic_leads"] = discover_competitor_leads(
                query, api_key=key,
            )
        except Exception as exc:
            st.error(f"Search failed: {exc}")

    if "vic_leads" in st.session_state:
        leads_df = pd.DataFrame(st.session_state["vic_leads"])
        chart_label(
            "Discovery leads (unverified)",
            "Snippets returned by the search API · manually verify before use",
        )
        st.dataframe(leads_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇  Download unverified leads CSV",
            leads_df.to_csv(index=False),
            file_name="vic_competitor_leads.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 02 · COMPETITOR EVIDENCE REGISTER
# ══════════════════════════════════════════════════════════════════════════════
section(
    "02",
    "Competitor evidence register",
    "Record individual claims with sources, dates, and explicit verification "
    "status.",
)
st.caption(
    "Each row represents **one dated claim from one source**. Verification "
    "status is self-declared and is displayed alongside every analysis result."
)

cols = [
    "evidence_id", "competitor", "kind", "offering", "source_url",
    "observed_on", "claim", "status", "price", "currency", "price_unit",
    "segment", "geography", "limitations",
]

upload = st.file_uploader("Upload competitor evidence CSV", type=["csv"])
try:
    df = pd.read_csv(upload, dtype=str).fillna("") if upload else pd.DataFrame(columns=cols)
except Exception as exc:
    st.error(str(exc))
    df = pd.DataFrame(columns=cols)

rows = st.data_editor(
    df, num_rows="dynamic", use_container_width=True,
    key="vic_competition_editor",
)

# Styled hint card — replaces two comma-joined captions
st.markdown(
    f'<div class="vic-registry-hint">'
    f'<div class="rh-row">'
    f'<span class="rh-lbl">Kinds</span>'
    f'<span class="rh-vals">{html.escape(", ".join(KINDS))}</span>'
    f'</div>'
    f'<div class="rh-row">'
    f'<span class="rh-lbl">Statuses</span>'
    f'<span class="rh-vals">{html.escape(", ".join(STATUSES))}</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# 03 · COMPARISON SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
section(
    "03",
    "Comparison settings",
    "Only comparable currencies and price units should be interpreted together.",
)

a, b = st.columns(2)
with a:
    currency = st.text_input(
        "Target currency", value="NGN", max_chars=3,
        help="Three-letter ISO 4217 code (e.g. NGN, USD, EUR, GBP).",
    ).upper()
with b:
    unit = st.text_input(
        "Target price unit", value="per month",
        help="e.g. per month, per unit, per year.",
    )

if st.button(
    "Analyze competitive evidence",
    type="primary",
    use_container_width=True,
    disabled=not bool(_vic_project_id),
):
    try:
        items = []
        for row in rows.to_dict("records"):
            def v(k):
                x = row.get(k, "")
                return "" if pd.isna(x) else str(x).strip()

            if not any(v(k) for k in cols):
                continue

            items.append(
                CompetitorEvidence(**{
                    k: (float(v(k)) if v(k) else None) if k == "price" else v(k)
                    for k in cols
                })
            )
        st.session_state["vic_competitive_report"] = analyze_competitors(
            product, items,
            target_currency=currency, target_price_unit=unit,
        )
        st.session_state["vic_competition_result_project"] = _vic_project_id
    except (ValueError, TypeError) as exc:
        st.error(f"Invalid evidence: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# 04 · COMPETITIVE ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════════
if not belongs(
    st.session_state.get("vic_competitive_report"),
    _vic_project_id,
    st.session_state.get("vic_competition_result_project"),
):
    st.markdown(
        '<div class="vic-empty" style="margin-top:1rem;">'
        '<h4>No competitive assessment yet</h4>'
        '<p>Complete the competitor register above and select '
        '<strong>Analyze competitive evidence</strong> to generate the '
        'assessment.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

report = st.session_state["vic_competitive_report"]
comparisons = report.get("price_comparisons") or []
warnings = report.get("warnings") or []
coverage = report.get("coverage") or {}

section(
    "04",
    "Competitive assessment",
    "Coverage and pricing comparisons are descriptive, not market-share "
    "estimates.",
)

decision_gate_badge(report["decision_gate"])

# ── KPI row ────────────────────────────────────────────────────────────────
r1 = st.columns(3)
with r1[0]:
    kpi_card(
        "Pricing comparisons",
        str(len(comparisons)),
        "Currency- and unit-aligned records",
        tone="good" if comparisons else "warn",
    )
with r1[1]:
    kpi_card(
        "Assessment warnings",
        str(len(warnings)),
        "See Warnings tab for detail",
        tone="good" if not warnings else "warn",
    )
with r1[2]:
    coverage_keys = len(coverage) if isinstance(coverage, dict) else 0
    kpi_card(
        "Coverage fields",
        str(coverage_keys),
        "Reported by the competitive engine",
    )

# ── Tabs: pricing, coverage, warnings, provenance ────────────────────────
tab_price, tab_cov, tab_warn, tab_export = st.tabs(
    ["💱 Pricing", "📊 Coverage", "⚠️ Warnings", "🧾 Export"]
)

# ── TAB · Pricing ────────────────────────────────────────────────────────
with tab_price:
    if comparisons:
        chart_label(
            "Price comparison by competitor",
            "Numeric values only · colour = teal · dashed baseline = 0",
        )
        chart = build_comparisons_chart(comparisons)
        if chart is not None:
            st.altair_chart(chart, use_container_width=True)
        else:
            st.caption(
                "Chart unavailable — comparisons do not expose both a "
                "competitor label and a numeric price column."
            )

        with st.expander("View pricing comparison table", expanded=True):
            st.dataframe(
                pd.DataFrame(comparisons),
                use_container_width=True, hide_index=True,
            )
    else:
        empty_state(
            "No price comparisons returned",
            "Ensure at least one competitor evidence row includes a numeric "
            "price, currency, and price unit.",
        )

# ── TAB · Coverage ───────────────────────────────────────────────────────
with tab_cov:
    chart_label(
        "Coverage summary",
        "As returned by the competitive analysis engine",
    )
    if coverage:
        st.markdown(
            '<div class="vic-json-wrap">'
            '<div class="json-lbl">Coverage</div>',
            unsafe_allow_html=True,
        )
        st.json(coverage)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        empty_state(
            "No coverage data returned",
            "The analysis engine did not return a coverage summary for this "
            "assessment.",
        )

# ── TAB · Warnings ───────────────────────────────────────────────────────
with tab_warn:
    if warnings:
        st.markdown(
            "".join(
                f'<div class="vic-warn">{html.escape(str(w))}</div>'
                for w in warnings
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="vic-success">'
            '<div class="icon">✓</div>'
            '<div class="body">No warnings reported for this assessment.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

# ── TAB · Export ─────────────────────────────────────────────────────────
with tab_export:
    section("05", "Provenance and export")

    limitations = report.get("limitations") or []
    if limitations:
        st.markdown(
            '<div class="vic-chart-title">Limitations of this assessment</div>',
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
        st.caption("No limitations reported for this assessment.")

    rule()
    st.download_button(
        "⬇  Download competitive evidence JSON",
        export_competitive_json(report),
        file_name="gags_vic_competitive_report.json",
        mime="application/json",
        use_container_width=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SAVE ACTION
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Save competitive assessment to the venture workspace")
st.caption(
    "Saves a new versioned competitive report against the selected venture. "
    "Earlier versions are retained and never overwritten."
)
save_current_button(
    _vic_db, _vic_project_id, "competition",
    st.session_state["vic_competitive_report"], "vic_save_competition",
)