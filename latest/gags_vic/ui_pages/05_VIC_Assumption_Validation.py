"""GAGS-VIC Phase 3 — evidence-to-assumption reconciliation workspace.

Aligned to:
  • ICAEW Financial Modelling Code (evidence separated from derived output)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • Reproducible reconciliation via exported report JSON

Design system: imported from gags_ui_styles. Page-specific CSS covers only
the decision-gate badge, styled warning cards, source-summary card, chart
labels, and the limitations list.

Drop-in replacement for pages/05_VIC_Assumption_Validation.py.
"""
from __future__ import annotations

import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from gags_ui_styles import (
    chip_row, empty_state, group, hero, inject, kpi_card, rule,
)
from gags_vic_assumption_validation import (
    reconcile_assumptions,
    export_reconciliation_json,
    ASSUMPTION_DIMENSIONS,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="GAGS | Assumption Validation", layout="wide")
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

/* ── Source summary card (uploaded or saved) ───────────────────────────── */
.vic-sources {
  display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;
  margin: 12px 0 14px;
}
.vic-source {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
}
.vic-source .src-lbl {
  font-size: .68rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; opacity: .68; margin-bottom: 5px;
}
.vic-source .src-val {
  font-size: .92rem; font-weight: 700; line-height: 1.35;
  word-break: break-word;
}
.vic-source .src-meta {
  font-size: .72rem; opacity: .65; margin-top: 4px;
}
.vic-source.good {
  border-color: rgba(5,150,105,.36);
  background: rgba(5,150,105,.06);
}
.vic-source.warn {
  border-color: rgba(217,119,6,.36);
  background: rgba(217,119,6,.06);
}

/* ── Evidence ID chip strip ────────────────────────────────────────────── */
.vic-ev-ids {
  display: flex; flex-wrap: wrap; gap: 6px;
  padding: 10px 14px; border-radius: 10px;
  border: 1px dashed var(--vic-line); background: var(--vic-soft);
  margin-bottom: 14px;
}
.vic-ev-ids .ev-lbl {
  font-size: .68rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; opacity: .68;
  margin-right: 6px; align-self: center;
}
.vic-ev-ids .ev-chip {
  display: inline-flex; align-items: center;
  padding: 3px 9px; border-radius: 999px;
  border: 1px solid var(--vic-line); background: #ffffff;
  font-size: .72rem; font-weight: 600;
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
}
.vic-ev-ids .ev-empty {
  font-size: .8rem; opacity: .6; align-self: center; font-style: italic;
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

/* ── Limitations list ──────────────────────────────────────────────────── */
.vic-lim {
  position: relative; padding-left: 18px; margin-bottom: 6px;
  font-size: .84rem; opacity: .82; line-height: 1.5;
}
.vic-lim::before {
  content: "•"; position: absolute; left: 2px;
  color: var(--vic-teal); font-weight: 700;
}

/* ── Unlinked assumptions chip strip ───────────────────────────────────── */
.vic-unlinked {
  display: flex; flex-wrap: wrap; gap: 6px;
  margin: 6px 0 14px;
}
.vic-unlinked .chip {
  display: inline-flex; align-items: center;
  padding: 5px 12px; border-radius: 999px;
  border: 1px solid rgba(220,38,38,.32);
  background: rgba(220,38,38,.06);
  color: var(--vic-bad);
  font-size: .76rem; font-weight: 600;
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


def source_card(label: str, value: str, meta: str, tone: str = "neutral") -> str:
    return (
        f'<div class="vic-source {tone}">'
        f'<div class="src-lbl">{html.escape(label)}</div>'
        f'<div class="src-val">{html.escape(value)}</div>'
        f'<div class="src-meta">{html.escape(meta)}</div>'
        f'</div>'
    )


def evidence_ids_strip(ids: list[str]) -> None:
    if ids:
        inner = "".join(
            f'<span class="ev-chip">{html.escape(str(i))}</span>' for i in ids
        )
    else:
        inner = '<span class="ev-empty">No evidence IDs in the market report.</span>'
    st.markdown(
        f'<div class="vic-ev-ids">'
        f'<span class="ev-lbl">Evidence IDs</span>'
        f'{inner}'
        f'</div>',
        unsafe_allow_html=True,
    )


def build_findings_chart(findings: list[dict]) -> alt.Chart | None:
    """Count findings by assumption → relation. Schema-tolerant."""
    if not findings:
        return None
    df = pd.DataFrame(findings)
    if "assumption" not in df.columns:
        return None
    if "relation" not in df.columns:
        df["relation"] = "declared"
    grouped = (
        df.groupby(["assumption", "relation"]).size()
        .reset_index(name="count")
    )
    return (
        alt.Chart(grouped)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("assumption:N", title=None,
                    sort=alt.SortField("count", order="descending"),
                    axis=alt.Axis(labelLimit=260, labelFontWeight=600)),
            x=alt.X("count:Q", title="Findings"),
            color=alt.Color(
                "relation:N",
                scale=alt.Scale(scheme="tealblues"),
                legend=alt.Legend(title="Relation", orient="bottom",
                                  labelFontWeight=600),
            ),
            tooltip=[
                alt.Tooltip("assumption:N", title="Assumption"),
                alt.Tooltip("relation:N", title="Relation"),
                alt.Tooltip("count:Q", title="Findings"),
            ],
        )
        .properties(height=max(220, 34 * grouped["assumption"].nunique() + 60),
                    title="Findings by assumption")
        .configure_view(strokeOpacity=0)
    )


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT — scope in-memory results to the selected venture
# ══════════════════════════════════════════════════════════════════════════════
_vic_db, _vic_project_id = project_picker()

if switched(st.session_state.get("vic_assumption_active_project"), _vic_project_id):
    st.session_state.pop("vic_reconciliation", None)
    st.session_state.pop("vic_assumption_result_project", None)
    st.session_state.pop("vic_assumption_editor", None)
    st.session_state["vic_assumption_active_project"] = _vic_project_id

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
    "GAGS-VIC · Phase 3",
    "Assumption reconciliation",
    "Trace financial assumptions to market observations, flag contradictions, "
    "and expose unsupported commercial claims.",
)

chip_row(
    "Evidence → assumptions",
    "Source-traceable",
    "Reproducible exports",
    "WCAG 2.2 AA aligned",
)

# ── Advisory: only mark comparable when units, geography, periods align ──
st.warning(
    "A source link or a declared supporting value **does not prove an "
    "assumption**. Only mark *comparable* when currency, units, period, and "
    "population are genuinely aligned."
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
# 01 · LOAD SOURCE REPORTS
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Load source reports",
    "Use exported JSON reports from the financial and market evidence "
    "workspaces, or load the saved reports for the selected venture.",
)
a, b = st.columns(2)
with a:
    fin_file = st.file_uploader(
        "Upload Phase 1 financial report JSON",
        type="json", key="vic_fin3",
    )
with b:
    market_file = st.file_uploader(
        "Upload Phase 2 market evidence report JSON",
        type="json", key="vic_market3",
    )

_saved_sources = (
    current_reports(_vic_db, _vic_project_id) if _vic_project_id else {}
)
_use_saved = (
    bool(_saved_sources.get("financial") and _saved_sources.get("market"))
    and st.checkbox(
        "Use saved financial and market reports from selected venture",
        value=True,
    )
)


# ══════════════════════════════════════════════════════════════════════════════
# 02 · MAP EVIDENCE TO ASSUMPTIONS
# ══════════════════════════════════════════════════════════════════════════════
if (fin_file and market_file) or _use_saved:
    try:
        financial = _saved_sources["financial"] if _use_saved else json.load(fin_file)
        market = _saved_sources["market"] if _use_saved else json.load(market_file)
        ids = [r["evidence_id"] for r in market.get("evidence", [])]

        # ── Source summary cards ──────────────────────────────────────────
        product_name = financial.get("product", "Unknown")
        source_tone = "good" if _use_saved else "warn"
        source_origin = "Saved workspace report" if _use_saved else "Uploaded JSON"
        st.markdown(
            f'<div class="vic-sources">'
            + source_card("Product", product_name, "From financial report",
                          "neutral")
            + source_card("Source", source_origin,
                          "Financial + market reports linked", source_tone)
            + '</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            f"**Financial assumptions:** {', '.join(ASSUMPTION_DIMENSIONS)}"
        )
        evidence_ids_strip(ids)

        section(
            "02",
            "Map evidence to assumptions",
            "Only declare comparability when units, geography, periods, and "
            "populations align.",
        )

        link_cols = ["assumption", "evidence_id", "relation", "comparable", "note"]
        upload_links = st.file_uploader(
            "Optional links CSV", type="csv", key="vic_links3",
        )
        if upload_links:
            table = pd.read_csv(upload_links).fillna("")
        else:
            table = pd.DataFrame(columns=link_cols)

        edited = st.data_editor(
            table, num_rows="dynamic", use_container_width=True,
            key="vic_links_editor",
        )

        c1, c2 = st.columns(2)
        with c1:
            tolerance = st.number_input(
                "Numeric difference tolerance (fraction)",
                min_value=0.0, max_value=1.0, value=0.15, step=0.05,
                help="Relative difference above which a numeric claim is "
                     "treated as a conflict.",
            )
        with c2:
            age = st.number_input(
                "Maximum evidence age (days)",
                min_value=0, value=365, step=30,
                help="Observations older than this are flagged as stale.",
            )

        if st.button(
            "Reconcile evidence",
            type="primary",
            use_container_width=True,
            disabled=not bool(_vic_project_id),
        ):
            links = []
            for row in edited.to_dict(orient="records"):
                if not any(str(v).strip() for v in row.values()):
                    continue
                comparable = row.get("comparable", False)
                if isinstance(comparable, str):
                    comparable = comparable.strip().lower() in (
                        "true", "1", "yes"
                    )
                links.append({
                    "assumption": str(row.get("assumption", "")).strip(),
                    "evidence_id": str(row.get("evidence_id", "")).strip(),
                    "relation": str(row.get("relation", "")).strip().lower(),
                    "comparable": bool(comparable),
                    "note": str(row.get("note", "")),
                })
            st.session_state["vic_reconciliation"] = reconcile_assumptions(
                financial, market, links,
                tolerance=tolerance, max_age_days=int(age),
            )
            st.session_state["vic_assumption_result_project"] = _vic_project_id
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        st.error(f"Input error: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# 03 · RECONCILIATION FINDINGS
# ══════════════════════════════════════════════════════════════════════════════
if not belongs(
    st.session_state.get("vic_reconciliation"),
    _vic_project_id,
    st.session_state.get("vic_assumption_result_project"),
):
    st.markdown(
        '<div class="vic-empty" style="margin-top:1rem;">'
        '<h4>No reconciliation yet</h4>'
        '<p>Load the financial and market reports above, map evidence to '
        'assumptions, and select <strong>Reconcile evidence</strong> to '
        'generate findings.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

report = st.session_state["vic_reconciliation"]
findings = report.get("findings") or []
unlinked = report.get("assumption_coverage", {}).get("unlinked", []) or []

section(
    "03",
    "Reconciliation findings",
    "Conflicts and unsupported assumptions require investigation, not "
    "automatic approval.",
)

decision_gate_badge(report["decision_gate"])

# ── KPI row ────────────────────────────────────────────────────────────────
r1 = st.columns(3)
with r1[0]:
    kpi_card(
        "Conflicting links",
        str(report["conflict_count"]),
        "Numeric contradictions or misaligned comparability",
        tone="bad" if report["conflict_count"] > 0 else "good",
    )
with r1[1]:
    kpi_card(
        "Qualified links",
        str(report["qualified_link_count"]),
        "Links marked comparable with aligned units",
        tone="good" if report["qualified_link_count"] > 0 else "neutral",
    )
with r1[2]:
    kpi_card(
        "Unlinked assumptions",
        str(len(unlinked)),
        "Financial assumptions with no supporting evidence",
        tone="warn" if unlinked else "good",
    )

# ── Unlinked assumptions strip ────────────────────────────────────────────
st.markdown(
    '<div class="vic-chart-title">Unlinked financial assumptions</div>',
    unsafe_allow_html=True,
)
if unlinked:
    st.markdown(
        '<div class="vic-unlinked">'
        + "".join(f'<span class="chip">{html.escape(str(a))}</span>'
                  for a in unlinked)
        + "</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="vic-success">'
        '<div class="icon">✓</div>'
        '<div class="body">All declared financial assumptions have at least '
        'one linked evidence record.</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ── Tabs: findings, chart, limitations & export ───────────────────────────
tab_find, tab_chart, tab_export = st.tabs(
    ["📋 Findings table", "📊 Findings chart", "🧾 Limitations & export"]
)

# ── TAB · Findings table ─────────────────────────────────────────────────
with tab_find:
    if findings:
        st.dataframe(
            pd.DataFrame(findings),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Findings are the reconciliation engine's interpretation of the "
            "declared links. Each row reflects a single assumption ↔ evidence "
            "pairing, not an independent verification."
        )
    else:
        empty_state(
            "No findings returned",
            "The reconciliation produced no rows for this configuration.",
        )

# ── TAB · Findings chart ─────────────────────────────────────────────────
with tab_chart:
    chart_label(
        "Findings by assumption",
        "Bar length = number of findings · colour = declared relation",
    )
    chart = build_findings_chart(findings)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)
    else:
        st.caption(
            "Chart unavailable — findings do not expose the required "
            "`assumption` column."
        )

# ── TAB · Limitations & export ───────────────────────────────────────────
with tab_export:
    section("04", "Model limitations and export")

    limitations = report.get("limitations") or []
    if limitations:
        st.markdown(
            '<div class="vic-chart-title">Limitations of this reconciliation</div>',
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
        st.caption("No limitations reported for this reconciliation.")

    rule()
    st.download_button(
        "⬇  Download reconciliation JSON",
        export_reconciliation_json(report),
        file_name="gags_vic_reconciliation.json",
        mime="application/json",
        use_container_width=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SAVE ACTION
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Save reconciliation to the venture workspace")
st.caption(
    "Saves a new versioned assumption-reconciliation report against the "
    "selected venture. Earlier versions are retained and never overwritten."
)
save_current_button(
    _vic_db, _vic_project_id, "assumption",
    st.session_state["vic_reconciliation"], "vic_save_assumption",
)