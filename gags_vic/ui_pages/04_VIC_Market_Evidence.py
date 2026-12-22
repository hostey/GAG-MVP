"""GAGS-VIC Phase 2 — market evidence intake and validation workspace.

Aligned to:
  • ICAEW Financial Modelling Code (evidence separated from derived output)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • ISO 4217 + BCP 47 locale-aware formatting
  • Source-traceable evidence provenance (SHA-256)

Design system: imported from gags_ui_styles. Page-specific CSS covers only
the evidence-register hint card, the coverage chart container, styled
warning list, and the SHA-256 block.

Drop-in replacement for pages/04_VIC_Market_Evidence.py.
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
from gags_vic_market_intelligence import (
    MarketEvidence, assess_market_evidence, export_market_json,
    REQUIRED_DIMENSIONS, ALLOWED_KINDS, ALLOWED_STRENGTH,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="GAGS | Market Evidence", layout="wide")
inject()  # shared design system: tokens, hero, cards, widget overrides

# Workflow integration — imported after set_page_config
from gags_vic.workflow.project_context import project_picker, save_current_button
from gags_vic.workflow.report_service import current_reports
from gags_vic.workflow.assessment_context import (
    switched, belongs, product_for_project,
)
from gags_platform.workspace import get_project


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SPECIFIC CSS — evidence-register hint, coverage container, SHA block,
# styled warning list, compact context card.
# Everything else comes from inject().
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Evidence-register hint card (dimensions / kinds / strengths) ─────── */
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

/* ── SHA-256 block ─────────────────────────────────────────────────────── */
.vic-sha {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line);
  background: var(--vic-soft);
  margin: 10px 0 14px;
}
.vic-sha .sha-label {
  font-size: .68rem; letter-spacing: .1em; text-transform: uppercase;
  font-weight: 700; opacity: .68; margin-bottom: 5px;
}
.vic-sha .sha-value {
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: .82rem; font-weight: 600; letter-spacing: .02em;
  word-break: break-all; opacity: .88;
}

/* ── Success banner (all dimensions covered) ───────────────────────────── */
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
                            "unviable", "insufficient", "weak")):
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


def coverage_counts(coverage: dict) -> dict[str, int]:
    """Best-effort record count per dimension, tolerant of dict or bool values."""
    out: dict[str, int] = {}
    for dim, val in (coverage or {}).items():
        if isinstance(val, dict):
            for key in ("count", "records", "observations", "n"):
                if key in val and isinstance(val[key], (int, float)):
                    out[dim] = int(val[key])
                    break
            else:
                out[dim] = 1 if any(bool(x) for x in val.values()) else 0
        else:
            out[dim] = 1 if bool(val) else 0
    return out


def build_coverage_chart(coverage: dict) -> alt.Chart | None:
    items = coverage_counts(coverage)
    if not items:
        return None
    df = pd.DataFrame([
        {
            "dimension": dim,
            "records": count,
            "required": dim in REQUIRED_DIMENSIONS,
        }
        for dim, count in items.items()
    ])
    df["_sort"] = df["required"].astype(int) * 1000 + df["records"]
    sorted_dims = df.sort_values("_sort", ascending=False)["dimension"].tolist()

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("dimension:N", sort=sorted_dims, title=None,
                    axis=alt.Axis(labelLimit=260, labelFontWeight=600)),
            x=alt.X("records:Q", title="Observations captured",
                    axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "required:N",
                scale=alt.Scale(domain=[True, False],
                                range=["#14b8a6", "#94a3b8"]),
                legend=alt.Legend(title="Required dimension",
                                  orient="bottom", labelFontWeight=600),
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Dimension"),
                alt.Tooltip("records:Q", title="Records"),
                alt.Tooltip("required:N", title="Required"),
            ],
        )
        .properties(height=max(240, 34 * len(df) + 60),
                    title="Evidence coverage by dimension")
        .configure_view(strokeOpacity=0)
    )


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT — scope in-memory results to the selected venture
# ══════════════════════════════════════════════════════════════════════════════
_vic_db, _vic_project_id = project_picker()

if switched(st.session_state.get("vic_market_active_project"), _vic_project_id):
    st.session_state.pop("vic_market_result", None)
    st.session_state.pop("vic_market_result_project", None)
    st.session_state.pop("vic_market_editor", None)
    st.session_state["vic_market_active_project"] = _vic_project_id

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
    "GAGS-VIC · Phase 2",
    "Market evidence workspace",
    "Organize customer, price, cost, and distribution observations into a "
    "source-traceable market evidence register.",
)

chip_row(
    "Evidence register",
    "Source-traceable",
    "Self-declared strength",
    "WCAG 2.2 AA aligned",
)

st.info(
    "Use independently collected interviews, supplier quotes, market reports, "
    "and transaction evidence. **Do not enter private customer information.**"
)

# ── Project context card ───────────────────────────────────────────────────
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
# 01 · PROJECT CONTEXT
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Project context",
    "Identify the product whose market evidence is being evaluated.",
)

product = st.text_input(
    "Product name",
    value=product_for_project(
        _vic_saved, _vic_project["name"] if _vic_project else ""
    ),
    help="Must match the Phase 1 financial report if linked.",
)


# ══════════════════════════════════════════════════════════════════════════════
# 02 · EVIDENCE REGISTER
# ══════════════════════════════════════════════════════════════════════════════
section(
    "02",
    "Evidence register",
    "Upload a CSV or add dated, individually attributable observations.",
)
st.caption(
    "Enter one row per independent source or observation. **Source** can be a "
    "URL, report identifier, or internal document reference. **Strength** is "
    "self-declared and not independently verified."
)

columns = [
    "evidence_id", "dimension", "kind", "claim", "source", "observed_on",
    "strength", "sample_size", "supporting_value", "currency", "limitations",
]
example = pd.DataFrame(columns=columns)

upload = st.file_uploader("Upload evidence CSV (optional)", type=["csv"])
if upload is not None:
    try:
        example = pd.read_csv(upload).fillna("")
    except Exception as exc:
        st.error(f"CSV could not be read: {exc}")

rows = st.data_editor(
    example,
    num_rows="dynamic",
    use_container_width=True,
    key="vic_market_editor",
)

# Styled hint card — replaces the three comma-joined captions
st.markdown(
    f'<div class="vic-registry-hint">'
    f'<div class="rh-row">'
    f'<span class="rh-lbl">Dimensions</span>'
    f'<span class="rh-vals">{html.escape(", ".join(REQUIRED_DIMENSIONS))} '
    f'— other dimensions are permitted but do not satisfy core coverage.</span>'
    f'</div>'
    f'<div class="rh-row">'
    f'<span class="rh-lbl">Kinds</span>'
    f'<span class="rh-vals">{html.escape(", ".join(ALLOWED_KINDS))}</span>'
    f'</div>'
    f'<div class="rh-row">'
    f'<span class="rh-lbl">Strengths</span>'
    f'<span class="rh-vals">{html.escape(", ".join(ALLOWED_STRENGTH))}</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# 03 · LINK AND EVALUATE
# ══════════════════════════════════════════════════════════════════════════════
section(
    "03",
    "Link and evaluate",
    "Optionally attach a Phase 1 financial report before assessment. If not "
    "attached, the saved financial report for the selected venture is used.",
)

financial_upload = st.file_uploader(
    "Optional Phase 1 financial report JSON", type=["json"],
)

if st.button(
    "Assess evidence",
    type="primary",
    use_container_width=True,
    disabled=not bool(_vic_project_id),
):
    try:
        evidence = []
        for row in rows.to_dict(orient="records"):
            def val(k):
                v = row.get(k, "")
                return "" if pd.isna(v) else str(v).strip()

            if not any(val(k) for k in columns):
                continue
            size = val("sample_size")
            numeric = val("supporting_value")
            evidence.append(
                MarketEvidence(
                    evidence_id=val("evidence_id"),
                    dimension=val("dimension"),
                    kind=val("kind"),
                    claim=val("claim"),
                    source=val("source"),
                    observed_on=val("observed_on"),
                    strength=val("strength"),
                    sample_size=int(size) if size else 0,
                    supporting_value=float(numeric) if numeric else None,
                    currency=val("currency") or None,
                    limitations=val("limitations"),
                )
            )
        financial = (
            json.load(financial_upload) if financial_upload is not None
            else (
                current_reports(_vic_db, _vic_project_id).get("financial")
                if _vic_project_id else None
            )
        )
        st.session_state["vic_market_result"] = assess_market_evidence(
            product, evidence, financial,
        )
        st.session_state["vic_market_result_project"] = _vic_project_id
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        st.error(str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# 04 · EVIDENCE ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════════
if not belongs(
    st.session_state.get("vic_market_result"),
    _vic_project_id,
    st.session_state.get("vic_market_result_project"),
):
    st.markdown(
        '<div class="vic-empty" style="margin-top:1rem;">'
        '<h4>No market evidence assessment yet</h4>'
        '<p>Complete the evidence register above and select '
        '<strong>Assess evidence</strong> to generate the market assessment.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

result = st.session_state["vic_market_result"]
coverage = result["dimension_coverage"]

# Preserve the original "populated" computation semantics exactly
populated = sum(
    bool(v) and (not isinstance(v, dict) or any(bool(x) for x in v.values()))
    for v in coverage.values()
)

section(
    "04",
    "Evidence assessment",
    "Review coverage, warnings, and provenance before exporting. Screening "
    "results are conditional on the declared evidence.",
)

decision_gate_badge(result["market_gate"])

# ── KPI row ────────────────────────────────────────────────────────────────
r1 = st.columns(3)
with r1[0]:
    kpi_card(
        "Required dimensions",
        str(len(REQUIRED_DIMENSIONS)),
        "Core coverage targets",
    )
with r1[1]:
    kpi_card(
        "Dimensions with records",
        str(populated),
        f"of {len(REQUIRED_DIMENSIONS)} required",
        tone="good" if populated >= len(REQUIRED_DIMENSIONS) else "warn",
    )
with r1[2]:
    kpi_card(
        "Assessment warnings",
        str(len(result.get("warnings") or [])),
        "See Warnings tab for detail",
        tone="good" if not result.get("warnings") else "warn",
    )

# ── Tabs: coverage, warnings, provenance ──────────────────────────────────
tab_cov, tab_warn, tab_prov = st.tabs(
    ["📊 Coverage", "⚠️ Warnings", "🧾 Provenance & export"]
)

# ── TAB · Coverage ────────────────────────────────────────────────────────
with tab_cov:
    chart_label(
        "Evidence coverage by dimension",
        "Required dimensions highlighted · non-required dims shown in grey",
    )
    chart = build_coverage_chart(coverage)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)
    else:
        st.caption("No coverage data returned for this assessment.")

    all_covered = populated >= len(REQUIRED_DIMENSIONS)
    if all_covered:
        st.markdown(
            '<div class="vic-success">'
            '<div class="icon">✓</div>'
            '<div class="body">All required dimensions have records. '
            'This is coverage, not validation — see Warnings and Provenance.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with st.expander("View coverage table"):
        st.dataframe(
            pd.DataFrame.from_dict(coverage, orient="index"),
            use_container_width=True,
        )

# ── TAB · Warnings ────────────────────────────────────────────────────────
with tab_warn:
    warnings = result.get("warnings") or []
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

# ── TAB · Provenance & export ─────────────────────────────────────────────
with tab_prov:
    chart_label("Evidence SHA-256", "Reproducibility fingerprint of the submitted register")
    st.markdown(
        f'<div class="vic-sha">'
        f'<div class="sha-label">SHA-256</div>'
        f'<div class="sha-value">{html.escape(result["evidence_sha256"])}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "The SHA-256 hash is derived from the submitted evidence register. Any "
        "change to the evidence produces a different hash and therefore a "
        "different saved assessment version."
    )
    rule()
    st.download_button(
        "⬇  Download market evidence JSON",
        export_market_json(result),
        file_name="gags_vic_market_evidence.json",
        mime="application/json",
        use_container_width=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SAVE ACTION
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Save market assessment to the venture workspace")
st.caption(
    "Saves a new versioned market report against the selected venture. Earlier "
    "versions are retained and never overwritten."
)
save_current_button(
    _vic_db, _vic_project_id, "market",
    st.session_state["vic_market_result"], "vic_save_market",
)