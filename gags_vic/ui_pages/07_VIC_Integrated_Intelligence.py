"""GAGS-VIC · Integrated commercial intelligence workspace.

Aligned to:
  • ICAEW Financial Modelling Code (evidence separated from derived output)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • Source-report hash provenance
  • Explicit module-coverage gating (missing ≠ absent risk)

Design system: imported from gags_ui_styles. Page-specific CSS covers only
the decision-gate badge, module-coverage grid, blocker cards, styled warning
list, and the audit note.

Drop-in replacement for pages/07_VIC_Integrated_Intelligence.py.
"""
from __future__ import annotations

import html
import json

import streamlit as st

from gags_ui_styles import (
    chip_row, empty_state, group, hero, inject, kpi_card, rule,
)
from gags_vic_integrated_assessment import (
    integrate_assessment, export_integrated_json,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GAGS-VIC | Integrated Intelligence", layout="wide",
)
inject()  # shared design system: tokens, hero, cards, widget overrides

# Workflow integration — imported after set_page_config
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.report_service import current_reports, integrate_saved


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

/* ── Decision gate banner (large) ──────────────────────────────────────── */
.vic-gate-lg {
  display: flex; align-items: flex-start; gap: 14px;
  padding: 18px 22px; border-radius: 14px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  margin: .4rem 0 1rem;
}
.vic-gate-lg .dot {
  width: 12px; height: 12px; border-radius: 50%;
  background: currentColor; flex-shrink: 0; margin-top: 7px;
  box-shadow: 0 0 0 5px rgba(148,163,184,.20);
}
.vic-gate-lg .body { flex: 1; min-width: 0; }
.vic-gate-lg .label {
  font-size: .68rem; letter-spacing: .11em; text-transform: uppercase;
  opacity: .72; font-weight: 700; margin-bottom: 4px;
}
.vic-gate-lg .value {
  font-size: 1rem; font-weight: 800; line-height: 1.4;
}
.vic-gate-lg.good {
  color: var(--vic-good);
  border-color: rgba(5,150,105,.42);
  background: rgba(5,150,105,.10);
}
.vic-gate-lg.warn {
  color: var(--vic-warn);
  border-color: rgba(217,119,6,.42);
  background: rgba(217,119,6,.10);
}
.vic-gate-lg.bad {
  color: var(--vic-bad);
  border-color: rgba(220,38,38,.42);
  background: rgba(220,38,38,.10);
}

/* ── Module coverage grid ──────────────────────────────────────────────── */
.vic-modules {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 10px;
  margin: 8px 0 14px;
}
.vic-module {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  display: flex; align-items: center; gap: 12px;
}
.vic-module .m-icon {
  width: 28px; height: 28px; border-radius: 8px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .85rem;
}
.vic-module.present {
  border-color: rgba(5,150,105,.36);
  background: rgba(5,150,105,.06);
}
.vic-module.present .m-icon {
  background: rgba(5,150,105,.18); color: var(--vic-good);
}
.vic-module.missing {
  border-color: rgba(148,163,184,.32);
  background: rgba(148,163,184,.05);
}
.vic-module.missing .m-icon {
  background: rgba(148,163,184,.18); color: #94a3b8;
}
.vic-module .m-body { min-width: 0; }
.vic-module .m-name {
  font-weight: 700; font-size: .86rem; line-height: 1.2;
  margin-bottom: 2px;
}
.vic-module .m-status {
  font-size: .68rem; letter-spacing: .06em; text-transform: uppercase;
  opacity: .68; font-weight: 700;
}

/* ── Blocker list ──────────────────────────────────────────────────────── */
.vic-blocker {
  position: relative; padding: 13px 16px 13px 44px;
  border-radius: 10px;
  border: 1px solid rgba(220,38,38,.32);
  background: rgba(220,38,38,.06);
  font-size: .86rem; line-height: 1.5;
  margin-bottom: 8px;
}
.vic-blocker::before {
  content: "!";
  position: absolute; left: 14px; top: 13px;
  width: 22px; height: 22px; border-radius: 50%;
  background: rgba(220,38,38,.20); color: var(--vic-bad);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .82rem;
}

/* ── Success card ──────────────────────────────────────────────────────── */
.vic-success {
  display: flex; align-items: center; gap: 12px;
  padding: 14px 18px; border-radius: 12px;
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
  font-size: .86rem; font-weight: 600; opacity: .92; line-height: 1.45;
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

/* ── Section label (for use inside tabs) ───────────────────────────────── */
.vic-chart-title {
  font-size: .72rem; font-weight: 700; letter-spacing: .09em;
  text-transform: uppercase; opacity: .72; margin: .35rem 0 .55rem;
}

/* ── Audit note ────────────────────────────────────────────────────────── */
.vic-audit {
  display: flex; align-items: flex-start; gap: 12px;
  padding: 13px 16px; border-radius: 12px;
  border: 1px dashed var(--vic-line); background: var(--vic-soft);
  margin: 10px 0;
  font-size: .82rem; opacity: .84; line-height: 1.5;
}
.vic-audit .icon {
  width: 26px; height: 26px; border-radius: 7px; flex-shrink: 0;
  background: rgba(99,102,241,.15); color: var(--vic-indigo);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .82rem;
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


def decision_gate_banner(text: str) -> None:
    t = (text or "").lower()
    if any(k in t for k in ("stop", "reject", "fail", "not viable", "no-go",
                            "unviable", "insufficient", "conflict", "blocked",
                            "issues", "incomplete")):
        cls = "bad"
    elif any(k in t for k in ("proceed", "viable", "pass", "strong",
                              "green", "clear", "ready")):
        cls = "good"
    else:
        cls = "warn"
    st.markdown(
        f'<div class="vic-gate-lg {cls}">'
        f'<span class="dot"></span>'
        f'<div class="body">'
        f'<div class="label">Integrated decision gate</div>'
        f'<div class="value">{html.escape(str(text))}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def module_card(name: str, present: bool) -> str:
    cls = "present" if present else "missing"
    sym = "✓" if present else "○"
    status = "Imported" if present else "Missing"
    return (
        f'<div class="vic-module {cls}">'
        f'<div class="m-icon">{sym}</div>'
        f'<div class="m-body">'
        f'<div class="m-name">{html.escape(name.title())}</div>'
        f'<div class="m-status">{status}</div>'
        f'</div>'
        f'</div>'
    )


def money(value, currency: str) -> str:
    if isinstance(value, (int, float)):
        return f"{currency or ''} {value:,.0f}".strip()
    return "—"


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT
# ══════════════════════════════════════════════════════════════════════════════
_vic_db, _vic_project_id = project_picker()


# ══════════════════════════════════════════════════════════════════════════════
# HERO + CHIPS
# ══════════════════════════════════════════════════════════════════════════════
hero(
    "GAGS-VIC · Integrated",
    "Integrated commercial intelligence",
    "Bring together financial, market, assumption, and competitive evidence "
    "in one reviewable decision workspace.",
)

chip_row(
    "Source-linked screening",
    "Module coverage gating",
    "Reproducible audit export",
    "WCAG 2.2 AA aligned",
)

# ── Active venture context card ────────────────────────────────────────────
if _vic_project_id:
    try:
        from gags_platform.workspace import get_project
        _vic_project = get_project(_vic_db, _vic_project_id)
        if _vic_project:
            st.markdown(
                f'<div class="vic-ctx">'
                f'<div class="ctx-item">'
                f'<span class="ctx-lbl">Active venture</span>'
                f'<span class="ctx-val">{html.escape(_vic_project["name"])}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    except Exception:
        pass  # Active venture display is optional; integration still works


# ══════════════════════════════════════════════════════════════════════════════
# 00 · PROJECT-CONNECTED ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════════
section(
    "00",
    "Project-connected assessment",
    "Run directly from reports already saved to your selected venture — no "
    "manual JSON uploads required.",
)

if _vic_project_id:
    if st.button(
        "Run assessment from saved venture reports",
        type="primary",
        use_container_width=True,
        key="vic_integrate_saved",
    ):
        try:
            _report_id, _result = integrate_saved(_vic_db, _vic_project_id)
            st.session_state["vic_integrated_report"] = _result
            st.success(
                f"Integrated report saved to project as version "
                f"`{_report_id[:8]}`."
            )
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Project integration rejected: {exc}")
else:
    st.caption(
        "Select a venture in the sidebar to enable project-connected "
        "integration, or import individual reports below."
    )


# ══════════════════════════════════════════════════════════════════════════════
# 01 · IMPORT ASSESSMENT REPORTS
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Import assessment reports",
    "Financial JSON is required. The other reports are optional but their "
    "absence limits the decision gate.",
)

with st.container(border=True):
    a, b = st.columns(2)
    with a:
        financial = st.file_uploader(
            "Phase 1 · Financial report JSON",
            type="json", key="f",
        )
        market = st.file_uploader(
            "Phase 2 · Market evidence JSON",
            type="json", key="m",
        )
    with b:
        reconciliation = st.file_uploader(
            "Phase 3 · Assumption reconciliation JSON",
            type="json", key="r",
        )
        competition = st.file_uploader(
            "Phase 4 · Competitive intelligence JSON",
            type="json", key="c",
        )
    assess = st.button(
        "Generate integrated assessment",
        type="primary",
        use_container_width=True,
    )

if assess:
    if not financial:
        st.error(
            "Upload the Phase 1 financial JSON report to continue."
        )
    else:
        try:
            def read(upload):
                return json.load(upload) if upload else None
            report = integrate_assessment(
                read(financial), read(market),
                read(reconciliation), read(competition),
            )
            st.session_state["vic_integrated_report"] = report
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            st.session_state.pop("vic_integrated_report", None)
            st.error(f"Assessment rejected: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
report = st.session_state.get("vic_integrated_report")

if not report:
    st.markdown(
        '<div class="vic-empty" style="margin-top:1rem;">'
        '<h4>No integrated assessment yet</h4>'
        '<p>Run the assessment from saved venture reports, or upload the '
        'individual reports above and select '
        '<strong>Generate integrated assessment</strong>.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="vic-audit">'
        '<div class="icon">i</div>'
        '<div>Do not treat <strong>missing reports</strong> as evidence that '
        'the corresponding risks are absent. Absent modules simply do not '
        'contribute to the screening result — they do not clear the risk.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# 02 · COMMERCIAL SCREENING
# ══════════════════════════════════════════════════════════════════════════════
section(
    "02",
    "Commercial screening",
    "Economic signals and evidence limitations remain separate from "
    "investment approval.",
)

# ── Product header ────────────────────────────────────────────────────────
st.markdown(
    f'<div style="font-weight:800;font-size:1.15rem;letter-spacing:-.01em;'
    f'margin:6px 0 10px;">{html.escape(str(report["product"]))}</div>',
    unsafe_allow_html=True,
)

decision_gate_banner(report["gate"])

# ── KPI row ────────────────────────────────────────────────────────────────
issues = report.get("issues") or []
report_currency = report.get("currency") or ""
metrics = report.get("metrics") or {}

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card(
        "Modeled NPV",
        money(metrics.get("npv"), report_currency),
        "From Phase 1 financial report",
        tone=(
            "good" if isinstance(metrics.get("npv"), (int, float))
            and metrics["npv"] > 0 else
            "bad" if isinstance(metrics.get("npv"), (int, float)) else
            "neutral"
        ),
    )
with c2:
    kpi_card(
        "Unit contribution",
        money(metrics.get("contribution_per_customer"), report_currency),
        "Price less variable cost",
    )
with c3:
    kpi_card(
        "Minimum cash",
        money(metrics.get("minimum_cash_balance"), report_currency),
        "Lowest projected liquidity point",
        tone=(
            "bad" if isinstance(metrics.get("minimum_cash_balance"), (int, float))
            and metrics["minimum_cash_balance"] < 0 else
            "good" if isinstance(metrics.get("minimum_cash_balance"), (int, float)) else
            "neutral"
        ),
    )
with c4:
    kpi_card(
        "Issues to resolve",
        str(len(issues)),
        "See Decision blockers tab",
        tone="bad" if issues else "good",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Tabs: coverage, blockers, export
# ══════════════════════════════════════════════════════════════════════════════
tab_cov, tab_block, tab_export = st.tabs(
    ["📊 Module coverage", "⚠️ Decision blockers", "🧾 Audit export"]
)


# ══════════════════════════════════════════════════════════════════════════════
# 03 · MODULE COVERAGE
# ══════════════════════════════════════════════════════════════════════════════
with tab_cov:
    section(
        "03",
        "Module coverage",
        "Each included report is checked for internal integrity and product "
        "consistency.",
    )
    modules = report.get("modules") or {}
    if modules:
        st.markdown(
            '<div class="vic-modules">'
            + "".join(
                module_card(name, bool(item.get("present")))
                for name, item in modules.items()
            )
            + '</div>',
            unsafe_allow_html=True,
        )
        present_count = sum(1 for m in modules.values() if m.get("present"))
        st.caption(
            f"**{present_count} of {len(modules)}** modules present. "
            "Missing modules do not contribute evidence to the screening "
            "result — they do not clear the corresponding risk."
        )
    else:
        empty_state(
            "No module coverage returned",
            "The integration engine did not report module-level coverage for "
            "this assessment.",
        )


# ══════════════════════════════════════════════════════════════════════════════
# 04 · DECISION BLOCKERS
# ══════════════════════════════════════════════════════════════════════════════
with tab_block:
    section(
        "04",
        "Decision blockers",
        "Resolve these before requesting human investment review.",
    )
    if issues:
        st.markdown(
            "".join(
                f'<div class="vic-blocker">{html.escape(str(issue))}</div>'
                for issue in issues
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="vic-success">'
            '<div class="icon">✓</div>'
            '<div class="body">No blockers found by implemented screening '
            'rules. <strong>Independent verification and human approval '
            'remain necessary.</strong></div>'
            '</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 05 · AUDIT EXPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_export:
    section(
        "05",
        "Export audit summary",
        "This report includes source-report hashes and the screening rationale.",
    )

    limitations = report.get("limitations") or []
    if limitations:
        st.markdown(
            '<div class="vic-chart-title">Methodology limitations</div>',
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
        st.caption("No limitations reported for this integrated assessment.")

    rule()
    st.download_button(
        "⬇  Download integrated JSON",
        export_integrated_json(report),
        "gags_vic_integrated_report.json",
        "application/json",
        use_container_width=True,
    )

    with st.expander("Review methodology and limitations"):
        if limitations:
            for limitation in limitations:
                st.write("• " + str(limitation))
        else:
            st.caption("No methodology limitations reported.")