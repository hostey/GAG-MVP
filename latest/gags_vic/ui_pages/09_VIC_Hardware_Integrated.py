"""GAGS-VIC — hardware-specific integrated decision screening workbench.

Aligned to:
  • ICAEW Financial Modelling Code (evidence separated from derived output)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding, contrast, focus states)
  • Reproducible audit export
  • Explicit module compatibility labelling (hardware vs subscription)

Design system: imported from gags_ui_styles. Page-specific CSS covers only
the decision-gate banner, module coverage grid with compatibility badges,
blocker cards, limitations list, and the save section.

Drop-in replacement for pages/09_VIC_Hardware_Integrated.py.
"""
from __future__ import annotations

import html
import json

import streamlit as st

from gags_ui_styles import (
    chip_row, empty_state, group, hero, inject, kpi_card, rule,
)
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.hardware_integration import integrate_saved_hardware

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GAGS | Hardware Integrated Intelligence", layout="wide",
)
inject()  # shared design system: tokens, hero, cards, widget overrides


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
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 10px;
  margin: 8px 0 14px;
}
.vic-module {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  display: flex; align-items: flex-start; gap: 12px;
}
.vic-module .m-icon {
  width: 28px; height: 28px; border-radius: 8px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .85rem;
}
.vic-module.present.compatible {
  border-color: rgba(5,150,105,.36);
  background: rgba(5,150,105,.06);
}
.vic-module.present.compatible .m-icon {
  background: rgba(5,150,105,.18); color: var(--vic-good);
}
.vic-module.present.incompatible {
  border-color: rgba(217,119,6,.36);
  background: rgba(217,119,6,.06);
}
.vic-module.present.incompatible .m-icon {
  background: rgba(217,119,6,.18); color: var(--vic-warn);
}
.vic-module.missing {
  border-color: rgba(148,163,184,.32);
  background: rgba(148,163,184,.05);
}
.vic-module.missing .m-icon {
  background: rgba(148,163,184,.18); color: #94a3b8;
}
.vic-module .m-body { flex: 1; min-width: 0; }
.vic-module .m-name {
  font-weight: 700; font-size: .86rem; line-height: 1.2;
  margin-bottom: 4px;
}
.vic-module .m-badges {
  display: flex; flex-wrap: wrap; gap: 5px;
}
.vic-module .m-badge {
  display: inline-flex; align-items: center;
  padding: 2px 8px; border-radius: 999px;
  font-size: .62rem; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  border: 1px solid var(--vic-line); background: rgba(255,255,255,.5);
  opacity: .85;
}
.vic-module.present.compatible .m-badge.status {
  border-color: rgba(5,150,105,.42); color: var(--vic-good);
  background: rgba(5,150,105,.08);
}
.vic-module.present.incompatible .m-badge.status {
  border-color: rgba(217,119,6,.42); color: var(--vic-warn);
  background: rgba(217,119,6,.08);
}
.vic-module.missing .m-badge.status {
  border-color: rgba(148,163,184,.42); color: #64748b;
  background: rgba(148,163,184,.10);
}
.vic-module .m-badge.compat.ok {
  border-color: rgba(5,150,105,.32); color: var(--vic-good);
}
.vic-module .m-badge.compat.not-ok {
  border-color: rgba(217,119,6,.32); color: var(--vic-warn);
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

/* ── Saved banner ──────────────────────────────────────────────────────── */
.vic-saved-banner {
  display: flex; align-items: center; gap: 14px;
  padding: 14px 18px; border-radius: 12px;
  border: 1px solid rgba(5,150,105,.32);
  background: rgba(5,150,105,.07);
  margin: 10px 0;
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
        f'<div class="label">Hardware decision gate</div>'
        f'<div class="value">{html.escape(str(text))}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def module_card(name: str, item: dict) -> str:
    """Module coverage card with hardware-compatibility badge."""
    present = bool(item.get("present"))
    compatible = bool(item.get("compatible", True))

    if present and compatible:
        cls = "present compatible"
        sym = "✓"
        status_label = "Present"
        compat_label = "Hardware-compatible"
        compat_cls = "ok"
    elif present and not compatible:
        cls = "present incompatible"
        sym = "!"
        status_label = "Present"
        compat_label = "Not validated for hardware"
        compat_cls = "not-ok"
    else:
        cls = "missing"
        sym = "○"
        status_label = "Missing"
        compat_label = "—"
        compat_cls = ""

    compat_html = (
        f'<span class="m-badge compat {compat_cls}">{html.escape(compat_label)}</span>'
        if present else ""
    )

    return (
        f'<div class="vic-module {cls}">'
        f'<div class="m-icon">{sym}</div>'
        f'<div class="m-body">'
        f'<div class="m-name">{html.escape(name.title())}</div>'
        f'<div class="m-badges">'
        f'<span class="m-badge status">{status_label}</span>'
        f'{compat_html}'
        f'</div>'
        f'</div>'
        f'</div>'
    )


def money(value, currency: str) -> str:
    if isinstance(value, (int, float)):
        return f"{currency} {value:,.0f}".strip()
    return "—"


# ══════════════════════════════════════════════════════════════════════════════
# PROJECT CONTEXT
# ══════════════════════════════════════════════════════════════════════════════
db, pid = project_picker(key="vic_hardware_integrated_project")


# ══════════════════════════════════════════════════════════════════════════════
# HERO + CHIPS
# ══════════════════════════════════════════════════════════════════════════════
hero(
    "GAGS-VIC · Hardware integrated",
    "Hardware integrated intelligence",
    "Management screening for hardware and one-time product ventures. Evidence "
    "gaps remain visible, and screening is not investment approval.",
)

chip_row(
    "Hardware-specific",
    "Module compatibility checked",
    "Reproducible audit export",
    "WCAG 2.2 AA aligned",
)

# ── Active venture context card ────────────────────────────────────────────
if not pid:
    st.warning("Select an active venture in the sidebar to run hardware screening.")
    st.stop()
else:
    try:
        from gags_platform.workspace import get_project
        _project = get_project(db, pid)
        if _project:
            st.markdown(
                f'<div class="vic-ctx">'
                f'<div class="ctx-item">'
                f'<span class="ctx-lbl">Active venture</span>'
                f'<span class="ctx-val">{html.escape(_project["name"])}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    except Exception:
        pass  # Optional context — screening still works without it


# ══════════════════════════════════════════════════════════════════════════════
# 01 · RUN ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════════
section(
    "01",
    "Run hardware assessment",
    "Screens the saved hardware reports for the selected venture. Nothing is "
    "written to the workspace unless you explicitly save the result below.",
)

if st.button(
    "Assess saved hardware venture",
    type="primary",
    use_container_width=True,
):
    try:
        _, result = integrate_saved_hardware(db, pid)
        st.session_state[f"hardware_integrated_{pid}"] = result
    except (ValueError, TypeError, KeyError) as exc:
        st.session_state.pop(f"hardware_integrated_{pid}", None)
        st.error(str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
result = st.session_state.get(f"hardware_integrated_{pid}")

if not result:
    st.markdown(
        '<div class="vic-empty" style="margin-top:1rem;">'
        '<h4>No hardware screening yet</h4>'
        '<p>Select <strong>Assess saved hardware venture</strong> above to '
        'generate the integrated hardware screening. The result is held in '
        'this session until you save it to the workspace.</p>'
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
    "investment approval. Hardware-specific module compatibility is checked "
    "independently of coverage.",
)

decision_gate_banner(result["gate"])

# ── KPI row ────────────────────────────────────────────────────────────────
m = result["metrics"]
currency = result["currency"]
issues = result.get("issues") or []

npv = m.get("npv")
contribution = m.get("contribution_per_unit")
min_cash = m.get("minimum_cash")

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card(
        "Scenario NPV",
        money(npv, currency),
        "Discounted at the stated annual rate",
        tone=(
            "good" if isinstance(npv, (int, float)) and npv > 0 else
            "bad" if isinstance(npv, (int, float)) else
            "neutral"
        ),
    )
with c2:
    kpi_card(
        "Unit contribution",
        money(contribution, currency),
        "Selling price less variable costs",
    )
with c3:
    kpi_card(
        "Minimum cash",
        money(min_cash, currency),
        "Lowest projected liquidity point",
        tone=(
            "bad" if isinstance(min_cash, (int, float)) and min_cash < 0 else
            "good" if isinstance(min_cash, (int, float)) else
            "neutral"
        ),
    )
with c4:
    kpi_card(
        "Issues to resolve",
        str(len(issues)),
        "See Decision issues tab",
        tone="bad" if issues else "good",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Tabs: coverage, issues, export
# ══════════════════════════════════════════════════════════════════════════════
tab_cov, tab_issues, tab_export = st.tabs(
    ["📊 Evidence coverage", "⚠️ Decision issues", "🧾 Limitations & export"]
)


# ══════════════════════════════════════════════════════════════════════════════
# 03 · EVIDENCE COVERAGE
# ══════════════════════════════════════════════════════════════════════════════
with tab_cov:
    section(
        "03",
        "Evidence coverage",
        "Each module is checked for presence and — where relevant — for "
        "hardware compatibility. A module can be present yet fail compatibility.",
    )

    modules = result.get("modules") or {}
    if modules:
        st.markdown(
            '<div class="vic-modules">'
            + "".join(module_card(name, item) for name, item in modules.items())
            + '</div>',
            unsafe_allow_html=True,
        )

        present_count = sum(1 for v in modules.values() if v.get("present"))
        compatible_count = sum(
            1 for v in modules.values()
            if v.get("present") and v.get("compatible", True)
        )
        incompatible = [
            name for name, v in modules.items()
            if v.get("present") and not v.get("compatible", True)
        ]

        st.caption(
            f"**{present_count} of {len(modules)}** modules present · "
            f"**{compatible_count}** hardware-compatible. "
            "Missing or incompatible modules do not clear the corresponding "
            "risk."
        )

        if incompatible:
            st.warning(
                f"Modules present but **not validated for hardware**: "
                f"{', '.join(n.title() for n in incompatible)}. Consider "
                "whether these should block the screening gate."
            )
    else:
        empty_state(
            "No module coverage returned",
            "The hardware integration engine did not report module-level "
            "coverage for this assessment.",
        )


# ══════════════════════════════════════════════════════════════════════════════
# 04 · DECISION ISSUES
# ══════════════════════════════════════════════════════════════════════════════
with tab_issues:
    section(
        "04",
        "Decision issues",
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
            '<div class="body">No issues flagged by implemented hardware '
            'screening rules. <strong>Independent verification and human '
            'approval remain necessary.</strong></div>'
            '</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 05 · LIMITATIONS & EXPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_export:
    section(
        "05",
        "Limitations and export",
        "Review methodology limitations before treating the screening as a "
        "decision.",
    )

    limitations = result.get("limitations") or []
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
        st.caption("No methodology limitations reported for this screening.")

    rule()
    st.download_button(
        "⬇  Download screening JSON",
        json.dumps(result, indent=2, ensure_ascii=False),
        file_name="gags_hardware_integrated.json",
        mime="application/json",
        use_container_width=True,
    )

    with st.expander("View raw screening payload"):
        st.json(result)


# ══════════════════════════════════════════════════════════════════════════════
# 06 · SAVE ACTION
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Save screening to the venture workspace")
st.caption(
    "Saves a new versioned hardware-specific integrated report against the "
    "selected venture. Earlier versions are retained and never overwritten."
)

if st.button(
    "Save screening to venture",
    type="primary",
    use_container_width=True,
    key=f"hardware_save_{pid}",
):
    try:
        rid, _ = integrate_saved_hardware(db, pid, save=True)
        st.markdown(
            f'<div class="vic-saved-banner">'
            f'<div class="icon">✓</div>'
            f'<div class="body">'
            f'<div class="title">Saved hardware screening to venture</div>'
            f'<div class="sub">Report ID: '
            f'<code>{html.escape(rid[:8])}</code> — new version created, '
            f'earlier versions retained.</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    except (ValueError, TypeError, KeyError) as exc:
        st.error(str(exc))