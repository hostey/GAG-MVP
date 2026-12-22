"""Single visible Streamlit sidebar entry for all GAGS Venture Intelligence tools.

Design system: imported from gags_ui_styles — do not redeclare tokens or
generic components here. Page-specific CSS (hub bar, tool selector) stays
below; everything else comes from the shared module.
"""
from __future__ import annotations

from pathlib import Path
import ast
import html
import os
import sqlite3

import streamlit as st

from gags_ui_styles import error_card, inject, rule
from gags_vic.workflow.venture_sync import database_path

st.set_page_config(page_title="GAGS | Venture Intelligence", page_icon="📊", layout="wide")
inject()  # shared design system: tokens, hero, chips, cards, widget overrides

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = ROOT / "gags_vic" / "ui_pages"

MODULES = [
    ("Venture Profile", "07_Venture_Profile_Intelligence.py"),
    ("Financial Viability · Subscriptions", "03_Venture_Intelligence.py"),
    ("Financial Viability · Hardware", "08_VIC_Hardware_Financial.py"),
    ("Market Evidence", "04_VIC_Market_Evidence.py"),
    ("Assumption Validation", "05_VIC_Assumption_Validation.py"),
    ("Competitive Intelligence", "06_VIC_Competitive_Intelligence.py"),
    ("Integrated Intelligence · Subscriptions", "07_VIC_Integrated_Intelligence.py"),
    ("Integrated Intelligence · Hardware", "09_VIC_Hardware_Integrated.py"),
    ("Hardware Assumption Evidence", "10_VIC_Hardware_Evidence.py"),
]


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SPECIFIC CSS — centered hub bar + tool selector.
# Everything else (tokens, widget overrides, generic components) comes from
# inject() above.
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Centered hub header ───────────────────────────────────────────────── */
.vic-hub-bar {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 24px 22px 20px;
  border: 1px solid var(--vic-line);
  border-radius: 16px;
  margin: 4px 0 16px;
  background: linear-gradient(120deg, rgba(20,184,166,.10), rgba(99,102,241,.05));
  gap: 14px;
}
.vic-hub-bar .brand {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
}
.vic-hub-bar .brand-mark {
  width: 40px;
  height: 40px;
  border-radius: 11px;
  flex-shrink: 0;
  background: linear-gradient(135deg, var(--vic-teal), var(--vic-indigo));
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-weight: 800;
  font-size: .84rem;
  letter-spacing: .02em;
  box-shadow: 0 8px 20px -12px rgba(20,184,166,.8);
}
.vic-hub-bar .brand-text { text-align: left; }
.vic-hub-bar .brand-text .kicker {
  font-size: .68rem;
  font-weight: 700;
  letter-spacing: .12em;
  text-transform: uppercase;
  opacity: .72;
}
.vic-hub-bar .brand-text .name {
  font-weight: 800;
  font-size: 1.14rem;
  letter-spacing: -.01em;
  line-height: 1.15;
}
.vic-hub-bar .badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 14px;
  border-radius: 999px;
  font-size: .74rem;
  font-weight: 700;
  border: 1px solid var(--vic-line);
  background: rgba(255,255,255,.62);
  font-variant-numeric: tabular-nums;
}
.vic-hub-bar .badge .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--vic-teal);
  box-shadow: 0 0 0 4px rgba(20,184,166,.20);
}
.vic-hub-bar .badge .lbl {
  font-size: .64rem;
  letter-spacing: .1em;
  text-transform: uppercase;
  opacity: .68;
  font-weight: 700;
}

/* ── Tool selector ─────────────────────────────────────────────────────── */
[data-testid="stSelectbox"] label[data-testid="stWidgetLabel"] p {
  font-weight: 700;
  font-size: .76rem;
  letter-spacing: .09em;
  text-transform: uppercase;
  opacity: .82;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  border-radius: 11px !important;
  border-color: var(--vic-line) !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within > div {
  border-color: var(--vic-teal) !important;
  box-shadow: 0 0 0 3px rgba(20,184,166,.2) !important;
}
</style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE LOADER — AST-based set_page_config stripping (unchanged)
# ══════════════════════════════════════════════════════════════════════════════

def without_page_config(path: Path):
    """Execute an existing page with only its top-level set_page_config calls removed.

    Preserves page source unchanged on disk, including its own state and callbacks.
    """
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))

    def is_page_config(node):
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "set_page_config"
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "st"
        )

    tree.body = [node for node in tree.body if not is_page_config(node)]
    ast.fix_missing_locations(tree)
    return compile(tree, str(path), "exec")


# ══════════════════════════════════════════════════════════════════════════════
# HUB HEADER — centered; renders before DB check so the user still sees
# they are inside Venture Intelligence even if the DB is misconfigured.
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="vic-hub-bar">'
    '<div class="brand">'
    '<div class="brand-mark">VI</div>'
    '<div class="brand-text">'
    '<div class="kicker">GAGS 3.0</div>'
    '<div class="name">Venture Intelligence</div>'
    '</div>'
    '</div>'
    '<div class="badge">'
    '<span class="dot"></span>'
    '<span class="lbl">Workspace</span>'
    '<span>8 tools</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE VERIFICATION — never initialize a new DB here.
# ══════════════════════════════════════════════════════════════════════════════
canonical_db = database_path()

if not canonical_db.is_file():
    error_card(
        "Workspace database not found",
        "The configured database path does not exist. Locate the database "
        "containing your existing ventures, then set "
        "<code>GAGS_WORKSPACE_DB</code> to its full path before restarting "
        "Streamlit. Do not create a new database here — that would risk "
        "masking a path mismatch.",
        code=str(canonical_db),
    )
    st.stop()

try:
    with sqlite3.connect(f"file:{canonical_db.as_posix()}?mode=ro", uri=True) as connection:
        has_projects = (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='projects'"
            ).fetchone()
            is not None
        )
except sqlite3.Error as exc:
    error_card(
        "Unable to inspect the workspace database",
        html.escape(str(exc)),
    )
    st.stop()

if not has_projects:
    error_card(
        "Database missing the projects table",
        "The configured database does not contain the expected "
        "<code>projects</code> table. This is likely not your original "
        "Workspace database.",
        code=str(canonical_db),
    )
    st.stop()

os.environ["GAGS_WORKSPACE_DB"] = str(canonical_db)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL SELECTOR + EMBEDDED PAGE
# ══════════════════════════════════════════════════════════════════════════════
available = [
    (label, filename)
    for label, filename in MODULES
    if (INTERNAL / filename).is_file()
]

if not available:
    st.error(
        "No internal Venture Intelligence pages found. Run the single-menu "
        "installer from your project root."
    )
    st.stop()

labels = [label for label, _ in available]
chosen = st.selectbox(
    "Choose a Venture Intelligence tool",
    labels,
    key="gags_vic_hub_selected_tool",
)
filename = dict(available)[chosen]

rule()  # shared divider

path = INTERNAL / filename
namespace = {
    "__name__": "__main__",
    "__file__": str(ROOT / "pages" / filename),
    "__package__": None,
}
exec(without_page_config(path), namespace)