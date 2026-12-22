"""Single visible Streamlit sidebar entry for all GAGS Venture Intelligence tools."""
from pathlib import Path
import ast
import os
import sqlite3
import streamlit as st

st.set_page_config(page_title='GAGS | Venture Intelligence', page_icon='📊', layout='wide')
ROOT = Path(__file__).resolve().parents[1]
INTERNAL = ROOT / 'gags_vic' / 'ui_pages'
MODULES = [
    ('Venture Profile', '07_Venture_Profile_Intelligence.py'),
    ('Financial Viability · Subscriptions', '03_Venture_Intelligence.py'),
    ('Financial Viability · Hardware', '08_VIC_Hardware_Financial.py'),
    ('Market Evidence', '04_VIC_Market_Evidence.py'),
    ('Assumption Validation', '05_VIC_Assumption_Validation.py'),
    ('Competitive Intelligence', '06_VIC_Competitive_Intelligence.py'),
    ('Integrated Intelligence · Subscriptions', '07_VIC_Integrated_Intelligence.py'),
    ('Integrated Intelligence · Hardware', '09_VIC_Hardware_Integrated.py'),
]

def without_page_config(path: Path):
    """Execute an existing page with only its top-level set_page_config calls removed.

    Preserves page source unchanged on disk, including its own state and callbacks.
    """
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    def is_page_config(node):
        return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == 'set_page_config'
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == 'st')
    tree.body = [node for node in tree.body if not is_page_config(node)]
    ast.fix_missing_locations(tree)
    return compile(tree, str(path), 'exec')

# Set one canonical database location for every embedded page.
# Never initialize a new database here: that could conceal a path mismatch.
canonical_db = Path(os.environ.get('GAGS_WORKSPACE_DB', str(ROOT / 'data' / 'gags_workspace.sqlite3'))).expanduser().resolve()
if not canonical_db.is_file():
    st.error('Workspace database not found at the configured location.')
    st.code(str(canonical_db))
    st.info('Locate the database containing your existing ventures, then set GAGS_WORKSPACE_DB to its full path before restarting Streamlit. Do not create a new database.')
    st.stop()
try:
    with sqlite3.connect(f'file:{canonical_db.as_posix()}?mode=ro', uri=True) as connection:
        has_projects = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='projects'").fetchone() is not None
except sqlite3.Error as exc:
    st.error(f'Unable to inspect the configured Workspace database: {exc}')
    st.stop()
if not has_projects:
    st.error('Configured database does not contain the projects table. This is likely not your original Workspace database.')
    st.code(str(canonical_db))
    st.stop()
os.environ['GAGS_WORKSPACE_DB'] = str(canonical_db)
st.title('Venture Intelligence')
st.caption('One workspace for venture profiles, financial modelling, evidence and integrated assessments')
available = [(label, filename) for label, filename in MODULES if (INTERNAL / filename).is_file()]
if not available:
    st.error('No internal Venture Intelligence pages found. Run the single-menu installer from your project root.')
    st.stop()
labels = [x[0] for x in available]
chosen = st.selectbox('Choose a tool', labels, key='gags_vic_hub_selected_tool')
filename = dict(available)[chosen]
st.divider()
path = INTERNAL / filename
# Run the original page in an isolated namespace; do not modify the source file.
# Preserve the original pages/ location for legacy __file__-based paths.
namespace = {'__name__': '__main__', '__file__': str(ROOT / 'pages' / filename), '__package__': None}
exec(without_page_config(path), namespace)
