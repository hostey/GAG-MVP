"""Single visible Streamlit sidebar entry for all GAGS Venture Intelligence tools."""
from pathlib import Path
import ast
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
namespace = {'__name__': '__main__', '__file__': str(path), '__package__': None}
exec(without_page_config(path), namespace)
