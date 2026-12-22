"""GAGS venture profile editor: white-first, project-scoped, persistent."""
from pathlib import Path
import os
import streamlit as st
from gags_platform.workspace import list_projects
from gags_platform.venture_profile import (
    BUSINESS_MODELS, PRODUCT_TYPES, STAGES, FIELDS,
    get_venture_profile, save_venture_profile, list_profile_history,
)

st.set_page_config(page_title='GAGS | Venture Profile', page_icon='🗂️', layout='wide')
st.markdown('''<style>
.stApp {background:#FFFFFF;color:#172A42}
[data-testid="stSidebar"] {background:#F7FAFF}
.block-container {max-width:1350px;padding-top:1.8rem}
.profile-hero {background:linear-gradient(110deg,#F2F7FF,#FFFFFF);border:1px solid #DFE8F4;
 border-radius:18px;padding:26px;margin-bottom:22px}
.profile-hero h1 {color:#172A42;margin:0.25rem 0}
.profile-hero p {color:#61738A;margin:0}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="profile-hero"><small>GAGS 3.0 / VENTURE INTELLIGENCE</small><h1>Venture Profile Intelligence</h1><p>Define the product, customers, business model, market and commercial maturity in one persistent venture record.</p></div>',unsafe_allow_html=True)
DB = Path(os.environ.get('GAGS_WORKSPACE_DB', str(Path(__file__).resolve().parents[1] / 'data' / 'gags_workspace.sqlite3')))
try:
    ventures = [p for p in list_projects(DB) if p['project_type']=='venture']
except Exception as exc:
    st.error(f'Unable to open workspace database: {exc}'); st.stop()
if not ventures:
    st.warning('No active venture exists. Create or restore a venture in GAGS Workspace first.')
    st.caption(f'Database: {DB}'); st.stop()
by_id = {p['id']:p for p in ventures}
selected = st.session_state.get('gags_selected_project')
if selected not in by_id: selected = ventures[0]['id']
project_id = st.selectbox('Active venture',list(by_id),index=list(by_id).index(selected),
    format_func=lambda pid:f"{by_id[pid]['name']} · {by_id[pid].get('category') or 'Uncategorized'}",
    key='gags_profile_project')
st.session_state['gags_selected_project'] = project_id
saved = get_venture_profile(DB,project_id)
revision = saved['revision'] if saved else 0
values = saved['profile'] if saved else {f:'' for f in FIELDS}
st.caption(f"Project ID: {project_id} · Current profile revision: {revision}")
with st.form(f'venture_profile_{project_id}'):
    st.subheader('1 · Problem and customer')
    a,b = st.columns(2)
    with a:
        problem = st.text_area('Customer problem',values['problem_statement'],height=125)
        customers = st.text_area('Target customer segments',values['target_customers'],height=125)
    with b:
        solution = st.text_area('Proposed product or solution',values['proposed_solution'],height=125)
        market = st.text_input('Geographic market',values['geographic_market'],placeholder='e.g. Abuja, Nigeria; expansion across West Africa')
    st.subheader('2 · Commercial model')
    c,d,e = st.columns(3)
    def choose(label, options, value):
        opts = ['Not specified'] + list(options)
        return st.selectbox(label,opts,index=opts.index(value) if value in opts else 0)
    with c: model = choose('Business model',BUSINESS_MODELS,values['business_model'])
    with d: product = choose('Product type',PRODUCT_TYPES,values['product_type'])
    with e: stage = choose('Development stage',STAGES,values['development_stage'])
    f,g = st.columns(2)
    with f:
        revenue = st.text_area('Revenue model and pricing notes',values['revenue_model_notes'],height=110)
        channels = st.text_area('Distribution and customer acquisition',values['distribution_channels'],height=110)
    with g:
        assumptions = st.text_area('Critical assumptions to validate',values['key_assumptions'],height=110)
        regulatory = st.text_area('Regulatory and operational considerations',values['regulatory_considerations'],height=110)
    submit = st.form_submit_button('Save venture profile',type='primary',use_container_width=True)
if submit:
    payload = dict(problem_statement=problem,proposed_solution=solution,target_customers=customers,
        geographic_market=market,business_model='' if model=='Not specified' else model,
        product_type='' if product=='Not specified' else product,
        development_stage='' if stage=='Not specified' else stage,
        revenue_model_notes=revenue,distribution_channels=channels,
        key_assumptions=assumptions,regulatory_considerations=regulatory)
    try:
        new_revision = save_venture_profile(DB,project_id,payload,expected_revision=revision)
        st.success(f'Venture profile saved as revision {new_revision}.')
        st.rerun()
    except (ValueError, OSError) as exc: st.error(str(exc))
with st.expander('Profile version history'):
    history = list_profile_history(DB,project_id)
    if history: st.dataframe(history,use_container_width=True,hide_index=True)
    else: st.caption('No saved profile versions yet.')
st.info('Profile fields describe declared venture context; they are not validated evidence of customer demand or profitability.')
