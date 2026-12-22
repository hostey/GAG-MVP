import hashlib, io, json, sqlite3
import pandas as pd
import streamlit as st
from gags_platform.workspace import list_projects
from gags_vic.workflow.venture_sync import database_path, inspect_database, choose_venture, commit_venture_selection
from gags_orchestrator.gateway import init, register, versions, plan, run, history, KINDS
st.set_page_config(page_title='GAGS | Innovation Gateway',layout='wide')
from gags_orchestrator.capability_registry import route
from gags_orchestrator.execution_engine import execute
from gags_orchestrator.dashboard import render_report
st.markdown("""<style>.stApp,[data-testid="stSidebar"],[data-testid="stHeader"]{background:#fff;color:#202124}</style>""",unsafe_allow_html=True)
st.title('GAGS × Hi2e | Investigation Command Centre')
st.warning('Local trusted-operator pilot only. No institutional access control or approval. Use non-sensitive test data.')
db=database_path(); ok, reason=inspect_database(db)
if not ok: st.error(reason); st.stop()
init(db)
projects=[p for p in list_projects(db) if p['project_type']=='venture']; names={p['id']:p['name'] for p in projects}
key='gateway_project'
if not choose_venture(st,projects,key): st.info('Create an active venture in GAGS Workspace first.'); st.stop()
pid=st.selectbox('Venture',list(names),format_func=names.get,key=key,on_change=commit_venture_selection,args=(st,key))
with st.form('gateway_register'):
    st.subheader('Register product version')
    version=st.text_input('Version identifier'); kind=st.selectbox('Product type',KINDS); claims=st.text_area('Intended use, users and claims')
    if st.form_submit_button('Register version'):
        try: register(db,pid,version,kind,claims); st.success('Version registered')
        except (ValueError,sqlite3.IntegrityError) as e: st.error(str(e))
vs=versions(db,pid)
if not vs: st.stop()
labels={v['id']:v['version'] for v in vs}; vid=st.selectbox('Investigation version',list(labels),format_func=labels.get,key='gateway_version_'+pid)
profile=json.loads(next(v['profile'] for v in vs if v['id']==vid)); st.subheader('Investigation plan')
from gags_orchestrator.capability_registry import REGISTRY
confirmed=False
if profile['kind'] in ('AI software','AI-enabled hardware'):
    confirmed=st.checkbox('This version has a compatible binary classification task',key='binary_'+vid)
planned=route(profile['kind'],confirmed)
st.dataframe([{'Investigation':c.title,'Domain':c.lane,'Status':planned[c.key].replace('_',' '),'Required evidence':c.requirement} for c in REGISTRY],hide_index=True,use_container_width=True)
frame=None; truth=prediction=group=sha=None
if confirmed:
    file=st.file_uploader('Optional binary prediction CSV',type=['csv'],key='gateway_csv_'+vid)
    if file:
        try:
            raw=file.getvalue()
            if len(raw)>5*1024*1024: raise ValueError('Maximum 5 MB')
            frame=pd.read_csv(io.BytesIO(raw))
            if len(frame)>50000 or len(frame.columns)<2: raise ValueError('Require 2 columns and at most 50,000 rows')
            sha=hashlib.sha256(raw).hexdigest(); cols=list(frame.columns)
            truth=st.selectbox('Ground truth',cols); prediction=st.selectbox('Prediction',cols,index=1); group=st.selectbox('Subgroup',[None]+cols)
        except Exception as e: st.error(str(e)); st.stop()
bootstrap=st.selectbox('Bootstrap resamples (only if support is adequate)',[200,500,0]) if confirmed else 0
if st.button('Execute supported investigations',type='primary'):
    try:
        with st.spinner('Executing supported investigations...'):
            execute(db,pid,vid,frame,truth,prediction,group,sha,binary_confirmed=confirmed,bootstrap=bootstrap)
        st.success('Investigation snapshot saved — inspect module statuses; not approved')
    except Exception as e: st.error(str(e))
st.subheader('Investigation history')
for item in history(db,pid,vid):
    with st.expander(item['created']+' · '+item['id'][:8]):
        if item['report'] is None: st.error('Snapshot integrity mismatch'); continue
        render_report(st,item['report']); st.download_button('Export provisional intelligence JSON',json.dumps(item['report'],indent=2),file_name='investigation_'+item['id']+'.json',mime='application/json',key=item['id'])
