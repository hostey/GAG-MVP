import hashlib, io, json, sqlite3
import pandas as pd
import streamlit as st
from gags_platform.workspace import list_projects
from gags_vic.workflow.venture_sync import database_path, inspect_database, choose_venture, commit_venture_selection
from gags_vic.workflow.evidence_access import principal
from gags_orchestrator.gateway import init, register, versions, plan, run, history, KINDS
st.set_page_config(page_title='GAGS | Scope & Versions',layout='wide')
from gags_orchestrator.capability_registry import route
from gags_orchestrator.execution_engine import execute
from gags_orchestrator.dashboard import render_report
from gags_platform.flow_ui import inject_gags_white_style, inject_workflow_style, render_flow, render_hero
inject_workflow_style()
inject_gags_white_style()
render_hero('Step 02 · GAGS assurance pathway', 'Scope the innovation and manage its versions', 'The first version is created when a person submits an item to GAGS. Use this step to confirm its intended use and claims, or register a new version when the design changes materially.')
render_flow(2)
st.info('Keep the evidence tied to the version actually being assessed. A material change may require GAGS to repeat affected investigations and assurance checks.')
st.caption('Centre-operated step · available to venture-scoped reviewers and administrators. Contributors do not need to manage versions themselves.')
db=database_path(); ok, reason=inspect_database(db)
if not ok: st.error(reason); st.stop()
init(db)
user=getattr(st,'user',None)
actor_sub=str(getattr(user,'sub','') or '').strip() if user is not None and getattr(user,'is_logged_in',False) else ''
if not actor_sub:
    st.error('Open GAGS through Home.py; the central entry point handles sign-in and role routing.')
    st.stop()
projects=[]
for project in list_projects(db):
    grant=principal(db,project['id'],actor_sub) if project['project_type']=='venture' else None
    if grant and grant['role'] in ('reviewer','admin'):
        projects.append(project)
names={p['id']:p['name'] for p in projects}
if not projects:
    st.info('This step is reserved for Centre reviewers and administrators. Ask an administrator to provision your venture role.')
    st.stop()
key='gateway_project'
if not choose_venture(st,projects,key): st.info('Submit a GAGS case in Step 01 before defining its version.'); st.page_link('pages/00_GAGS_Workspace.py',label='Go to Step 01 · Submit & Register'); st.stop()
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
st.page_link('pages/04_GAGS_Scientific_Intelligence_Studio.py',label='Next: scientific and AI assurance',icon='➡️')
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
