"""Install this file under GAGS/pages/01_Model_Intelligence.py."""
import io
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from gags_model_intelligence import ModelRegistry, evaluate_probabilities, compare_evaluations

st.set_page_config(page_title='GAGS · Model Intelligence', layout='wide')
st.title('GAGS 3.0 · Model Intelligence')
st.caption('Offline probability evaluation · Version registry · Calibration · Evidence')
st.warning('Use only data you are authorized to process. Local SQLite is not suitable for sensitive multi-user deployments.')
registry = ModelRegistry(Path('data')/'gags3_models.sqlite3')
with st.expander('Register a model', expanded=False):
    name = st.text_input('Model name')
    purpose = st.text_input('Intended purpose')
    if st.button('Register model'):
        try: registry.register_model(name,purpose); st.success('Model registered'); st.rerun()
        except Exception as e: st.error(str(e))
models = registry.list_models()
if not models: st.info('Register a model first.'); st.stop()
model = st.selectbox('Model', models, format_func=lambda x: x['name'])
with st.expander('Register a version'):
    version = st.text_input('Version identifier')
    description = st.text_input('Version notes')
    if st.button('Register version'):
        try: registry.register_version(model['id'],version,description); st.success('Version registered'); st.rerun()
        except Exception as e: st.error(str(e))
versions = registry.list_versions(model['id'])
if not versions: st.info('Register a model version first.'); st.stop()
v = st.selectbox('Evaluate version', versions, format_func=lambda x:x['version'])
upload = st.file_uploader('CSV with observed labels and predicted probabilities',type=['csv'])
if upload:
    if upload.size > 25*1024*1024: st.error('Maximum 25 MB'); st.stop()
    try:
        df = pd.read_csv(io.BytesIO(upload.getvalue()))
        if len(df)>250000: raise ValueError('Maximum 250,000 rows')
    except Exception as e: st.error(str(e)); st.stop()
    cols=list(df.columns)
    if len(cols)<2: st.error('At least two columns required'); st.stop()
    c1,c2,c3=st.columns(3)
    with c1: truth=st.selectbox('Observed outcome (0/1)',cols)
    with c2: probability=st.selectbox('Predicted probability',cols,index=1)
    with c3: group=st.selectbox('Comparison group',['None']+cols)
    threshold=st.slider('Decision threshold',0.01,0.99,0.50,0.01)
    bins=st.slider('Calibration bins',2,20,10)
    if st.button('Evaluate and store evidence',type='primary'):
        try:
            report=evaluate_probabilities(df,truth,probability,threshold=threshold,
                group=None if group=='None' else group,bins=bins)
            report['dataset_label']=upload.name
            eid=registry.save_evaluation(v['id'],report)
            st.session_state['gags3_phase2_eid']=eid
            st.session_state['gags3_phase2_version']=v['id']
            st.success('Evaluation saved: '+eid)
        except Exception as e: st.error(str(e))
    if st.session_state.get('gags3_phase2_eid') and st.session_state.get('gags3_phase2_version') == v['id']:
        try:
            r=registry.load_evaluation(st.session_state['gags3_phase2_eid'])
            st.subheader('Performance and calibration')
            st.json(r['probability_metrics'])
            st.dataframe(pd.DataFrame(r['calibration_bins']))
            if r['groups']: st.dataframe(pd.DataFrame.from_dict(r['groups'],orient='index'))
            st.download_button('Export evidence JSON',json.dumps(r,indent=2),file_name='gags_model_evidence.json')
        except KeyError: pass
st.subheader('Compare saved evaluations')
records=[]
for version_item in versions:
    for item in registry.list_evaluations(version_item['id']):
        records.append({**item, 'version':version_item['version']})
if len(records)>=2:
    a=st.selectbox('Baseline',records,index=1,format_func=lambda x:x['version']+' · '+x['id'][:8])
    b=st.selectbox('Candidate',records,index=0,format_func=lambda x:x['version']+' · '+x['id'][:8])
    if st.button('Compare'):
        try: st.json(compare_evaluations(registry.load_evaluation(a['id']),registry.load_evaluation(b['id'])))
        except Exception as e: st.error(str(e))
else: st.info('Save two evaluations (across any registered versions) to compare.')
