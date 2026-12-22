"""GAGS 3.0 MVP: evidence-first offline model investigation."""
import io
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from gags_investigation import EvidenceStore, evaluate_binary_classifier

st.set_page_config(page_title='GAGS · Investigation Workbench',page_icon='🔎',layout='wide')
st.title('AI System Investigation Workbench')
st.caption('GAGS 3.0 MVP · Offline binary-classifier evaluation · Evidence-first, not simulation-first')
st.info('Upload only datasets you are authorized to process. This MVP stores aggregate metrics and a fingerprint of selected columns, not raw uploaded rows. Avoid sensitive records on shared installations.')
file = st.file_uploader('Upload model predictions with ground truth (CSV)',type=['csv'])
if file is None:
    st.markdown('**Required:** one binary ground-truth column, one binary prediction column (0/1), and optionally a subgroup column. The first release does not support regression, multilabel or causal inference.')
    st.stop()
try:
    if file.size > 25*1024*1024: raise ValueError('CSV must be 25 MB or smaller')
    df = pd.read_csv(io.BytesIO(file.getvalue()))
    if len(df)>250000: raise ValueError('Limit 250,000 rows in the interactive MVP')
except Exception as exc:
    st.error(f'Cannot load dataset: {exc}')
    st.stop()
st.write(f'{len(df):,} records · {len(df.columns)} columns')
columns=list(df.columns)
a,b,c=st.columns(3)
with a: truth=st.selectbox('Ground truth (0/1)',columns)
with b: prediction=st.selectbox('Model prediction (0/1)',columns,index=min(1,len(columns)-1))
with c: group=st.selectbox('Protected / comparison group (optional)',['None']+columns)
resamples=st.slider('Bootstrap resamples per metric',0,1000,200,50)
if st.button('Run reproducible investigation',type='primary'):
    try:
        report=evaluate_binary_classifier(df,truth,prediction,None if group=='None' else group,
                                          n_bootstrap=resamples,seed=42,dataset_label=file.name)
        st.session_state['gags3_report']=report
    except (ValueError,TypeError) as exc: st.error(str(exc))
report=st.session_state.get('gags3_report')
if report:
    st.subheader('Overall evaluation')
    st.json(report['overall'])
    if report['groups']:
        st.subheader('Group-level evaluation')
        st.dataframe(pd.DataFrame.from_dict(report['groups'],orient='index'),use_container_width=True)
        st.subheader('Disparities and bootstrap uncertainty')
        st.json(report['disparities'])
    for warning in report['warnings']:st.warning(warning)
    st.caption(f"Input fingerprint (SHA-256): {report['dataset_sha256']}")
    st.download_button('Download evidence JSON',json.dumps(report,indent=2),file_name='gags3_evidence.json',mime='application/json')
    if st.button('Save investigation in local evidence registry'):
        try:
            store=EvidenceStore(Path('data')/'gags3_evidence.sqlite3')
            ident=store.save(report)
            st.success(f'Saved evidence record: {ident}')
        except Exception as exc:st.error(f'Unable to save: {exc}')
