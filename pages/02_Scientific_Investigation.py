"""Install under pages/02_Scientific_Investigation.py (Streamlit multipage app)."""
import io
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from gags_scientific_investigation import investigate_dataset, evidence_bundle
from gags_model_intelligence import ModelRegistry

st.set_page_config(page_title='GAGS · Scientific Investigation', layout='wide')
st.title('GAGS 3.0 · Scientific Investigation')
st.caption('Real-data evaluation → evidence-linked findings → human-reviewable next steps')
st.warning('Descriptive offline evidence only. No causal, clinical, regulatory, or deployment approval claims. Upload only authorized data.')
file = st.file_uploader('Upload prediction dataset (CSV)', type=['csv'])
if file is None:
    st.info('Provide binary ground-truth labels and either predictions or probabilities; subgroup labels are optional.')
    st.stop()
if file.size > 25 * 1024 * 1024:
    st.error('File exceeds 25 MB.'); st.stop()
try:
    df = pd.read_csv(io.BytesIO(file.getvalue()))
    if not 0 < len(df) <= 250000: raise ValueError('Dataset must contain 1–250,000 rows')
    if len(df.columns) < 2: raise ValueError('At least two columns are required')
except Exception as exc:
    st.error(f'Could not read dataset: {exc}'); st.stop()
cols = list(df.columns)
mode = st.radio('Evaluation type', ['Probability', 'Binary prediction'], horizontal=True)
c1,c2,c3 = st.columns(3)
with c1: truth = st.selectbox('Observed outcome (0/1)', cols)
with c2: selected = st.selectbox('Predicted probability' if mode == 'Probability' else 'Predicted class (0/1)', cols, index=min(1, len(cols)-1))
with c3: group = st.selectbox('Subgroup', ['None'] + cols)
if mode == 'Probability':
    threshold = st.slider('Decision threshold', 0.01, 0.99, 0.50, 0.01)
    bins = st.slider('Calibration bins', 2, 30, 10)
else:
    threshold, bins = 0.5, 10
r1,r2,r3 = st.columns(3)
with r1: disparity_trigger = st.slider('Disparity review trigger', 0.0, 1.0, 0.10, 0.01)
with r2: calibration_trigger = st.slider('ECE review trigger', 0.0, 1.0, 0.10, 0.01)
with r3: minimum = st.number_input('Small-group review threshold', 1, 10000, 30)
resamples = st.slider('Bootstrap resamples', 0, 1000, 200, 50)
if st.button('Investigate evidence', type='primary'):
    try:
        evaluation, investigation = investigate_dataset(
            df, truth, probability=selected if mode == 'Probability' else None,
            prediction=selected if mode != 'Probability' else None,
            group=None if group == 'None' else group, threshold=threshold, bins=bins,
            n_bootstrap=resamples, disparity_review_threshold=disparity_trigger,
            calibration_review_threshold=calibration_trigger, min_group_size=int(minimum))
        bundle = evidence_bundle(evaluation, investigation)
        st.session_state['gags_phase3_bundle'] = bundle
    except Exception as exc:
        st.error(f'Investigation failed: {exc}')
bundle = st.session_state.get('gags_phase3_bundle')
if bundle:
    inv = bundle['investigation']
    st.subheader('Evidence assessment')
    st.write('Evidence strength:', inv['evidence_strength']['level'])
    st.write('Review status:', inv['review_status'])
    st.metric('Findings', inv['finding_count'])
    for finding in inv['findings']:
        with st.expander(f"{finding['severity'].upper()} · {finding['message']}"):
            st.json(finding)
    if not inv['findings']:
        st.info('No configured triggers fired. This does not establish safety or fairness.')
    st.subheader('Scientific limitations')
    for item in inv['limitations']: st.write('•', item)
    st.download_button('Download linked evidence bundle', json.dumps(bundle, indent=2),
                       file_name='gags_scientific_investigation.json', mime='application/json')
    with st.expander('Save investigation to a registered model version'):
        registry = ModelRegistry(Path('data') / 'gags3_models.sqlite3')
        models = registry.list_models()
        if not models:
            st.info('Register a model and version in the Model Intelligence page first.')
        else:
            model = st.selectbox('Model', models, format_func=lambda x: x['name'])
            versions = registry.list_versions(model['id'])
            if versions:
                version = st.selectbox('Version', versions, format_func=lambda x: x['version'])
                if st.button('Save linked evidence to registry'):
                    record_id = registry.save_evaluation(version['id'], bundle)
                    st.success(f'Saved evidence record: {record_id}')
            else:
                st.info('Register a version in Model Intelligence first.')
