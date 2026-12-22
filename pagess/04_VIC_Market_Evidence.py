"""GAGS-VIC Phase 2 market evidence intake and validation workspace."""
import json
import pandas as pd
import streamlit as st
from gags_vic_market_intelligence import MarketEvidence, assess_market_evidence, export_market_json, REQUIRED_DIMENSIONS, ALLOWED_KINDS, ALLOWED_STRENGTH

st.set_page_config(page_title='GAGS | Market Evidence', layout='wide')
st.title('GAGS-VIC — Market Evidence Intelligence')
st.caption('Phase 2 · Offline, source-traceable market evidence · No automatic verification or invented market statistics')
st.info('Use independently collected interviews, supplier quotes, market reports and transaction evidence. Do not enter private customer information.')
product = st.text_input('Product name (must match Phase 1 financial report if linked)', value='Example agricultural advisory service')
st.subheader('Evidence records')
st.caption('Enter one row per independent source/observation. Source can be a URL, report identifier, or internal document reference. Strength is self-declared.')
columns = ['evidence_id','dimension','kind','claim','source','observed_on','strength','sample_size','supporting_value','currency','limitations']
example = pd.DataFrame(columns=columns)
upload = st.file_uploader('Upload evidence CSV (optional)',type=['csv'])
if upload is not None:
    try: example = pd.read_csv(upload).fillna('')
    except Exception as exc: st.error(f'CSV could not be read: {exc}')
rows = st.data_editor(example, num_rows='dynamic', use_container_width=True, key='vic_market_editor')
st.caption('Dimensions: '+', '.join(REQUIRED_DIMENSIONS)+'; other dimensions are permitted but do not satisfy core coverage.')
st.caption('Kinds: '+', '.join(ALLOWED_KINDS)+'; strengths: '+', '.join(ALLOWED_STRENGTH))
financial_upload = st.file_uploader('Optional Phase 1 financial report JSON',type=['json'])
if st.button('Assess evidence',type='primary'):
    try:
        evidence=[]
        for row in rows.to_dict(orient='records'):
            def val(k):
                v=row.get(k,'')
                return '' if pd.isna(v) else str(v).strip()
            if not any(val(k) for k in columns): continue
            size = val('sample_size')
            numeric = val('supporting_value')
            evidence.append(MarketEvidence(evidence_id=val('evidence_id'),dimension=val('dimension'),kind=val('kind'),
                claim=val('claim'),source=val('source'),observed_on=val('observed_on'),strength=val('strength'),
                sample_size=int(size) if size else 0, supporting_value=float(numeric) if numeric else None,
                currency=val('currency') or None, limitations=val('limitations')))
        financial = json.load(financial_upload) if financial_upload is not None else None
        st.session_state['vic_market_result']=assess_market_evidence(product,evidence,financial)
    except (ValueError,TypeError,KeyError,json.JSONDecodeError) as exc:
        st.error(str(exc))
if 'vic_market_result' in st.session_state:
    result=st.session_state['vic_market_result']
    st.subheader('Market evidence assessment')
    st.write('**Decision gate:**',result['market_gate'])
    st.dataframe(pd.DataFrame.from_dict(result['dimension_coverage'],orient='index'),use_container_width=True)
    for warning in result['warnings']: st.warning(warning)
    st.caption('Evidence SHA-256: '+result['evidence_sha256'])
    st.download_button('Download market evidence JSON',export_market_json(result),file_name='gags_vic_market_evidence.json',mime='application/json')
