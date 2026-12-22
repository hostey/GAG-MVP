"""GAGS-VIC Phase 4: competitor evidence, optional API-based discovery leads."""
import os
import pandas as pd
import streamlit as st
from gags_vic_competitive_intelligence import (CompetitorEvidence, analyze_competitors,
    discover_competitor_leads, export_competitive_json, KINDS, STATUSES)

st.set_page_config(page_title='GAGS | Competitive Intelligence',layout='wide')
st.title('GAGS-VIC — Competitive Intelligence')
st.caption('Phase 4 · Competitor discovery leads and source-traceable comparisons; not independent verification')
st.warning('Search snippets and analyst-entered claims are not verified facts. Never infer market size or commercial viability from competitor lists.')
product = st.text_input('Product name',value='Example agricultural advisory service')
with st.expander('Optional live competitor discovery (Brave Search API)',expanded=False):
    st.caption('Requires your own Brave Search API key. Search results are leads for manual verification, not evidence records.')
    key = st.text_input('Brave Search API key',value=os.environ.get('BRAVE_SEARCH_API_KEY',''),type='password')
    query = st.text_input('Search query',value='agricultural advisory app Nigeria competitors pricing')
    if st.button('Discover competitor leads'):
        try: st.session_state['vic_leads'] = discover_competitor_leads(query,api_key=key)
        except Exception as exc: st.error(f'Search failed: {exc}')
    if 'vic_leads' in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state['vic_leads']),use_container_width=True)
        st.download_button('Download unverified leads CSV',pd.DataFrame(st.session_state['vic_leads']).to_csv(index=False),
                           file_name='vic_competitor_leads.csv',mime='text/csv')
st.subheader('Competitor evidence')
st.caption('Each row represents one dated claim from one source. Verification status is self-declared.')
cols=['evidence_id','competitor','kind','offering','source_url','observed_on','claim','status','price','currency','price_unit','segment','geography','limitations']
upload=st.file_uploader('Upload competitor evidence CSV',type=['csv'])
try: df=pd.read_csv(upload,dtype=str).fillna('') if upload else pd.DataFrame(columns=cols)
except Exception as exc:
    st.error(str(exc)); df=pd.DataFrame(columns=cols)
rows=st.data_editor(df,num_rows='dynamic',use_container_width=True)
st.caption('Kinds: '+', '.join(KINDS)+' · Statuses: '+', '.join(STATUSES))
a,b=st.columns(2)
with a: currency=st.text_input('Target currency (e.g. NGN)',value='NGN')
with b: unit=st.text_input('Target price unit (e.g. per month)',value='per month')
if st.button('Analyze competitive evidence',type='primary'):
    try:
        items=[]
        for row in rows.to_dict('records'):
            def v(k):
                x=row.get(k,''); return '' if pd.isna(x) else str(x).strip()
            if not any(v(k) for k in cols): continue
            items.append(CompetitorEvidence(**{k:(float(v(k)) if v(k) else None) if k=='price' else v(k) for k in cols}))
        st.session_state['vic_competitive_report']=analyze_competitors(product,items,target_currency=currency,target_price_unit=unit)
    except (ValueError,TypeError) as exc: st.error(f'Invalid evidence: {exc}')
if 'vic_competitive_report' in st.session_state:
    report=st.session_state['vic_competitive_report']
    st.subheader('Competitive assessment')
    st.write('**Decision gate:**',report['decision_gate'])
    st.json(report['coverage'])
    st.dataframe(pd.DataFrame(report['price_comparisons']),use_container_width=True)
    for warning in report['warnings']: st.warning(warning)
    st.download_button('Download competitive evidence JSON',export_competitive_json(report),
                       file_name='gags_vic_competitive_report.json',mime='application/json')
