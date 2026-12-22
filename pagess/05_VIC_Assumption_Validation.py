"""GAGS-VIC Phase 3: evidence-to-assumption reconciliation workspace."""
import json
import pandas as pd
import streamlit as st
from gags_vic_assumption_validation import (reconcile_assumptions,
    export_reconciliation_json, ASSUMPTION_DIMENSIONS)

st.set_page_config(page_title='GAGS | Assumption Validation', layout='wide')
st.title('GAGS-VIC — Assumption Validation')
st.caption('Phase 3 · Links Phase 1 financial inputs to Phase 2 market evidence; no external authentication')
st.warning('A source link or a declared supporting value does not prove an assumption. Only mark comparable when currency, units, period and population are genuinely aligned.')
a, b = st.columns(2)
with a:
    fin_file = st.file_uploader('Upload Phase 1 financial report JSON', type='json', key='vic_fin3')
with b:
    market_file = st.file_uploader('Upload Phase 2 market evidence report JSON', type='json', key='vic_market3')
if fin_file and market_file:
    try:
        financial = json.load(fin_file)
        market = json.load(market_file)
        ids = [r['evidence_id'] for r in market.get('evidence', [])]
        st.write('**Product:**', financial.get('product', 'Unknown'))
        st.caption('Financial assumptions: '+', '.join(ASSUMPTION_DIMENSIONS))
        st.caption('Evidence IDs: '+(', '.join(ids) if ids else 'None'))
        link_cols = ['assumption','evidence_id','relation','comparable','note']
        upload_links = st.file_uploader('Optional links CSV', type='csv', key='vic_links3')
        if upload_links:
            table = pd.read_csv(upload_links).fillna('')
        else:
            table = pd.DataFrame(columns=link_cols)
        edited = st.data_editor(table, num_rows='dynamic', use_container_width=True, key='vic_links_editor')
        tolerance = st.number_input('Numeric difference tolerance (fraction)', min_value=0.0, max_value=1.0, value=0.15, step=0.05)
        age = st.number_input('Maximum evidence age (days)', min_value=0, value=365, step=30)
        if st.button('Reconcile evidence', type='primary'):
            links = []
            for row in edited.to_dict(orient='records'):
                if not any(str(v).strip() for v in row.values()): continue
                comparable = row.get('comparable', False)
                if isinstance(comparable, str): comparable = comparable.strip().lower() in ('true','1','yes')
                links.append({'assumption': str(row.get('assumption','')).strip(),
                              'evidence_id': str(row.get('evidence_id','')).strip(),
                              'relation': str(row.get('relation','')).strip().lower(),
                              'comparable': bool(comparable), 'note': str(row.get('note',''))})
            st.session_state['vic_reconciliation'] = reconcile_assumptions(
                financial, market, links, tolerance=tolerance, max_age_days=int(age))
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        st.error(f'Input error: {exc}')
if 'vic_reconciliation' in st.session_state:
    report = st.session_state['vic_reconciliation']
    st.subheader('Assessment')
    st.write('**Decision gate:**', report['decision_gate'])
    st.metric('Conflicting links', report['conflict_count'])
    st.metric('Qualified links', report['qualified_link_count'])
    st.write('**Unlinked financial assumptions:**', ', '.join(report['assumption_coverage']['unlinked']) or 'None')
    st.dataframe(pd.DataFrame(report['findings']), use_container_width=True)
    for limitation in report['limitations']: st.caption('• '+limitation)
    st.download_button('Download reconciliation JSON', export_reconciliation_json(report),
                       file_name='gags_vic_reconciliation.json', mime='application/json')
