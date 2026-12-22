"""GAGS-VIC Phase 3: evidence-to-assumption reconciliation workspace."""
import json
import pandas as pd
import streamlit as st
from vic_ui_theme import setup, hero, section, note
from gags_vic_assumption_validation import (reconcile_assumptions,
    export_reconciliation_json, ASSUMPTION_DIMENSIONS)

st.set_page_config(page_title='GAGS | Assumption Validation', layout='wide')
from gags_vic.workflow.project_context import project_picker, save_current_button
from gags_vic.workflow.report_service import current_reports
_vic_db, _vic_project_id = project_picker()
setup()
hero('3', 'Assumption reconciliation', 'Trace financial assumptions to market observations, flag contradictions and expose unsupported commercial claims.')
st.warning('A source link or a declared supporting value does not prove an assumption. Only mark comparable when currency, units, period and population are genuinely aligned.')
section('01', 'Load source reports', 'Use exported JSON reports from the financial and market evidence workspaces.')
a, b = st.columns(2)
with a:
    fin_file = st.file_uploader('Upload Phase 1 financial report JSON', type='json', key='vic_fin3')
with b:
    market_file = st.file_uploader('Upload Phase 2 market evidence report JSON', type='json', key='vic_market3')
_saved_sources = current_reports(_vic_db, _vic_project_id) if _vic_project_id else {}
_use_saved = bool(_saved_sources.get('financial') and _saved_sources.get('market')) and st.checkbox('Use saved financial and market reports from selected venture', value=True)
if (fin_file and market_file) or _use_saved:
    try:
        financial = _saved_sources['financial'] if _use_saved else json.load(fin_file)
        market = _saved_sources['market'] if _use_saved else json.load(market_file)
        ids = [r['evidence_id'] for r in market.get('evidence', [])]
        st.write('**Product:**', financial.get('product', 'Unknown'))
        st.caption('Financial assumptions: '+', '.join(ASSUMPTION_DIMENSIONS))
        st.caption('Evidence IDs: '+(', '.join(ids) if ids else 'None'))
        section('02', 'Map evidence to assumptions', 'Only declare comparability when units, geography, periods and populations align.')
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
    section('03', 'Reconciliation findings', 'Conflicts and unsupported assumptions require investigation, not automatic approval.')
    st.write('**Decision gate:**', report['decision_gate'])
    a,b,c = st.columns(3)
    a.metric('Conflicting links', report['conflict_count'])
    b.metric('Qualified links', report['qualified_link_count'])
    c.metric('Unlinked assumptions', len(report['assumption_coverage']['unlinked']))
    st.write('**Unlinked financial assumptions:**', ', '.join(report['assumption_coverage']['unlinked']) or 'None')
    st.dataframe(pd.DataFrame(report['findings']), use_container_width=True)
    for limitation in report['limitations']: st.caption('• '+limitation)
    st.download_button('Download reconciliation JSON', export_reconciliation_json(report),
                       file_name='gags_vic_reconciliation.json', mime='application/json')

if st.session_state.get('vic_reconciliation') is not None:
    save_current_button(_vic_db, _vic_project_id, 'assumption', st.session_state['vic_reconciliation'], 'vic_save_assumption')
