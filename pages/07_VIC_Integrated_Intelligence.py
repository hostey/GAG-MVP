"""White-first integrated GAGS-VIC intelligence workspace."""
import json
import streamlit as st
from gags_vic_integrated_assessment import integrate_assessment, export_integrated_json
from vic_ui_theme import setup, hero, section, note

st.set_page_config(page_title='GAGS-VIC | Integrated Intelligence',layout='wide')
setup()
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.report_service import current_reports, integrate_saved
_vic_db, _vic_project_id = project_picker()
hero('05','Integrated Commercial Intelligence','Bring together financial, market, assumption and competitive evidence in one reviewable decision workspace.', 'White-first workspace · Source-linked screening')
section('00','Project-connected assessment','Run directly from reports already saved to your selected venture; no manual JSON uploads required.')
if _vic_project_id:
    if st.button('Run assessment from saved venture reports', type='primary', key='vic_integrate_saved'):
        try:
            _report_id, _result = integrate_saved(_vic_db, _vic_project_id)
            st.session_state['vic_integrated_report'] = _result
            st.success('Integrated report saved to project as version '+_report_id[:8])
        except (ValueError, TypeError, KeyError) as exc:
            st.error('Project integration rejected: '+str(exc))

section('01','Import assessment reports','Financial JSON is required. The other reports are optional but their absence limits the decision gate.')
with st.container(border=True):
    a,b=st.columns(2)
    with a:
        financial=st.file_uploader('Phase 1 · Financial report JSON',type='json',key='f')
        market=st.file_uploader('Phase 2 · Market evidence JSON',type='json',key='m')
    with b:
        reconciliation=st.file_uploader('Phase 3 · Assumption reconciliation JSON',type='json',key='r')
        competition=st.file_uploader('Phase 4 · Competitive intelligence JSON',type='json',key='c')
    assess=st.button('Generate integrated assessment',type='primary',use_container_width=True)
if assess:
    if not financial:
        st.error('Upload the Phase 1 financial JSON report to continue.')
    else:
        try:
            def read(upload): return json.load(upload) if upload else None
            report=integrate_assessment(read(financial),read(market),read(reconciliation),read(competition))
            st.session_state['vic_integrated_report']=report
        except (ValueError,TypeError,KeyError,json.JSONDecodeError) as exc:
            st.session_state.pop('vic_integrated_report',None)
            st.error(f'Assessment rejected: {exc}')
report=st.session_state.get('vic_integrated_report')
if report:
    section('02','Commercial screening','Economic signals and evidence limitations remain separate from investment approval.')
    st.subheader(report['product'])
    st.info(report['gate'])
    c1,c2,c3,c4=st.columns(4)
    def money(v): return f"{report['currency'] or ''} {v:,.0f}" if isinstance(v,(int,float)) else '—'
    c1.metric('Modeled NPV',money(report['metrics']['npv']))
    c2.metric('Unit contribution',money(report['metrics']['contribution_per_customer']))
    c3.metric('Minimum cash',money(report['metrics']['minimum_cash_balance']))
    c4.metric('Issues to resolve',len(report['issues']))
    section('03','Module coverage','Each included report is checked for internal integrity and product consistency.')
    for name, item in report['modules'].items():
        st.write(('✓' if item['present'] else '○')+'  **'+name.title()+'** — '+('Imported' if item['present'] else 'Missing'))
    section('04','Decision blockers','Resolve these before requesting human investment review.')
    if report['issues']:
        for issue in report['issues']: st.warning(issue)
    else: st.success('No blockers found by implemented screening rules. Independent verification and human approval remain necessary.')
    section('05','Export audit summary','This report includes source-report hashes and the screening rationale.')
    st.download_button('Download integrated JSON',export_integrated_json(report),'gags_vic_integrated_report.json','application/json',use_container_width=True)
    with st.expander('Review methodology and limitations'):
        for limitation in report['limitations']: st.write('• '+limitation)
else:
    note('Upload your Phase 1 report to start. Do not treat missing reports as evidence that the corresponding risks are absent.')
