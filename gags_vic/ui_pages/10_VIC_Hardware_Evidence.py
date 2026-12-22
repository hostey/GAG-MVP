"""Hardware evidence register; loaded inside the existing Venture Intelligence hub."""
from datetime import date
import streamlit as st
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.hardware_reports import latest_hardware_report
from gags_vic.workflow.hardware_evidence import FIELDS, STATUSES, add_evidence, list_evidence, reconcile

st.set_page_config(page_title='GAGS | Hardware Evidence',layout='wide')
st.title('Hardware Assumption Evidence')
st.caption('Source-linked financial assumptions · Venture-scoped · No automatic source authentication')
db,pid=project_picker(key='vic_hardware_evidence_project')
if not pid: st.stop()
latest=latest_hardware_report(db,pid)
if not latest:
    st.warning('Save a hardware financial assessment for this venture first.')
    st.stop()
report=latest['report']
st.info('Latest saved hardware assessment: '+latest['created_at']+' · '+report['currency'])
with st.form('hardware_evidence_form_'+pid):
    st.subheader('Record supporting evidence')
    field=st.selectbox('Financial assumption',list(FIELDS),format_func=lambda x:FIELDS[x])
    a,b=st.columns(2)
    with a:
        claimed_value=st.number_input('Value in '+report['currency'],min_value=0.0,value=float(report['inputs'][field]))
        source_type=st.selectbox('Evidence type',['Supplier quotation','Customer interview','Purchase order','Invoice','Pilot observation','Market survey','Cost estimate','Other'])
        observed_on=st.date_input('Evidence observed on',value=date.today(),max_value=date.today())
    with b:
        source_reference=st.text_input('Source reference / document ID',help='Record a traceable identifier. Do not enter confidential credentials.')
        verification_status=st.selectbox('Review status',STATUSES)
        notes=st.text_area('Evidence notes')
    submitted=st.form_submit_button('Save evidence record',type='primary')
if submitted:
    try:
        eid=add_evidence(db,pid,field=field,claimed_value=claimed_value,currency=report['currency'],
            source_type=source_type,source_reference=source_reference,observed_on=observed_on.isoformat(),
            verification_status=verification_status,notes=notes)
        st.success('Evidence saved: '+eid[:8])
    except ValueError as exc: st.error(str(exc))
rows=list_evidence(db,pid)
result=reconcile(report,rows)
st.subheader('Assumption reconciliation')
if result['all_checked_and_aligned']:
    st.success('All tracked values align with evidence marked independently checked. Human verification remains necessary.')
else:
    st.warning(f'{len(result["gaps"])} evidence gaps or mismatches require attention.')
st.dataframe([{'Assumption':FIELDS[k],'Model value':v['financial_value'],'Evidence value':v['evidence_value'],
               'Result':v['status'],'Source':v.get('source_reference','')} for k,v in result['findings'].items()],use_container_width=True)
with st.expander('Evidence history and limitations'):
    st.dataframe(rows,use_container_width=True)
    for limitation in result['limitations']: st.caption('• '+limitation)
