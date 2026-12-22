"""Hardware evidence register; loaded inside the existing Venture Intelligence hub."""
from datetime import date
import streamlit as st
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.hardware_reports import latest_hardware_report
from gags_vic.workflow.hardware_evidence import FIELDS, STATUSES, add_evidence, list_evidence, reconcile
from gags_vic.workflow.evidence_documents import save_document, list_documents, read_document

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
st.subheader('Evidence quality policy')
max_age_days=st.number_input('Maximum evidence age (days)',min_value=1,max_value=3650,value=180,step=30,help='Screening policy; older evidence is flagged as stale.')
result=reconcile(report,rows,max_age_days=int(max_age_days))
st.subheader('Assumption reconciliation')
if result['all_checked_and_aligned']:
    st.success('All tracked values align with evidence marked independently checked. Human verification remains necessary.')
else:
    st.warning(f'{len(result["gaps"])} evidence gaps or mismatches require attention.')
st.dataframe([{'Assumption':FIELDS[k],'Model value':v['financial_value'],'Evidence value':v['evidence_value'],
               'Result':v['status'],'Age (days)':v.get('age_days'),'Conflicts':len(v.get('conflicting_evidence_ids',[])),'Source':v.get('source_reference','')} for k,v in result['findings'].items()],use_container_width=True)
with st.expander('Evidence history and limitations'):
    st.dataframe(rows,use_container_width=True)
    for limitation in result['limitations']: st.caption('• '+limitation)

st.divider()
st.subheader('Document-backed evidence')
from gags_vic.workflow.evidence_access import require_role, record_submitter, principal
# Only trust Streamlit's verified OIDC identity, never an editable text field.
user = getattr(st, 'user', None)
authenticated = bool(user is not None and getattr(user, 'is_logged_in', False))
actor_sub = str(getattr(user, 'sub', '') or '') if authenticated else ''
access = principal(db, pid, actor_sub) if actor_sub else None
if not access:
    st.warning('Document submission and review require configured Streamlit OIDC login and an administrator-provisioned venture role.')

st.caption('Documents are linked to individual evidence records. SHA-256 checks integrity, not authenticity or independent verification. Uploaded files are stored locally; protect your data directory with appropriate access controls.')
if rows:
    evidence_options={r['id']: f"{FIELDS.get(r['field'],r['field'])} · {r['source_reference']} · {r['id'][:8]}" for r in rows}
    with st.form('evidence_document_upload_'+pid):
        chosen=st.selectbox('Attach to evidence record',list(evidence_options),format_func=lambda x:evidence_options[x])
        uploaded=st.file_uploader('Supporting file (PDF, PNG, JPEG, CSV, TXT; maximum 12 MiB)',type=['pdf','png','jpg','jpeg','csv','txt'])
        attach=st.form_submit_button('Attach supporting document')
    if attach:
        if not access or access['role'] not in ('submitter','admin'):
            st.error('Access denied: submitter permission required.')
            st.stop()
        if uploaded is None: st.error('Select a document first.')
        else:
            try:
                document_id=save_document(db,pid,chosen,uploaded.name,uploaded.getvalue())
                record_submitter(db,pid,document_id,actor_sub)
                st.success('Document attached: '+document_id[:8])
            except (ValueError,OSError,PermissionError) as exc: st.error(str(exc))
    docs=list_documents(db,pid)
    if docs:
        st.dataframe([{'Document ID':r['id'][:8],'Evidence ID':r['evidence_id'][:8], 'File':r['original_name'],'SHA-256':r['sha256'],'Bytes':r['size_bytes'],'Uploaded':r['uploaded_at']} for r in docs],use_container_width=True)
        doc_lookup={r['id']:r for r in docs}
        selected_doc=st.selectbox('Inspect or retrieve attachment',list(doc_lookup),format_func=lambda x:doc_lookup[x]['original_name']+' · '+x[:8])
        try:
            document_bytes,metadata=read_document(db,pid,selected_doc)
            st.download_button('Download verified attachment',document_bytes,file_name=metadata['original_name'],key='evidence_download_'+selected_doc)
            st.caption('Stored-file integrity check passed. This does not establish source authenticity.')
        except (ValueError,OSError) as exc: st.error('Document integrity or storage error: '+str(exc))
else:
    st.info('Create an evidence record before attaching a document.')

st.divider()
st.subheader('Document review and decision register')
st.caption('Review decisions require verified OIDC identity and a provisioned reviewer role. Document approval does not establish external source authenticity.')
from gags_vic.workflow.evidence_review import DECISIONS, submit_review, list_reviews, review_status
review_docs=list_documents(db,pid)
if review_docs:
    review_lookup={d['id']:d for d in review_docs}
    with st.form('evidence_review_form_'+pid):
        review_doc=st.selectbox('Document to review',list(review_lookup),format_func=lambda x:review_lookup[x]['original_name']+' · '+x[:8])
        review_decision=st.selectbox('Review decision',DECISIONS)
        st.caption('Reviewer identity comes from the authenticated OIDC session, not a free-text name.')
        rationale=st.text_area('Decision rationale and required corrections')
        save_review=st.form_submit_button('Record review decision')
    if save_review:
        try:
            review_id=submit_review(db,pid,review_doc,decision=review_decision,actor_sub=actor_sub,rationale=rationale)
            st.success('Review decision recorded: '+review_id[:8])
        except (ValueError,OSError,PermissionError) as exc: st.error(str(exc))
    status=review_status(db,pid,review_doc)
    st.write('Latest declared review status:',status['status'])
    history=list_reviews(db,pid)
    if history:
        st.dataframe([{'Document':r['document_id'][:8],'Decision':r['decision'],'Reviewer (declared)':r['reviewer_name'],
                       'Rationale':r['rationale'],'Reviewed at':r['reviewed_at'],'SHA-256':r['reviewed_sha256']} for r in history],use_container_width=True)
else:
    st.info('Attach a supporting document before recording a review.')
