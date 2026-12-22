"""Shared project picker and save action; Streamlit imports only inside UI functions."""
from .report_service import database_path, ensure_venture, save_assessment, workflow_status

def project_picker(key='vic_active_project'):
    import streamlit as st
    from gags_platform.workspace import init_db, list_projects
    db = database_path()
    init_db(db)
    projects = [p for p in list_projects(db) if p['project_type'] == 'venture']
    with st.sidebar:
        st.divider()
        st.caption('GAGS-VIC / ACTIVE VENTURE')
        if not projects:
            st.info('Create a venture in GAGS Workspace to save reports.')
            return db, None
        ids = [p['id'] for p in projects]
        selected = st.session_state.get(key, st.session_state.get('gags_selected_project'))
        index = ids.index(selected) if selected in ids else 0
        pid = st.selectbox('Current venture', ids, index=index, format_func=lambda x: next(p['name'] for p in projects if p['id']==x), key=key)
        st.session_state['gags_selected_project'] = pid
        status = workflow_status(db,pid)
        st.caption(' · '.join(f"{k}: {'✓' if v['saved'] else '—'}" for k,v in status.items() if k!='integrated'))
        return db,pid

def save_current_button(db, pid, kind, report, key):
    import streamlit as st
    if not pid:
        st.caption('Select or create a venture project in GAGS Workspace to save this assessment.')
        return
    if st.button('Save assessment to selected venture',key=key):
        try:
            rid=save_assessment(db,pid,kind,report)
            st.success('Saved a new report version: '+rid[:8])
        except (ValueError,TypeError,KeyError) as exc:
            st.error('Save rejected: '+str(exc))
