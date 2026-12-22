"""Visible, synchronized venture selection for all GAGS-VIC Streamlit pages."""
from .report_service import database_path, save_assessment, workflow_status
from .venture_sync import choose_venture, commit_venture_selection


def project_picker(key='vic_active_project'):
    import streamlit as st
    from gags_platform.workspace import init_db, list_projects
    db = database_path()
    try:
        init_db(db)
        projects = [p for p in list_projects(db) if p['project_type'] == 'venture']
    except Exception as exc:
        st.error(f'Cannot open the GAGS workspace database: {exc}')
        st.code(str(db))
        return db, None

    with st.container(border=True):
        st.markdown('#### Active venture')
        if not projects:
            st.warning('No active ventures found in the workspace database. Create one in GAGS Workspace first.')
            st.caption('Database location:')
            st.code(str(db))
            try:
                st.page_link('pages/00_GAGS_Workspace.py', label='Open GAGS Workspace', icon='📁')
            except Exception:
                st.caption('Open GAGS Workspace using the left navigation menu.')
            return db, None

        names = {p['id']: p['name'] for p in projects}
        ids = list(names)
        choose_venture(st, projects, key)
        selected = st.selectbox(
            'Venture / product', ids, format_func=lambda pid: names[pid], key=key,
            on_change=commit_venture_selection, args=(st, key),
            help='This selection is shared with the other VIC pages.'
        )
        st.session_state['gags_selected_project'] = selected
        st.session_state[key + '__last_global'] = selected
        st.caption('Saved venture: ' + names[selected])
        status = workflow_status(db, selected)
        st.caption('Assessment progress: ' + ' · '.join(
            f"{kind.title()}: {'Saved' if value['saved'] else 'Pending'}"
            for kind, value in status.items()
        ))
        with st.expander('Workspace database diagnostics'):
            st.code(str(db))
            st.caption(f'Active ventures in this database: {len(projects)}')
    return db, selected


def save_current_button(db, pid, kind, report, key):
    import streamlit as st
    if not pid:
        st.warning('Create or select a venture before saving an assessment.')
        return
    if st.button('Save assessment to selected venture', key=key):
        try:
            rid = save_assessment(db, pid, kind, report)
            st.success('Saved report version ' + rid[:8] + ' to the selected venture.')
        except (ValueError, TypeError, KeyError) as exc:
            st.error('Save rejected: ' + str(exc))
