"""Canonical workspace location and consistent venture selection across embedded pages."""
from __future__ import annotations
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def database_path():
    configured = os.environ.get('GAGS_WORKSPACE_DB', '').strip()
    return Path(configured).expanduser().resolve() if configured else ROOT / 'data' / 'gags_workspace.sqlite3'


def inspect_database(path=None):
    path = Path(path or database_path()).resolve()
    if not path.is_file():
        return False, f'Database file not found: {path}'
    try:
        with sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='projects'").fetchone():
                return False, f'Database has no projects table: {path}'
    except sqlite3.Error as exc:
        return False, f'Unable to read workspace database {path}: {exc}'
    return True, ''


def choose_venture(st, projects, key):
    """Reconcile the global selection with a per-widget key on every rerun.

    Streamlit widget keys persist between reruns. The global selection is the
    authoritative cross-page value; widget callbacks update it immediately.
    """
    ids = [p['id'] for p in projects if p['project_type'] == 'venture' and p['status'] == 'active']
    if not ids:
        st.session_state.pop('gags_selected_project', None)
        return None
    shared = st.session_state.get('gags_selected_project')
    if shared not in ids:
        shared = ids[0]
        st.session_state['gags_selected_project'] = shared
    previous = st.session_state.get(key + '__last_global')
    if st.session_state.get(key) not in ids or previous != shared:
        st.session_state[key] = shared
    st.session_state[key + '__last_global'] = shared
    return shared


def commit_venture_selection(st, key):
    selected = st.session_state[key]
    st.session_state['gags_selected_project'] = selected
    st.session_state[key + '__last_global'] = selected
