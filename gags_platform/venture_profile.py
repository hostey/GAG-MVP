"""Project-scoped venture profiles, stored separately from financial reports."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from .workspace import connect, init_db

BUSINESS_MODELS = ('Subscription / SaaS','One-time product sales','Usage-based','Marketplace / Commission','Licensing','Services / Consulting','Hardware + recurring service','Other')
PRODUCT_TYPES = ('Software','Hardware','Hybrid hardware and software','Service','Research / IP','Other')
STAGES = ('Idea','Problem discovery','Prototype','MVP','Pilot','Early revenue','Growth','Other')
FIELDS = ('problem_statement','proposed_solution','target_customers','geographic_market','business_model','product_type','development_stage','revenue_model_notes','distribution_channels','key_assumptions','regulatory_considerations')
CHOICES = {'business_model': BUSINESS_MODELS, 'product_type': PRODUCT_TYPES, 'development_stage': STAGES}

def init_profile_db(db_path):
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS venture_profiles (
            project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
            payload TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        )''')
        conn.execute('''CREATE TABLE IF NOT EXISTS venture_profile_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            revision INTEGER NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL,
            UNIQUE(project_id,revision)
        )''')

def _clean(data):
    if not isinstance(data, dict):
        raise ValueError('Profile must be an object')
    unknown = set(data) - set(FIELDS)
    if unknown: raise ValueError('Unknown fields: ' + ', '.join(sorted(unknown)))
    out = {}
    for field in FIELDS:
        value = data.get(field, '')
        if not isinstance(value, str): raise ValueError(f'{field} must be text')
        value = value.strip()
        if len(value) > 4000: raise ValueError(f'{field} exceeds 4000 characters')
        if field in CHOICES and value and value not in CHOICES[field]:
            raise ValueError(f'Invalid {field} selection')
        out[field] = value
    return out

def get_venture_profile(db_path, project_id):
    init_profile_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute('SELECT payload,revision,updated_at FROM venture_profiles WHERE project_id=?', (project_id,)).fetchone()
        if not row: return None
        return {'project_id': project_id, 'revision': row['revision'], 'updated_at': row['updated_at'], 'profile': json.loads(row['payload'])}

def save_venture_profile(db_path, project_id, data, expected_revision=None):
    """Atomic upsert with optional optimistic concurrency check and immutable history."""
    cleaned = _clean(data)
    init_profile_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    payload = json.dumps(cleaned, sort_keys=True, ensure_ascii=False)
    with connect(db_path) as conn:
        project = conn.execute('SELECT project_type,status FROM projects WHERE id=?', (project_id,)).fetchone()
        if project is None: raise ValueError('Project not found')
        if project['project_type'] != 'venture': raise ValueError('Profile requires a venture')
        if project['status'] != 'active': raise ValueError('Archived venture cannot be edited')
        current = conn.execute('SELECT revision FROM venture_profiles WHERE project_id=?', (project_id,)).fetchone()
        revision = current['revision'] if current else 0
        if expected_revision is not None and expected_revision != revision:
            raise ValueError('Profile was updated elsewhere. Reload before saving.')
        new_revision = revision + 1
        conn.execute('''INSERT INTO venture_profiles(project_id,payload,revision,updated_at)
            VALUES (?,?,?,?) ON CONFLICT(project_id) DO UPDATE SET
            payload=excluded.payload,revision=excluded.revision,updated_at=excluded.updated_at''',
            (project_id,payload,new_revision,now))
        conn.execute('INSERT INTO venture_profile_history(project_id,revision,payload,created_at) VALUES (?,?,?,?)',
                     (project_id,new_revision,payload,now))
        conn.execute('UPDATE projects SET updated_at=? WHERE id=?',(now,project_id))
        conn.execute('INSERT INTO project_events(id,project_id,event_type,detail,created_at) VALUES (?,?,?,?,?)',
                     (__import__('uuid').uuid4().hex,project_id,'venture_profile_saved',f'revision:{new_revision}',now))
    return new_revision

def list_profile_history(db_path, project_id):
    init_profile_db(db_path)
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute('SELECT revision,created_at FROM venture_profile_history WHERE project_id=? ORDER BY revision DESC', (project_id,))]
