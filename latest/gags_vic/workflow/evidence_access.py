"""Provisioned, project-scoped reviewer permissions. Identity must come from verified OIDC."""
from datetime import datetime, timezone
from gags_platform.workspace import connect, init_db

ROLES = ('submitter', 'reviewer', 'admin')

def init_access(db):
    init_db(db)
    with connect(db) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS vic_evidence_access (
          project_id TEXT NOT NULL REFERENCES projects(id), subject TEXT NOT NULL,
          display_name TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('submitter','reviewer','admin')),
          granted_at TEXT NOT NULL, PRIMARY KEY(project_id,subject))''')
        c.execute('''CREATE TABLE IF NOT EXISTS vic_document_submitters (
          document_id TEXT PRIMARY KEY REFERENCES vic_evidence_documents(id),
          project_id TEXT NOT NULL REFERENCES projects(id), subject TEXT NOT NULL,
          recorded_at TEXT NOT NULL)''')

def provision(db, project_id, subject, name, role):
    """Administrative offline provisioning only; never call from a user-facing form."""
    if role not in ROLES or not subject or not subject.strip() or not name or not name.strip():
        raise ValueError('Valid role, immutable identity subject and name required')
    init_access(db)
    with connect(db) as c:
        p=c.execute('SELECT project_type FROM projects WHERE id=?',(project_id,)).fetchone()
        if not p or p['project_type']!='venture': raise ValueError('Unknown venture')
        c.execute('''INSERT INTO vic_evidence_access VALUES (?,?,?,?,?)
          ON CONFLICT(project_id,subject) DO UPDATE SET display_name=excluded.display_name,role=excluded.role,granted_at=excluded.granted_at''',
          (project_id,subject.strip(),name.strip(),role,datetime.now(timezone.utc).isoformat()))

def principal(db, project_id, subject):
    if not subject: return None
    init_access(db)
    with connect(db) as c:
        r=c.execute('SELECT * FROM vic_evidence_access WHERE project_id=? AND subject=?',(project_id,subject)).fetchone()
        return dict(r) if r else None

def require_role(db,project_id,subject,allowed):
    p=principal(db,project_id,subject)
    if not p or p['role'] not in allowed: raise PermissionError('Access denied: provisioned venture role required')
    return p

def record_submitter(db,project_id,document_id,subject):
    require_role(db,project_id,subject,('submitter','admin'))
    with connect(db) as c:
        r=c.execute('SELECT id FROM vic_evidence_documents WHERE project_id=? AND id=?',(project_id,document_id)).fetchone()
        if not r: raise ValueError('Document does not belong to venture')
        c.execute('INSERT INTO vic_document_submitters VALUES (?,?,?,?)',
                  (document_id,project_id,subject,datetime.now(timezone.utc).isoformat()))

def submitter_for(db,project_id,document_id):
    init_access(db)
    with connect(db) as c:
        r=c.execute('SELECT subject FROM vic_document_submitters WHERE project_id=? AND document_id=?',(project_id,document_id)).fetchone()
        return r['subject'] if r else None
