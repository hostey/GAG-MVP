"""Append-only reviewer decisions for venture-scoped hardware evidence attachments.

Reviewer identity is declared, not authenticated. Do not deploy as an approval authority
until integrated with role-based identity and authorization.
"""
import json
import uuid
from datetime import datetime, timezone
from gags_platform.workspace import connect
from gags_vic.workflow.evidence_documents import init_documents

DECISIONS = ('approved', 'rejected', 'changes_requested')

def init_reviews(db):
    init_documents(db)
    with connect(db) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS vic_evidence_reviews (
          id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          document_id TEXT NOT NULL REFERENCES vic_evidence_documents(id),
          evidence_id TEXT NOT NULL, decision TEXT NOT NULL,
          reviewer_name TEXT NOT NULL, rationale TEXT NOT NULL,
          reviewed_sha256 TEXT NOT NULL, reviewed_at TEXT NOT NULL)''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_vic_review_doc ON vic_evidence_reviews(project_id,document_id,reviewed_at)')

def submit_review(db, project_id, document_id, *, decision, actor_sub, rationale):
    """Fail-closed: trusted OIDC subject, provisioned reviewer, independent submitter."""
    from gags_vic.workflow.evidence_access import require_role, submitter_for
    if decision not in DECISIONS: raise ValueError('Invalid decision')
    rationale = str(rationale).strip()
    if not (10 <= len(rationale) <= 3000): raise ValueError('Rationale must be 10–3000 characters')
    reviewer = require_role(db, project_id, actor_sub, ('reviewer','admin'))
    uploader = submitter_for(db,project_id,document_id)
    if uploader is None:
        raise PermissionError('Legacy document has no authenticated submitter attribution; review blocked')
    if uploader == actor_sub:
        raise PermissionError('Separation of duties: cannot review own submission')
    init_reviews(db)
    from gags_vic.workflow.evidence_documents import read_document
    _, metadata = read_document(db,project_id,document_id)
    with connect(db) as c:
        project = c.execute('SELECT project_type,status FROM projects WHERE id=?',(project_id,)).fetchone()
        if not project or project['project_type']!='venture' or project['status']!='active':
            raise ValueError('An active venture is required')
        rid=uuid.uuid4().hex
        c.execute("""INSERT INTO vic_evidence_reviews
          (id,project_id,document_id,evidence_id,decision,reviewer_name,rationale,reviewed_sha256,reviewed_at)
          VALUES (?,?,?,?,?,?,?,?,?)""", (rid,project_id,document_id,metadata['evidence_id'],decision,
          reviewer['display_name']+' [sub:'+actor_sub+']',rationale,metadata['sha256'],datetime.now(timezone.utc).isoformat()))
    return rid

def list_reviews(db, project_id, document_id=None):
    init_reviews(db)
    with connect(db) as c:
        if document_id:
            rows=c.execute('SELECT * FROM vic_evidence_reviews WHERE project_id=? AND document_id=? ORDER BY reviewed_at DESC,id DESC',(project_id,document_id))
        else:
            rows=c.execute('SELECT * FROM vic_evidence_reviews WHERE project_id=? ORDER BY reviewed_at DESC,id DESC',(project_id,))
        return [dict(r) for r in rows]

def review_status(db,project_id,document_id):
    history=list_reviews(db,project_id,document_id)
    if not history: return {'status':'pending','latest':None,'history_count':0}
    latest=history[0]
    return {'status':latest['decision'],'latest':latest,'history_count':len(history)}
