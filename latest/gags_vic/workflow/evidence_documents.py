"""Local, venture-scoped evidence document store. Hashes prove byte consistency, not authenticity."""
import hashlib
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from gags_platform.workspace import connect, init_db

MAX_BYTES = 12 * 1024 * 1024
ALLOWED = {'.pdf', '.png', '.jpg', '.jpeg', '.csv', '.txt'}

def init_documents(db):
    init_db(db)
    with connect(db) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS vic_evidence_documents (
          id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          evidence_id TEXT NOT NULL, original_name TEXT NOT NULL, stored_name TEXT NOT NULL,
          sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL, uploaded_at TEXT NOT NULL,
          FOREIGN KEY(evidence_id) REFERENCES vic_hardware_evidence(id))''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_vic_docs_project ON vic_evidence_documents(project_id,evidence_id)')

def _store_root(db):
    return Path(db).resolve().parent / 'evidence_documents'

def save_document(db, project_id, evidence_id, original_name, content):
    """Store immutable bytes and a scoped DB record; never trust client paths."""
    from gags_vic.workflow.hardware_evidence import init_evidence
    init_evidence(db)
    init_documents(db)
    name = Path(str(original_name).replace('\\','/')).name
    suffix = Path(name).suffix.lower()
    if not name or suffix not in ALLOWED or len(name)>180:
        raise ValueError('Unsupported document filename or extension')
    if not isinstance(content,bytes) or not 0 < len(content) <= MAX_BYTES:
        raise ValueError('Document must be nonempty and no larger than 12 MiB')
    # Basic signature screening; not malware detection or file authenticity.
    if suffix=='.pdf' and not content.startswith(b'%PDF-'):
        raise ValueError('File content does not appear to be PDF')
    if suffix=='.png' and not content.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('File content does not appear to be PNG')
    if suffix in {'.jpg','.jpeg'} and not content.startswith(b'\xff\xd8\xff'):
        raise ValueError('File content does not appear to be JPEG')
    with connect(db) as c:
        project=c.execute('SELECT project_type,status FROM projects WHERE id=?',(project_id,)).fetchone()
        evidence=c.execute('SELECT id FROM vic_hardware_evidence WHERE id=? AND project_id=?',(evidence_id,project_id)).fetchone()
        if not project or project['project_type']!='venture' or project['status']!='active' or not evidence:
            raise ValueError('Active venture and matching evidence record required')
    digest=hashlib.sha256(content).hexdigest()
    doc_id=uuid.uuid4().hex
    folder=_store_root(db) / project_id
    folder.mkdir(parents=True,exist_ok=True)
    stored=doc_id+suffix
    target=folder/stored
    fd,tmp=tempfile.mkstemp(prefix='.pending-',dir=folder)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,target)
        try:
            with connect(db) as c:
                c.execute('INSERT INTO vic_evidence_documents VALUES (?,?,?,?,?,?,?,?)',
                    (doc_id,project_id,evidence_id,name,stored,digest,len(content),datetime.now(timezone.utc).isoformat()))
        except Exception:
            target.unlink(missing_ok=True)
            raise
    finally:
        Path(tmp).unlink(missing_ok=True)
    return doc_id

def list_documents(db,project_id,evidence_id=None):
    init_documents(db)
    with connect(db) as c:
        if evidence_id is None:
            rows=c.execute('SELECT * FROM vic_evidence_documents WHERE project_id=? ORDER BY uploaded_at DESC',(project_id,))
        else:
            rows=c.execute('SELECT * FROM vic_evidence_documents WHERE project_id=? AND evidence_id=? ORDER BY uploaded_at DESC',(project_id,evidence_id))
        return [dict(r) for r in rows]

def read_document(db,project_id,doc_id):
    init_documents(db)
    with connect(db) as c:
        row=c.execute('SELECT * FROM vic_evidence_documents WHERE project_id=? AND id=?',(project_id,doc_id)).fetchone()
    if row is None: raise ValueError('Document not found for this venture')
    path=_store_root(db)/project_id/row['stored_name']
    content=path.read_bytes()
    if len(content)!=row['size_bytes'] or hashlib.sha256(content).hexdigest()!=row['sha256']:
        raise ValueError('Stored document failed integrity check')
    return content,dict(row)
