"""SQLite-backed venture and investigation workspaces; no implicit seed data."""
from __future__ import annotations
import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_TYPES = ("venture", "ai_investigation")
REPORT_TYPES = ("financial", "market", "assumption", "competition", "integrated")

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

@contextmanager
def connect(db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db(db_path):
    with connect(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS projects (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, project_type TEXT NOT NULL,
          description TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active',
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          CHECK(project_type IN ('venture','ai_investigation')),
          CHECK(status IN ('active','archived'))
        );
        CREATE TABLE IF NOT EXISTS project_reports (
          id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          report_type TEXT NOT NULL, payload TEXT NOT NULL, sha256 TEXT NOT NULL,
          created_at TEXT NOT NULL,
          CHECK(report_type IN ('financial','market','assumption','competition','integrated'))
        );
        CREATE INDEX IF NOT EXISTS idx_reports_project ON project_reports(project_id, created_at);
        CREATE TABLE IF NOT EXISTS project_events (
          id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          event_type TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL
        );
        """)

def create_project(db_path, name, project_type='venture', description=''):
    name = str(name).strip()
    if not name or len(name)>180: raise ValueError('Project name must be 1–180 characters')
    if project_type not in PROJECT_TYPES: raise ValueError('Unsupported project type')
    pid = str(uuid.uuid4()); now=utc_now()
    with connect(db_path) as conn:
        conn.execute('INSERT INTO projects VALUES (?,?,?,?,?,?,?)', (pid,name,project_type,str(description).strip(),'active',now,now))
        conn.execute('INSERT INTO project_events VALUES (?,?,?,?,?)', (str(uuid.uuid4()),pid,'project_created',name,now))
    return pid

def list_projects(db_path, include_archived=False):
    with connect(db_path) as conn:
        q='SELECT * FROM projects' + ('' if include_archived else " WHERE status='active'") + ' ORDER BY updated_at DESC, id DESC'
        return [dict(row) for row in conn.execute(q)]

def get_project(db_path, project_id):
    with connect(db_path) as conn:
        row=conn.execute('SELECT * FROM projects WHERE id=?',(project_id,)).fetchone()
        return dict(row) if row else None

def set_project_status(db_path, project_id, status):
    if status not in ('active','archived'): raise ValueError('Unsupported status')
    with connect(db_path) as conn:
        cur=conn.execute('UPDATE projects SET status=?,updated_at=? WHERE id=?',(status,utc_now(),project_id))
        if not cur.rowcount: raise ValueError('Project not found')
        conn.execute('INSERT INTO project_events VALUES (?,?,?,?,?)',(str(uuid.uuid4()),project_id,'status_changed',status,utc_now()))

def save_report(db_path, project_id, report_type, payload):
    if report_type not in REPORT_TYPES: raise ValueError('Unsupported report type')
    if not isinstance(payload,dict): raise ValueError('Report must be a JSON object')
    raw=json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if len(raw.encode('utf-8'))>5_000_000: raise ValueError('Report exceeds 5 MB limit')
    digest=hashlib.sha256(raw.encode('utf-8')).hexdigest()
    rid=str(uuid.uuid4()); now=utc_now()
    with connect(db_path) as conn:
        row=conn.execute('SELECT project_type,status FROM projects WHERE id=?',(project_id,)).fetchone()
        if not row: raise ValueError('Project not found')
        if row['status']!='active': raise ValueError('Cannot add reports to archived projects')
        if row['project_type']!='venture': raise ValueError('VIC reports require a venture project')
        conn.execute('INSERT INTO project_reports VALUES (?,?,?,?,?,?)',(rid,project_id,report_type,raw,digest,now))
        conn.execute('UPDATE projects SET updated_at=? WHERE id=?',(now,project_id))
        conn.execute('INSERT INTO project_events VALUES (?,?,?,?,?)',(str(uuid.uuid4()),project_id,'report_saved',f'{report_type}:{digest[:12]}',now))
    return rid

def list_reports(db_path, project_id):
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute('SELECT id,project_id,report_type,sha256,created_at FROM project_reports WHERE project_id=? ORDER BY created_at DESC,rowid DESC',(project_id,))]

def latest_reports(db_path, project_id):
    result={}
    with connect(db_path) as conn:
        for r in conn.execute('SELECT report_type,payload FROM project_reports WHERE project_id=? ORDER BY created_at DESC,rowid DESC',(project_id,)):
            if r['report_type'] not in result: result[r['report_type']]=json.loads(r['payload'])
    return result

def list_events(db_path, project_id, limit=25):
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute('SELECT event_type,detail,created_at FROM project_events WHERE project_id=? ORDER BY created_at DESC,rowid DESC LIMIT ?',(project_id,max(1,min(100,int(limit)))))]
