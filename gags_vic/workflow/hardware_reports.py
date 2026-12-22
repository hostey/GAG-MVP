"""Dedicated hardware report storage; does not modify legacy report types."""
import hashlib
import json
import uuid
from datetime import datetime, timezone
from gags_platform.workspace import connect, init_db

def init_hardware_reports(db):
    init_db(db)
    with connect(db) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS vic_hardware_reports (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            payload TEXT NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL)''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_hardware_project ON vic_hardware_reports(project_id,created_at)')

def save_hardware_report(db, project_id, report):
    init_hardware_reports(db)
    raw=json.dumps(report,sort_keys=True,ensure_ascii=False,allow_nan=False)
    if len(raw.encode('utf8'))>5_000_000: raise ValueError('Report exceeds size limit')
    digest=hashlib.sha256(raw.encode('utf8')).hexdigest()
    now=datetime.now(timezone.utc).isoformat(timespec='seconds')
    rid=uuid.uuid4().hex
    with connect(db) as c:
        p=c.execute('SELECT project_type,status FROM projects WHERE id=?',(project_id,)).fetchone()
        if p is None or p['project_type']!='venture' or p['status']!='active': raise ValueError('An active venture is required')
        c.execute('INSERT INTO vic_hardware_reports VALUES (?,?,?,?,?)',(rid,project_id,raw,digest,now))
        c.execute('UPDATE projects SET updated_at=? WHERE id=?',(now,project_id))
        c.execute('INSERT INTO project_events VALUES (?,?,?,?,?)',(uuid.uuid4().hex,project_id,'hardware_report_saved',digest[:12],now))
    return rid

def latest_hardware_report(db, project_id):
    init_hardware_reports(db)
    with connect(db) as c:
        row=c.execute('SELECT payload,sha256,created_at FROM vic_hardware_reports WHERE project_id=? ORDER BY created_at DESC,rowid DESC LIMIT 1',(project_id,)).fetchone()
        return None if row is None else {'report':json.loads(row['payload']),'sha256':row['sha256'],'created_at':row['created_at']}
