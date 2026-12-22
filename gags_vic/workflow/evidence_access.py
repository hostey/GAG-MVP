"""Provisioned, project-scoped reviewer permissions. Identity must come from verified OIDC."""
from datetime import datetime, timezone
import uuid
from gags_platform.workspace import connect, init_db

ROLES = ('submitter', 'reviewer', 'admin')

def _platform_admin_subjects():
    try:
        import streamlit as st
        return {str(value).strip() for value in st.secrets.get('gags', {}).get('platform_admin_subjects', [])}
    except Exception:
        return set()

def _require_platform_admin(actor_sub):
    if str(actor_sub or '').strip() not in _platform_admin_subjects():
        raise PermissionError('Only a configured GAGS platform administrator can assign or revoke venture roles.')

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
        c.execute('''CREATE TABLE IF NOT EXISTS gags_access_requests (
          request_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
          subject TEXT NOT NULL, display_name TEXT NOT NULL,
          requested_role TEXT NOT NULL CHECK(requested_role='reviewer'),
          reason TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','approved','declined')),
          requested_at TEXT NOT NULL, resolved_at TEXT, resolved_by_sub TEXT,
          resolved_by_name TEXT, resolution_note TEXT,
          UNIQUE(project_id,subject))''')
        c.execute('''CREATE TABLE IF NOT EXISTS gags_role_audit (
          audit_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
          actor_sub TEXT NOT NULL, actor_name TEXT NOT NULL,
          target_sub TEXT NOT NULL, target_name TEXT NOT NULL,
          action TEXT NOT NULL, old_role TEXT, new_role TEXT, detail TEXT NOT NULL,
          occurred_at TEXT NOT NULL)''')
        c.execute('''CREATE TABLE IF NOT EXISTS gags_user_directory (
          subject TEXT PRIMARY KEY, display_name TEXT NOT NULL, email TEXT NOT NULL DEFAULT '',
          issuer TEXT NOT NULL DEFAULT '', email_verified INTEGER NOT NULL DEFAULT 0,
          first_seen TEXT NOT NULL, last_seen TEXT NOT NULL)''')
        columns={row['name'] for row in c.execute('PRAGMA table_info(gags_user_directory)')}
        if 'issuer' not in columns:
            c.execute("ALTER TABLE gags_user_directory ADD COLUMN issuer TEXT NOT NULL DEFAULT ''")
        if 'email_verified' not in columns:
            c.execute("ALTER TABLE gags_user_directory ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0")
        c.execute("UPDATE gags_user_directory SET issuer='https://accounts.google.com',email_verified=1 WHERE issuer='' AND subject NOT LIKE 'oidc:%'")


def record_identity(db, subject, display_name, email='', issuer='', email_verified=False):
    """Record the minimum verified OIDC claims needed for staff onboarding."""
    subject, display_name = str(subject or '').strip(), str(display_name or '').strip()
    email = str(email or '').strip().lower()
    issuer=str(issuer or '').strip()
    if not subject or len(subject)>500 or not display_name or len(display_name)>320 or len(email)>320 or not issuer or len(issuer)>500:
        raise ValueError('Valid OIDC identity required')
    init_access(db)
    now=datetime.now(timezone.utc).isoformat()
    with connect(db) as c:
        c.execute('''INSERT INTO gags_user_directory
          (subject,display_name,email,issuer,email_verified,first_seen,last_seen)
          VALUES (?,?,?,?,?,?,?)
          ON CONFLICT(subject) DO UPDATE SET display_name=excluded.display_name,email=excluded.email,
            issuer=excluded.issuer,email_verified=excluded.email_verified,last_seen=excluded.last_seen''',
          (subject,display_name,email,issuer,int(bool(email_verified)),now,now))


def list_known_identities(db, actor_sub):
    """Return the onboarding directory only to a configured platform admin."""
    _require_platform_admin(actor_sub)
    with connect(db) as c:
        return [dict(row) for row in c.execute(
            'SELECT subject,display_name,email,issuer,email_verified,first_seen,last_seen FROM gags_user_directory ORDER BY last_seen DESC LIMIT 500')]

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
    try:
        import streamlit as st
        platform_admins = {str(value).strip() for value in st.secrets.get('gags',{}).get('platform_admin_subjects',[])}
        if subject in platform_admins:
            with connect(db) as c:
                project = c.execute("SELECT name,project_type,status FROM projects WHERE id=?",(project_id,)).fetchone()
            if project and project['project_type']=='venture' and project['status']=='active':
                return {'project_id':project_id,'subject':subject,'display_name':str(getattr(st.user,'name','Platform administrator')),'role':'admin','granted_at':'platform allowlist'}
    except Exception:
        # Non-Streamlit administrative scripts continue to use explicit
        # venture grants; only the live authenticated app reads this allowlist.
        pass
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


def request_reviewer_access(db, case_id, subject, name, reason):
    """Create a venture-scoped reviewer onboarding request from a signed-in identity."""
    subject, name = str(subject or '').strip(), str(name or '').strip()
    reason = str(reason or '').strip()
    case_id = str(case_id or '').strip().upper()
    if not subject or len(subject) > 500 or not name or len(name) > 320:
        raise ValueError('A verified OIDC identity and display name are required.')
    if not case_id or len(case_id) > 40:
        raise ValueError('Enter the GAGS case ID shown on the submission receipt.')
    if len(reason) < 10 or len(reason) > 1200:
        raise ValueError('Explain the work you will perform (10–1,200 characters).')
    init_access(db)
    with connect(db) as c:
        case = c.execute('SELECT project_id FROM gags_submissions WHERE upper(case_id)=?', (case_id,)).fetchone()
        if not case:
            raise ValueError('No matching GAGS case was found. Check the case ID and try again.')
        pid = case['project_id']
        current = c.execute('SELECT role FROM vic_evidence_access WHERE project_id=? AND subject=?', (pid, subject)).fetchone()
        if current and current['role'] in ('reviewer','admin'):
            raise ValueError('This identity already has reviewer or administrator access.')
        if current and current['role'] == 'submitter':
            raise ValueError('This identity is the submitter. Keep that role so the submitter report remains available; request access with a separate staff account.')
        now = datetime.now(timezone.utc).isoformat()
        prior = c.execute('SELECT request_id,status FROM gags_access_requests WHERE project_id=? AND subject=?', (pid, subject)).fetchone()
        if prior and prior['status'] == 'pending':
            raise ValueError('A reviewer onboarding request for this case is already pending.')
        request_id = prior['request_id'] if prior else str(uuid.uuid4())
        if prior:
            c.execute('''UPDATE gags_access_requests SET display_name=?,requested_role='reviewer',reason=?,status='pending',requested_at=?,resolved_at=NULL,resolved_by_sub=NULL,resolved_by_name=NULL,resolution_note=NULL WHERE request_id=?''', (name, reason, now, request_id))
        else:
            c.execute('''INSERT INTO gags_access_requests
              (request_id,project_id,subject,display_name,requested_role,reason,status,requested_at)
              VALUES(?,?,?,?,'reviewer',?,'pending',?)''', (request_id,pid,subject,name,reason,now))
        c.execute('''INSERT INTO gags_role_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                  (str(uuid.uuid4()),pid,subject,name,subject,name,'access_requested',None,'reviewer',reason,now))
    return request_id


def admin_projects(db, actor_sub):
    """Return active ventures for a configured platform admin or venture admin."""
    from gags_platform.workspace import list_projects
    # A platform admin may be allowlisted in .streamlit/secrets.toml by the
    # deployment owner. The list is passed explicitly by the UI and never
    # inferred from an email address.
    platform_admin_subjects = _platform_admin_subjects()
    if actor_sub in platform_admin_subjects:
        return [p for p in list_projects(db) if p['project_type']=='venture']
    return [p for p in list_projects(db) if p['project_type']=='venture'
            and (principal(db,p['id'],actor_sub) or {}).get('role')=='admin']


def _require_admin(db, project_id, actor_sub):
    platform_admin_subjects = _platform_admin_subjects()
    if actor_sub in platform_admin_subjects:
        return {'role': 'admin', 'subject': actor_sub}
    return require_role(db, project_id, actor_sub, ('admin',))


def assign_venture_role(db, project_id, actor_sub, actor_name, target_sub, target_name, role):
    """Grant reviewer or Venture Admin on one venture; only platform Admin can grant."""
    _require_platform_admin(actor_sub)
    actor_name = str(actor_name or '').strip()
    target_sub, target_name = str(target_sub or '').strip(), str(target_name or '').strip()
    role = str(role or '').strip()
    if role not in ('reviewer', 'admin'):
        raise ValueError('Choose Reviewer or Venture Admin.')
    if not actor_name or not target_sub or len(target_sub) > 500 or not target_name or len(target_name) > 320:
        raise ValueError('A verified account, display name and administrator name are required.')
    if target_sub == actor_sub:
        raise ValueError('The platform administrator cannot provision their own venture role here.')
    init_access(db)
    now = datetime.now(timezone.utc).isoformat()
    with connect(db) as c:
        project = c.execute("SELECT name, project_type, status FROM projects WHERE id=?", (project_id,)).fetchone()
        if not project or project['project_type'] != 'venture' or project['status'] != 'active':
            raise ValueError('Select an active venture.')
        prior = c.execute('SELECT role FROM vic_evidence_access WHERE project_id=? AND subject=?', (project_id, target_sub)).fetchone()
        if prior:
            raise ValueError(f"This identity already has the {prior['role']} role for this venture. Remove that role before granting another.")
        c.execute('INSERT INTO vic_evidence_access VALUES (?,?,?,?,?)', (project_id, target_sub, target_name, role, now))
        action = 'venture_admin_granted' if role == 'admin' else 'reviewer_granted'
        c.execute('''INSERT INTO gags_role_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                  (str(uuid.uuid4()), project_id, actor_sub, actor_name, target_sub, target_name,
                   action, None, role, 'Granted by platform administrator in the role assignment panel', now))


def revoke_venture_role(db, project_id, actor_sub, actor_name, target_sub):
    """Revoke reviewer or Venture Admin access from one venture; preserve submitter ownership."""
    _require_platform_admin(actor_sub)
    actor_name, target_sub = str(actor_name or '').strip(), str(target_sub or '').strip()
    if not actor_name or not target_sub:
        raise ValueError('Administrator and target identity are required.')
    if target_sub == actor_sub:
        raise ValueError('Use another platform administrator to revoke your own venture-specific role.')
    now = datetime.now(timezone.utc).isoformat()
    with connect(db) as c:
        target = c.execute('SELECT display_name, role FROM vic_evidence_access WHERE project_id=? AND subject=?',
                           (project_id, target_sub)).fetchone()
        if not target or target['role'] not in ('reviewer', 'admin'):
            raise ValueError('Only Reviewer or Venture Admin access can be revoked here. Submitter records are protected.')
        c.execute('DELETE FROM vic_evidence_access WHERE project_id=? AND subject=?', (project_id, target_sub))
        action = 'venture_admin_revoked' if target['role'] == 'admin' else 'reviewer_removed'
        c.execute('''INSERT INTO gags_role_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                  (str(uuid.uuid4()), project_id, actor_sub, actor_name, target_sub, target['display_name'],
                   action, target['role'], None, 'Revoked by platform administrator in the role assignment panel', now))


def access_roster(db, project_id, actor_sub):
    _require_admin(db, project_id, actor_sub)
    with connect(db) as c:
        return [dict(r) for r in c.execute(
            '''SELECT a.subject,COALESCE(NULLIF(d.display_name,''),a.display_name) AS display_name,
                      COALESCE(d.email,'') AS email,a.role,a.granted_at
               FROM vic_evidence_access a LEFT JOIN gags_user_directory d ON d.subject=a.subject
               WHERE a.project_id=? ORDER BY a.role,display_name''',
            (project_id,))]


def onboarding_requests(db, project_id, actor_sub, status='pending'):
    _require_admin(db, project_id, actor_sub)
    with connect(db) as c:
        return [dict(r) for r in c.execute(
            '''SELECT request_id,subject,display_name,requested_role,reason,status,requested_at
               FROM gags_access_requests WHERE project_id=? AND status=? ORDER BY requested_at''',
            (project_id,status))]


def resolve_reviewer_request(db, project_id, request_id, actor_sub, actor_name, approve, note=''):
    """Approve or decline a request; only an admin for this venture can resolve it."""
    _require_admin(db, project_id, actor_sub)
    actor_name, note = str(actor_name or '').strip(), str(note or '').strip()
    if not actor_name or len(note) > 1200:
        raise ValueError('Administrator name is required; resolution note is limited to 1,200 characters.')
    now = datetime.now(timezone.utc).isoformat()
    with connect(db) as c:
        req = c.execute('SELECT * FROM gags_access_requests WHERE request_id=? AND project_id=?', (request_id,project_id)).fetchone()
        if not req or req['status']!='pending':
            raise ValueError('This onboarding request is no longer pending. Refresh the page.')
        existing = c.execute('SELECT role FROM vic_evidence_access WHERE project_id=? AND subject=?', (project_id,req['subject'])).fetchone()
        if approve:
            if existing:
                raise ValueError('The identity already has a venture role. No role was overwritten; preserve submitter access and resolve the account assignment with the administrator.')
            c.execute('INSERT INTO vic_evidence_access VALUES (?,?,?,?,?)', (project_id,req['subject'],req['display_name'],'reviewer',now))
            action, new_role, status = 'reviewer_granted','reviewer','approved'
        else:
            action, new_role, status = 'reviewer_request_declined',None,'declined'
        c.execute('''UPDATE gags_access_requests SET status=?,resolved_at=?,resolved_by_sub=?,resolved_by_name=?,resolution_note=? WHERE request_id=?''',
                  (status,now,actor_sub,actor_name,note,request_id))
        c.execute('''INSERT INTO gags_role_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                  (str(uuid.uuid4()),project_id,actor_sub,actor_name,req['subject'],req['display_name'],action,existing['role'] if existing else None,new_role,note,now))


def add_reviewer(db, project_id, actor_sub, actor_name, target_sub, target_name):
    """Admin-only direct provisioning for a person already verified out-of-band."""
    _require_admin(db, project_id, actor_sub)
    target_sub,target_name=str(target_sub or '').strip(),str(target_name or '').strip()
    if not target_sub or len(target_sub)>500 or not target_name or len(target_name)>320:
        raise ValueError('Enter the reviewer display name and exact OIDC identity key.')
    if target_sub == actor_sub:
        raise ValueError('Use a separate staff identity for review duties.')
    now=datetime.now(timezone.utc).isoformat()
    with connect(db) as c:
        prior=c.execute('SELECT role FROM vic_evidence_access WHERE project_id=? AND subject=?',(project_id,target_sub)).fetchone()
        if prior:
            raise ValueError('This identity already has a role for this venture. Existing access was not changed.')
        c.execute('INSERT INTO vic_evidence_access VALUES (?,?,?,?,?)',(project_id,target_sub,target_name,'reviewer',now))
        c.execute('''INSERT INTO gags_role_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                  (str(uuid.uuid4()),project_id,actor_sub,str(actor_name),target_sub,target_name,'reviewer_granted',None,'reviewer','Direct administrator provisioning',now))


def remove_reviewer(db, project_id, actor_sub, actor_name, target_sub):
    """Remove reviewer access only; submitter and administrator roles are protected."""
    _require_admin(db, project_id, actor_sub)
    if target_sub == actor_sub:
        raise ValueError('You cannot remove your own administrator access here.')
    now=datetime.now(timezone.utc).isoformat()
    with connect(db) as c:
        target=c.execute('SELECT display_name,role FROM vic_evidence_access WHERE project_id=? AND subject=?',(project_id,target_sub)).fetchone()
        if not target or target['role']!='reviewer':
            raise ValueError('Only reviewer access can be removed here. Submitter and administrator roles are protected.')
        c.execute('DELETE FROM vic_evidence_access WHERE project_id=? AND subject=?',(project_id,target_sub))
        c.execute('''INSERT INTO gags_role_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                  (str(uuid.uuid4()),project_id,actor_sub,str(actor_name),target_sub,target['display_name'],'reviewer_removed','reviewer',None,'Reviewer access removed by venture administrator',now))


def role_audit(db, project_id, actor_sub, limit=100):
    _require_admin(db, project_id, actor_sub)
    with connect(db) as c:
        return [dict(r) for r in c.execute(
            'SELECT occurred_at,actor_name,target_name,action,old_role,new_role,detail FROM gags_role_audit WHERE project_id=? ORDER BY occurred_at DESC LIMIT ?',
            (project_id,max(1,min(int(limit),500))))]
