"""Expert onboarding and case-scoped specialist assignments for GAGS.

Expert approval is a Centre credentialing decision. Approval alone grants no
case access. A separate, audited assignment is required for every case/domain.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone

from gags_platform.workspace import connect, init_db

DOMAINS = (
    "Scientific validity", "AI assurance", "Safety and robustness",
    "Fairness and inclusion", "Humanitas and human impact",
    "Privacy and cybersecurity", "Regulatory and standards",
    "Domain expertise", "Research ethics", "Environmental impact",
)
STATUSES = ("pending", "approved", "changes_requested", "declined", "suspended")
RECOMMENDATIONS = ("supports", "supports_with_conditions", "concerns", "unable_to_assess")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init(db):
    init_db(db)
    with connect(db) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS gags_expert_applications(
          subject TEXT PRIMARY KEY, display_name TEXT NOT NULL, email TEXT NOT NULL,
          issuer TEXT NOT NULL, primary_domain TEXT NOT NULL, specialties_json TEXT NOT NULL,
          qualifications TEXT NOT NULL, experience_years INTEGER NOT NULL,
          evidence_refs TEXT NOT NULL, affiliation TEXT NOT NULL, availability TEXT NOT NULL,
          conflict_declaration TEXT NOT NULL, confidentiality_attested INTEGER NOT NULL,
          status TEXT NOT NULL CHECK(status IN ('pending','approved','changes_requested','declined','suspended')),
          application_note TEXT NOT NULL DEFAULT '', applied_at TEXT NOT NULL,
          reviewed_at TEXT, reviewed_by_sub TEXT, reviewed_by_name TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS gags_expert_assignments(
          assignment_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES gags_submissions(case_id),
          project_id TEXT NOT NULL REFERENCES projects(id), subject TEXT NOT NULL,
          review_domain TEXT NOT NULL, instruction TEXT NOT NULL, due_date TEXT NOT NULL DEFAULT '',
          assigned_by_sub TEXT NOT NULL, assigned_by_name TEXT NOT NULL, assigned_at TEXT NOT NULL,
          status TEXT NOT NULL CHECK(status IN ('active','revoked','completed')),
          UNIQUE(case_id,subject,review_domain))""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_gags_expert_assignment_subject ON gags_expert_assignments(subject,status)")
        c.execute("""CREATE TABLE IF NOT EXISTS gags_expert_assessments(
          assessment_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL REFERENCES gags_expert_assignments(assignment_id),
          case_id TEXT NOT NULL REFERENCES gags_submissions(case_id), subject TEXT NOT NULL,
          reviewer_name TEXT NOT NULL, findings TEXT NOT NULL, evidence_refs TEXT NOT NULL,
          limitations TEXT NOT NULL, recommendation TEXT NOT NULL,
          conflict_check TEXT NOT NULL DEFAULT '', snapshot_sha256 TEXT NOT NULL DEFAULT '',
          payload_sha256 TEXT NOT NULL, created_at TEXT NOT NULL)""")
        assessment_columns = {r["name"] for r in c.execute("PRAGMA table_info(gags_expert_assessments)")}
        if "conflict_check" not in assessment_columns:
            c.execute("ALTER TABLE gags_expert_assessments ADD COLUMN conflict_check TEXT NOT NULL DEFAULT ''")
        if "snapshot_sha256" not in assessment_columns:
            c.execute("ALTER TABLE gags_expert_assessments ADD COLUMN snapshot_sha256 TEXT NOT NULL DEFAULT ''")
        c.execute("""CREATE TABLE IF NOT EXISTS gags_expert_audit(
          event_id TEXT PRIMARY KEY, subject TEXT NOT NULL, actor_sub TEXT NOT NULL,
          actor_name TEXT NOT NULL, action TEXT NOT NULL, details_json TEXT NOT NULL,
          payload_sha256 TEXT NOT NULL, previous_chain_sha256 TEXT NOT NULL,
          chain_sha256 TEXT NOT NULL, occurred_at TEXT NOT NULL)""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_gags_expert_audit_subject ON gags_expert_audit(subject,occurred_at)")


def _append_expert_audit(c, *, subject, actor_sub, actor_name, action, details):
    occurred_at = _now()
    detail_json = json.dumps(details, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload = {"subject": subject, "actor_sub": actor_sub, "actor_name": actor_name,
               "action": action, "details_json": detail_json, "occurred_at": occurred_at}
    payload_sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    previous_row = c.execute("SELECT chain_sha256 FROM gags_expert_audit WHERE subject=? ORDER BY rowid DESC LIMIT 1", (subject,)).fetchone()
    previous = previous_row["chain_sha256"] if previous_row else "GENESIS"
    chain = hashlib.sha256((previous + "|" + payload_sha).encode()).hexdigest()
    c.execute("INSERT INTO gags_expert_audit VALUES(?,?,?,?,?,?,?,?,?,?)",
              (str(uuid.uuid4()), subject, actor_sub, actor_name, action, detail_json,
               payload_sha, previous, chain, occurred_at))


def _admin(db, project_id, actor_sub):
    from gags_vic.workflow.evidence_access import _require_admin
    return _require_admin(db, project_id, actor_sub)


def _platform_admin(actor_sub):
    try:
        import streamlit as st
        admins = {str(s).strip() for s in st.secrets.get("gags", {}).get("platform_admin_subjects", [])}
    except Exception:
        admins = set()
    if actor_sub not in admins:
        raise PermissionError("Only a GAGS platform administrator may approve expert credentials.")


def application_for(db, subject):
    init(db)
    with connect(db) as c:
        row = c.execute("SELECT * FROM gags_expert_applications WHERE subject=?", (subject,)).fetchone()
    return dict(row) if row else None


def submit_application(db, *, subject, display_name, email, issuer, primary_domain,
                       specialties, qualifications, experience_years, evidence_refs,
                       affiliation, availability, conflict_declaration,
                       confidentiality_attested):
    """Create/update an applicant's own expert profile; never grants access."""
    init(db)
    subject, display_name = str(subject or "").strip(), str(display_name or "").strip()
    email, issuer = str(email or "").strip().lower(), str(issuer or "").strip()
    fields = {
        "qualifications": (qualifications, 3000), "evidence references": (evidence_refs, 6000),
        "affiliation": (affiliation, 500), "availability": (availability, 500),
        "conflict declaration": (conflict_declaration, 2000),
    }
    clean = {}
    for label, (value, limit) in fields.items():
        value = str(value or "").strip()
        if not value or len(value) > limit:
            raise ValueError(f"Provide {label} (maximum {limit} characters).")
        clean[label] = value
    if not subject or len(subject) > 500 or not display_name or len(display_name) > 320 or not email or len(email) > 320 or not issuer or len(issuer) > 500:
        raise ValueError("A signed-in identity with verified email is required.")
    if primary_domain not in DOMAINS:
        raise ValueError("Choose a valid primary review domain.")
    specialties = list(dict.fromkeys(str(v).strip() for v in (specialties or []) if str(v).strip()))
    if not specialties or len(specialties) > 12 or any(len(v) > 120 for v in specialties):
        raise ValueError("Enter 1–12 specific areas of expertise.")
    years = int(experience_years)
    if not 0 <= years <= 60:
        raise ValueError("Years of relevant experience must be between 0 and 60.")
    if not confidentiality_attested:
        raise ValueError("Confirm confidentiality and conflict-of-interest obligations.")
    now = _now()
    with connect(db) as c:
        # Serialize competing clicks/requests so one OIDC subject can only create
        # one application record. An update is permitted only after the Centre
        # explicitly requests changes on that same record.
        c.execute("BEGIN IMMEDIATE")
        prior = c.execute("SELECT status FROM gags_expert_applications WHERE subject=?", (subject,)).fetchone()
        prior_status = prior["status"] if prior else ""
        if prior_status == "pending":
            raise ValueError("Your expert application has already been submitted and is awaiting Centre review. Do not submit it again.")
        if prior_status == "approved":
            raise ValueError("Your expert profile is already approved. Contact the Centre administrator if your details need updating.")
        if prior_status == "suspended":
            raise ValueError("Your expert profile is suspended. Contact the Centre administrator.")
        if prior_status == "declined":
            raise ValueError("The Centre has completed its decision on this application. Contact the Centre administrator before taking further action.")
        if prior_status and prior_status != "changes_requested":
            raise ValueError("An application already exists for this account. Contact the Centre administrator.")
        c.execute("""INSERT INTO gags_expert_applications
          (subject,display_name,email,issuer,primary_domain,specialties_json,qualifications,
           experience_years,evidence_refs,affiliation,availability,conflict_declaration,
           confidentiality_attested,status,application_note,applied_at,reviewed_at,reviewed_by_sub,reviewed_by_name)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'pending','',?,NULL,NULL,NULL)
          ON CONFLICT(subject) DO UPDATE SET display_name=excluded.display_name,email=excluded.email,
           issuer=excluded.issuer,primary_domain=excluded.primary_domain,specialties_json=excluded.specialties_json,
           qualifications=excluded.qualifications,experience_years=excluded.experience_years,
           evidence_refs=excluded.evidence_refs,affiliation=excluded.affiliation,availability=excluded.availability,
           conflict_declaration=excluded.conflict_declaration,confidentiality_attested=excluded.confidentiality_attested,
           status='pending',application_note='',applied_at=excluded.applied_at,
           reviewed_at=NULL,reviewed_by_sub=NULL,reviewed_by_name=NULL""",
          (subject, display_name, email, issuer, primary_domain, json.dumps(specialties, ensure_ascii=False),
           clean["qualifications"], years, clean["evidence references"], clean["affiliation"],
           clean["availability"], clean["conflict declaration"], 1, now))
        profile_fingerprint = hashlib.sha256(json.dumps({
            "primary_domain": primary_domain, "specialties": specialties,
            "qualifications": clean["qualifications"], "experience_years": years,
            "evidence_refs": clean["evidence references"], "affiliation": clean["affiliation"],
            "availability": clean["availability"], "conflict_declaration": clean["conflict declaration"]
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        _append_expert_audit(c, subject=subject, actor_sub=subject, actor_name=display_name,
                             action="expert_application_resubmitted" if prior_status == "changes_requested" else "expert_application_submitted",
                             details={"profile_sha256": profile_fingerprint})
    return now


def list_applications(db, actor_sub, status="pending"):
    _platform_admin(actor_sub)
    if status not in STATUSES:
        raise ValueError("Invalid application status.")
    init(db)
    with connect(db) as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM gags_expert_applications WHERE status=? ORDER BY applied_at", (status,))]


def decide_application(db, *, subject, actor_sub, actor_name, decision, note):
    _platform_admin(actor_sub)
    if decision not in ("approved", "changes_requested", "declined", "suspended"):
        raise ValueError("Invalid expert credentialing decision.")
    note = str(note or "").strip()
    if len(note) < 10 or len(note) > 2000:
        raise ValueError("Record a reason of 10–2,000 characters for the credentialing decision.")
    from gags_vic.workflow.evidence_access import init_access
    init_access(db)
    with connect(db) as c:
        row = c.execute("SELECT subject,status,display_name FROM gags_expert_applications WHERE subject=?", (subject,)).fetchone()
        if not row:
            raise ValueError("Expert application not found.")
        if row["status"] == "suspended" and decision != "approved":
            raise ValueError("A suspended expert can only be reinstated by an approval decision.")
        c.execute("UPDATE gags_expert_applications SET status=?,application_note=?,reviewed_at=?,reviewed_by_sub=?,reviewed_by_name=? WHERE subject=?",
                  (decision, note, _now(), actor_sub, str(actor_name).strip(), subject))
        _append_expert_audit(c, subject=subject, actor_sub=actor_sub,
                             actor_name=str(actor_name).strip(),
                             action="expert_credentialing_decision",
                             details={"previous_status": row["status"], "new_status": decision, "reason": note})
        if decision != "approved":
            now = _now()
            grants = c.execute("SELECT project_id,display_name,role FROM vic_evidence_access WHERE subject=? AND role='reviewer'", (subject,)).fetchall()
            for grant in grants:
                c.execute("DELETE FROM vic_evidence_access WHERE project_id=? AND subject=? AND role='reviewer'", (grant["project_id"], subject))
                c.execute("INSERT INTO gags_role_audit VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          (str(uuid.uuid4()), grant["project_id"], actor_sub, str(actor_name).strip(),
                           subject, grant["display_name"], "expert_status_revoked_venture_access",
                           "reviewer", None, "Expert status changed to " + decision, now))
            assignments = c.execute("""SELECT assignment_id,project_id,case_id,review_domain
              FROM gags_expert_assignments WHERE subject=? AND status='active'""", (subject,)).fetchall()
            c.execute("UPDATE gags_expert_assignments SET status='revoked' WHERE subject=? AND status='active'", (subject,))
            for assignment in assignments:
                c.execute("INSERT INTO gags_role_audit VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          (str(uuid.uuid4()), assignment["project_id"], actor_sub, str(actor_name).strip(),
                           subject, row["display_name"], "expert_status_revoked_case_assignment",
                           "case_reviewer", None, f"{assignment['case_id']} · {assignment['review_domain']} · expert status {decision}", now))


def expert_audit(db, subject, actor_sub):
    _platform_admin(actor_sub)
    init(db)
    with connect(db) as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM gags_expert_audit WHERE subject=? ORDER BY rowid", (subject,))]
    previous, intact = "GENESIS", True
    result = []
    for row in rows:
        payload = {"subject": row["subject"], "actor_sub": row["actor_sub"],
                   "actor_name": row["actor_name"], "action": row["action"],
                   "details_json": row["details_json"], "occurred_at": row["occurred_at"]}
        payload_sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        chain_sha = hashlib.sha256((previous + "|" + row["payload_sha256"]).encode()).hexdigest()
        intact = intact and row["payload_sha256"] == payload_sha and row["previous_chain_sha256"] == previous and row["chain_sha256"] == chain_sha
        row["details"] = json.loads(row.pop("details_json"))
        row["integrity"] = "verified" if intact else "failed"
        result.append(row)
        previous = row["chain_sha256"]
    return result


def approved_experts(db, actor_sub, project_id):
    _admin(db, project_id, actor_sub)
    init(db)
    with connect(db) as c:
        return [dict(r) for r in c.execute(
            "SELECT subject,display_name,primary_domain,specialties_json,status "
            "FROM gags_expert_applications WHERE status='approved' ORDER BY display_name")]


def assign_case_expert(db, *, case_id, subject, domain, instruction, due_date,
                       actor_sub, actor_name):
    case_id, subject = str(case_id or "").strip().upper(), str(subject or "").strip()
    if domain not in DOMAINS:
        raise ValueError("Choose a valid specialist review domain.")
    instruction = str(instruction or "").strip()
    due_date = str(due_date or "").strip()
    if len(instruction) < 10 or len(instruction) > 1200:
        raise ValueError("Provide a case-specific review question (10–1,200 characters).")
    if len(due_date) > 20:
        raise ValueError("Invalid due date.")
    init(db)
    from gags_vic.workflow.evidence_access import init_access
    init_access(db)
    with connect(db) as c:
        case = c.execute("SELECT project_id,submitter_sub,declared_ai FROM gags_submissions WHERE upper(case_id)=?", (case_id,)).fetchone()
        expert = c.execute("SELECT display_name,status FROM gags_expert_applications WHERE subject=?", (subject,)).fetchone()
        if not case:
            raise ValueError("GAGS case not found.")
        _admin(db, case["project_id"], actor_sub)
        if subject == case["submitter_sub"] or subject == actor_sub:
            raise ValueError("The submitter and assigning administrator cannot be assigned as this independent expert.")
        if domain == "AI assurance" and not case["declared_ai"]:
            raise ValueError("This GAGS case is not currently routed as involving AI. Confirm the submission's AI involvement before assigning an AI assurance expert.")
        if not expert or expert["status"] != "approved":
            raise ValueError("Only a Centre-approved expert can receive a specialist assignment.")
        now = _now()
        assignment_id = str(uuid.uuid4())
        old = c.execute("SELECT assignment_id FROM gags_expert_assignments WHERE case_id=? AND subject=? AND review_domain=?",
                        (case_id, subject, domain)).fetchone()
        if old:
            c.execute("UPDATE gags_expert_assignments SET instruction=?,due_date=?,assigned_by_sub=?,assigned_by_name=?,assigned_at=?,status='active' WHERE assignment_id=?",
                      (instruction, due_date, actor_sub, actor_name, now, old["assignment_id"]))
            assignment_id = old["assignment_id"]
        else:
            c.execute("INSERT INTO gags_expert_assignments VALUES(?,?,?,?,?,?,?,?,?,?, 'active')",
                      (assignment_id, case_id, case["project_id"], subject, domain, instruction,
                       due_date, actor_sub, actor_name, now))
        c.execute("""INSERT INTO gags_role_audit VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                  (str(uuid.uuid4()), case["project_id"], actor_sub, actor_name, subject,
                   expert["display_name"], "case_expert_assigned", None, "case_reviewer",
                   f"{case_id} · {domain} · {instruction}", now))
    return assignment_id


def my_assignments(db, subject):
    init(db)
    with connect(db) as c:
        return [dict(r) for r in c.execute("""SELECT a.*,s.title,s.submitter_sub,s.version_id,
              p.name AS project_name FROM gags_expert_assignments a
              JOIN gags_submissions s ON s.case_id=a.case_id JOIN projects p ON p.id=a.project_id
              JOIN gags_expert_applications x ON x.subject=a.subject
              WHERE a.subject=? AND a.status='active' AND x.status='approved' ORDER BY a.due_date,a.assigned_at""", (subject,))]


def assignment_for_case(db, case_id, subject):
    init(db)
    with connect(db) as c:
        rows = c.execute("SELECT a.* FROM gags_expert_assignments a JOIN gags_expert_applications x ON x.subject=a.subject WHERE a.case_id=? AND a.subject=? AND a.status='active' AND x.status='approved' ORDER BY a.assigned_at DESC",
                         (case_id, subject)).fetchall()
    return [dict(r) for r in rows]


def can_review_case(db, case_id, subject):
    case = None
    from gags_assurance.submission_reports import get_case
    case = get_case(db, case_id)
    if not case or subject == case["submitter_sub"]:
        return False
    from gags_vic.workflow.evidence_access import principal
    role = principal(db, case["project_id"], subject)
    return bool((role and role["role"] in ("reviewer", "admin")) or assignment_for_case(db, case_id, subject))


def record_specialist_assessment(db, *, assignment_id, subject, reviewer_name, findings,
                                 evidence_refs, limitations, recommendation,
                                 conflict_check, conflict_details=""):
    if recommendation not in RECOMMENDATIONS:
        raise ValueError("Choose a valid specialist recommendation.")
    values = [str(v or "").strip() for v in (reviewer_name, findings, evidence_refs, limitations)]
    if not values[0] or not 10 <= len(values[1]) <= 6000 or len(values[2]) > 3000 or len(values[3]) < 10 or len(values[3]) > 3000:
        raise ValueError("Enter your name, substantive findings (10–6,000 characters), evidence references and limitations (10–3,000 characters).")
    if conflict_check not in ("none identified", "potential conflict disclosed", "conflict; recusal requested"):
        raise ValueError("Complete the case-specific conflict-of-interest check.")
    conflict_details = str(conflict_details or "").strip()
    if conflict_check == "conflict; recusal requested":
        raise PermissionError("Do not submit an assessment. Ask the Centre administrator to recuse you and reassign the case.")
    if conflict_check == "potential conflict disclosed" and not 10 <= len(conflict_details) <= 2000:
        raise ValueError("Describe the potential conflict (10–2,000 characters) so the Centre can decide whether you may proceed.")
    init(db)
    with connect(db) as c:
        assignment = c.execute("SELECT * FROM gags_expert_assignments WHERE assignment_id=? AND subject=? AND status='active'",
                               (assignment_id, subject)).fetchone()
        if not assignment:
            raise PermissionError("No active assignment exists for this case and identity.")
        app = c.execute("SELECT status FROM gags_expert_applications WHERE subject=?", (subject,)).fetchone()
        if not app or app["status"] != "approved":
            raise PermissionError("Expert approval is no longer active.")
        from gags_assurance.submission_reports import snapshot
        _, current_snapshot = snapshot(db, assignment["case_id"])
        payload = {"assignment_id": assignment_id, "case_id": assignment["case_id"], "subject": subject,
                   "reviewer_name": values[0], "findings": values[1], "evidence_refs": values[2],
                   "limitations": values[3], "recommendation": recommendation,
                   "conflict_check": conflict_check + (": " + conflict_details if conflict_details else ""),
                   "snapshot_sha256": current_snapshot["snapshot_sha256"],
                   "created_at": _now()}
        sha = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        assessment_id = str(uuid.uuid4())
        c.execute("""INSERT INTO gags_expert_assessments
          (assessment_id,assignment_id,case_id,subject,reviewer_name,findings,evidence_refs,
           limitations,recommendation,conflict_check,snapshot_sha256,payload_sha256,created_at)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (assessment_id, assignment_id, assignment["case_id"], subject, values[0], values[1],
                   values[2], values[3], recommendation, payload["conflict_check"],
                   payload["snapshot_sha256"], sha, payload["created_at"]))
    return assessment_id


def latest_assessment(db, assignment_id, subject):
    init(db)
    with connect(db) as c:
        row = c.execute("SELECT * FROM gags_expert_assessments WHERE assignment_id=? AND subject=? ORDER BY created_at DESC LIMIT 1",
                        (assignment_id, subject)).fetchone()
    if not row:
        return None
    record = dict(row)
    payload = {key: record[key] for key in ("assignment_id", "case_id", "subject", "reviewer_name", "findings", "evidence_refs", "limitations", "recommendation", "conflict_check", "snapshot_sha256", "created_at")}
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    record["integrity"] = "verified" if expected == record["payload_sha256"] else "failed"
    return record


def assessments_for_venture(db, project_id, actor_sub):
    _admin(db, project_id, actor_sub)
    init(db)
    with connect(db) as c:
        rows = [dict(r) for r in c.execute("""SELECT a.assignment_id,a.case_id,a.subject,x.display_name,a.review_domain
          FROM gags_expert_assignments a JOIN gags_expert_applications x ON x.subject=a.subject
          WHERE a.project_id=? ORDER BY a.assigned_at DESC""", (project_id,))]
    results = []
    for assignment in rows:
        report = latest_assessment(db, assignment["assignment_id"], assignment["subject"])
        if report:
            results.append({**assignment, **report})
    return results


def case_assignments_for_venture(db, project_id, actor_sub):
    _admin(db, project_id, actor_sub)
    init(db)
    with connect(db) as c:
        return [dict(r) for r in c.execute("""SELECT a.assignment_id,a.case_id,a.subject,a.review_domain,
          a.instruction,a.due_date,a.assigned_at,a.status,a.assigned_by_name,
          s.title,x.display_name,x.status AS expert_status
          FROM gags_expert_assignments a JOIN gags_submissions s ON s.case_id=a.case_id
          JOIN gags_expert_applications x ON x.subject=a.subject WHERE a.project_id=?
          ORDER BY CASE a.status WHEN 'active' THEN 0 ELSE 1 END,a.assigned_at DESC""", (project_id,))]


def revoke_case_assignment(db, assignment_id, actor_sub, actor_name):
    init(db)
    from gags_vic.workflow.evidence_access import init_access
    init_access(db)
    with connect(db) as c:
        row = c.execute("""SELECT a.*,x.display_name FROM gags_expert_assignments a
          JOIN gags_expert_applications x ON x.subject=a.subject WHERE assignment_id=?""", (assignment_id,)).fetchone()
        if not row:
            raise ValueError("Expert assignment not found.")
        _admin(db, row["project_id"], actor_sub)
        if row["status"] != "active":
            raise ValueError("This assignment is no longer active.")
        now = _now()
        c.execute("UPDATE gags_expert_assignments SET status='revoked' WHERE assignment_id=?", (assignment_id,))
        c.execute("INSERT INTO gags_role_audit VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                  (str(uuid.uuid4()), row["project_id"], actor_sub, actor_name, row["subject"],
                   row["display_name"], "case_expert_assignment_revoked", "case_reviewer", None,
                   f"{row['case_id']} · {row['review_domain']}", now))
