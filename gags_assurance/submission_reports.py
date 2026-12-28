"""GAGS submission, independent review and two-audience report service.

Submissions bind to an existing GAGS innovation version. Identities are
obtained from the caller's verified OIDC subject and checked against the
existing administrator-provisioned venture roles.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone

from gags_orchestrator.gateway import active, canonical, connect, digest, utc_now

SUBMISSION_TYPES = (
    "idea", "research", "prototype", "product_service",
    "operating_venture", "public_intervention", "research_output",
)
SUBMISSION_TYPE_LABELS = {
    "idea": "Early-stage idea or concept",
    "research": "Research project or study",
    "prototype": "Prototype or proof of concept",
    "product_service": "Product or service",
    "operating_venture": "Operating venture or startup",
    "public_intervention": "Public, institutional or community intervention",
    "research_output": "Research output, intellectual property or technology transfer",
}
CONTRIBUTOR_TYPES = (
    "Student", "Researcher", "Innovator / entrepreneur",
    "University staff", "Community member", "Other",
)
INNOVATION_DOMAINS = (
    "AI, data science and autonomous systems",
    "Software, digital services and platforms",
    "Hardware, electronics, IoT and robotics",
    "Health, medicine and biomedical technology",
    "Agriculture, food systems and post-harvest technology",
    "Energy, climate and environmental systems",
    "Manufacturing, materials and industrial processes",
    "Infrastructure, construction and mobility",
    "Education, learning and workforce development",
    "Finance, commerce and enterprise services",
    "Public services, policy and institutional processes",
    "Social, community and cultural innovation",
    "Scientific method, research tool or research infrastructure",
    "Other or cross-sector innovation",
)
MATURITY_STAGES = (
    "Problem or concept only", "Feasibility being examined",
    "Laboratory or design prototype", "Tested in a controlled setting",
    "Field or user pilot", "Validated with intended users",
    "Early deployment", "Operating at scale", "Not yet known",
)
EVIDENCE_TYPES = (
    "None yet", "Literature or prior-art review", "Analytical or simulation results",
    "Laboratory or bench tests", "Field tests", "User research or usability tests",
    "Clinical or safety evidence", "Operational or market evidence",
    "Independent evaluation", "Other evidence", "Not yet known",
)
HUMANITAS_PRINCIPLES = (
    {"key": "human_dignity", "label": "Human Dignity", "controls": ("HC-01", "AC-01"),
     "prompt": "How could this affect people's agency, privacy, relationships, work, learning or treatment? What protects their choice and dignity?"},
    {"key": "solidarity", "label": "Solidarity", "controls": ("HC-02", "SI-01"),
     "prompt": "Who could be excluded or carry extra cost, especially people who are poor, sick, displaced, women and girls, young people, workers or conflict-affected communities? How will benefits and burdens be shared?"},
    {"key": "subsidiarity", "label": "Subsidiarity", "controls": ("AC-01", "IV-01"),
     "prompt": "How will people and communities closest to the impact take part in decisions about design, data, testing, use, correction or withdrawal?"},
    {"key": "common_good", "label": "The Common Good", "controls": ("SI-01", "SR-01"),
     "prompt": "What public or community good does this serve? Could it undermine justice, peace, health, learning, livelihoods or essential services?"},
    {"key": "universal_destination", "label": "The Universal Destination of Goods", "controls": ("HC-02", "PV-01", "SI-01"),
     "prompt": "Who owns or controls the data, knowledge, model or infrastructure, and can underserved people access the benefits at a fair cost?"},
    {"key": "truth", "label": "Truth", "controls": ("SC-01", "SC-02", "TR-01"),
     "prompt": "How will claims be checked, uncertainty and limitations be communicated, and misleading or manipulative use be prevented?"},
    {"key": "integral_person", "label": "The Integral Person", "controls": ("HC-01", "HC-02", "TR-01"),
     "prompt": "Could people be reduced to scores, profiles or outputs? What wider effects may there be on their development, relationships, culture, work and capacity to act?"},
)
REGISTRATION_PROFILE_SCHEMA = 1
DECISIONS = ("accepted_for_next_stage", "changes_requested", "not_recommended")
REVIEW_PROGRESS_CHECKS = (
    ("scope", "Submission scope, intended use and affected people reviewed"),
    ("claims", "Material claims matched against the submitted evidence"),
    ("science", "Scientific or technical methods, results and limitations reviewed"),
    ("humanitas", "Humanitas, fairness, safety, privacy and societal controls reviewed"),
    ("ai", "AI assurance reviewed where AI is involved"),
    ("recommendation", "Open issues and a reasoned Centre recommendation prepared"),
)


def validate_registration_profile(profile):
    """Reject incomplete dossiers before a case or venture is created."""
    if not isinstance(profile, dict) or profile.get("schema_version") != REGISTRATION_PROFILE_SCHEMA:
        raise ValueError("The GAGS registration dossier is missing or uses an unsupported schema")

    def check_values(value, path="registration"):
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > 100:
                    raise ValueError("Registration field names are invalid")
                check_values(item, path + "." + key)
        elif isinstance(value, list):
            if len(value) > 50:
                raise ValueError(f"Too many selections in {path}")
            for item in value:
                check_values(item, path)
        elif isinstance(value, str):
            if len(value) > 6000:
                raise ValueError(f"'{path.replace('.', ' ')}' exceeds the 6,000 character limit")
        elif not isinstance(value, (bool, int, float)) and value is not None:
            raise ValueError(f"Unsupported value in {path}")

    check_values(profile)
    for key in ("innovation_domain", "technical_profile", "technical_explanation", "ai_involvement", "physical_involvement", "health_involvement", "gags_question"):
        value = profile.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Complete the registration field '{key.replace('_', ' ')}'")
    if not isinstance(profile.get("physical_system"), bool) or not isinstance(profile.get("health_related"), bool):
        raise ValueError("Physical and health assurance routing must be explicit")
    if not isinstance(profile.get("ai_assurance_required"), bool):
        raise ValueError("AI assurance routing must be explicit")
    if profile.get("submitter_attestation") is not True:
        raise ValueError("Confirm the submitter declaration before registering this case")
    humanitas = profile.get("humanitas")
    if not isinstance(humanitas, dict):
        raise ValueError("Complete the GAGS Humanitas principles assessment")
    for principle in HUMANITAS_PRINCIPLES:
        answer = humanitas.get(principle["key"])
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Complete the Humanitas reflection for {principle['label']}; enter 'Not yet known' where appropriate")
    if profile.get("ai_involvement") not in ("Yes", "No", "Not sure; assess whether AI is involved"):
        raise ValueError("Choose a valid AI involvement response")
    if profile.get("physical_involvement") not in ("Yes", "No", "Not sure; include physical safety screening"):
        raise ValueError("Choose a valid physical-system response")
    if profile.get("health_involvement") not in ("Yes", "No", "Not sure; include health assurance screening"):
        raise ValueError("Choose a valid health-impact response")
    ai_required = (
        profile["ai_involvement"] != "No"
        or profile["technical_profile"] in ("AI software", "AI-enabled hardware")
        or profile["innovation_domain"].startswith("AI,")
    )
    if profile["ai_assurance_required"] != ai_required:
        raise ValueError("AI assurance routing does not match the declared AI involvement, system type and domain")
    physical_required = profile["physical_involvement"] != "No" or profile["technical_profile"] in ("Hardware / IoT", "AI-enabled hardware")
    health_required = profile["health_involvement"] != "No" or profile["innovation_domain"].startswith("Health,")
    if profile["physical_system"] != physical_required or profile["health_related"] != health_required:
        raise ValueError("Conditional safety routing does not match the selected registration responses")
    required = {
        "context": ("summary", "affiliation", "use_context", "target_users", "geography", "alternatives", "maturity"),
        "evidence": ("available", "claims_to_test", "success_metrics", "summary", "limitations", "validation_plan"),
        "governance": ("data_categories", "human_oversight", "harm_if_failure", "risk_mitigations", "misuse_and_security", "human_research", "environmental_impact", "data_handling", "inclusion", "regulatory_status", "ethics_status", "ip_status"),
        "implementation": ("adoption_path", "operating_requirements", "sustainability", "support_needed", "team_capability"),
    }
    if profile.get("ai_assurance_required"):
        required["ai_assurance"] = ("role", "inputs_outputs", "evaluation", "human_control")
    if profile.get("physical_system"):
        required["physical_safety"] = ("hazards", "failure_modes")
    if profile.get("health_related"):
        required["health_assurance"] = ("claims", "human_subjects", "clinical_evidence")
    for section, keys in required.items():
        values = profile.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"Complete the {section.replace('_', ' ')} section")
        for key in keys:
            value = values.get(key)
            if value is None or (isinstance(value, str) and not value.strip()) or value == []:
                raise ValueError(f"Complete '{key.replace('_', ' ')}' in the {section.replace('_', ' ')} section; enter 'Not yet known' where appropriate")
    if profile["context"].get("maturity") not in MATURITY_STAGES:
        raise ValueError("Choose a valid development stage")
    available = profile["evidence"].get("available")
    if not isinstance(available, list) or not available or any(item not in EVIDENCE_TYPES for item in available):
        raise ValueError("Choose valid existing evidence categories")
    if "None yet" in available and len(available) > 1:
        raise ValueError("‘None yet’ cannot be combined with other evidence categories")
    encoded = canonical(profile)
    if len(encoded.encode("utf-8")) > 50000:
        raise ValueError("Registration answers exceed the 50 KB limit")
    return encoded


def create_intake_case(db, *, actor_sub, actor_name, submission_type, title,
                       problem, proposal, intended_benefit, innovation_kind,
                       declared_ai=False, category="", contributor_type="Other",
                       innovation_domain="", intake_profile=None):
    """Atomically create a GAGS submission, project, version and owner's role.

    Each authenticated submitter receives submitter access only to the new
    record. Reviewer roles are granted by an administrator after sign-in.
    """
    from gags_orchestrator.gateway import KINDS
    from gags_platform.workspace import init_db
    from gags_vic.workflow.evidence_access import init_access

    if submission_type not in SUBMISSION_TYPES:
        raise ValueError("Choose a valid GAGS submission pathway")
    if innovation_kind not in KINDS:
        raise ValueError("Choose a valid innovation type")
    if contributor_type not in CONTRIBUTOR_TYPES:
        raise ValueError("Choose a valid contributor group")
    if innovation_domain not in INNOVATION_DOMAINS:
        raise ValueError("Choose a valid innovation domain")
    if not isinstance(declared_ai, bool):
        raise ValueError("AI involvement must be explicitly declared")
    actor_sub = str(actor_sub or "").strip()
    actor_name = str(actor_name or "").strip()
    if not actor_sub or len(actor_sub) > 500 or not actor_name or len(actor_name) > 320:
        raise ValueError("Verified OIDC identity and display name required")
    title = str(title or "").strip()
    problem = str(problem or "").strip()
    proposal = str(proposal or "").strip()
    intended_benefit = str(intended_benefit or "").strip()
    category = str(category or "").strip()
    intake_profile = dict(intake_profile or {})
    try:
        profile_json = validate_registration_profile(intake_profile)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("Registration answers must contain valid structured data") from exc
    if intake_profile.get("innovation_domain") != innovation_domain or intake_profile.get("technical_profile") != innovation_kind:
        raise ValueError("The structured dossier does not match the selected innovation domain and technical profile")
    if bool(declared_ai) != intake_profile.get("ai_assurance_required"):
        raise ValueError("AI assurance routing does not match the submitter's declaration")
    for label, value, maximum in (
        ("Title", title, 180), ("Problem or research question", problem, 6000),
        ("Proposed approach", proposal, 6000), ("Intended benefit", intended_benefit, 4000),
        ("Category", category, 120),
    ):
        if not value or len(value) > maximum:
            raise ValueError(f"{label} is required and limited to {maximum} characters")

    init_db(db)
    from gags_orchestrator import gateway
    gateway.init(db)
    init_access(db)
    init(db)
    project_id, version_id = str(uuid.uuid4()), str(uuid.uuid4())
    case_id = "GAGS-" + uuid.uuid4().hex[:12].upper()
    now = utc_now()
    profile = canonical({
        "kind": innovation_kind,
        "claims": proposal,
        "registration": intake_profile,
    })
    with connect(db) as connection:
        connection.execute(
            """INSERT INTO projects
            (id,name,project_type,description,status,created_at,updated_at,category)
            VALUES(?,?,'venture',?,'active',?,?,?)""",
            (project_id, title, problem, now, now, category),
        )
        connection.execute(
            "INSERT INTO project_events VALUES (?,?,?,?,?)",
            (str(uuid.uuid4()), project_id, "gags_submission_registered", case_id, now),
        )
        connection.execute(
            "INSERT INTO gateway_versions VALUES (?,?,?,?,?)",
            (version_id, project_id, "1.0", profile, now),
        )
        connection.execute(
            "INSERT INTO vic_evidence_access VALUES (?,?,?,?,?)",
            (project_id, actor_sub, actor_name, "submitter", now),
        )
        connection.execute(
            """INSERT INTO gags_submissions
            (case_id,project_id,version_id,submission_type,title,problem,proposal,
             intended_benefit,declared_ai,submitter_sub,submitter_name,status,created_at,contributor_type,
             innovation_domain,intake_profile_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (case_id, project_id, version_id, submission_type, title, problem,
             proposal, intended_benefit,
             int(declared_ai or innovation_kind in ("AI software", "AI-enabled hardware")),
             actor_sub, actor_name, "submitted", now, contributor_type,
             innovation_domain, profile_json),
        )
    return {"case_id": case_id, "project_id": project_id, "version_id": version_id}


def init(db):
    with connect(db) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS gags_submissions(
            case_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id),
            version_id TEXT NOT NULL REFERENCES gateway_versions(id),
            submission_type TEXT NOT NULL,
            title TEXT NOT NULL,
            problem TEXT NOT NULL,
            proposal TEXT NOT NULL,
            intended_benefit TEXT NOT NULL,
            declared_ai INTEGER NOT NULL CHECK(declared_ai IN (0,1)),
            submitter_sub TEXT NOT NULL,
            submitter_name TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            contributor_type TEXT NOT NULL DEFAULT 'Not recorded',
            innovation_domain TEXT NOT NULL DEFAULT 'Not recorded',
            intake_profile_json TEXT NOT NULL DEFAULT '{}',
            UNIQUE(project_id,version_id,submitter_sub))"""
        )
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(gags_submissions)")}
        if "contributor_type" not in columns:
            connection.execute("ALTER TABLE gags_submissions ADD COLUMN contributor_type TEXT NOT NULL DEFAULT 'Not recorded'")
        if "innovation_domain" not in columns:
            connection.execute("ALTER TABLE gags_submissions ADD COLUMN innovation_domain TEXT NOT NULL DEFAULT 'Not recorded'")
        if "intake_profile_json" not in columns:
            connection.execute("ALTER TABLE gags_submissions ADD COLUMN intake_profile_json TEXT NOT NULL DEFAULT '{}'")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_gags_submissions_project "
            "ON gags_submissions(project_id,created_at)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS gags_submission_reviews(
            review_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES gags_submissions(case_id),
            reviewer_sub TEXT NOT NULL,
            reviewer_name TEXT NOT NULL,
            decision TEXT NOT NULL,
            public_reason TEXT NOT NULL,
            internal_notes TEXT NOT NULL,
            snapshot_sha256 TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            previous_chain_sha256 TEXT NOT NULL,
            chain_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL)"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_gags_submission_reviews_case "
            "ON gags_submission_reviews(case_id,created_at)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS gags_submission_reports(
            report_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES gags_submissions(case_id),
            audience TEXT NOT NULL CHECK(audience IN ('centre','submitter')),
            markdown TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            source_snapshot_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL)"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_gags_submission_reports_case "
            "ON gags_submission_reports(case_id,created_at)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS gags_review_drafts(
            case_id TEXT NOT NULL REFERENCES gags_submissions(case_id),
            reviewer_sub TEXT NOT NULL,
            reviewer_name TEXT NOT NULL,
            checks_json TEXT NOT NULL DEFAULT '{}',
            private_notes TEXT NOT NULL DEFAULT '',
            draft_decision TEXT NOT NULL DEFAULT '',
            snapshot_sha256 TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY(case_id,reviewer_sub))"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_gags_review_drafts_case "
            "ON gags_review_drafts(case_id,updated_at)"
        )


def _review_draft_actor(db, case_id, actor_sub):
    from gags_vic.workflow.evidence_access import require_role

    case = get_case(db, case_id)
    if not case:
        raise ValueError("GAGS case not found")
    actor_sub = str(actor_sub or "").strip()
    if not actor_sub:
        raise PermissionError("Authenticated reviewer identity required")
    if actor_sub == case["submitter_sub"]:
        raise PermissionError("Separation of duties: submitter cannot review own case")
    role = require_role(db, case["project_id"], actor_sub, ("reviewer", "admin"))
    return case, role


def get_review_draft(db, case_id, actor_sub):
    """Return only the authenticated reviewer's own resumable draft."""
    _review_draft_actor(db, case_id, actor_sub)
    init(db)
    with connect(db) as connection:
        row = connection.execute(
            "SELECT * FROM gags_review_drafts WHERE case_id=? AND reviewer_sub=?",
            (case_id, str(actor_sub).strip()),
        ).fetchone()
    if not row:
        return {"checks": {}, "private_notes": "", "draft_decision": "", "updated_at": "", "stale": False}
    try:
        checks = json.loads(row["checks_json"] or "{}")
    except (TypeError, ValueError):
        checks = {}
    current_snapshot = readiness(db, case_id)["snapshot_sha256"]
    return {
        "checks": checks if isinstance(checks, dict) else {},
        "private_notes": row["private_notes"],
        "draft_decision": row["draft_decision"],
        "updated_at": row["updated_at"],
        "stale": bool(row["snapshot_sha256"] and row["snapshot_sha256"] != current_snapshot),
    }


def save_review_draft(db, case_id, *, actor_sub, actor_name, checks,
                      private_notes="", draft_decision=""):
    """Save reviewer progress without recording or publishing an official decision."""
    case, _ = _review_draft_actor(db, case_id, actor_sub)
    actor_name = str(actor_name or "").strip()
    if not actor_name or len(actor_name) > 320:
        raise ValueError("Reviewer name is required")
    if not isinstance(checks, dict):
        raise ValueError("Review checklist must be a mapping")
    allowed = {key for key, _ in REVIEW_PROGRESS_CHECKS}
    clean_checks = {key: bool(checks.get(key, False)) for key in allowed}
    private_notes = str(private_notes or "").strip()
    if len(private_notes) > 6000:
        raise ValueError("Draft notes exceed 6000 characters")
    draft_decision = str(draft_decision or "").strip()
    if draft_decision and draft_decision not in DECISIONS:
        raise ValueError("Invalid draft recommendation")
    gate = readiness(db, case_id)
    now = utc_now()
    init(db)
    with connect(db) as connection:
        connection.execute(
            """INSERT INTO gags_review_drafts
            (case_id,reviewer_sub,reviewer_name,checks_json,private_notes,draft_decision,snapshot_sha256,updated_at)
            VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(case_id,reviewer_sub) DO UPDATE SET
            reviewer_name=excluded.reviewer_name,checks_json=excluded.checks_json,
            private_notes=excluded.private_notes,draft_decision=excluded.draft_decision,
            snapshot_sha256=excluded.snapshot_sha256,updated_at=excluded.updated_at""",
            (case["case_id"], str(actor_sub).strip(), actor_name,
             canonical(clean_checks), private_notes, draft_decision,
             gate["snapshot_sha256"], now),
        )
    return {"updated_at": now, "checks": clean_checks, "snapshot_sha256": gate["snapshot_sha256"]}


def review_progress_for_project(db, project_id, actor_sub):
    """Admin-only progress metadata; draft notes remain private to their author."""
    from gags_vic.workflow.evidence_access import require_role

    require_role(db, project_id, actor_sub, ("admin",))
    init(db)
    with connect(db) as connection:
        reviewers = [dict(row) for row in connection.execute(
            "SELECT subject,display_name FROM vic_evidence_access WHERE project_id=? AND role='reviewer' ORDER BY display_name",
            (project_id,),
        )]
        cases = [dict(row) for row in connection.execute(
            "SELECT case_id,title,declared_ai,intake_profile_json FROM gags_submissions WHERE project_id=? ORDER BY created_at DESC",
            (project_id,),
        )]
        drafts = [dict(row) for row in connection.execute(
            """SELECT d.case_id,d.reviewer_sub,d.checks_json,d.snapshot_sha256,d.updated_at
            FROM gags_review_drafts d JOIN gags_submissions s ON s.case_id=d.case_id
            WHERE s.project_id=?""", (project_id,),
        )]
    draft_map = {(row["case_id"], row["reviewer_sub"]): row for row in drafts}
    rows = []
    for case in cases:
        official = latest_review(db, case["case_id"])
        ai_required = readiness(db, case["case_id"])["ai_required"]
        applicable_checks = [key for key, _ in REVIEW_PROGRESS_CHECKS if key != "ai" or ai_required]
        for reviewer in reviewers:
            draft = draft_map.get((case["case_id"], reviewer["subject"]))
            checks = {}
            if draft:
                try:
                    checks = json.loads(draft["checks_json"] or "{}")
                except (TypeError, ValueError):
                    checks = {}
            completed = sum(bool(checks.get(key)) for key in applicable_checks)
            stale = bool(draft and draft["snapshot_sha256"] != readiness(db, case["case_id"])["snapshot_sha256"])
            rows.append({
                "case_id": case["case_id"], "submission": case["title"],
                "reviewer": reviewer["display_name"],
                "progress": f"{completed}/{len(applicable_checks)} ({round(100 * completed / len(applicable_checks))}%)",
                "status": "Evidence changed; refresh review" if stale else ("Decision recorded" if official else ("In progress" if draft else "Not started")),
                "last saved": draft["updated_at"] if draft else "—",
                "latest Centre decision": official["decision"].replace("_", " ").title() if official else "—",
            })
    return rows


def create_case(db, project_id, version_id, *, actor_sub, actor_name,
                submission_type, title, problem, proposal, intended_benefit,
                declared_ai):
    from gags_vic.workflow.evidence_access import require_role

    if submission_type not in SUBMISSION_TYPES:
        raise ValueError("Choose idea, venture, innovation or research")
    values = {
        "title": (title, 180),
        "problem": (problem, 6000),
        "proposal": (proposal, 6000),
        "intended_benefit": (intended_benefit, 4000),
        "actor_name": (actor_name, 320),
    }
    clean = {}
    for key, (value, maximum) in values.items():
        value = str(value or "").strip()
        if not value or len(value) > maximum:
            raise ValueError(f"{key.replace('_',' ').title()} is required and limited to {maximum} characters")
        clean[key] = value
    actor_sub = str(actor_sub or "").strip()
    if not actor_sub or len(actor_sub) > 500:
        raise ValueError("Authenticated OIDC subject required")
    if not isinstance(declared_ai, bool):
        raise ValueError("AI involvement must be explicitly declared")
    require_role(db, project_id, actor_sub, ("submitter", "admin"))
    case_id = "GAGS-" + uuid.uuid4().hex[:12].upper()
    init(db)
    with connect(db) as connection:
        active(connection, project_id)
        if not connection.execute(
            "SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?",
            (version_id, project_id),
        ).fetchone():
            raise ValueError("Version does not belong to the selected venture")
        connection.execute(
            """INSERT INTO gags_submissions
            (case_id,project_id,version_id,submission_type,title,problem,proposal,
             intended_benefit,declared_ai,submitter_sub,submitter_name,status,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (case_id, project_id, version_id, submission_type, clean["title"],
             clean["problem"], clean["proposal"], clean["intended_benefit"],
             int(declared_ai), actor_sub, clean["actor_name"], "submitted", utc_now()),
        )
    return case_id


def get_case(db, case_id):
    init(db)
    with connect(db) as connection:
        row = connection.execute(
            """SELECT s.*,p.name AS project_name,p.category AS category,v.version AS version_label,v.profile
            FROM gags_submissions s
            JOIN projects p ON p.id=s.project_id
            JOIN gateway_versions v ON v.id=s.version_id
            WHERE s.case_id=?""", (case_id,),
        ).fetchone()
        return dict(row) if row else None


def list_my_cases(db, actor_sub):
    """List only cases created by the exact authenticated OIDC subject."""
    actor_sub = str(actor_sub or "").strip()
    if not actor_sub:
        raise PermissionError("Verified OIDC identity required")
    init(db)
    with connect(db) as connection:
        ids = [row["case_id"] for row in connection.execute(
            "SELECT case_id FROM gags_submissions WHERE submitter_sub=? ORDER BY created_at DESC",
            (actor_sub,),
        )]
    return [get_case(db, case_id) for case_id in ids]


def list_cases(db, project_id, actor_sub):
    from gags_vic.workflow.evidence_access import principal
    from gags_vic.workflow.expert_governance import init as init_experts

    role = principal(db, project_id, actor_sub)
    init_experts(db)
    init(db)
    with connect(db) as connection:
        assigned_ids = [r["case_id"] for r in connection.execute(
            "SELECT a.case_id FROM gags_expert_assignments a JOIN gags_expert_applications x ON x.subject=a.subject "
            "WHERE a.project_id=? AND a.subject=? AND a.status='active' AND x.status='approved'",
            (project_id, actor_sub),
        )]
        if role and role["role"] in ("reviewer", "admin"):
            rows = connection.execute(
                "SELECT case_id FROM gags_submissions WHERE project_id=? ORDER BY created_at DESC",
                (project_id,),
            )
        elif role and role["role"] == "submitter":
            rows = connection.execute(
                "SELECT case_id FROM gags_submissions WHERE project_id=? AND (submitter_sub=? OR case_id IN (SELECT a.case_id FROM gags_expert_assignments a JOIN gags_expert_applications x ON x.subject=a.subject WHERE a.project_id=? AND a.subject=? AND a.status='active' AND x.status='approved')) ORDER BY created_at DESC",
                (project_id, actor_sub, project_id, actor_sub),
            )
        else:
            if not assigned_ids:
                raise PermissionError("No venture role or active case-specific expert assignment is provisioned for this identity.")
            rows = connection.execute(
                "SELECT case_id FROM gags_submissions WHERE project_id=? AND case_id IN (SELECT a.case_id FROM gags_expert_assignments a JOIN gags_expert_applications x ON x.subject=a.subject WHERE a.project_id=? AND a.subject=? AND a.status='active' AND x.status='approved') ORDER BY created_at DESC",
                (project_id, project_id, actor_sub),
            )
        ids = [row["case_id"] for row in rows]
    return [get_case(db, case_id) for case_id in ids]


def snapshot(db, case_id):
    from gags_assurance import ai_assurance, assurance_case, kernel

    case = get_case(db, case_id)
    if not case:
        raise ValueError("GAGS case not found")
    pid, vid = case["project_id"], case["version_id"]
    assurance = assurance_case.history(db, pid, vid)
    ai = ai_assurance.history(db, pid, vid)
    science = kernel.history(db, pid, vid)
    current = {
        "case_id": case_id,
        "assurance": assurance[0] if assurance else None,
        "ai_assurance": ai[0] if ai else None,
        "scientific_cases": science,
    }
    snapshot_payload = {
        "case": {key: case[key] for key in (
            "case_id", "project_id", "version_id", "submission_type", "title",
            "problem", "proposal", "intended_benefit", "declared_ai",
            "submitter_sub", "created_at",
        )},
        "assurance_id": current["assurance"]["id"] if current["assurance"] else None,
        "assurance_hash": current["assurance"]["payload_sha256"] if current["assurance"] else None,
        "ai_id": current["ai_assurance"]["id"] if current["ai_assurance"] else None,
        "ai_hash": current["ai_assurance"]["payload_sha256"] if current["ai_assurance"] else None,
        "science": [(item["id"], digest(canonical(item["payload"])))
                    for item in science if item.get("payload") is not None],
    }
    # Keep legacy review hashes stable. New structured intake answers become
    # part of the snapshot only when a dossier was actually registered.
    if case.get("intake_profile_json") not in (None, "", "{}"):
        snapshot_payload["registration"] = {
            "innovation_domain": case.get("innovation_domain", ""),
            "contributor_type": case.get("contributor_type", ""),
            "category": case.get("category", ""),
            "intake_profile_json": case["intake_profile_json"],
        }
    raw = canonical(snapshot_payload)
    current["snapshot_sha256"] = digest(raw)
    current["integrity"] = {
        "assurance": current["assurance"]["integrity"] if current["assurance"] else "missing",
        "ai_assurance": current["ai_assurance"]["integrity"] if current["ai_assurance"] else "missing",
        "scientific": "verified" if all(item.get("payload") is not None for item in science) else "failed",
    }
    return case, current


def readiness(db, case_id):
    from gags_assurance import ai_assurance

    case, current = snapshot(db, case_id)
    issues = []
    assurance_item = current["assurance"]
    if not assurance_item or not assurance_item.get("payload"):
        issues.append("Centre assurance case is missing or has failed integrity verification")
    elif assurance_item["integrity"] != "verified":
        issues.append("Centre assurance history integrity check failed")
    else:
        centre_gate = assurance_item["payload"].get("decision_gates", {})
        if centre_gate.get("state") != "ready_for_independent_review":
            issues.append("GAGS scientific and governance controls are not review-ready")
    ai_required = bool(case["declared_ai"] or json.loads(case["profile"]).get("kind") in ("AI software", "AI-enabled hardware"))
    if ai_required:
        ai_item = current["ai_assurance"]
        if not ai_item or not ai_item.get("payload"):
            issues.append("Mandatory AI assurance record is missing")
        elif ai_item["integrity"] != "verified":
            issues.append("AI assurance history integrity check failed")
        elif ai_item["payload"].get("gate", {}).get("state") != "ai_ready_for_independent_review":
            issues.append("Mandatory AI assurance protocol or evidence is incomplete")
    science = current["scientific_cases"]
    if not science:
        issues.append("No scientific investigation case has been saved")
    elif any(item.get("payload") is None for item in science):
        issues.append("A saved scientific case failed integrity verification")
    return {
        "state": "ready_for_independent_review" if not issues else "investigation_required",
        "ai_required": ai_required,
        "issues": issues,
        "snapshot_sha256": current["snapshot_sha256"],
        "deployment_authorized": False,
    }


def latest_review(db, case_id):
    history = review_history(db, case_id)
    return history[0] if history else None


def _review_chain_hash(previous, payload_hash):
    return hashlib.sha256((previous + "|" + payload_hash).encode("utf-8")).hexdigest()


def review_history(db, case_id):
    init(db)
    with connect(db) as connection:
        rows = connection.execute(
            "SELECT * FROM gags_submission_reviews WHERE case_id=? ORDER BY rowid ASC",
            (case_id,),
        ).fetchall()
    previous = "GENESIS"
    result = []
    intact = True
    for row in rows:
        record = dict(row)
        payload = canonical({key: record[key] for key in (
            "review_id", "case_id", "reviewer_sub", "reviewer_name", "decision",
            "public_reason", "internal_notes", "snapshot_sha256", "created_at",
        )})
        payload_ok = digest(payload) == record["payload_sha256"]
        link_ok = record["previous_chain_sha256"] == previous
        chain_ok = record["chain_sha256"] == _review_chain_hash(previous, record["payload_sha256"])
        intact = intact and payload_ok and link_ok and chain_ok
        record["integrity"] = "verified" if intact else "failed"
        result.append(record)
        previous = record["chain_sha256"]
    return list(reversed(result))


def record_review(db, case_id, *, actor_sub, actor_name, decision,
                  public_reason, internal_notes=""):
    from gags_vic.workflow.evidence_access import require_role

    case = get_case(db, case_id)
    if not case:
        raise ValueError("GAGS case not found")
    if decision not in DECISIONS:
        raise ValueError("Invalid review decision")
    actor_sub = str(actor_sub or "").strip()
    actor_name = str(actor_name or "").strip()
    public_reason = str(public_reason or "").strip()
    internal_notes = str(internal_notes or "").strip()
    if not actor_sub or not actor_name:
        raise PermissionError("Authenticated reviewer identity required")
    if actor_sub == case["submitter_sub"]:
        raise PermissionError("Separation of duties: submitter cannot review own case")
    if not 10 <= len(public_reason) <= 3000:
        raise ValueError("Submitter-facing reason must contain 10–3000 characters")
    if len(internal_notes) > 6000:
        raise ValueError("Internal review notes exceed 6000 characters")
    role = require_role(db, case["project_id"], actor_sub, ("reviewer", "admin"))
    gate = readiness(db, case_id)
    history = review_history(db, case_id)
    if history and history[0]["integrity"] != "verified":
        raise ValueError("Review audit chain integrity failed; GAGS will not append to a compromised history")
    if decision == "accepted_for_next_stage" and gate["state"] != "ready_for_independent_review":
        raise ValueError("Cannot advance case while required GAGS evidence or assurance gates are incomplete")
    review_id = uuid.uuid4().hex
    created_at = utc_now()
    with connect(db) as connection:
        previous_row = connection.execute(
            "SELECT chain_sha256 FROM gags_submission_reviews WHERE case_id=? ORDER BY rowid DESC LIMIT 1",
            (case_id,),
        ).fetchone()
        previous = previous_row["chain_sha256"] if previous_row else "GENESIS"
        reviewer_name = actor_name + " [" + role["role"] + "]"
        record = {
            "review_id": review_id, "case_id": case_id,
            "reviewer_sub": actor_sub, "reviewer_name": reviewer_name,
            "decision": decision, "public_reason": public_reason,
            "internal_notes": internal_notes,
            "snapshot_sha256": gate["snapshot_sha256"], "created_at": created_at,
        }
        payload_hash = digest(canonical(record))
        chain_hash = _review_chain_hash(previous, payload_hash)
        connection.execute(
            """INSERT INTO gags_submission_reviews
            (review_id,case_id,reviewer_sub,reviewer_name,decision,public_reason,
             internal_notes,snapshot_sha256,payload_sha256,previous_chain_sha256,
             chain_sha256,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (review_id, case_id, actor_sub, reviewer_name, decision, public_reason,
             internal_notes, gate["snapshot_sha256"], payload_hash, previous,
             chain_hash, created_at),
        )
        connection.execute(
            "UPDATE gags_submissions SET status=? WHERE case_id=?",
            (decision, case_id),
        )
    return review_id


def _source_bundle(db, case_id):
    case, current = snapshot(db, case_id)
    review = latest_review(db, case_id)
    if not review:
        raise ValueError("A reviewer decision is required before publishing reports")
    if review["integrity"] != "verified":
        raise ValueError("Review audit chain integrity failed; report release is blocked")
    gate = readiness(db, case_id)
    if review["snapshot_sha256"] != gate["snapshot_sha256"]:
        raise ValueError("Assurance evidence changed after review; the reviewer must record a new decision")
    if review["decision"] == "accepted_for_next_stage" and gate["state"] != "ready_for_independent_review":
        raise ValueError("Current evidence no longer meets the review gate; request a new independent review")
    return case, current, review, gate


def _decision_label(decision):
    return {
        "accepted_for_next_stage": "Accepted to proceed to the next controlled stage",
        "changes_requested": "Changes and additional evidence requested",
        "not_recommended": "Not recommended to proceed in its current form",
    }.get(decision, "Not reviewed")


def _intake_profile(case):
    try:
        value = json.loads(case.get("intake_profile_json") or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _profile_value(value):
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "Not recorded"
    if value is None or value == "":
        return "Not recorded"
    return str(value)


def _humanitas_report_lines(answers, controls, *, centre_report):
    lines = [
        "## Humanitas principles and GAGS control crosswalk",
        "",
        "GAGS applies the seven Compact principles as a case-level human-impact lens. The control mapping below is GAGS's operational crosswalk to its existing assurance controls; it does not certify institutional adherence to the Compact.",
        "",
    ]
    for principle in HUMANITAS_PRINCIPLES:
        lines.extend([
            f"### {principle['label']}",
            "",
            f"**Submitter reflection:** {_profile_value(answers.get(principle['key']))}",
            f"**GAGS controls to examine:** {', '.join(principle['controls'])}",
        ])
        for control_id in principle["controls"]:
            record = controls.get(control_id, {})
            status = record.get("status", "not yet assessed")
            if centre_report:
                lines.append(f"- {control_id}: {status}; required in this assurance case: {record.get('required', 'not recorded')}; evidence: {record.get('evidence') or 'not supplied'}; rationale: {record.get('rationale') or 'not recorded'}")
            else:
                lines.append(f"- {control_id}: {status}")
        lines.append("")
    lines.extend([
        "These are submitter declarations and GAGS control statuses. Reviewers must assess them against evidence and the perspectives of affected people; unresolved responses remain evidence gaps.",
        "",
    ])
    return lines


def _centre_markdown(case, current, review, gate):
    assurance = current["assurance"]["payload"] if current["assurance"] else {}
    ai = current["ai_assurance"]["payload"] if current["ai_assurance"] else {}
    registration = _intake_profile(case)
    context = registration.get("context", {})
    evidence = registration.get("evidence", {})
    governance = registration.get("governance", {})
    implementation = registration.get("implementation", {})
    humanitas = registration.get("humanitas", {})
    lines = [
        "# GAGS Scientific and Governance Assurance Dossier",
        "",
        f"**Case:** {case['case_id']}  ",
        f"**Submission:** {case['title']} ({SUBMISSION_TYPE_LABELS.get(case['submission_type'], case['submission_type'])})  ",
        f"**Pathway:** {SUBMISSION_TYPE_LABELS.get(case['submission_type'], case['submission_type'])}  ",
        f"**Innovation domain:** {case.get('innovation_domain', 'Not recorded')}  ",
        f"**Sector:** {case.get('category', 'Not recorded')}  ",
        f"**Contributor group:** {case.get('contributor_type', 'Not recorded')}  ",
        f"**Innovation version:** {case['version_label']}  ",
        f"**Submitted:** {case['created_at']}  ",
        f"**Submitter:** {case['submitter_name']}  ",
        f"**AI assurance required:** {'Yes' if gate['ai_required'] else 'No'}  ",
        f"**Decision:** {_decision_label(review['decision'])}  ",
        f"**Review record integrity:** {review.get('integrity', 'verified')}  ",
        f"**Snapshot SHA-256:** `{gate['snapshot_sha256']}`",
        "",
        "## Submission and context",
        "",
        "### Problem",
        case["problem"],
        "",
        "### Proposed approach",
        case["proposal"],
        "",
        "### Intended benefit",
        case["intended_benefit"],
        "",
        "### Structured registration context (submitter-declared)",
        "",
        f"- Technical description: {_profile_value(registration.get('technical_explanation'))}",
        f"- Plain-language summary: {_profile_value(context.get('summary'))}",
        f"- Institution or affiliation: {_profile_value(context.get('affiliation'))}",
        f"- Use setting: {_profile_value(context.get('use_context'))}",
        f"- Intended and affected users: {_profile_value(context.get('target_users'))}",
        f"- Intended geography: {_profile_value(context.get('geography'))}",
        f"- Current alternatives: {_profile_value(context.get('alternatives'))}",
        f"- Development stage: {_profile_value(context.get('maturity'))}",
        f"- Claims to test: {_profile_value(evidence.get('claims_to_test'))}",
        f"- Success measures: {_profile_value(evidence.get('success_metrics'))}",
        f"- Evidence available: {_profile_value(evidence.get('available'))}",
        f"- Known limitations: {_profile_value(evidence.get('limitations'))}",
        f"- Proposed validation: {_profile_value(evidence.get('validation_plan'))}",
        f"- Data/resources used: {_profile_value(governance.get('data_categories'))}",
        f"- Human accountability and oversight: {_profile_value(governance.get('human_oversight'))}",
        f"- Failure consequence: {_profile_value(governance.get('harm_if_failure'))}",
        f"- Safeguards and redress: {_profile_value(governance.get('risk_mitigations'))}",
        f"- Misuse and security: {_profile_value(governance.get('misuse_and_security'))}",
        f"- Human/animal research and consent: {_profile_value(governance.get('human_research'))}",
        f"- Environmental and infrastructure effects: {_profile_value(governance.get('environmental_impact'))}",
        f"- Regulatory status: {_profile_value(governance.get('regulatory_status'))}",
        f"- Ethics and consent status: {_profile_value(governance.get('ethics_status'))}",
        f"- Intellectual property and dependencies: {_profile_value(governance.get('ip_status'))}",
        f"- Adoption and business/delivery route: {_profile_value(implementation.get('adoption_path'))}",
        f"- Operating requirements: {_profile_value(implementation.get('operating_requirements'))}",
        f"- Sustainability: {_profile_value(implementation.get('sustainability'))}",
        f"- Requested Centre support: {_profile_value(implementation.get('support_needed'))}",
        f"- Submitter's key question for GAGS: {_profile_value(registration.get('gags_question'))}",
        "",
        "### Assurance routing declared at registration",
        "",
        f"- Primary domain: {_profile_value(registration.get('innovation_domain'))}",
        f"- Technical profile: {_profile_value(registration.get('technical_profile'))}",
        f"- Technical explanation: {_profile_value(registration.get('technical_explanation'))}",
        f"- AI involvement: {_profile_value(registration.get('ai_involvement'))}",
        f"- AI assurance screening required: {_profile_value(registration.get('ai_assurance_required'))}",
        f"- AI role: {_profile_value(registration.get('ai_assurance', {}).get('role'))}",
        f"- AI inputs and outputs: {_profile_value(registration.get('ai_assurance', {}).get('inputs_outputs'))}",
        f"- AI evaluation: {_profile_value(registration.get('ai_assurance', {}).get('evaluation'))}",
        f"- AI human control: {_profile_value(registration.get('ai_assurance', {}).get('human_control'))}",
        f"- Physical system: {_profile_value(registration.get('physical_system'))}",
        f"- Physical-system screening response: {_profile_value(registration.get('physical_involvement'))}",
        f"- Physical hazards: {_profile_value(registration.get('physical_safety', {}).get('hazards'))}",
        f"- Physical failure modes: {_profile_value(registration.get('physical_safety', {}).get('failure_modes'))}",
        f"- Health-related: {_profile_value(registration.get('health_related'))}",
        f"- Health screening response: {_profile_value(registration.get('health_involvement'))}",
        f"- Health claims: {_profile_value(registration.get('health_assurance', {}).get('claims'))}",
        f"- Human participants or records: {_profile_value(registration.get('health_assurance', {}).get('human_subjects'))}",
        f"- Clinical evidence and approvals: {_profile_value(registration.get('health_assurance', {}).get('clinical_evidence'))}",
        "",
        "The answers above are declarations supplied at intake. They are not verified facts, evidence of effectiveness, regulatory determinations or safety approvals.",
        "",
        "## Assurance disposition",
        "",
        f"- GAGS gate at review: `{gate['state']}`",
        f"- Deployment authorised: **No**",
        f"- Reviewer: {review['reviewer_name']}",
        f"- Reviewer decision recorded: {review['created_at']}",
        f"- Submitter-facing rationale: {review['public_reason']}",
        f"- Internal reviewer notes: {review['internal_notes'] or 'None recorded'}",
        "",
        "## Scientific assurance",
        "",
    ]
    insert_at = lines.index("## Assurance disposition")
    lines[insert_at:insert_at] = _humanitas_report_lines(humanitas, assurance.get("controls", {}), centre_report=True)
    if assurance:
        gates = assurance.get("decision_gates", {})
        risk = assurance.get("risk_triage", {})
        lines.extend([
            f"- Assurance level: {risk.get('label', 'Not recorded')} (ordinal score {risk.get('score', 'n/a')})",
            f"- Assurance gate: `{gates.get('state', 'Not recorded')}`",
            f"- Open controls: {', '.join(gates.get('missing_controls', [])) or 'None reported'}",
            f"- Unresolved scientific claims: {', '.join(gates.get('unresolved_claims', [])) or 'None reported'}",
            "",
            "### Risk rationale",
            risk.get("rationale", "Not recorded"),
            "",
            "### Humanitas, safety and governance controls",
        ])
        for key, control in assurance.get("controls", {}).items():
            lines.append(f"- **{key} · {control.get('title','Control')}** — {control.get('status','not_started')}; required: {control.get('required', False)}; evidence: {control.get('evidence') or 'not supplied'}; rationale: {control.get('rationale') or 'not recorded'}")
    else:
        lines.append("No GAGS assurance case was available in the source snapshot.")
    lines.extend(["", "## AI assurance", ""])
    if ai:
        profile = ai.get("profile", {})
        ai_gate = ai.get("gate", {})
        lines.extend([
            f"- System type: {profile.get('system_type_label', 'Not recorded')}",
            f"- Decision role: {profile.get('decision_role_label', 'Not recorded')}",
            f"- Model source: {profile.get('model_source_label', 'Not recorded')}",
            f"- AI gate: `{ai_gate.get('state', 'Not recorded')}`",
            "- Deployment authorised: **No**",
            "",
            "### AI assurance evidence register",
        ])
        for row in ai.get("evidence", []):
            lines.append(f"- **{row.get('id')} · {row.get('area')}** — {row.get('status')}; evidence: {row.get('evidence') or 'not supplied'}; rationale: {row.get('rationale') or 'not recorded'}")
        measured = ai.get("measured_evaluation")
        if measured:
            lines.extend(["", "### Measured evaluation", "", f"Method: {measured.get('method','Not recorded')}", "", "```json", json.dumps(measured.get("metrics", {}), indent=2, ensure_ascii=False), "```"])
    elif gate["ai_required"]:
        lines.append("Mandatory AI assurance record is missing; the case cannot proceed to the next stage.")
    else:
        lines.append("AI was declared not applicable for this submission; the declaration has not been independently verified.")
    lines.extend(["", "## Scientific claims and measurements", ""])
    for item in current["scientific_cases"]:
        if not item.get("payload"):
            lines.append(f"- Case {item['id'][:8]}: integrity check failed.")
            continue
        payload = item["payload"]
        genome = payload.get("genome", {})
        results = payload.get("results", {})
        lines.append(f"### Investigation {item['id'][:8]} · {item['created']}")
        for index, claim in enumerate(genome.get("claims", [])):
            found = results.get(str(index), [])
            if not found:
                lines.append(f"- **Claim:** {claim.get('text','')} — no measurement attached.")
            for result in found:
                lines.append(f"- **Claim:** {claim.get('text','')} — `{result.get('status')}`; estimate {result.get('estimate')} {result.get('unit','')}; 95% interval [{result.get('lower')}, {result.get('upper')}]; n={result.get('n')}; source SHA-256 `{result.get('sha256')}`.")
        lines.append("")
    lines.extend([
        "## Evidence integrity and limitations",
        "",
        f"- Assurance chain: {current['integrity']['assurance']}",
        f"- AI assurance chain: {current['integrity']['ai_assurance']}",
        f"- Scientific case integrity: {current['integrity']['scientific']}",
        "- Integrity hashes establish byte consistency, not source authenticity or scientific validity.",
        "- The evidence package is investigator supplied and remains subject to qualified independent verification.",
        "- This dossier records a GAGS assessment and reviewer decision. It is not regulatory certification, clinical clearance, investment approval or deployment authorisation.",
        "",
    ])
    return "\n".join(lines)


def _submitter_markdown(case, current, review, gate):
    assurance = current["assurance"]["payload"] if current["assurance"] else {}
    ai = current["ai_assurance"]["payload"] if current["ai_assurance"] else {}
    registration = _intake_profile(case)
    context = registration.get("context", {})
    evidence = registration.get("evidence", {})
    humanitas = registration.get("humanitas", {})
    decision = _decision_label(review["decision"])
    lines = [
        f"# GAGS Innovation Assessment Brief",
        "",
        f"**Case ID:** {case['case_id']}  ",
        f"**Your submission:** {case['title']}  ",
        f"**Type:** {SUBMISSION_TYPE_LABELS.get(case['submission_type'], case['submission_type'].replace('_', ' ').title())}  ",
        f"**Pathway:** {SUBMISSION_TYPE_LABELS.get(case['submission_type'], case['submission_type'])}  ",
        f"**Innovation domain:** {case.get('innovation_domain', 'Not recorded')}  ",
        f"**Development stage at registration:** {_profile_value(context.get('maturity'))}  ",
        f"**Version reviewed:** {case['version_label']}  ",
        f"**Assessment date:** {review['created_at']}  ",
        f"**Outcome:** {decision}",
        "",
        "## What GAGS assessed",
        "",
        f"**Plain-language description:** {_profile_value(context.get('summary'))}  ",
        f"**Intended users:** {_profile_value(context.get('target_users'))}  ",
        f"**Intended setting:** {_profile_value(context.get('use_context'))}  ",
        "",
        case["problem"],
        "",
        "### Proposed approach",
        case["proposal"],
        "",
        "### Your claims and evidence at registration",
        "",
        f"- Claims submitted for assessment: {_profile_value(evidence.get('claims_to_test'))}",
        f"- Evidence declared: {_profile_value(evidence.get('available'))}",
        f"- Validation approach proposed: {_profile_value(evidence.get('validation_plan'))}",
        "",
        "## What the evidence shows",
        "",
    ]
    insert_at = lines.index("## What the evidence shows")
    lines[insert_at:insert_at] = _humanitas_report_lines(humanitas, assurance.get("controls", {}), centre_report=False)
    if assurance:
        risk = assurance.get("risk_triage", {})
        gates = assurance.get("decision_gates", {})
        lines.extend([
            f"- GAGS assurance level: {risk.get('label', 'Not recorded')}.",
            f"- Scientific and governance gate at assessment: {gates.get('state', 'Not recorded').replace('_',' ').title()}.",
            f"- Intended benefit recorded: {case['intended_benefit']}",
            "",
            "### Scientific claim findings",
        ])
        found_any = False
        for item in current["scientific_cases"]:
            if not item.get("payload"):
                continue
            genome = item["payload"].get("genome", {})
            results = item["payload"].get("results", {})
            for index, claim in enumerate(genome.get("claims", [])):
                findings = results.get(str(index), [])
                if not findings:
                    lines.append(f"- **Not yet tested:** {claim.get('text','')}.")
                    found_any = True
                for result in findings:
                    status = result.get("status", "inconclusive").replace("_", " ").title()
                    lines.append(f"- **{status}:** {claim.get('text','')} — estimate {result.get('estimate')} {result.get('unit','')}; 95% interval [{result.get('lower')}, {result.get('upper')}].")
                    found_any = True
        if not found_any:
            lines.append("No claim-level measurement was available in this assessment snapshot.")
    else:
        lines.append("The GAGS scientific assurance record was not available in the assessment snapshot.")
    lines.extend(["", "## AI assurance", ""])
    if ai:
        profile = ai.get("profile", {})
        lines.append(f"AI system type assessed: {profile.get('system_type_label','Not recorded')}.")
        lines.append(f"AI assurance gate: {ai.get('gate',{}).get('state','Not recorded').replace('_',' ').title()}.")
        failures = [row for row in ai.get("evidence", []) if row.get("status") in ("failed", "not_started", "planned") and row.get("critical")]
        if failures:
            lines.append("Critical AI evidence still to complete: " + ", ".join(f"{row['id']} ({row['question']})" for row in failures) + ".")
        if ai.get("measured_evaluation"):
            lines.append("AI performance measures are descriptive and apply only to the uploaded evaluation data and stated protocol.")
    elif gate["ai_required"]:
        lines.append("AI involvement was declared or identified from the registered system type. The mandatory AI assurance assessment remains incomplete.")
    else:
        lines.append("AI was declared not applicable for this submission.")
    lines.extend([
        "",
        "## Centre feedback",
        "",
        review["public_reason"],
        "",
        "## Recommended next steps",
        "",
    ])
    actions = []
    if assurance:
        gates = assurance.get("decision_gates", {})
        actions.extend("Provide evidence for " + key for key in gates.get("missing_controls", []))
        actions.extend("Clarify or retest claim: " + claim for claim in gates.get("unresolved_claims", []))
    if ai:
        actions.extend("Complete AI evidence: " + row["id"] for row in ai.get("evidence", []) if row.get("critical") and row.get("status") not in ("evidence_attached", "independently_reviewed"))
    if not actions and review["decision"] == "accepted_for_next_stage":
        actions.append("Proceed to the next controlled stage while preserving the assessed version and evidence record.")
    if not actions:
        actions.append("Discuss the Centre feedback with your project contact and update the evidence before requesting another review.")
    lines.extend(f"- {action}." for action in dict.fromkeys(actions))
    lines.extend([
        "",
        "## Important note",
        "",
        "This brief reports the evidence and decision recorded for this GAGS case and version. It does not certify regulatory compliance, guarantee commercial success, provide clinical approval or authorise deployment. The Centre may need to review new evidence or a materially changed version again.",
        "",
        f"**Assessed evidence snapshot SHA-256:** `{current['snapshot_sha256']}`",
        "",
    ])
    return "\n".join(lines)


def publish_reports(db, case_id, *, actor_sub):
    from gags_vic.workflow.evidence_access import require_role

    case, current, review, gate = _source_bundle(db, case_id)
    role = require_role(db, case["project_id"], actor_sub, ("reviewer", "admin"))
    if actor_sub == case["submitter_sub"]:
        raise PermissionError("Submitter cannot publish the Centre's reviewed reports")
    if actor_sub == review["reviewer_sub"]:
        raise PermissionError("Independent release required: the decision reviewer cannot publish their own report")
    centre = _centre_markdown(case, current, review, gate)
    submitter = _submitter_markdown(case, current, review, gate)
    reports = []
    with connect(db) as connection:
        for audience, content in (("centre", centre), ("submitter", submitter)):
            report_id = "GAGS-RPT-" + uuid.uuid4().hex[:12].upper()
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            connection.execute(
                """INSERT INTO gags_submission_reports
                (report_id,case_id,audience,markdown,content_sha256,source_snapshot_sha256,created_at)
                VALUES(?,?,?,?,?,?,?)""",
                (report_id, case_id, audience, content, content_hash,
                 gate["snapshot_sha256"], utc_now()),
            )
            reports.append({"report_id": report_id, "audience": audience,
                            "content_sha256": content_hash, "content": content})
    return reports


def list_reports(db, case_id, *, actor_sub):
    case = get_case(db, case_id)
    if not case:
        raise ValueError("GAGS case not found")
    from gags_vic.workflow.evidence_access import require_role

    role = require_role(db, case["project_id"], actor_sub, ("submitter", "reviewer", "admin"))
    if role["role"] == "submitter" and actor_sub != case["submitter_sub"]:
        raise PermissionError("Reports are visible only to the case submitter")
    init(db)
    with connect(db) as connection:
        if role["role"] == "submitter":
            rows = connection.execute(
                "SELECT * FROM gags_submission_reports WHERE case_id=? AND audience='submitter' ORDER BY created_at DESC,rowid DESC",
                (case_id,),
            )
        else:
            rows = connection.execute(
                "SELECT * FROM gags_submission_reports WHERE case_id=? ORDER BY created_at DESC,rowid DESC",
                (case_id,),
            )
        result=[]
        for row in rows:
            record=dict(row)
            valid = hashlib.sha256(record["markdown"].encode("utf-8")).hexdigest() == record["content_sha256"]
            record["integrity"] = "verified" if valid else "failed"
            if not valid:
                record["markdown"] = ""
            result.append(record)
        return result
