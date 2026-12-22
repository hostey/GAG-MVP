"""Version-scoped GAGS assurance cases with conservative decision gates.

This module records investigator declarations and evidence references. It does
not infer legal compliance, certify safety, or authorise deployment.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid

from gags_orchestrator.gateway import active, canonical, connect, digest, utc_now


DIMENSIONS = {
    "harm_severity": "Worst credible harm",
    "affected_scale": "Scale of affected people or environment",
    "reversibility": "Difficulty of reversing harm",
    "dependency": "Dependence placed on the innovation",
    "uncertainty": "Scientific and operational uncertainty",
}

LEVELS = {
    1: "Limited assurance",
    2: "Standard assurance",
    3: "Enhanced assurance",
    4: "Critical assurance",
}

EXPOSURES = {
    "health": "Health or clinical consequences",
    "physical_harm": "Physical injury or infrastructure damage",
    "personal_data": "Personal or sensitive data",
    "exclusion": "Exclusion, discrimination or unequal access",
    "environment": "Environmental damage or waste",
    "cybersecurity": "Cybersecurity or adversarial misuse",
    "essential_service": "Essential service or public-interest dependency",
    "autonomous_action": "Automated action with limited human intervention",
}

CONTROL_CATALOG = {
    "SC-01": ("Scientific validity", 1, "Protocol, measurements, uncertainty and reproducibility"),
    "SC-02": ("Claim-to-evidence traceability", 1, "Version-scoped evidence for every material claim"),
    "HC-01": ("Human dignity", 1, "Effects on dignity, agency and vulnerable people"),
    "HC-02": ("Fairness and inclusion", 2, "Distributional effects, accessibility and affected groups"),
    "SR-01": ("Safety and robustness", 2, "Hazards, failure modes, operating limits and recovery"),
    "TR-01": ("Transparency", 2, "Purpose, limitations and intelligible user information"),
    "AC-01": ("Accountability and oversight", 2, "Named owners, escalation, monitoring and human authority"),
    "PV-01": ("Privacy and data governance", 2, "Lawful data handling, minimisation, retention and security"),
    "RG-01": ("Regulatory applicability", 2, "Jurisdiction, dated primary sources and qualified review"),
    "CS-01": ("Cybersecurity and misuse", 3, "Threat model, abuse cases, controls and residual exposure"),
    "SI-01": ("Societal and environmental impact", 3, "Who benefits, who bears costs and environmental effects"),
    "IV-01": ("Independent validation", 3, "Reviewer independent of the submitter and development work"),
    "PM-01": ("Post-deployment monitoring", 4, "Drift, incidents, complaints, rollback and retirement"),
}

CONTROL_STATUSES = (
    "not_started",
    "in_progress",
    "evidence_attached",
    "independently_reviewed",
    "not_applicable",
)


def _clean_text(value, label, maximum=4000):
    value = str(value or "").strip()
    if not value:
        raise ValueError(f"{label} is required")
    if len(value) > maximum:
        raise ValueError(f"{label} exceeds {maximum} characters")
    return value


def triage(dimensions, exposures=(), rationale=""):
    """Return an explainable investigator-confirmed assurance level.

    Dimension values are ordinal screening inputs (0-3), not probabilities.
    Automatic escalation is deliberately conservative.
    """
    if set(dimensions) != set(DIMENSIONS):
        raise ValueError("All risk dimensions are required")
    values = {}
    for key, value in dimensions.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be an integer from 0 to 3")
        if not math.isfinite(value) or int(value) != value or not 0 <= value <= 3:
            raise ValueError(f"{key} must be an integer from 0 to 3")
        values[key] = int(value)
    exposures = list(dict.fromkeys(exposures))
    if set(exposures) - set(EXPOSURES):
        raise ValueError("Unknown exposure")
    rationale = _clean_text(rationale, "Risk rationale", 6000)

    score = sum(values.values())
    level = 1 if score <= 4 else 2 if score <= 8 else 3 if score <= 12 else 4
    escalation = []
    if values["harm_severity"] == 3 and values["reversibility"] >= 2:
        level = 4
        escalation.append("severe and difficult-to-reverse harm")
    if values["harm_severity"] >= 2 and {
        "health", "physical_harm", "essential_service"
    }.intersection(exposures):
        level = max(level, 3)
        escalation.append("material harm in a high-stakes context")
    if "autonomous_action" in exposures and values["dependency"] >= 2:
        level = max(level, 3)
        escalation.append("material dependency on autonomous action")

    return {
        "schema": 1,
        "dimensions": values,
        "exposures": exposures,
        "score": score,
        "level": level,
        "label": LEVELS[level],
        "escalation_reasons": sorted(set(escalation)),
        "rationale": rationale,
        "limitations": [
            "Ordinal screening inputs are investigator declarations, not measured probabilities.",
            "The score supports scoping; it does not quantify absolute risk.",
            "Unselected exposures are not certified absent.",
        ],
    }


def required_controls(risk):
    level = int(risk["level"])
    required = {
        key for key, (_, minimum, _) in CONTROL_CATALOG.items() if minimum <= level
    }
    exposures = set(risk.get("exposures", ()))
    if "personal_data" in exposures:
        required.add("PV-01")
    if "cybersecurity" in exposures or "autonomous_action" in exposures:
        required.add("CS-01")
    if exposures.intersection({"health", "physical_harm", "essential_service"}):
        required.update({"SR-01", "IV-01"})
    if exposures.intersection({"exclusion", "environment"}):
        required.add("SI-01")
    return sorted(required)


def control_record(risk, supplied=None):
    supplied = supplied or {}
    unknown = set(supplied) - set(CONTROL_CATALOG)
    if unknown:
        raise ValueError("Unknown control: " + ", ".join(sorted(unknown)))
    required = set(required_controls(risk))
    output = {}
    for key, (title, minimum, evidence_needed) in CONTROL_CATALOG.items():
        row = supplied.get(key, {})
        status = row.get("status", "not_started")
        if status not in CONTROL_STATUSES:
            raise ValueError(f"Invalid status for {key}")
        evidence = str(row.get("evidence", "")).strip()
        rationale = str(row.get("rationale", "")).strip()
        if len(evidence) > 2000 or len(rationale) > 3000:
            raise ValueError(f"Control text too long for {key}")
        if status in ("evidence_attached", "independently_reviewed") and not evidence:
            raise ValueError(f"{key} requires an evidence reference")
        if status == "not_applicable" and not rationale:
            raise ValueError(f"{key} requires a non-applicability rationale")
        output[key] = {
            "title": title,
            "required": key in required,
            "minimum_level": minimum,
            "evidence_needed": evidence_needed,
            "status": status,
            "evidence": evidence,
            "rationale": rationale,
        }
    return output


def decision_gates(risk, controls, genome=None, results=None, ai_required=False, ai_gate=None):
    """Compute readiness for independent review, never approval."""
    results = results or {}
    required = [key for key, row in controls.items() if row["required"]]
    missing_controls = [
        key for key in required
        if controls[key]["status"] not in ("evidence_attached", "independently_reviewed")
    ]
    unresolved_claims = []
    adverse_claims = []
    if genome:
        for index, claim in enumerate(genome.get("claims", [])):
            states = {row.get("status") for row in results.get(str(index), [])}
            if "contradicts" in states:
                adverse_claims.append(claim.get("text", f"Claim {index + 1}"))
            if not states or not states.intersection({"supports", "contradicts"}):
                unresolved_claims.append(claim.get("text", f"Claim {index + 1}"))

    intake_complete = bool(risk.get("rationale"))
    protocol_complete = bool(genome and genome.get("claims") and genome.get("plan"))
    evidence_complete = protocol_complete and not unresolved_claims
    control_complete = not missing_controls

    ai_complete = not ai_required or bool(
        ai_gate and ai_gate.get("state") == "ai_ready_for_independent_review"
    )
    ai_failed = bool(
        ai_required and ai_gate and ai_gate.get("state") == "blocked_by_failed_ai_evidence"
    )

    if adverse_claims or ai_failed:
        state = "blocked_by_adverse_evidence"
    elif not intake_complete or not protocol_complete:
        state = "foundation_incomplete"
    elif not evidence_complete or not control_complete or not ai_complete:
        state = "investigation_required"
    else:
        state = "ready_for_independent_review"

    return {
        "state": state,
        "risk_level": risk["level"],
        "gates": {
            "intake_complete": intake_complete,
            "protocol_complete": protocol_complete,
            "claim_evidence_complete": evidence_complete,
            "required_controls_evidenced": control_complete,
            "mandatory_ai_assurance_complete": ai_complete,
        },
        "missing_controls": missing_controls,
        "unresolved_claims": unresolved_claims,
        "adverse_claims": adverse_claims,
        "ai_assurance_required": bool(ai_required),
        "ai_assurance_state": ai_gate.get("state") if ai_gate else "missing" if ai_required else "not_required",
        "independent_review_required": True,
        "deployment_authorized": False,
        "limitations": [
            "Review readiness is not approval, certification or legal compliance.",
            "Evidence references are recorded but not authenticated by this module.",
            "A qualified reviewer must assess evidence quality and applicability.",
        ],
    }


def build(risk, controls, gates, recorded_by, notes=""):
    recorded_by = _clean_text(recorded_by, "Recorder identity", 320)
    notes = str(notes or "").strip()
    if len(notes) > 6000:
        raise ValueError("Notes exceed 6000 characters")
    return {
        "schema": 1,
        "risk_triage": risk,
        "controls": controls,
        "decision_gates": gates,
        "recorded_by": recorded_by,
        "identity_assurance": "operator_declared",
        "notes": notes,
        "deployment_authorized": False,
    }


def _chain_digest(previous, record_id, created, payload_sha256):
    value = "|".join((previous, record_id, created, payload_sha256))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def save(db, project_id, version_id, assurance_case):
    raw = canonical(assurance_case)
    if len(raw.encode("utf-8")) > 1_000_000:
        raise ValueError("Assurance case exceeds 1 MB")
    payload_sha256 = digest(raw)
    record_id = str(uuid.uuid4())
    created = utc_now()
    with connect(db) as connection:
        active(connection, project_id)
        version = connection.execute(
            "SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?",
            (version_id, project_id),
        ).fetchone()
        if not version:
            raise ValueError("Version mismatch")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS gags_assurance_cases(
            id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL REFERENCES gateway_versions(id),
            payload TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            previous_chain_sha256 TEXT NOT NULL,
            chain_sha256 TEXT NOT NULL,
            created TEXT NOT NULL)"""
        )
        prior = connection.execute(
            "SELECT chain_sha256 FROM gags_assurance_cases "
            "WHERE version_id=? ORDER BY rowid DESC LIMIT 1",
            (version_id,),
        ).fetchone()
        previous = prior["chain_sha256"] if prior else "GENESIS"
        chain = _chain_digest(previous, record_id, created, payload_sha256)
        connection.execute(
            "INSERT INTO gags_assurance_cases VALUES(?,?,?,?,?,?,?)",
            (record_id, version_id, raw, payload_sha256, previous, chain, created),
        )
    return record_id


def history(db, project_id, version_id):
    with connect(db) as connection:
        active(connection, project_id)
        version = connection.execute(
            "SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?",
            (version_id, project_id),
        ).fetchone()
        if not version:
            raise ValueError("Version mismatch")
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='gags_assurance_cases'"
        ).fetchone()
        if not exists:
            return []
        rows = connection.execute(
            "SELECT * FROM gags_assurance_cases WHERE version_id=? "
            "ORDER BY rowid ASC",
            (version_id,),
        ).fetchall()

    previous = "GENESIS"
    output = []
    chain_intact = True
    for row in rows:
        payload_valid = digest(row["payload"]) == row["payload_sha256"]
        link_valid = row["previous_chain_sha256"] == previous
        chain_valid = row["chain_sha256"] == _chain_digest(
            row["previous_chain_sha256"], row["id"], row["created"], row["payload_sha256"]
        )
        chain_intact = chain_intact and payload_valid and link_valid and chain_valid
        payload = None
        if payload_valid:
            try:
                payload = json.loads(row["payload"])
            except json.JSONDecodeError:
                payload_valid = False
                chain_intact = False
        output.append({
            "id": row["id"],
            "created": row["created"],
            "payload": payload,
            "payload_sha256": row["payload_sha256"],
            "chain_sha256": row["chain_sha256"],
            "integrity": "verified" if chain_intact else "failed",
        })
        previous = row["chain_sha256"]
    return list(reversed(output))
