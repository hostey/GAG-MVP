"""Adaptive AI assurance router for version-scoped GAGS investigations.

The router selects evidence requirements from an investigator-confirmed AI
system profile. Automated measurement is intentionally limited to prediction
tables. Other modalities remain protocol-led until suitable evidence and
qualified test methods are supplied.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid

import numpy as np
import pandas as pd
from scipy.stats import beta

from gags_orchestrator.gateway import active, canonical, connect, digest, utc_now


AI_SYSTEM_TYPES = {
    "binary_classification": "Binary classification",
    "multiclass_classification": "Multiclass classification",
    "regression": "Regression / numeric prediction",
    "ranking_recommendation": "Ranking or recommendation",
    "generative_language": "Generative language or multimodal model",
    "computer_vision": "Computer vision",
    "autonomous_control": "Autonomous or decision-control system",
    "hybrid_embedded": "AI-enabled hardware / embedded system",
}

DECISION_ROLES = {
    "informational": "Information only; no individual decision",
    "advisory": "Advises a human decision-maker",
    "human_confirmed": "Acts after meaningful human confirmation",
    "automated": "Acts or decides without prior human confirmation",
}

MODEL_SOURCES = {
    "developed_internally": "Developed internally",
    "fine_tuned_external": "Externally sourced and fine-tuned",
    "external_api": "External model or API",
    "open_weight": "Open-weight model",
    "unknown": "Not yet established",
}

STATUSES = (
    "not_started",
    "planned",
    "evidence_attached",
    "independently_reviewed",
    "failed",
    "not_applicable",
)

UNIVERSAL = (
    ("AI-GOV-01", "Governance", "Named accountable owner and lifecycle responsibilities", "Owner, roles, escalation and change-control record", True),
    ("AI-MAP-01", "Context", "Intended use, users, affected people and operating boundaries", "Versioned system purpose and context record", True),
    ("AI-MAP-02", "Boundaries", "Prohibited uses, foreseeable misuse and out-of-scope conditions", "Misuse analysis and enforceable limitations", True),
    ("AI-DATA-01", "Data", "Data provenance, authority, consent or lawful basis and lineage", "Dataset record with source, dates, rights and transformations", True),
    ("AI-DATA-02", "Data", "Representativeness, missingness, quality and subgroup coverage", "Data-quality and coverage analysis", True),
    ("AI-MEAS-01", "Performance", "Task-valid performance with uncertainty and meaningful comparator", "Held-out results, intervals, baselines and protocol", True),
    ("AI-FAIR-01", "Fairness", "Subgroup and pathway-level disparity assessment", "Affected-group analysis and justified fairness criteria", True),
    ("AI-SAFE-01", "Safety", "Failure modes, stress tests and safe operating envelope", "Hazard log, stress results and residual-risk record", True),
    ("AI-ROB-01", "Robustness", "Distribution shift, noise and boundary-condition testing", "Shift protocol and results", True),
    ("AI-SEC-01", "Security", "Threat model, adversarial misuse and supply-chain exposure", "Threat model, red-team evidence and mitigations", True),
    ("AI-PRIV-01", "Privacy", "Personal-data exposure, memorisation, leakage and retention", "Privacy assessment and test evidence", True),
    ("AI-TRAN-01", "Transparency", "Explanations and limitations appropriate to each audience", "Model/system card and user-facing communication", True),
    ("AI-HUM-01", "Humanitas", "Human dignity, agency, inclusion and vulnerable-group effects", "Humanitas impact assessment and stakeholder evidence", True),
    ("AI-OVR-01", "Oversight", "Human authority, contestability, appeal and safe fallback", "Oversight procedure, override and appeal tests", True),
    ("AI-MON-01", "Monitoring", "Drift, incidents, complaints, rollback and retirement", "Monitoring plan, thresholds and incident process", True),
    ("AI-REG-01", "Regulatory", "Jurisdiction and applicable obligations identified from current primary sources", "Dated applicability analysis and qualified review", True),
)

TYPE_REQUIREMENTS = {
    "binary_classification": (
        ("AI-BIN-01", "Performance", "Sensitivity, specificity and error-cost assessment", "Confusion matrix and exact intervals", True),
        ("AI-BIN-02", "Calibration", "Probability calibration where scores drive action", "Calibration curve, Brier score and threshold rationale", False),
    ),
    "multiclass_classification": (
        ("AI-MCL-01", "Performance", "Per-class recall and macro performance", "Per-class results with uncertainty", True),
        ("AI-MCL-02", "Error analysis", "Material class confusions and asymmetric harms", "Confusion analysis linked to consequences", True),
    ),
    "regression": (
        ("AI-REGRESS-01", "Performance", "Absolute error, squared error and systematic bias", "MAE, RMSE, bias and subgroup results", True),
        ("AI-REGRESS-02", "Extremes", "Tail and decision-boundary error", "Error distribution and operational threshold analysis", True),
    ),
    "ranking_recommendation": (
        ("AI-RANK-01", "Ranking", "Position quality using a task-valid relevance definition", "Ranking protocol and position-sensitive metrics", True),
        ("AI-RANK-02", "Exposure", "Allocation, exposure and feedback-loop disparities", "Exposure analysis by affected group", True),
    ),
    "generative_language": (
        ("AI-GEN-01", "Content validity", "Groundedness, fabrication and citation integrity", "Domain evaluation set and expert review", True),
        ("AI-GEN-02", "Content safety", "Harmful content, bias, privacy leakage and misuse", "Structured red-team protocol and results", True),
        ("AI-GEN-03", "Dependency", "Provider, model-version and prompt/configuration dependency", "Provider record, version pinning and fallback", True),
    ),
    "computer_vision": (
        ("AI-CV-01", "Vision performance", "Task metric by class, subgroup and acquisition condition", "Labelled external test set and stratified results", True),
        ("AI-CV-02", "Image shift", "Lighting, device, resolution, occlusion and domain shift", "Image stress suite and operating limits", True),
    ),
    "autonomous_control": (
        ("AI-AUTO-01", "Control safety", "Unsafe-action envelope and fail-safe transition", "Simulation, hardware-in-loop or controlled safety tests", True),
        ("AI-AUTO-02", "Human control", "Emergency stop, override latency and authority", "Verified override and recovery tests", True),
    ),
    "hybrid_embedded": (
        ("AI-EMB-01", "Integrated safety", "Joint model, sensor, firmware and actuator failure analysis", "Integrated hazard analysis and physical test evidence", True),
        ("AI-EMB-02", "Resource limits", "Performance under compute, power, thermal and connectivity constraints", "Bench results across the operating envelope", True),
    ),
}

CONTEXT_REQUIREMENTS = {
    "automated": (
        ("AI-AUTO-GATE", "Oversight", "Automated action has a justified authority boundary and tested intervention", "Authority record and intervention test", True),
    ),
    "health": (
        ("AI-HIGH-HEALTH", "High stakes", "Clinical validity, safety and qualified domain oversight", "Independent domain validation and safety evidence", True),
    ),
    "essential_service": (
        ("AI-HIGH-SERVICE", "High stakes", "Continuity, fallback and service-denial consequences", "Continuity and failover test evidence", True),
    ),
}

REFERENCES = {
    "NIST AI RMF": "https://www.nist.gov/itl/ai-risk-management-framework",
    "NIST GAI Profile": "https://doi.org/10.6028/NIST.AI.600-1",
    "UNESCO Ethical Impact Assessment": "https://www.unesco.org/ethics-ai/en/eia",
    "ISO/IEC 42001 overview": "https://www.iso.org/standard/42001",
    "EU AI Act": "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng",
}


def _required_text(value, label, maximum=6000):
    value = str(value or "").strip()
    if not value:
        raise ValueError(f"{label} is required")
    if len(value) > maximum:
        raise ValueError(f"{label} exceeds {maximum} characters")
    return value


def system_profile(system_type, decision_role, model_source, intended_use,
                   affected_people, operating_context, prohibited_uses,
                   data_summary, owner, high_stakes=()):
    if system_type not in AI_SYSTEM_TYPES:
        raise ValueError("Unsupported AI system type")
    if decision_role not in DECISION_ROLES:
        raise ValueError("Unsupported AI decision role")
    if model_source not in MODEL_SOURCES:
        raise ValueError("Unsupported model source")
    high_stakes = list(dict.fromkeys(high_stakes))
    allowed = {"health", "essential_service"}
    if set(high_stakes) - allowed:
        raise ValueError("Unknown high-stakes context")
    return {
        "schema": 1,
        "system_type": system_type,
        "system_type_label": AI_SYSTEM_TYPES[system_type],
        "decision_role": decision_role,
        "decision_role_label": DECISION_ROLES[decision_role],
        "model_source": model_source,
        "model_source_label": MODEL_SOURCES[model_source],
        "intended_use": _required_text(intended_use, "Intended use"),
        "affected_people": _required_text(affected_people, "Affected people"),
        "operating_context": _required_text(operating_context, "Operating context"),
        "prohibited_uses": _required_text(prohibited_uses, "Prohibited uses"),
        "data_summary": _required_text(data_summary, "Data summary"),
        "accountable_owner": _required_text(owner, "Accountable owner", 500),
        "high_stakes": high_stakes,
        "profile_source": "investigator_confirmed",
        "deployment_authorized": False,
    }


def protocol(profile):
    requirements = list(UNIVERSAL) + list(TYPE_REQUIREMENTS[profile["system_type"]])
    if profile["decision_role"] == "automated":
        requirements += list(CONTEXT_REQUIREMENTS["automated"])
    for context in profile.get("high_stakes", []):
        requirements += list(CONTEXT_REQUIREMENTS[context])
    unique = {}
    for requirement_id, area, question, evidence, critical in requirements:
        unique[requirement_id] = {
            "id": requirement_id,
            "area": area,
            "question": question,
            "evidence_required": evidence,
            "critical": bool(critical),
        }
    return {
        "schema": 1,
        "system_type": profile["system_type"],
        "requirements": list(unique.values()),
        "references": REFERENCES,
        "limitations": [
            "The protocol is selected from an investigator-confirmed system profile.",
            "It is a minimum evidence route, not a complete sector-specific legal analysis.",
            "A listed standard is a reference point, not a claim of certification or conformity.",
        ],
        "deployment_authorized": False,
    }


def evidence_register(protocol_record, supplied=None):
    supplied = supplied or {}
    known = {row["id"] for row in protocol_record["requirements"]}
    if set(supplied) - known:
        raise ValueError("Unknown AI assurance requirement")
    rows = []
    for requirement in protocol_record["requirements"]:
        entry = supplied.get(requirement["id"], {})
        status = entry.get("status", "not_started")
        if status not in STATUSES:
            raise ValueError("Invalid AI evidence status")
        evidence = str(entry.get("evidence", "")).strip()
        rationale = str(entry.get("rationale", "")).strip()
        if len(evidence) > 2000 or len(rationale) > 3000:
            raise ValueError("AI evidence entry is too long")
        if status in ("evidence_attached", "independently_reviewed", "failed") and not evidence:
            raise ValueError(requirement["id"] + " requires an evidence reference")
        if status == "not_applicable" and not rationale:
            raise ValueError(requirement["id"] + " requires a non-applicability rationale")
        rows.append({**requirement, "status": status, "evidence": evidence, "rationale": rationale})
    return rows


def _binomial_interval(k, n):
    if not n:
        return None
    return [
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    ]


def _classification(frame, truth, prediction, subgroup):
    y = frame[truth]
    p = frame[prediction]
    labels = sorted(set(y.tolist()) | set(p.tolist()), key=str)
    if len(labels) < 2:
        raise ValueError("Classification requires at least two observed classes")
    correct = int((y == p).sum())
    result = {
        "n": len(frame),
        "classes": [str(value) for value in labels],
        "accuracy": correct / len(frame),
        "accuracy_ci": _binomial_interval(correct, len(frame)),
        "per_class": {},
    }
    recalls = []
    for label in labels:
        actual = y == label
        n = int(actual.sum())
        hits = int((actual & (p == label)).sum())
        recall = hits / n if n else None
        result["per_class"][str(label)] = {
            "n": n, "recall": recall, "recall_ci": _binomial_interval(hits, n)
        }
        if recall is not None:
            recalls.append(recall)
    result["macro_recall"] = sum(recalls) / len(recalls)
    result["groups"] = {}
    if subgroup:
        if frame[subgroup].isna().any():
            raise ValueError("Subgroup labels cannot be missing")
        if frame[subgroup].nunique(dropna=False) > 100:
            raise ValueError("Maximum 100 subgroups")
        for group, subset in frame.groupby(subgroup, dropna=False):
            hits = int((subset[truth] == subset[prediction]).sum())
            result["groups"][str(group)] = {
                "n": len(subset),
                "accuracy": hits / len(subset),
                "accuracy_ci": _binomial_interval(hits, len(subset)),
            }
        accuracies = [row["accuracy"] for row in result["groups"].values()]
        result["subgroup_accuracy_gap"] = max(accuracies) - min(accuracies)
    return result


def _regression(frame, truth, prediction, subgroup):
    y = pd.to_numeric(frame[truth], errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(frame[prediction], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Regression truth and prediction must be finite numbers")
    error = p - y
    metrics = {
        "n": len(frame),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mean_error_bias": float(np.mean(error)),
        "median_absolute_error": float(np.median(np.abs(error))),
        "absolute_error_p95": float(np.quantile(np.abs(error), 0.95)),
        "groups": {},
    }
    if subgroup:
        if frame[subgroup].isna().any():
            raise ValueError("Subgroup labels cannot be missing")
        if frame[subgroup].nunique(dropna=False) > 100:
            raise ValueError("Maximum 100 subgroups")
        for group, indices in frame.groupby(subgroup, dropna=False).groups.items():
            group_error = error[np.asarray(list(indices), dtype=int)]
            metrics["groups"][str(group)] = {
                "n": len(group_error),
                "mae": float(np.mean(np.abs(group_error))),
                "rmse": float(np.sqrt(np.mean(group_error ** 2))),
                "mean_error_bias": float(np.mean(group_error)),
            }
        values = [row["mae"] for row in metrics["groups"].values()]
        metrics["subgroup_mae_gap"] = max(values) - min(values)
    return metrics


def evaluate(frame, system_type, truth, prediction, subgroup=None):
    if system_type not in ("binary_classification", "multiclass_classification", "regression"):
        raise ValueError("This AI type requires a protocol-led evaluation; no valid generic table metric is offered")
    if not isinstance(frame, pd.DataFrame) or not 2 <= len(frame) <= 50000:
        raise ValueError("Require 2 to 50,000 evaluation rows")
    if truth == prediction or truth not in frame or prediction not in frame:
        raise ValueError("Select distinct truth and prediction columns")
    if subgroup and (subgroup in (truth, prediction) or subgroup not in frame):
        raise ValueError("Select a distinct subgroup column")
    if frame[[truth, prediction]].isna().any().any():
        raise ValueError("Truth and prediction cannot contain missing values")
    if system_type == "binary_classification" and len(set(frame[truth]) | set(frame[prediction])) != 2:
        raise ValueError("Binary evaluation requires exactly two observed classes")
    if system_type in ("binary_classification", "multiclass_classification"):
        metrics = _classification(frame, truth, prediction, subgroup)
        method = "Exact binomial intervals for accuracy and per-class recall"
    else:
        metrics = _regression(frame.reset_index(drop=True), truth, prediction, subgroup)
        method = "Descriptive paired prediction errors; no causal or deployment inference"
    return {
        "schema": 1,
        "system_type": system_type,
        "configuration": {"truth": truth, "prediction": prediction, "subgroup": subgroup},
        "metrics": metrics,
        "method": method,
        "limitations": [
            "Uploaded labels and dataset provenance are not authenticated by this computation.",
            "Internal performance does not establish external validity, safety or fairness.",
            "Subgroup gaps are descriptive and require context, uncertainty and harm analysis.",
        ],
        "deployment_authorized": False,
    }


def gate(profile, evidence, measured=None):
    missing = [row["id"] for row in evidence if row["critical"] and row["status"] not in ("evidence_attached", "independently_reviewed")]
    failed = [row["id"] for row in evidence if row["status"] == "failed"]
    measured_required = profile["system_type"] in (
        "binary_classification", "multiclass_classification", "regression"
    )
    measured_missing = measured_required and not measured
    if failed:
        state = "blocked_by_failed_ai_evidence"
    elif missing or measured_missing:
        state = "ai_assurance_incomplete"
    else:
        state = "ai_ready_for_independent_review"
    return {
        "state": state,
        "failed_requirements": failed,
        "missing_critical_requirements": missing,
        "measured_evaluation_required": measured_required,
        "measured_evaluation_missing": measured_missing,
        "independent_review_required": True,
        "deployment_authorized": False,
    }


def build(profile, protocol_record, evidence, gate_record, measured, recorded_by, notes=""):
    recorded_by = _required_text(recorded_by, "Recorder identity", 320)
    notes = str(notes or "").strip()
    if len(notes) > 6000:
        raise ValueError("Notes exceed 6000 characters")
    return {
        "schema": 1,
        "profile": profile,
        "protocol": protocol_record,
        "evidence": evidence,
        "measured_evaluation": measured,
        "gate": gate_record,
        "recorded_by": recorded_by,
        "identity_assurance": "operator_declared",
        "notes": notes,
        "deployment_authorized": False,
    }


def _chain_hash(previous, record_id, created, payload_sha256):
    raw = "|".join((previous, record_id, created, payload_sha256))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def save(db, project_id, version_id, record):
    raw = canonical(record)
    if len(raw.encode("utf-8")) > 2_000_000:
        raise ValueError("AI assurance record exceeds 2 MB")
    payload_sha256 = digest(raw)
    record_id = str(uuid.uuid4())
    created = utc_now()
    with connect(db) as connection:
        active(connection, project_id)
        if not connection.execute(
            "SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?",
            (version_id, project_id),
        ).fetchone():
            raise ValueError("Version mismatch")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS gags_ai_assurance_cases(
            id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL REFERENCES gateway_versions(id),
            payload TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            previous_chain_sha256 TEXT NOT NULL,
            chain_sha256 TEXT NOT NULL,
            created TEXT NOT NULL)"""
        )
        prior = connection.execute(
            "SELECT chain_sha256 FROM gags_ai_assurance_cases WHERE version_id=? ORDER BY rowid DESC LIMIT 1",
            (version_id,),
        ).fetchone()
        previous = prior["chain_sha256"] if prior else "GENESIS"
        chain = _chain_hash(previous, record_id, created, payload_sha256)
        connection.execute(
            "INSERT INTO gags_ai_assurance_cases VALUES(?,?,?,?,?,?,?)",
            (record_id, version_id, raw, payload_sha256, previous, chain, created),
        )
    return record_id


def history(db, project_id, version_id):
    with connect(db) as connection:
        active(connection, project_id)
        if not connection.execute(
            "SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?",
            (version_id, project_id),
        ).fetchone():
            raise ValueError("Version mismatch")
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gags_ai_assurance_cases'"
        ).fetchone()
        if not exists:
            return []
        rows = connection.execute(
            "SELECT * FROM gags_ai_assurance_cases WHERE version_id=? ORDER BY rowid ASC",
            (version_id,),
        ).fetchall()
    previous = "GENESIS"
    intact = True
    output = []
    for row in rows:
        payload_valid = digest(row["payload"]) == row["payload_sha256"]
        link_valid = row["previous_chain_sha256"] == previous
        chain_valid = row["chain_sha256"] == _chain_hash(
            row["previous_chain_sha256"], row["id"], row["created"], row["payload_sha256"]
        )
        intact = intact and payload_valid and link_valid and chain_valid
        payload = None
        if payload_valid:
            try:
                payload = json.loads(row["payload"])
            except json.JSONDecodeError:
                intact = False
        output.append({
            "id": row["id"], "created": row["created"], "payload": payload,
            "integrity": "verified" if intact else "failed",
            "payload_sha256": row["payload_sha256"], "chain_sha256": row["chain_sha256"],
        })
        previous = row["chain_sha256"]
    return list(reversed(output))
