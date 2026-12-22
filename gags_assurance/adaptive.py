"""Deterministic, explainable investigation compiler. No inferred compliance."""
import json, uuid, hashlib
from gags_orchestrator.gateway import connect, active, utc_now, canonical, digest
METHODS={
 'physical':('Physical performance','Controlled bench tests; measurement uncertainty; endurance','Test logs, calibration records, operating envelope'),
 'software':('Software reliability','Functional, integration and failure recovery tests','Requirements, test results, threat model'),
 'ai':('AI behaviour','Task-specific held-out evaluation, subgroup and shift tests','Model card, labelled evaluation data, split provenance'),
 'research':('Research validity','Independent reproduction, assumptions and counterexamples','Protocol, derivations, code or experimental records'),
 'service':('Service effectiveness','Comparator study, process outcomes and stakeholder interviews','Service protocol, outcome records, sampling plan'),
 'material':('Material performance','Composition, durability and relevant laboratory testing','Material specification, laboratory reports'),
 'unknown':('Technical discovery','Clarify mechanism and intended use before selecting tests','Description, prototype or design evidence')}
RISKS={'health':'Clinical safety and oversight','energy':'Electrical and thermal safety','environment':'Environmental exposure and waste','personal_data':'Privacy and data protection','physical_harm':'Physical safety and emergency controls','exclusion':'Accessibility and distributional harm'}
def compile_plan(description, claims, mechanisms, risks):
    if not description.strip() or not claims or any(not c.strip() for c in claims): raise ValueError('Description and claims required')
    if set(mechanisms)-METHODS.keys() or set(risks)-RISKS.keys(): raise ValueError('Unknown route')
    mechanisms=list(dict.fromkeys(mechanisms)) or ['unknown']; risks=list(dict.fromkeys(risks))
    nodes=[]
    def add(key,title,method,evidence,critical=False,deps=()):
        nodes.append(dict(id=key,title=title,method=method,evidence=evidence,critical=critical,depends_on=list(deps),status='evidence_required'))
    add('scope','Scope and provenance','Confirm mechanism, intended use and version','Design description and provenance',True)
    for m in mechanisms: add('method:'+m,*METHODS[m],deps=('scope',))
    for i,c in enumerate(claims): add('claim:'+str(i+1),c,'Define measurable endpoint, comparator, threshold and uncertainty before testing','Claim-specific protocol and results',deps=tuple('method:'+m for m in mechanisms))
    for r in risks: add('risk:'+r,RISKS[r],'Identify hazards, affected parties, mitigations and residual risk','Independent domain review and supporting evidence',True,('scope',))
    add('humanitas','Humanitas applicability','Map proposed controls to actual mechanisms and affected people','Control mapping and qualified review',True,('scope',))
    add('regulatory','Regulatory applicability','Identify jurisdiction, authoritative obligations and applicability','Dated primary sources and qualified review',True,('scope',))
    add('impact','Societal consequences','Compare baseline and proposed outcomes; identify who benefits and who bears costs','Stakeholder evidence and measured or explicitly modelled outcomes',False,('scope',))
    return dict(schema=1,description=description,claims=claims,mechanisms=mechanisms,risks=risks,nodes=nodes,decision='Not assessed',deployment_authorized=False,limitations=['Routes are submitter-confirmed, not automatic semantic classification.','Unselected risks are not certified absent.','Plan is not executed evidence.'])
def save_plan(db,pid,vid,plan):
    with connect(db) as c:
        active(c,pid)
        if not c.execute('SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone(): raise ValueError('Version mismatch')
        c.execute('CREATE TABLE IF NOT EXISTS adaptive_plans(id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES gateway_versions(id), payload TEXT NOT NULL, sha256 TEXT NOT NULL, created TEXT NOT NULL)')
        raw=canonical(plan); rid=str(uuid.uuid4()); c.execute('INSERT INTO adaptive_plans VALUES(?,?,?,?,?)',(rid,vid,raw,digest(raw),utc_now())); return rid
