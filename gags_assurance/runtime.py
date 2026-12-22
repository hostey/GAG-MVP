"""Deterministic protocol planning; suggestions are not verified evidence."""
import re
from gags_assurance import kernel

CATALOG = {
 'mean': {'method':'Student t interval','reference':'https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm','requirements':'Independent representative measurements; assess sampling distribution and measurement uncertainty.'},
 'proportion': {'method':'Exact binomial interval','reference':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html','requirements':'Independent binary observations with a common probability within the defined population.'},
}

def candidates(description):
    """Extract candidate threshold statements; never silently accept them."""
    pattern=r'(?P<direction>at least|at most|no more than|no less than|>=|<=|≥|≤)\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|[a-zA-Z]+(?:/[a-zA-Z]+)?)?'
    out=[]
    for line in re.split(r'[\n;]|(?<=[.!?])\s+',description):
        for m in re.finditer(pattern,line,re.I):
            out.append({'statement':line.strip(),'matched':m.group(0),'target':float(m['value']),'unit':m['unit'] or 'unspecified','direction':'minimum' if m['direction'].lower() in ('at least','no less than','>=','≥') else 'maximum','status':'requires_confirmation'})
    return out

def schedule(nodes):
    by_id={n['id']:n for n in nodes}
    if len(by_id)!=len(nodes): raise ValueError('Duplicate node IDs')
    if any(d not in by_id for n in nodes for d in n['depends_on']): raise ValueError('Unknown dependency')
    pending=set(by_id); done=set(); layers=[]
    while pending:
        ready=sorted(k for k in pending if set(by_id[k]['depends_on'])<=done)
        if not ready: raise ValueError('Cyclic investigation dependencies')
        layers.append(ready); done.update(ready); pending.difference_update(ready)
    return layers

def protocol(genome):
    nodes=genome['plan']['nodes']; layers=schedule(nodes)
    contracts=[]
    for i,c in enumerate(genome['claims']):
        contracts.append({'claim_index':i,'claim':c['text'],'target':c['target'],'direction':c['direction'],'unit':c['unit'],**CATALOG[c['method']],'status':'requires_protocol_review','execution':'local_computation_after_evidence_upload'})
    return {'dependency_layers':layers,'contracts':contracts,'deployment_authorized':False}
