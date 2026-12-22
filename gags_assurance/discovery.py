"""Conservative dependency reasoning; links are hypotheses, not causal estimates."""
from collections import deque
from gags_assurance import kernel


def analyse(genome, results, links=()):
    base=kernel.graph(genome,results)
    nodes={n['id']:dict(n) for n in base['nodes']}
    edges=list(base['edges'])
    states={}
    for i,claim in enumerate(genome['claims']):
        key=f'claim:{i}'
        s={r['status'] for r in results.get(str(i),[])}
        states[key]='conflicting' if {'supports','contradicts'}<=s else 'contradicted' if 'contradicts' in s else 'supported_conditionally' if 'supports' in s else 'inconclusive' if s else 'missing_evidence'
        nodes[key]['status']=states[key]
    for p in genome['plan']['nodes']:
        if p['id'].startswith('claim:'): continue
        key='obligation:'+p['id']
        nodes[key]=dict(id=key,type='obligation',text=p['title'],critical=p['critical'],status='evidence_required')
    for key,title in [('commercial','Commercial assumptions'),('operations','Operational feasibility')]:
        nodes[key]=dict(id=key,type='consequence',text=title,status='not_assessed')
    eligible=set(states)|{k for k in nodes if nodes[k]['type'] in ('obligation','consequence')}
    adjacency={k:[] for k in eligible}; seen=set()
    for link in links:
        a,b=link['source'],link['target']; reason=link['reason'].strip()
        if a not in eligible or b not in eligible or a==b or not reason: raise ValueError('Invalid dependency or missing rationale')
        if (a,b) in seen: raise ValueError('Duplicate dependency')
        seen.add((a,b)); adjacency[a].append(b)
        edges.append(dict(source=a,target=b,relation='hypothesised_dependency',reason=reason))
    impacts=[]
    for root,state in states.items():
        if state=='supported_conditionally': continue
        queue=deque([(root,[root])]); visited={root}
        while queue:
            a,path=queue.popleft()
            for b in sorted(adjacency[a]):
                if b in visited: continue
                visited.add(b); route=path+[b]; queue.append((b,route))
                impacts.append(dict(origin=root,origin_status=state,affected=b,path=route,action='review_required'))
    return dict(nodes=list(nodes.values()),edges=edges,claim_status=states,impacts=impacts,critical_open=[k for k,n in nodes.items() if n.get('critical')],deployment_authorized=False,limitations=['Dependencies are investigator-entered hypotheses, not established causal relationships.','Review flags do not establish downstream failure or compliance.','No automatic approval or quantitative causal effect.'])
