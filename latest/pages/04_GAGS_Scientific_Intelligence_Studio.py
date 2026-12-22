"""Single entry point for version-scoped scientific intelligence."""
import io, json, sqlite3, runpy
from pathlib import Path
import pandas as pd
import streamlit as st
from gags_platform.workspace import list_projects
from gags_vic.workflow.venture_sync import database_path, inspect_database, choose_venture, commit_venture_selection
from gags_orchestrator.gateway import init, versions
from gags_assurance import kernel, engine, adaptive, runtime, discovery

st.set_page_config(page_title='GAGS Scientific Intelligence Studio', layout='wide')
st.markdown('''<style>.stApp,[data-testid="stSidebar"]{background:#fff;color:#202124} h1,h2,h3{letter-spacing:-.035em} [data-testid="stMetric"]{border-bottom:1px solid #d7dce2;padding-bottom:12px}</style>''',unsafe_allow_html=True)
st.caption('GAGS / SCIENTIFIC INTELLIGENCE INFRASTRUCTURE')
st.title('Scientific Intelligence Studio')
st.caption('Understand the invention. Investigate the claim. Preserve the evidence.')
st.warning('Trusted local research pilot. Non-sensitive evidence only. No deployment approval.')
mode=st.radio('Working environment',['Innovation case file','Specialist research tools'],horizontal=True,key='studio_mode')
if mode=='Specialist research tools':
    tools={'Binary classifier workbench':'00_AI_Investigation_Workbench.py','Model registry and calibration':'01_Model_Intelligence.py','Dataset investigation':'02_Scientific_Investigation.py'}
    tool=st.selectbox('Research tool',list(tools),key='studio_legacy_tool')
    st.caption('Standalone research tools; their records are not automatically linked to an innovation version.')
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'gags_assurance'/'legacy'/tools[tool]))
    st.stop()
db=database_path(); ok,reason=inspect_database(db)
if not ok: st.error(reason); st.stop()
init(db); projects=list_projects(db); names={p['id']:p['name'] for p in projects}; key='studio_project'
if not choose_venture(st,projects,key):
    st.info('Register an innovation in Workspace first.'); st.page_link('pages/00_GAGS_Workspace.py',label='Open Workspace'); st.stop()
pid=st.selectbox('Innovation',[p['id'] for p in projects if p['project_type']=='venture' and p['status']=='active'],format_func=names.get,key=key,on_change=commit_venture_selection,args=(st,key))
vs=versions(db,pid)
if not vs: st.info('Register a version in Innovation Gateway.'); st.page_link('pages/03_Innovation_Gateway.py',label='Open Innovation Gateway'); st.stop()
labels={v['id']:v['version'] for v in vs}; vk='gateway_version_'+pid
if st.session_state.get(vk) not in labels: st.session_state[vk]=next(iter(labels))
vid=st.selectbox('Version',list(labels),format_func=labels.get,key=vk)
profile=json.loads(next(v['profile'] for v in vs if v['id']==vid)); scope='studio_'+pid+'_'+vid
st.divider()
section=st.radio('Case file',['Anatomy & protocol','Investigation runtime','Experiments','AI assurance','Discovery graph','Evidence & dossier'],horizontal=True,key=scope+'_section')
case=st.session_state.get(scope)
if section=='Anatomy & protocol':
    st.subheader('01 / Innovation anatomy')
    count=st.number_input('Number of measurable claims',1,20,1,key=scope+'_count')
    with st.form(scope+'_genome'):
        purpose=st.text_input('Intended outcome'); desc=st.text_area('Mechanism and design',value=profile.get('claims',''))
        mech=st.multiselect('Confirmed mechanisms',list(adaptive.METHODS),format_func=lambda x:adaptive.METHODS[x][0]); risks=st.multiselect('Known exposures',list(adaptive.RISKS),format_func=adaptive.RISKS.get)
        dep=st.text_area('Operating conditions and dependencies'); people=st.text_area('Affected people and environment')
        claims=[]
        for i in range(int(count)):
            st.markdown(f'**Claim {i+1}**'); text=st.text_input('Testable statement',key=f'{scope}_text{i}'); a,b,c,d=st.columns(4)
            method=a.selectbox('Method',list(kernel.METHODS),format_func=kernel.METHODS.get,key=f'{scope}_method{i}'); unit=b.text_input('Unit',key=f'{scope}_unit{i}'); direction=c.selectbox('Direction',['minimum','maximum'],key=f'{scope}_direction{i}'); target=d.number_input('Target',value=0.,key=f'{scope}_target{i}')
            claims.append(dict(text=text,method=method,unit=unit,direction=direction,target=target))
        if st.form_submit_button('Compile new case (replaces unsaved draft)',type='primary'):
            try:
                g=kernel.genome(purpose,desc,mech,risks,dep,people,claims); st.session_state[scope]={'g':g,'r':{}}; case=st.session_state[scope]; st.success('Protocol compiled. Save the case in Evidence & dossier.')
            except ValueError as e: st.error(str(e))
    if case:
        st.subheader('Investigation protocol')
        for n in case['g']['plan']['nodes']:
            with st.expander(n['title']+(' · critical' if n['critical'] else '')):
                st.write(n['method']); st.caption(n['evidence']); st.caption('Dependencies: '+(', '.join(n['depends_on']) or 'None'))
        if st.button('Save protocol'): st.success(adaptive.save_plan(db,pid,vid,case['g']['plan']))
elif section=='Investigation runtime':
    st.subheader('Scientific knowledge and protocol planning')
    description=st.text_area('Innovation description for candidate claim discovery',value=profile.get('claims',''),key=scope+'_discovery')
    suggestions=runtime.candidates(description)
    st.caption('Candidate thresholds only. Confirm meaning, units and methodology in Anatomy & protocol. No automatic acceptance.')
    if suggestions: st.dataframe(suggestions)
    else: st.info('No explicit threshold detected. Define claims manually.')
    if case:
        plan=runtime.protocol(case['g'])
        st.subheader('Dependency-ordered investigation plan')
        nodes={n['id']:n for n in case['g']['plan']['nodes']}
        for i,layer in enumerate(plan['dependency_layers'],1):
            st.markdown(f'**Stage {i}**')
            for node in layer: st.write(nodes[node]['title']+' — '+nodes[node]['status'])
        st.caption('Planning order only; dependencies are not yet enforced by the experiment executor.')
        for c in plan['contracts']:
            with st.expander(c['claim']):
                st.write(c['method']); st.write(c['requirements']); st.markdown('[Method reference]('+c['reference']+')'); st.caption(c['status'])
        st.download_button('Export investigation contracts',json.dumps(plan,indent=2),'investigation_protocol.json')
    else: st.info('Compile or restore a case to generate investigation contracts.')
elif section=='Experiments':
    if not case: st.info('Compile a case or restore a saved case in Evidence & dossier.'); st.stop()
    g=case['g']; i=st.selectbox('Claim',range(len(g['claims'])),format_func=lambda j:g['claims'][j]['text'],key=scope+'_claim'); c=g['claims'][i]
    st.write(c['direction'],c['target'],c['unit']); f=st.file_uploader('Measurement CSV: one column named value',type='csv',key=scope+'_measurement_'+str(i))
    if f and st.button('Execute experiment',type='primary'):
        try: case['r'].setdefault(str(i),[]).append(kernel.evaluate(c,f.getvalue()))
        except (ValueError,ArithmeticError) as e: st.error(str(e))
    for r in case['r'].get(str(i),[]):
        st.markdown('**'+r['status'].upper()+' — '+format(r['estimate'],'.5g')+' '+r['unit']+'**'); st.write('95% interval:',r['lower'],r['upper'],'n =',r['n']); st.caption(r['assumptions'])
elif section=='Discovery graph':
    st.subheader('Scientific discovery and consequence tracing')
    if not case: st.info('Compile or restore a scientific case first.'); st.stop()
    links=case.setdefault('links',[])
    report=discovery.analyse(case['g'],case['r'],links)
    options={n['id']:n.get('text',n['id']) for n in report['nodes'] if n['type'] in ('claim','obligation','consequence')}
    st.caption('Define a dependency only when you can explain why the downstream investigation depends on the upstream finding. Links are hypotheses, not verified causality.')
    with st.form(scope+'_dependency'):
        source=st.selectbox('Upstream question',list(options),format_func=options.get)
        target=st.selectbox('Affected question',list(options),format_func=options.get,index=1)
        reason=st.text_area('Scientific rationale for dependency')
        if st.form_submit_button('Add dependency'):
            candidate=links+[dict(source=source,target=target,reason=reason)]
            try:
                discovery.analyse(case['g'],case['r'],candidate); case['links']=candidate; st.rerun()
            except ValueError as e: st.error(str(e))
    if links:
        st.dataframe(links)
        idx=st.selectbox('Dependency to remove',range(len(links)),format_func=lambda i:options[links[i]['source']]+' → '+options[links[i]['target']])
        if st.button('Remove selected dependency'): links.pop(idx); st.rerun()
    st.markdown('**Scientific claim states**')
    st.dataframe([dict(claim=options[k],status=v) for k,v in report['claim_status'].items()])
    st.markdown('**Downstream review queue**')
    if report['impacts']:
        for item in report['impacts']:
            st.warning(' → '.join(options[k] for k in item['path'])+' | '+item['origin_status']+' | Review required')
    else: st.info('No linked unresolved claim impacts. This does not establish safety or readiness.')
    st.markdown('**Open critical investigations**')
    for k in report['critical_open']: st.write(options[k])
    st.download_button('Export discovery graph',json.dumps(report,indent=2),'discovery_graph.json')
elif section=='AI assurance':
    st.caption('Optional specialist investigation; not required for non-AI innovations.')
    f=st.file_uploader('Binary prediction CSV',type='csv',key=scope+'_ai')
    if f:
        try:
            raw=f.getvalue()
            if len(raw)>5_000_000: raise ValueError('Maximum 5 MB')
            df=pd.read_csv(io.BytesIO(raw)); cols=list(df.columns)
            if len(cols)<3: raise ValueError('Three distinct columns required')
            a,b,c=st.columns(3); y=a.selectbox('Ground truth',cols); p=b.selectbox('Prediction',cols,index=1); g=c.selectbox('Subgroup',cols,index=2)
            acc=st.number_input('Minimum accuracy',0.,1.,.9); fnr=st.number_input('Maximum FNR',0.,1.,.1)
            access=None
            if st.checkbox('Hypothetical access scenario'):
                access={str(x):st.slider('Access constraint: '+str(x),0.,1.,.15,key=scope+'_access_'+str(x)) for x in df[g].dropna().unique()[:100]}
            if st.button('Execute and save AI assurance',type='primary'):
                r=engine.assess(df,y,p,g,acc,fnr,access); r['configuration']={'truth':y,'prediction':p,'group':g}; st.success(engine.save(db,pid,vid,r,raw))
        except Exception as e: st.error(str(e))
    for item in engine.history(db,pid,vid):
        with st.expander(item['created']+' / '+item['id'][:8]):
            if item['payload'] is None: st.error('Integrity mismatch'); continue
            r=item['payload']['report']; st.write(r['recommendation'])
            for k in ['scientific','model','humanitas','safety','fairness','regulatory','societal']:
                st.markdown('**'+k.title()+'**'); st.json(r[k],expanded=False)
            st.download_button('Export AI assurance',json.dumps(item['payload'],indent=2),item['id']+'.json',key=item['id'])
else:
    if case:
        graph=kernel.graph(case['g'],case['r']); st.subheader('Evidence relationships'); st.dataframe(graph['edges'])
        if any(n['type']=='contradiction' for n in graph['nodes']): st.warning('Conflicting evidence: investigate comparability.')
        if st.button('Save scientific case',type='primary'): st.success(kernel.save(db,pid,vid,dict(case['g'],discovery_links=case.get('links',[])),case['r']))
        st.download_button('Export draft dossier',json.dumps(dict(genome=case['g'],results=case['r'],graph=graph,discovery=discovery.analyse(case['g'],case['r'],case.get('links',[]))),indent=2),'scientific_case.json')
    st.subheader('Saved scientific cases')
    for item in kernel.history(db,pid,vid):
        with st.expander(item['created']+' / '+item['id'][:8]):
            if item['payload'] is None: st.error('Integrity mismatch'); continue
            if st.button('Restore as working draft',key='restore_'+item['id']):
                st.session_state[scope]={'g':item['payload']['genome'],'r':item['payload']['results'],'links':item['payload']['genome'].get('discovery_links',[])}; st.rerun()
            st.download_button('Export saved case',json.dumps(item['payload'],indent=2),item['id']+'.json',key=item['id'])
    st.caption('Humanitas, regulatory and physical validation remain unresolved until qualified evidence is reviewed. No deployment authorisation.')
