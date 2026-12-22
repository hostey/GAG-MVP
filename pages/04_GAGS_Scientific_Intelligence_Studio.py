"""Single entry point for version-scoped scientific intelligence."""
import io, json, sqlite3, runpy
from pathlib import Path
import pandas as pd
import streamlit as st
from gags_platform.workspace import list_projects
from gags_vic.workflow.venture_sync import database_path, inspect_database, choose_venture, commit_venture_selection
from gags_vic.workflow.evidence_access import principal
from gags_orchestrator.gateway import init, versions
from gags_assurance import kernel, engine, adaptive, runtime, discovery, assurance_case, ai_assurance

st.set_page_config(page_title='GAGS | Scientific & AI Assurance', layout='wide')
from gags_platform.flow_ui import inject_gags_white_style, inject_workflow_style, render_flow, render_hero
inject_workflow_style()
inject_gags_white_style()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SCOPED VISUAL LAYER — white background, scientific workbench language.
#
# Palette (layered over shared tokens; whites are intentional here):
#   Ink        #0B1220   Primary text
#   Slate      #334155   Secondary text
#   Muted      #64748B   Tertiary / captions
#   Hairline   #E2E8F0   Borders, dividers
#   Hairline-2 #CBD5E1   Stronger borders
#   Paper      #FFFFFF   Surfaces (this page is intentionally white)
#   Mist       #F8FAFC   Subtle card wash
#   Teal       #0D9488   Primary accent
#   Teal Soft  #14B8A6   Accent glow
#   Indigo     #6366F1   Secondary accent
#   Emerald    #059669   Success / evidence attached
#   Amber      #F59E0B   Attention / pending
#   Rose       #E11D48   Danger / adverse
#
# Principles:
#   • White canvas, hairline borders, no heavy shadows.
#   • One accent family (teal) + one secondary (indigo).
#   • Section headers become numbered kicker + title pairs.
#   • Forms sit inside a soft white card with a top accent rule.
#   • Expanders become dossier cards with a left accent bar.
#   • Tabs get a clear active state (colour + inset underline).
#   • Visible focus rings on every interactive surface (WCAG 2.2 AA 2.4.11).
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
:root {
  --s-ink:        #0B1220;
  --s-slate:      #334155;
  --s-muted:      #64748B;
  --s-hairline:   #E2E8F0;
  --s-hairline-2: #CBD5E1;
  --s-paper:      #FFFFFF;
  --s-mist:       #F8FAFC;
  --s-teal:       #0D9488;
  --s-teal-soft:  #14B8A6;
  --s-indigo:     #6366F1;
  --s-emerald:    #059669;
  --s-amber:      #F59E0B;
  --s-rose:       #E11D48;
}

/* ── White canvas ──────────────────────────────────────────────────────── */
.stApp, [data-testid="stAppViewContainer"] {
  background: #FFFFFF;
}
[data-testid="stHeader"] {
  background: rgba(255,255,255,.85);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--s-hairline);
}
.block-container {
  padding-top: 1.6rem !important;
  padding-bottom: 3rem !important;
}

/* ── Headings & body copy ──────────────────────────────────────────────── */
h1, h2, h3, h4 { color: var(--s-ink); letter-spacing: -.015em; }
h3 { font-weight: 800; font-size: 1.18rem; margin-top: 1.2rem; margin-bottom: .55rem; }
h4 { font-weight: 700; font-size: 1rem; margin-top: 1rem; margin-bottom: .45rem; }
p, li, label { color: var(--s-slate); }
[data-testid="stCaptionContainer"] { color: var(--s-muted) !important; }
hr { border-color: var(--s-hairline); margin: 1.1rem 0; }

/* ── Numbered section headers inside the workbench ─────────────────────── */
.s-kicker {
  font-size: .66rem; letter-spacing: .14em; text-transform: uppercase;
  font-weight: 700; color: var(--s-teal);
  margin: 1.2rem 0 4px;
}
.s-title {
  font-size: 1.28rem; font-weight: 800; letter-spacing: -.02em;
  color: var(--s-ink); line-height: 1.25; margin: 0 0 6px;
}
.s-lede {
  font-size: .9rem; color: var(--s-muted); line-height: 1.55;
  margin: 0 0 14px; max-width: 78ch;
}

/* ── Forms: soft card with top accent ──────────────────────────────────── */
[data-testid="stForm"] {
  position: relative;
  padding: 22px 22px 18px;
  border-radius: 14px;
  border: 1px solid var(--s-hairline);
  background: linear-gradient(180deg, #FFFFFF, var(--s-mist));
  box-shadow: 0 1px 0 rgba(15,23,42,.02);
}
[data-testid="stForm"]::before {
  content: "";
  position: absolute; inset: 0 0 auto 0; height: 3px;
  border-radius: 14px 14px 0 0;
  background: linear-gradient(90deg, var(--s-teal-soft), var(--s-indigo));
  opacity: .75;
}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, var(--s-teal) 0%, #0F766E 60%, var(--s-indigo) 120%);
  border: none; border-radius: 10px; font-weight: 700; letter-spacing: .01em;
  box-shadow: 0 10px 24px -16px rgba(13,148,136,.6);
  transition: transform .12s ease, box-shadow .12s ease, filter .12s ease;
}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover {
  transform: translateY(-1px);
  filter: brightness(1.04);
  box-shadow: 0 14px 28px -16px rgba(13,148,136,.75);
}

/* ── Inputs: white paper, hairline borders, teal focus ─────────────────── */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  background: #FFFFFF !important;
  border: 1px solid var(--s-hairline) !important;
  border-radius: 9px !important;
  transition: border-color .15s ease, box-shadow .15s ease;
}
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--s-teal-soft) !important;
  box-shadow: 0 0 0 3px rgba(20,184,166,.18) !important;
}

/* ── Buttons (page-scoped) ─────────────────────────────────────────────── */
.main .stButton > button, [data-testid="stAppViewContainer"] .stButton > button {
  border-radius: 10px; font-weight: 600; transition: transform .12s ease, box-shadow .12s ease, background .15s ease;
}
.main .stButton > button[kind="primary"], [data-testid="stAppViewContainer"] .stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--s-teal) 0%, #0F766E 60%, var(--s-indigo) 120%);
  border: none; font-weight: 700;
  box-shadow: 0 10px 24px -16px rgba(13,148,136,.6);
}
.main .stButton > button[kind="primary"]:hover, [data-testid="stAppViewContainer"] .stButton > button[kind="primary"]:hover {
  transform: translateY(-1px); filter: brightness(1.04);
  box-shadow: 0 14px 28px -16px rgba(13,148,136,.75);
}
.main .stButton > button:focus-visible, [data-testid="stAppViewContainer"] .stButton > button:focus-visible {
  outline: 2px solid var(--s-teal-soft); outline-offset: 2px;
}

/* ── Tabs: clear active state (colour + underline, not colour alone) ───── */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  border-bottom: 1px solid var(--s-hairline);
}
.stTabs [data-baseweb="tab"] {
  padding: 9px 14px;
  border-radius: 10px 10px 0 0;
  color: var(--s-muted);
  font-weight: 600;
  transition: background .15s ease, color .15s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  background: rgba(13,148,136,.06); color: var(--s-teal);
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(180deg, rgba(13,148,136,.10), transparent);
  color: var(--s-teal);
  box-shadow: inset 0 -2px 0 var(--s-teal-soft);
}
.stTabs [data-baseweb="tab"]:focus-visible {
  outline: 2px solid var(--s-teal-soft); outline-offset: 2px;
}

/* ── Radio as pill-group (mode + workbench + AI sub-tabs) ──────────────── */
[data-testid="stRadio"] > div[role="radiogroup"] {
  display: flex; flex-wrap: wrap; gap: 6px;
  padding: 4px;
  border-radius: 12px;
  border: 1px solid var(--s-hairline);
  background: var(--s-mist);
}
[data-testid="stRadio"] > div[role="radiogroup"] > label {
  margin: 0 !important;
  padding: 6px 12px;
  border-radius: 9px;
  font-size: .84rem;
  font-weight: 600;
  color: var(--s-slate);
  transition: background .15s ease, color .15s ease, box-shadow .15s ease;
  cursor: pointer;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
  background: rgba(13,148,136,.06); color: var(--s-teal);
}
[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
  background: #FFFFFF;
  color: var(--s-teal);
  box-shadow: 0 1px 0 rgba(15,23,42,.02), 0 4px 10px -6px rgba(13,148,136,.35);
  border: 1px solid rgba(13,148,136,.28);
}
[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child { display: none; }

/* ── Expanders: dossier cards with a left accent bar ───────────────────── */
[data-testid="stExpander"] {
  border: 1px solid var(--s-hairline) !important;
  border-radius: 12px !important;
  background: #FFFFFF;
  overflow: hidden;
  transition: border-color .15s ease, box-shadow .15s ease;
}
[data-testid="stExpander"]:hover {
  border-color: rgba(13,148,136,.32) !important;
  box-shadow: 0 8px 20px -16px rgba(13,148,136,.45);
}
[data-testid="stExpander"] details > summary {
  position: relative;
  padding-left: 16px !important;
  font-weight: 600;
  color: var(--s-ink);
}
[data-testid="stExpander"] details > summary::before {
  content: "";
  position: absolute; left: 0; top: 8px; bottom: 8px; width: 3px;
  border-radius: 0 3px 3px 0;
  background: linear-gradient(180deg, var(--s-teal-soft), var(--s-indigo));
  opacity: .85;
}

/* ── Metrics: calm, legible, tabular ───────────────────────────────────── */
[data-testid="stMetric"] {
  padding: 14px 16px;
  border-radius: 12px;
  border: 1px solid var(--s-hairline);
  background: linear-gradient(180deg, #FFFFFF, var(--s-mist));
}
[data-testid="stMetricLabel"] {
  font-size: .66rem !important; letter-spacing: .1em; text-transform: uppercase;
  font-weight: 700; color: var(--s-muted) !important;
}
[data-testid="stMetricValue"] {
  font-size: 1.35rem !important; font-weight: 800;
  font-variant-numeric: tabular-nums; color: var(--s-ink) !important;
}

/* ── Alerts: hairline, no loud colours ─────────────────────────────────── */
[data-testid="stAlert"] {
  border-radius: 12px;
  border: 1px solid var(--s-hairline);
  background: #FFFFFF;
  box-shadow: 0 1px 0 rgba(15,23,42,.02);
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
  font-weight: 600; letter-spacing: -.003em;
}

/* ── Dataframes: soft frame ────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--s-hairline);
  border-radius: 12px;
  overflow: hidden;
}

/* ── File uploader: calm dropzone ──────────────────────────────────────── */
[data-testid="stFileUploaderDropzone"] {
  border: 1px dashed var(--s-hairline-2) !important;
  border-radius: 12px !important;
  background: var(--s-mist) !important;
  transition: border-color .15s ease, background .15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--s-teal-soft) !important;
  background: rgba(20,184,166,.04) !important;
}

/* ── Code blocks (JSON dumps): soft ink, easy on the eye ───────────────── */
[data-testid="stCode"] pre, .stCode pre {
  border-radius: 12px;
  border: 1px solid var(--s-hairline);
  background: #FBFDFF !important;
  font-size: .82rem;
}

/* ── Page-link chip (Next: independent review…) ────────────────────────── */
[data-testid="stPageLink"] a {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 6px 12px;
  border-radius: 999px;
  border: 1px solid rgba(13,148,136,.35);
  background: linear-gradient(135deg, rgba(20,184,166,.10), rgba(99,102,241,.08));
  color: var(--s-teal) !important;
  font-weight: 700; font-size: .82rem;
  text-decoration: none !important;
  transition: transform .12s ease, box-shadow .12s ease;
}
[data-testid="stPageLink"] a:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 18px -12px rgba(13,148,136,.55);
}

/* ── Status pills used by status_pill()-style markup ──────────────────── */
[data-testid="stMarkdownContainer"] .pill,
.status-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 999px;
  font-size: .68rem; font-weight: 700; letter-spacing: .05em;
  text-transform: uppercase;
  border: 1px solid var(--s-hairline);
  background: #FFFFFF;
}

/* ── Responsive ────────────────────────────────────────────────────────── */
@media (max-width: 820px) {
  [data-testid="stForm"] { padding: 16px 14px 12px; }
  .s-title { font-size: 1.12rem; }
}
</style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-LOCAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def section_header(kicker: str, title: str, lede: str | None = None) -> None:
    """Render a numbered section header with optional lede copy."""
    html_parts = [
        f'<div class="s-kicker">{kicker}</div>',
        f'<div class="s-title">{title}</div>',
    ]
    if lede:
        html_parts.append(f'<div class="s-lede">{lede}</div>')
    st.markdown("".join(html_parts), unsafe_allow_html=True)


render_hero('Step 03 · GAGS assurance pathway', 'Scientific and AI assurance', 'Build a defensible case from the innovation version: make claims testable, record scientific evidence, assess risks and controls, and run mandatory AI assurance whenever the submission uses AI.')
render_flow(3)
st.caption('Centre-operated assessment · available to venture-scoped reviewers and administrators. Contributors can follow the case and access their released brief in Step 04.')
st.warning('GAGS records assurance evidence and readiness for independent review. It does not authorise deployment.')

mode=st.radio('Working environment',['Innovation case file','Specialist research tools'],horizontal=True,key='studio_mode')
if mode=='Specialist research tools':
    tools={'Binary classifier workbench':'00_AI_Investigation_Workbench.py','Model registry and calibration':'01_Model_Intelligence.py','Dataset investigation':'02_Scientific_Investigation.py'}
    tool=st.selectbox('Research tool',list(tools),key='studio_legacy_tool')
    st.caption('Standalone research tools; their records are not automatically linked to an innovation version.')
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'gags_assurance'/'legacy'/tools[tool]))
    st.stop()

db=database_path(); ok,reason=inspect_database(db)
if not ok: st.error(reason); st.stop()
user=getattr(st,'user',None)
actor_sub=str(getattr(user,'sub','') or '').strip() if user is not None and getattr(user,'is_logged_in',False) else ''
if not actor_sub:
    st.error('Open GAGS through Home.py; the central entry point handles sign-in and role routing.')
    st.stop()
init(db)

projects=[]
for project in list_projects(db):
    grant=principal(db,project['id'],actor_sub) if project['project_type']=='venture' and project['status']=='active' else None
    if grant and grant['role'] in ('reviewer','admin'):
        projects.append(project)
names={p['id']:p['name'] for p in projects}; key='studio_project'
if not projects:
    st.info('Scientific and AI assurance records are Centre work. Ask an administrator to provision your reviewer role for the relevant venture.')
    st.stop()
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

section=st.radio('Assurance workbench',['Anatomy & protocol','Risk & controls','Investigation runtime','Experiments','AI assurance','Discovery graph','Evidence & dossier'],horizontal=True,key=scope+'_section')
case=st.session_state.get(scope)
st.page_link('pages/06_GAGS_Review_Reports.py', label='Next: independent review and reports', icon='➡️')

if section=='Anatomy & protocol':
    section_header('01 · Protocol', 'Innovation anatomy')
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
        section_header('01 · Protocol', 'Investigation protocol')
        for n in case['g']['plan']['nodes']:
            with st.expander(n['title']+(' · critical' if n['critical'] else '')):
                st.write(n['method']); st.caption(n['evidence']); st.caption('Dependencies: '+(', '.join(n['depends_on']) or 'None'))
        if st.button('Save protocol'): st.success(adaptive.save_plan(db,pid,vid,case['g']['plan']))

elif section=='Risk & controls':
    section_header('02 · Assurance case', 'Risk, controls and review gates', 'This is conservative scoping, not a probability model, compliance finding or deployment decision.')
    levels={0:'0 · negligible',1:'1 · limited',2:'2 · material',3:'3 · severe'}
    with st.form(scope+'_assurance_case'):
        st.markdown('**Risk triage**')
        dimensions={}
        columns=st.columns(len(assurance_case.DIMENSIONS))
        for column,(key,label) in zip(columns,assurance_case.DIMENSIONS.items()):
            dimensions[key]=column.selectbox(label,list(levels),format_func=levels.get,key=scope+'_risk_'+key)
        exposures=st.multiselect('Credible exposures',list(assurance_case.EXPOSURES),format_func=assurance_case.EXPOSURES.get,key=scope+'_exposures')
        risk_rationale=st.text_area('Risk rationale and worst credible consequence',key=scope+'_risk_rationale')
        st.markdown('**Control evidence register**')
        st.caption('Use a stable document ID, experiment ID, report ID or controlled repository reference. A filename alone is weak evidence.')
        supplied={}
        for control_id,(title,minimum,evidence_needed) in assurance_case.CONTROL_CATALOG.items():
            with st.expander(f'{control_id} · {title} · introduced at level {minimum}'):
                st.caption(evidence_needed)
                a,b=st.columns([1,2])
                status=a.selectbox('Status',assurance_case.CONTROL_STATUSES,key=scope+'_status_'+control_id)
                evidence=b.text_input('Evidence reference',key=scope+'_evidence_'+control_id)
                rationale=st.text_area('Assessment rationale / non-applicability justification',key=scope+'_control_rationale_'+control_id)
                supplied[control_id]={'status':status,'evidence':evidence,'rationale':rationale}
        recorded_by=st.text_input('Recorded by (current pilot: operator-declared identity)',key=scope+'_recorded_by')
        notes=st.text_area('Assurance notes',key=scope+'_assurance_notes')
        submitted=st.form_submit_button('Evaluate gates and append assurance revision',type='primary')
    if submitted:
        try:
            risk=assurance_case.triage(dimensions,exposures,risk_rationale)
            controls=assurance_case.control_record(risk,supplied)
            ai_required=profile.get('kind') in ('AI software','AI-enabled hardware')
            ai_saved=ai_assurance.history(db,pid,vid)
            ai_gate=ai_saved[0]['payload']['gate'] if ai_saved and ai_saved[0]['payload'] else None
            gates=assurance_case.decision_gates(risk,controls,case['g'] if case else None,case['r'] if case else None,ai_required,ai_gate)
            record=assurance_case.build(risk,controls,gates,recorded_by,notes)
            record_id=assurance_case.save(db,pid,vid,record)
            st.session_state[scope+'_latest_assurance']=record
            st.success('Assurance revision appended: '+record_id[:8])
        except ValueError as exc: st.error(str(exc))
    latest=st.session_state.get(scope+'_latest_assurance')
    if latest:
        risk=latest['risk_triage']; gates=latest['decision_gates']
        a,b,c=st.columns(3); a.metric('Assurance level',str(risk['level'])+' · '+risk['label']); b.metric('Gate state',gates['state'].replace('_',' ').title()); c.metric('Deployment authorised','No')
        if gates['adverse_claims']: st.error('Adverse evidence: '+', '.join(gates['adverse_claims']))
        if gates['unresolved_claims']: st.warning('Unresolved claims: '+', '.join(gates['unresolved_claims']))
        if gates['missing_controls']: st.warning('Controls requiring evidence: '+', '.join(gates['missing_controls']))
        st.json(gates['gates'])
    section_header('02 · Assurance case', 'Assurance revision history')
    revisions=assurance_case.history(db,pid,vid)
    if not revisions: st.info('No assurance revisions saved for this innovation version.')
    for revision in revisions:
        with st.expander(revision['created']+' / '+revision['id'][:8]+' / integrity: '+revision['integrity']):
            if revision['payload'] is None: st.error('Payload integrity failure'); continue
            saved=revision['payload']; st.write(saved['decision_gates']['state']); st.caption('Risk level '+str(saved['risk_triage']['level'])+' · identity '+saved['identity_assurance'])
            st.download_button('Export assurance revision',json.dumps(saved,indent=2),revision['id']+'.json',key='assurance_export_'+revision['id'])

elif section=='Investigation runtime':
    section_header('03 · Runtime', 'Scientific knowledge and protocol planning')
    description=st.text_area('Innovation description for candidate claim discovery',value=profile.get('claims',''),key=scope+'_discovery')
    suggestions=runtime.candidates(description)
    st.caption('Candidate thresholds only. Confirm meaning, units and methodology in Anatomy & protocol. No automatic acceptance.')
    if suggestions: st.dataframe(suggestions)
    else: st.info('No explicit threshold detected. Define claims manually.')
    if case:
        plan=runtime.protocol(case['g'])
        section_header('03 · Runtime', 'Dependency-ordered investigation plan')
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
    section_header('04 · Experiments', 'Execute a measured claim')
    if not case: st.info('Compile a case or restore a saved case in Evidence & dossier.'); st.stop()
    g=case['g']; i=st.selectbox('Claim',range(len(g['claims'])),format_func=lambda j:g['claims'][j]['text'],key=scope+'_claim'); c=g['claims'][i]
    st.write(c['direction'],c['target'],c['unit']); f=st.file_uploader('Measurement CSV: one column named value',type='csv',key=scope+'_measurement_'+str(i))
    if f and st.button('Execute experiment',type='primary'):
        try: case['r'].setdefault(str(i),[]).append(kernel.evaluate(c,f.getvalue()))
        except (ValueError,ArithmeticError) as e: st.error(str(e))
    for r in case['r'].get(str(i),[]):
        st.markdown('**'+r['status'].upper()+' — '+format(r['estimate'],'.5g')+' '+r['unit']+'**'); st.write('95% interval:',r['lower'],r['upper'],'n =',r['n']); st.caption(r['assumptions'])

elif section=='Discovery graph':
    section_header('05 · Discovery', 'Scientific discovery and consequence tracing')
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
    section_header('06 · AI assurance', 'AI system assurance track')
    ai_mandatory=profile.get('kind') in ('AI software','AI-enabled hardware')
    if ai_mandatory: st.error('Mandatory AI assurance track for this innovation version. The overall GAGS case cannot become review-ready until this track is complete.')
    else: st.info('Activate this track only if the innovation contains an AI component. Declaring a non-AI type does not certify that AI is absent.')
    ai_key=scope+'_ai_case'; ai_case=st.session_state.setdefault(ai_key,{'profile':None,'protocol':None,'evidence':{},'measured':None})
    ai_tab=st.radio('AI assurance workflow',['1 · System profile','2 · Evidence protocol','3 · Measured evaluation','4 · Gate & record'],horizontal=True,key=scope+'_ai_tab')
    if ai_tab=='1 · System profile':
        section_header('06 · AI assurance', 'AI system profile', 'Confirm the actual role of AI. GAGS does not infer the model type from marketing language.')
        with st.form(scope+'_ai_profile'):
            a,b,c=st.columns(3)
            system_type=a.selectbox('AI system type',list(ai_assurance.AI_SYSTEM_TYPES),format_func=ai_assurance.AI_SYSTEM_TYPES.get)
            decision_role=b.selectbox('Decision role',list(ai_assurance.DECISION_ROLES),format_func=ai_assurance.DECISION_ROLES.get)
            model_source=c.selectbox('Model source',list(ai_assurance.MODEL_SOURCES),format_func=ai_assurance.MODEL_SOURCES.get)
            intended=st.text_area('Intended use and decision supported')
            affected=st.text_area('Affected people, groups and environments')
            context=st.text_area('Operating context, users and boundary conditions')
            prohibited=st.text_area('Prohibited and out-of-scope uses')
            data_summary=st.text_area('Training, validation and operational data summary')
            owner=st.text_input('Accountable owner')
            stakes=st.multiselect('High-stakes contexts',['health','essential_service'],format_func=lambda x:{'health':'Health or clinical','essential_service':'Essential or public-interest service'}[x])
            if st.form_submit_button('Compile mandatory AI protocol',type='primary'):
                try:
                    p=ai_assurance.system_profile(system_type,decision_role,model_source,intended,affected,context,prohibited,data_summary,owner,stakes)
                    ai_case.update(profile=p,protocol=ai_assurance.protocol(p),evidence={},measured=None); st.success('AI protocol compiled. Continue to Evidence protocol.')
                except ValueError as exc: st.error(str(exc))
        if ai_case['profile']: st.json(ai_case['profile'],expanded=False)
    elif ai_tab=='2 · Evidence protocol':
        section_header('06 · AI assurance', 'Evidence protocol')
        if not ai_case['protocol']: st.warning('Compile the AI system profile first.'); st.stop()
        protocol_rows=ai_case['protocol']['requirements']; st.dataframe(protocol_rows,hide_index=True,use_container_width=True)
        requirement_map={row['id']:row for row in protocol_rows}
        with st.form(scope+'_ai_evidence_update'):
            requirement_id=st.selectbox('Requirement',list(requirement_map),format_func=lambda x:x+' · '+requirement_map[x]['question'])
            status=st.selectbox('Status',ai_assurance.STATUSES)
            evidence_ref=st.text_input('Stable evidence reference')
            rationale=st.text_area('Assessment rationale / non-applicability justification')
            if st.form_submit_button('Add or update evidence entry'):
                candidate=dict(ai_case['evidence']); candidate[requirement_id]={'status':status,'evidence':evidence_ref,'rationale':rationale}
                try: ai_assurance.evidence_register(ai_case['protocol'],candidate); ai_case['evidence']=candidate; st.success('Evidence entry updated.')
                except ValueError as exc: st.error(str(exc))
        register=ai_assurance.evidence_register(ai_case['protocol'],ai_case['evidence'])
        completed=sum(row['status'] in ('evidence_attached','independently_reviewed') for row in register)
        st.metric('Evidence coverage',f'{completed}/{len(register)}')
        st.dataframe([{k:row[k] for k in ('id','area','critical','status','evidence')} for row in register],hide_index=True,use_container_width=True)
    elif ai_tab=='3 · Measured evaluation':
        section_header('06 · AI assurance', 'Measured evaluation')
        if not ai_case['profile']: st.warning('Compile the AI system profile first.'); st.stop()
        system_type=ai_case['profile']['system_type']
        supported=system_type in ('binary_classification','multiclass_classification','regression')
        if not supported:
            st.warning('GAGS will not manufacture a generic score for this AI type. Complete the modality-specific protocol with controlled test evidence and qualified review.')
            st.dataframe([row for row in ai_case['protocol']['requirements'] if row['id'].startswith(('AI-GEN','AI-CV','AI-AUTO','AI-EMB','AI-RANK'))],hide_index=True,use_container_width=True)
        else:
            upload=st.file_uploader('Evaluation CSV',type='csv',key=scope+'_adaptive_ai_csv')
            if upload:
                try:
                    raw=upload.getvalue()
                    if len(raw)>5_000_000: raise ValueError('Maximum 5 MB')
                    frame=pd.read_csv(io.BytesIO(raw)); columns=list(frame.columns)
                    if len(columns)<2: raise ValueError('At least two columns required')
                    a,b,c=st.columns(3); truth=a.selectbox('Ground truth',columns); prediction=b.selectbox('Prediction',columns,index=1); subgroup=c.selectbox('Subgroup (optional)',['None']+columns)
                    if st.button('Run type-appropriate evaluation',type='primary'):
                        ai_case['measured']=ai_assurance.evaluate(frame,system_type,truth,prediction,None if subgroup=='None' else subgroup); st.success('Evaluation completed. It remains unreviewed evidence.')
                except (ValueError,pd.errors.ParserError,UnicodeDecodeError) as exc: st.error(str(exc))
            if ai_case['measured']: st.json(ai_case['measured'])
    else:
        section_header('06 · AI assurance', 'Gate & record')
        if not ai_case['profile'] or not ai_case['protocol']: st.warning('Compile the AI system profile first.'); st.stop()
        register=ai_assurance.evidence_register(ai_case['protocol'],ai_case['evidence']); gate=ai_assurance.gate(ai_case['profile'],register,ai_case['measured'])
        st.subheader(gate['state'].replace('_',' ').title()); st.json(gate)
        recorded_by=st.text_input('Recorded by (pilot: operator-declared identity)',key=scope+'_ai_recorded_by')
        notes=st.text_area('AI assurance notes',key=scope+'_ai_notes')
        if st.button('Append AI assurance revision',type='primary'):
            try:
                record=ai_assurance.build(ai_case['profile'],ai_case['protocol'],register,gate,ai_case['measured'],recorded_by,notes)
                st.success('AI assurance revision appended: '+ai_assurance.save(db,pid,vid,record)[:8])
            except ValueError as exc: st.error(str(exc))
        section_header('06 · AI assurance', 'Saved AI assurance revisions')
        for item in ai_assurance.history(db,pid,vid):
            with st.expander(item['created']+' / '+item['id'][:8]+' / integrity: '+item['integrity']):
                if item['payload'] is None: st.error('Integrity failure'); continue
                st.write(item['payload']['gate']['state']); st.caption(item['payload']['profile']['system_type_label'])
                st.download_button('Export AI assurance record',json.dumps(item['payload'],indent=2),item['id']+'.json',key='adaptive_ai_'+item['id'])
        legacy=engine.history(db,pid,vid)
        if legacy:
            with st.expander('Legacy binary assurance records'):
                st.caption('Preserved for audit continuity. New records use the adaptive AI assurance protocol.')
                for item in legacy: st.write(item['created'],item['id'][:8],'verified' if item['payload'] else 'integrity failure')

else:
    section_header('07 · Dossier', 'Evidence & dossier')
    if case:
        graph=kernel.graph(case['g'],case['r']); st.subheader('Evidence relationships'); st.dataframe(graph['edges'])
        if any(n['type']=='contradiction' for n in graph['nodes']): st.warning('Conflicting evidence: investigate comparability.')
        if st.button('Save scientific case',type='primary'): st.success(kernel.save(db,pid,vid,dict(case['g'],discovery_links=case.get('links',[])),case['r']))
        st.download_button('Export draft dossier',json.dumps(dict(genome=case['g'],results=case['r'],graph=graph,discovery=discovery.analyse(case['g'],case['r'],case.get('links',[]))),indent=2),'scientific_case.json')
    section_header('07 · Dossier', 'Saved scientific cases')
    for item in kernel.history(db,pid,vid):
        with st.expander(item['created']+' / '+item['id'][:8]):
            if item['payload'] is None: st.error('Integrity mismatch'); continue
            if st.button('Restore as working draft',key='restore_'+item['id']):
                st.session_state[scope]={'g':item['payload']['genome'],'r':item['payload']['results'],'links':item['payload']['genome'].get('discovery_links',[])}; st.rerun()
            st.download_button('Export saved case',json.dumps(item['payload'],indent=2),item['id']+'.json',key=item['id'])
    st.caption('Humanitas, regulatory and physical validation remain unresolved until qualified evidence is reviewed. No deployment authorisation.')