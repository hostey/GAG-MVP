"""Render both schema 1 and 2 without modifying stored records."""
def render_report(st,r):
    st.warning('Provisional investigation — no approval or governed reliance.')
    tasks=r.get('tasks',{}); cols=st.columns(3)
    cols[0].metric('Investigation tasks',len(tasks)); cols[1].metric('Computed / retrieved',sum(v in ('computed_unreviewed','retrieved_unreviewed') for v in tasks.values())); cols[2].metric('Failed modules',sum(v=='failed' for v in tasks.values()))
    st.dataframe([{'Task':k.replace('_',' '),'Status':v.replace('_',' ')} for k,v in tasks.items()],hide_index=True,use_container_width=True)
    a,b=st.tabs(['GAGS • Scientific intelligence','Hi2e • Commercial intelligence'])
    with a:
        s=r.get('scientific')
        if s:
            o=s.get('overall',{}); acc=o.get('accuracy'); c,d=st.columns(2); c.metric('Observations',o.get('n','Unknown')); d.metric('Accuracy',f'{acc:.1%}' if acc is not None else 'Unavailable')
            groups=s.get('groups',{}); gaps=s.get('disparities',{})
            if groups: st.dataframe([{'Group':k,**v} for k,v in groups.items()],hide_index=True,use_container_width=True)
            if gaps: st.dataframe([{'Metric':k,'Gap':v.get('gap'),'95% interval':str(v.get('bootstrap_95') or 'Unavailable')} for k,v in gaps.items()],hide_index=True,use_container_width=True)
            for w in s.get('warnings',[]): st.caption(w)
            for w in (r.get('statistical_assurance') or {}).get('issues',[]): st.warning(w)
            st.caption('Descriptive results; dataset provenance and applicability not independently established.')
        else: st.info('No scientific findings available.')
    with b:
        reports=r.get('commercial_reports',[])
        st.caption('Historical project reports, not version-linked or independently reviewed.')
        if reports: st.dataframe([{k:x.get(k) for k in ('type','created','integrity','status','id')} for x in reports],hide_index=True,use_container_width=True)
        else: st.info('No historical commercial reports retrieved.')
    for k,v in r.get('errors',{}).items(): st.error(f'{k}: {v}')
    for limitation in r.get('limitations',[]): st.caption(limitation)
    with st.expander('Raw technical evidence',expanded=False): st.json(r,expanded=False)
