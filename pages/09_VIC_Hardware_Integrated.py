"""Hardware-specific integrated decision screening; separate from subscription integration."""
import json
import streamlit as st
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.hardware_integration import integrate_saved_hardware

st.set_page_config(page_title='GAGS | Hardware Integrated Intelligence',layout='wide')
st.title('Hardware Integrated Intelligence')
st.caption('White-background management screening · Evidence gaps remain visible · Not investment approval')
db,pid=project_picker(key='vic_hardware_integrated_project')
if not pid:
    st.warning('Select an active venture in the sidebar.')
    st.stop()
if st.button('Assess saved hardware venture',type='primary'):
    try:
        _,result=integrate_saved_hardware(db,pid)
        st.session_state[f'hardware_integrated_{pid}']=result
    except (ValueError,TypeError,KeyError) as exc:
        st.session_state.pop(f'hardware_integrated_{pid}',None)
        st.error(str(exc))
result=st.session_state.get(f'hardware_integrated_{pid}')
if result:
    st.warning(result['gate'])
    a,b,c,d=st.columns(4)
    m=result['metrics']; currency=result['currency']
    a.metric('Scenario NPV',f'{currency} {m["npv"]:,.0f}')
    b.metric('Unit contribution',f'{currency} {m["contribution_per_unit"]:,.0f}')
    c.metric('Minimum cash',f'{currency} {m["minimum_cash"]:,.0f}')
    d.metric('Issues to resolve',len(result['issues']))
    st.subheader('Evidence coverage')
    for name,item in result['modules'].items():
        st.write(f'**{name.title()}** — '+('present' if item['present'] else 'missing')+' · '+('compatible' if item.get('compatible',True) else 'not validated for hardware'))
    st.subheader('Decision issues')
    for issue in result['issues']: st.warning(issue)
    with st.expander('Limitations and methodology'):
        for limitation in result['limitations']: st.write('• '+limitation)
    st.download_button('Download screening JSON',json.dumps(result,indent=2,ensure_ascii=False),
                       file_name='gags_hardware_integrated.json',mime='application/json')
    if st.button('Save screening to venture'):
        try:
            rid,_=integrate_saved_hardware(db,pid,save=True)
            st.success('Saved hardware-specific integrated screening: '+rid[:8])
        except (ValueError,TypeError,KeyError) as exc: st.error(str(exc))
