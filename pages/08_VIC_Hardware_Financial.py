"""Dedicated hardware financial assessment; deliberately separate from subscription model."""
import json
import streamlit as st
import pandas as pd
from gags_vic.workflow.project_context import project_picker
from gags_vic.workflow.profile_assessment import load_profile_context
from gags_vic.engines.hardware_financial import HardwareInputs, evaluate_hardware
from gags_vic.workflow.hardware_reports import save_hardware_report, latest_hardware_report

st.set_page_config(page_title='GAGS | Hardware Unit Economics',layout='wide')
st.title('Hardware & One-time Product Economics')
st.caption('White-background financial workbench · project-scoped · evidence-dependent scenarios')
db, pid = project_picker()
if not pid:
    st.warning('Select an active venture first.')
    st.stop()
context=load_profile_context(db,pid)
profile=context['profile']
st.write('**Business model:**',profile.get('business_model') or 'Not set')
st.write('**Product type:**',profile.get('product_type') or 'Not set')
if profile.get('business_model') not in ('One-time product sales','Hardware + recurring service') and profile.get('product_type') not in ('Hardware','Hybrid hardware and software'):
    st.error('This model is for hardware and one-time product sales. Update the venture profile before continuing.')
    st.stop()
if profile.get('business_model')=='Hardware + recurring service':
    st.warning('This model covers hardware sales ONLY. Recurring service income and associated costs are excluded.')
prior=latest_hardware_report(db,pid)
if prior:
    st.caption('Latest saved hardware assessment: '+prior['created_at'])
    if st.button('Load latest saved assumptions'):
        st.session_state[f'hw_loaded_{pid}']=prior['report']['inputs']
        st.session_state.pop(f'hw_result_{pid}',None)
        st.rerun()
defaults={**HardwareInputs().__dict__,**st.session_state.get(f'hw_loaded_{pid}',{})}
with st.form(f'hw_form_{pid}'):
    st.subheader('Operating assumptions')
    a,b,c=st.columns(3)
    with a:
        currency=st.text_input('Currency',value=defaults['currency'])
        months=st.number_input('Forecast months',1,120,int(defaults['months']))
        unit_price=st.number_input('Selling price / unit',min_value=0.,value=float(defaults['unit_price']))
        unit_cost=st.number_input('Supplier / production cost per unit',min_value=0.,value=float(defaults['unit_cost']))
        other_variable_cost_per_unit=st.number_input('Other variable cost per unit',min_value=0.,value=float(defaults['other_variable_cost_per_unit']))
    with b:
        units_sold_monthly=st.number_input('Expected monthly unit demand',min_value=0,value=int(defaults['units_sold_monthly']))
        units_purchased_monthly=st.number_input('Monthly units purchased',min_value=0,value=int(defaults['units_purchased_monthly']))
        initial_inventory_units=st.number_input('Opening inventory units (already paid)',min_value=0,value=int(defaults['initial_inventory_units']))
        fixed_cost_monthly=st.number_input('Fixed operating cost / month',min_value=0.,value=float(defaults['fixed_cost_monthly']))
        marketing_monthly=st.number_input('Marketing spend / month',min_value=0.,value=float(defaults['marketing_monthly']))
    with c:
        opening_cash=st.number_input('Opening cash before capex',min_value=0.,value=float(defaults['opening_cash']))
        initial_capex=st.number_input('Initial capital expenditure',min_value=0.,value=float(defaults['initial_capex']))
        collection_same_month_fraction=st.slider('Customer payment collected same month (%)',0,100,int(defaults['collection_same_month_fraction']*100))/100
        supplier_payment_same_month_fraction=st.slider('Supplier purchases paid same month (%)',0,100,int(defaults['supplier_payment_same_month_fraction']*100))/100
        annual_discount_rate=st.number_input('Annual discount rate (%)',min_value=0.,value=float(defaults['annual_discount_rate']*100))/100
    submitted=st.form_submit_button('Evaluate hardware venture',type='primary')
if submitted:
    try:
        v=HardwareInputs(currency=currency,months=months,unit_price=unit_price,unit_cost=unit_cost,
            units_sold_monthly=units_sold_monthly,units_purchased_monthly=units_purchased_monthly,
            initial_inventory_units=initial_inventory_units,opening_cash=opening_cash,initial_capex=initial_capex,
            fixed_cost_monthly=fixed_cost_monthly,marketing_monthly=marketing_monthly,
            other_variable_cost_per_unit=other_variable_cost_per_unit,
            collection_same_month_fraction=collection_same_month_fraction,
            supplier_payment_same_month_fraction=supplier_payment_same_month_fraction,
            annual_discount_rate=annual_discount_rate)
        st.session_state[f'hw_result_{pid}']=evaluate_hardware(v)
    except ValueError as exc: st.error(str(exc))
report=st.session_state.get(f'hw_result_{pid}')
if report:
    m=report['metrics']; st.subheader('Scenario results')
    a,b,c,d=st.columns(4)
    a.metric('NPV',f'{report["currency"]} {m["npv"]:,.0f}')
    b.metric('Minimum cash',f'{report["currency"]} {m["minimum_cash"]:,.0f}')
    c.metric('Unit contribution',f'{report["currency"]} {m["contribution_per_unit"]:,.0f}')
    d.metric('Monthly break-even units',str(m['monthly_break_even_units']) if m['monthly_break_even_units'] is not None else 'Not attainable')
    if m['minimum_cash']<0: st.error('Projected cash shortfall. The scenario requires additional liquidity or revised assumptions.')
    if m['unmet_demand_units']: st.warning(f'Unfilled demand: {m["unmet_demand_units"]:,} units due to inventory constraints.')
    df=pd.DataFrame(report['months'])
    st.line_chart(df.set_index('month')[['revenue','operating_cash_flow','closing_cash']])
    st.dataframe(df,use_container_width=True)
    st.subheader('Model limitations')
    for item in report['limitations']: st.caption('• '+item)
    st.download_button('Download JSON scenario',json.dumps(report,indent=2),file_name='hardware_scenario.json',mime='application/json')
    st.download_button('Download forecast CSV',df.to_csv(index=False),file_name='hardware_forecast.csv',mime='text/csv')
    if st.button('Save assessment to selected venture'):
        try:
            rid=save_hardware_report(db,pid,report)
            st.success('Saved to venture. Assessment ID: '+rid)
        except ValueError as exc: st.error(str(exc))
