"""GAGS-VIC Phase 1 Streamlit page. Copy into the existing GAGS pages folder."""
import json
import pandas as pd
import streamlit as st
from vic_ui_theme import setup, hero, section, note
from gags_venture_viability import VentureInputs, EVIDENCE_FIELDS, EVIDENCE_LEVELS, evaluate_venture, sensitivity_analysis, export_report_json

st.set_page_config(page_title='GAGS | Venture Intelligence', layout='wide')
from gags_vic.workflow.project_context import project_picker, save_current_button
_vic_db, _vic_project_id = project_picker()
setup()
hero('1', 'Venture economics', 'Build a transparent operating model, inspect cash flow and stress-test the assumptions behind your commercial case.')

section('01', 'Configure your commercial model', 'Edit operating assumptions and evidence confidence before running the assessment.')
with st.form('vic_inputs'):
    name = st.text_input('Product name', 'Example agricultural advisory service')
    currency = st.text_input('Currency code (all figures use this currency)', 'NGN')
    product_type = st.selectbox('Product type', ['software', 'hardware', 'service', 'research innovation', 'other'])
    a, b, c = st.columns(3)
    with a:
        price = st.number_input('Price per active customer per month', min_value=0.0, value=25000.0, step=1000.0)
        variable_cost = st.number_input('Variable cost per active customer per month', min_value=0.0, value=9000.0, step=1000.0)
        fixed_cost = st.number_input('Fixed operating cost per month', min_value=0.0, value=900000.0, step=10000.0)
    with b:
        starting = st.number_input('Starting active customers', min_value=0, value=100)
        new = st.number_input('New customers acquired per month', min_value=0, value=10)
        churn = st.number_input('Monthly customer churn (%)', min_value=0.0, max_value=100.0, value=3.0)
        cac = st.number_input('Acquisition cost per new customer', min_value=0.0, value=2000.0)
    with c:
        investment = st.number_input('Initial investment at month 0', min_value=0.0, value=2000000.0)
        cash = st.number_input('Initial available cash before investment', min_value=0.0, value=3000000.0)
        months = st.number_input('Forecast months', min_value=1, max_value=120, value=24)
        discount = st.number_input('Annual discount rate (%)', min_value=0.0, max_value=1000.0, value=20.0)
        tax = st.number_input('Illustrative positive-surplus tax (%)', min_value=0.0, max_value=100.0, value=0.0)
    st.markdown('#### Evidence confidence')
    st.caption('Select evidence quality honestly. These are self-declared and not independently verified.')
    evidence = {}
    ecols = st.columns(2)
    for i, key in enumerate(EVIDENCE_FIELDS):
        with ecols[i % 2]:
            evidence[key] = st.selectbox(key.replace('_', ' ').title(), EVIDENCE_LEVELS, key=f'vic_{key}')
    submitted = st.form_submit_button('Evaluate venture', type='primary')

if submitted:
    try:
        inputs = VentureInputs(name=name, currency=currency, product_type=product_type,
            price=price, variable_cost=variable_cost, fixed_monthly_cost=fixed_cost,
            starting_customers=int(starting), monthly_new_customers=int(new),
            monthly_churn_rate=churn / 100, acquisition_cost_per_new_customer=cac,
            initial_investment=investment, initial_cash=cash, forecast_months=int(months),
            annual_discount_rate=discount / 100, tax_rate=tax / 100, evidence=evidence)
        st.session_state['vic_report'] = evaluate_venture(inputs)
        st.session_state['vic_sensitivity'] = sensitivity_analysis(inputs)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))

if 'vic_report' in st.session_state:
    report = st.session_state['vic_report']
    m = report['metrics']
    section('02', 'Commercial viability snapshot', 'Modeled results are conditional on the inputs, not forecasts of actual sales.')
    st.write('**Decision gate:**', report['decision_gate'])
    st.info('Decision gates are screening rules, not investment approval or an estimated probability of success.')
    cols = st.columns(4)
    cols[0].metric('Modeled NPV', f"{report['currency']} {m['npv']:,.0f}")
    cols[1].metric('Contribution / customer', f"{report['currency']} {m['contribution_per_customer']:,.0f}")
    cols[2].metric('Break-even customers*', str(m['break_even_customers_excluding_acquisition']) if m['break_even_customers_excluding_acquisition'] is not None else 'Not attainable')
    cols[3].metric('Minimum cash balance', f"{report['currency']} {m['minimum_cash_balance']:,.0f}")
    st.caption('*Break-even excludes acquisition spending, taxes and initial investment.')
    section('03', 'Operating trajectory', 'Compare monthly revenue, operating cash generation and liquidity.')
    df = pd.DataFrame(report['monthly_forecast'])
    st.line_chart(df.set_index('month')[['revenue', 'net_operating_cash_flow', 'ending_cash']], use_container_width=True)
    st.dataframe(df, use_container_width=True)
    section('04', 'Sensitivity and uncertainty', 'One-factor-at-a-time changes; interactions are not represented.')
    st.dataframe(pd.DataFrame(st.session_state['vic_sensitivity']), use_container_width=True)
    section('05', 'Evidence gaps and exports')
    st.write('Weak or missing evidence:', ', '.join(report['weak_evidence_fields']) or 'None self-reported')
    for note in report['limitations']:
        st.caption('• ' + note)
    st.download_button('Download reproducible JSON report', export_report_json(report),
        file_name='gags_vic_assessment.json', mime='application/json')
    st.download_button('Download monthly forecast CSV', df.to_csv(index=False),
        file_name='gags_vic_forecast.csv', mime='text/csv')

if st.session_state.get('vic_report') is not None:
    save_current_button(_vic_db, _vic_project_id, 'financial', st.session_state['vic_report'], 'vic_save_fin')
