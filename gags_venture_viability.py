"""GAGS-VIC Phase 1: transparent, evidence-aware commercial viability analysis.

All currency amounts must use the SAME user-specified currency. This is decision
support, not a calibrated probability of commercial success or investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math
from typing import Any


@dataclass(frozen=True)
class VentureInputs:
    name: str
    currency: str = 'NGN'
    product_type: str = 'software'
    price: float = 25000.0
    variable_cost: float = 9000.0
    fixed_monthly_cost: float = 900000.0
    starting_customers: int = 100
    monthly_new_customers: int = 10
    monthly_churn_rate: float = 0.03
    acquisition_cost_per_new_customer: float = 2000.0
    initial_investment: float = 2000000.0
    initial_cash: float = 3000000.0
    forecast_months: int = 24
    annual_discount_rate: float = 0.20
    tax_rate: float = 0.0
    evidence: dict[str, str] | None = None


EVIDENCE_FIELDS = ('price', 'demand', 'variable_cost', 'fixed_cost', 'customer_acquisition', 'retention', 'initial_investment')
EVIDENCE_LEVELS = ('unverified', 'estimate', 'documented', 'validated')


def _finite_nonnegative(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{field} must be a finite, nonnegative number')


def validate_inputs(x: VentureInputs) -> None:
    if not x.name.strip():
        raise ValueError('Product name is required')
    if not x.currency.strip() or len(x.currency.strip()) > 8:
        raise ValueError('Currency code is required (maximum 8 characters)')
    if not isinstance(x.forecast_months, int) or isinstance(x.forecast_months, bool) or not 1 <= x.forecast_months <= 120:
        raise ValueError('forecast_months must be between 1 and 120')
    if not isinstance(x.starting_customers, int) or isinstance(x.starting_customers, bool) or x.starting_customers < 0:
        raise ValueError('starting_customers must be a nonnegative integer')
    if not isinstance(x.monthly_new_customers, int) or isinstance(x.monthly_new_customers, bool) or x.monthly_new_customers < 0:
        raise ValueError('monthly_new_customers must be a nonnegative integer')
    for field in ('price', 'variable_cost', 'fixed_monthly_cost', 'acquisition_cost_per_new_customer', 'initial_investment', 'initial_cash', 'annual_discount_rate'):
        _finite_nonnegative(getattr(x, field), field)
    for field in ('monthly_churn_rate', 'tax_rate'):
        val = getattr(x, field)
        _finite_nonnegative(val, field)
        if val > 1:
            raise ValueError(f'{field} must be between 0 and 1')
    if x.annual_discount_rate > 10:
        raise ValueError('annual_discount_rate must be a decimal fraction, e.g. 0.20 for 20%')
    for key, value in (x.evidence or {}).items():
        if key not in EVIDENCE_FIELDS or value not in EVIDENCE_LEVELS:
            raise ValueError(f'Invalid evidence entry: {key}={value}')


def evaluate_venture(x: VentureInputs) -> dict[str, Any]:
    """Deterministic month-by-month forecast; excludes depreciation, working capital and financing.

    Monthly customer counts are expected-value quantities (may be fractional due to churn).
    Tax is applied to positive operating cash surplus, not full statutory taxable income.
    """
    validate_inputs(x)
    contribution_per_customer = x.price - x.variable_cost
    break_even_customers = math.ceil(x.fixed_monthly_cost / contribution_per_customer) if contribution_per_customer > 0 else None
    customers = float(x.starting_customers)
    cash = x.initial_cash - x.initial_investment
    monthly_rate = (1 + x.annual_discount_rate) ** (1 / 12) - 1
    rows = []
    cumulative_operating = -x.initial_investment
    payback_month = None
    npv = -x.initial_investment
    for month in range(1, x.forecast_months + 1):
        acquired = x.monthly_new_customers
        churned = customers * x.monthly_churn_rate
        customers = customers - churned + acquired
        revenue = customers * x.price
        variable = customers * x.variable_cost
        acquisition = acquired * x.acquisition_cost_per_new_customer
        operating_before_tax = revenue - variable - x.fixed_monthly_cost - acquisition
        illustrative_tax = max(0.0, operating_before_tax) * x.tax_rate
        net_cash_flow = operating_before_tax - illustrative_tax
        cash += net_cash_flow
        cumulative_operating += net_cash_flow
        npv += net_cash_flow / ((1 + monthly_rate) ** month)
        if payback_month is None and cumulative_operating >= 0:
            payback_month = month
        rows.append({'month': month, 'customers': round(customers, 4), 'new_customers': acquired,
                     'churned_customers': round(churned, 4), 'revenue': round(revenue, 2),
                     'variable_costs': round(variable, 2), 'fixed_costs': round(x.fixed_monthly_cost, 2),
                     'acquisition_costs': round(acquisition, 2), 'illustrative_tax': round(illustrative_tax, 2),
                     'net_operating_cash_flow': round(net_cash_flow, 2), 'ending_cash': round(cash, 2)})
    evidence = {k: (x.evidence or {}).get(k, 'unverified') for k in EVIDENCE_FIELDS}
    missing = [k for k, v in evidence.items() if v in ('unverified', 'estimate')]
    min_cash = min([x.initial_cash - x.initial_investment] + [r['ending_cash'] for r in rows])
    if contribution_per_customer <= 0:
        decision = 'REVISE — nonpositive unit contribution'
    elif min_cash < 0:
        decision = 'REVISE — funding shortfall in forecast'
    elif npv <= 0:
        decision = 'REVISE — nonpositive modeled NPV'
    elif missing:
        decision = 'VALIDATE — key commercial assumptions lack strong evidence'
    else:
        decision = 'PILOT REVIEW — positive modeled economics; human approval required'
    inputs_dict = asdict(x)
    canonical = json.dumps(inputs_dict, sort_keys=True, allow_nan=False, separators=(',', ':'))
    result = {
        'schema_version': 'gags-vic-1.0', 'product': x.name, 'currency': x.currency,
        'inputs': inputs_dict, 'inputs_sha256': hashlib.sha256(canonical.encode()).hexdigest(),
        'metrics': {
            'contribution_per_customer': round(contribution_per_customer, 2),
            'contribution_margin': round(contribution_per_customer / x.price, 6) if x.price else None,
            'break_even_customers_excluding_acquisition': break_even_customers,
            'npv': round(npv, 2), 'payback_month_within_horizon': payback_month,
            'minimum_cash_balance': round(min_cash, 2),
            'final_cash_balance': rows[-1]['ending_cash'],
            'total_revenue': round(sum(r['revenue'] for r in rows), 2),
            'total_operating_cash_flow': round(sum(r['net_operating_cash_flow'] for r in rows), 2),
        },
        'evidence_status': evidence, 'weak_evidence_fields': missing,
        'decision_gate': decision, 'monthly_forecast': rows,
        'limitations': [
            'Scenario projection only; not a forecast validated against observed market demand.',
            'No probability of commercial success is estimated.',
            'Customer acquisition is fixed monthly; churn is applied before new customer additions.',
            'Break-even customer count excludes acquisition costs, taxes and initial investment.',
            'Cash flow omits working capital, financing, depreciation, capital replacements and timing of receipts.',
            'Illustrative tax is not a jurisdiction-specific tax calculation.',
            'NPV is a modeled project cash-flow NPV; no terminal value is included.',
            'Evidence labels are user declarations and have not been independently verified.',
        ],
    }
    return result


def sensitivity_analysis(x: VentureInputs, change: float = 0.20) -> list[dict[str, Any]]:
    """One-factor-at-a-time NPV sensitivity; not a probability distribution."""
    from dataclasses import replace
    if not 0 < change < 1:
        raise ValueError('change must be between 0 and 1')
    output = []
    for field in ('price', 'variable_cost', 'fixed_monthly_cost', 'monthly_new_customers', 'acquisition_cost_per_new_customer'):
        cases = {}
        for label, multiplier in (('low', 1 - change), ('base', 1), ('high', 1 + change)):
            raw = getattr(x, field) * multiplier
            value = max(0, round(raw)) if field == 'monthly_new_customers' else raw
            cases[label] = evaluate_venture(replace(x, **{field: value}))['metrics']['npv']
        output.append({'assumption': field, 'npv_low': cases['low'], 'npv_base': cases['base'], 'npv_high': cases['high']})
    return output


def export_report_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
