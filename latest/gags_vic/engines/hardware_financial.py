"""Deterministic unit-sales, inventory and cash-flow model. No demand prediction."""
from dataclasses import dataclass, asdict
from math import isfinite

@dataclass(frozen=True)
class HardwareInputs:
    currency: str = 'NGN'
    months: int = 12
    unit_price: float = 120000
    unit_cost: float = 65000
    units_sold_monthly: int = 40
    units_purchased_monthly: int = 40
    initial_inventory_units: int = 0
    opening_cash: float = 5000000
    initial_capex: float = 2000000
    fixed_cost_monthly: float = 500000
    marketing_monthly: float = 100000
    other_variable_cost_per_unit: float = 5000
    collection_same_month_fraction: float = 1.0
    supplier_payment_same_month_fraction: float = 1.0
    annual_discount_rate: float = 0.15
    opening_receivables: float = 0
    opening_payables: float = 0


def _validate(v):
    if not isinstance(v.months, int) or isinstance(v.months, bool) or not 1 <= v.months <= 120: raise ValueError('months must be an integer from 1 to 120')
    for key, x in asdict(v).items():
        if key in ('currency', 'months'): continue
        if not isinstance(x, (int, float)) or isinstance(x, bool) or not isfinite(x) or x < 0: raise ValueError(f'{key} must be finite and nonnegative')
    for key in ('units_sold_monthly','units_purchased_monthly','initial_inventory_units'):
        if isinstance(getattr(v,key), bool) or int(getattr(v,key)) != getattr(v,key): raise ValueError(f'{key} must be a whole number')
    for key in ('collection_same_month_fraction','supplier_payment_same_month_fraction'):
        if getattr(v,key) > 1: raise ValueError(f'{key} must be between 0 and 1')
    if not v.currency.strip() or len(v.currency) > 8: raise ValueError('Enter a currency code')


def evaluate_hardware(v: HardwareInputs) -> dict:
    _validate(v)
    inventory = int(v.initial_inventory_units)
    cash = v.opening_cash - v.initial_capex
    receivables = v.opening_receivables
    payables = v.opening_payables
    rows = []
    npv = -v.initial_capex
    monthly_rate = (1 + v.annual_discount_rate) ** (1/12) - 1
    for month in range(1, v.months + 1):
        inventory += v.units_purchased_monthly
        sold = min(inventory, v.units_sold_monthly)
        unfilled = v.units_sold_monthly - sold
        inventory -= sold
        revenue = sold * v.unit_price
        purchases = v.units_purchased_monthly * v.unit_cost
        # One-month collection/payment lag. All prior-month balances settle in current month.
        receipts = receivables + revenue * v.collection_same_month_fraction
        supplier_paid = payables + purchases * v.supplier_payment_same_month_fraction
        receivables = revenue * (1 - v.collection_same_month_fraction)
        payables = purchases * (1 - v.supplier_payment_same_month_fraction)
        other_variable = sold * v.other_variable_cost_per_unit
        operating_outflow = v.fixed_cost_monthly + v.marketing_monthly + other_variable
        net_cash = receipts - supplier_paid - operating_outflow
        cash += net_cash
        npv += net_cash / (1 + monthly_rate) ** month
        contribution = revenue - sold * (v.unit_cost + v.other_variable_cost_per_unit)
        rows.append(dict(month=month, units_sold=sold, unmet_demand=unfilled, units_purchased=v.units_purchased_monthly,
                         closing_inventory_units=inventory, revenue=revenue, purchases_cash_paid=supplier_paid,
                         cash_collected=receipts, contribution=contribution, operating_cash_flow=net_cash,
                         closing_cash=cash, receivables=receivables, payables=payables))
    contribution_per_unit = v.unit_price - v.unit_cost - v.other_variable_cost_per_unit
    fixed = v.fixed_cost_monthly + v.marketing_monthly
    break_even = None if contribution_per_unit <= 0 else __import__('math').ceil(fixed/contribution_per_unit)
    return {'model':'hardware_unit_sales_v1','currency':v.currency,'inputs':asdict(v),'months':rows,
            'metrics':{'npv':npv,'closing_cash':cash,'minimum_cash':min(v.opening_cash-v.initial_capex, *(r['closing_cash'] for r in rows)),
                       'contribution_per_unit':contribution_per_unit,'monthly_break_even_units':break_even,
                       'unmet_demand_units':sum(r['unmet_demand'] for r in rows),
                       'ending_inventory_units':inventory,'ending_receivables':receivables,'ending_payables':payables},
            'limitations':['Deterministic scenario, not a demand forecast or investment recommendation.',
                           'Unit cost is assumed constant; no taxes, depreciation, financing, returns, inflation, salvage value or terminal working-capital recovery.',
                           'Opening inventory is assumed already paid for; opening receivables/payables settle in month 1.',
                           'Same-month fractions represent a one-month settlement lag for remaining amounts.',
                           'NPV discounts operating cash flows and initial capex; opening cash is liquidity, not investment cost.',
                           'Inventory costs are recognized in cash when purchased; contribution uses cost of units sold.']}
