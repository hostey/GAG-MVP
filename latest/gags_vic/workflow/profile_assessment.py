"""Venture profile to assessment bridge; no Streamlit dependency.

Fail closed for unsupported business models: Phase 1 assumes recurring monthly
revenue per active customer and cannot represent one-off hardware sales.
"""
from __future__ import annotations
from gags_platform.venture_profile import get_venture_profile

RECURRING_MODELS = frozenset({'Subscription / SaaS'})
NONRECURRING_MODELS = frozenset({'One-time product sales', 'Usage-based', 'Marketplace / Commission', 'Licensing', 'Services / Consulting', 'Hardware + recurring service', 'Other'})

def load_profile_context(db_path, project_id):
    if not project_id:
        return {'profile': {}, 'revision': None, 'has_profile': False}
    record = get_venture_profile(db_path, project_id)
    if not record:
        return {'profile': {}, 'revision': None, 'has_profile': False}
    return {'profile': record['profile'], 'revision': record['revision'], 'has_profile': True}

def financial_model_eligibility(profile):
    """Return eligibility and explicit reasons; no implicit model conversion."""
    model = (profile or {}).get('business_model', '').strip()
    product = (profile or {}).get('product_type', '').strip()
    if not model:
        return False, 'Set the business model in Venture Profile Intelligence before financial evaluation.'
    if model not in RECURRING_MODELS:
        return False, f'{model} is not supported by the recurring-customer Phase 1 financial engine. Use a dedicated product-specific model; do not interpret monthly customers as unit sales.'
    if product in {'Hardware', 'Hybrid hardware and software'}:
        return False, 'Hardware and hybrid ventures require inventory, unit sales, capital expenditure and working-capital modelling; Phase 1 is not suitable.'
    return True, 'Subscription-style recurring revenue model. Confirm that price and variable cost are monthly per active customer.'

def profile_assessment_context(profile):
    profile = profile or {}
    return {k: profile.get(k, '') for k in ('business_model', 'product_type', 'development_stage', 'target_customers', 'geographic_market', 'revenue_model_notes', 'distribution_channels')}
