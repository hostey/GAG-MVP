# GAGS-VIC Phase 2 — Market Evidence Intelligence

**Add-on** to GAGS-VIC Phase 1. Does not replace or modify existing modules.

## Installation
Copy `gags_vic_market_intelligence.py` and `tests_gags_vic_market_intelligence.py` to the GAGS project root. Copy `pages/04_VIC_Market_Evidence.py` into `pages/`.

```powershell
python -m unittest -v tests_gags_venture_viability tests_gags_vic_market_intelligence
streamlit run Home.py
```

## What this release actually does
- Accepts manually entered or CSV-imported source records for customer demand, pricing, competitors, costs and distribution.
- Validates basic source metadata, evidence types, dates, numeric fields and duplicate evidence IDs.
- Reports coverage and whether any primary/transactional evidence is declared.
- Distinguishes gaps, demand validation and human review gates, without assigning arbitrary success percentages.
- Links to a Phase 1 financial JSON report by its existing input fingerprint (not a reconciliation of assumptions).
- Exports deterministic evidence JSON and SHA-256 digest.

## Required CSV fields
`evidence_id,dimension,kind,claim,source,observed_on,strength,sample_size,supporting_value,currency,limitations`

`dimension`: demand, price, competition, cost, distribution (other dimensions allowed but not counted toward core coverage).
`kind`: customer_interview, paid_order, pilot_usage, competitor, supplier_quote, market_report, regulatory, other.
`strength`: unverified, secondary, primary, transactional. **These are user declarations**.
`observed_on`: YYYY-MM-DD.

## Limitations and next gate
- No live web market research, source authentication, customer identity verification, or automatic market-size calculation.
- No sales probability or commercial-success prediction. A paid order record is not independently verified.
- Do not upload sensitive personal/customer information into the evidence CSV.
- Next: provenance attachments, duplicate-source detection, verified market research connectors, explicit assumption-to-evidence mapping, and market-financial reconciliation.
