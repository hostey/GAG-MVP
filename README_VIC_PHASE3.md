# GAGS-VIC Phase 3 — Assumption Validation and Evidence Reconciliation

This is an **add-on** to the existing Phase 1 and Phase 2 GAGS-VIC modules. It does not overwrite them.

## Install

Copy `gags_vic_assumption_validation.py` and `tests_gags_vic_assumption_validation.py` to the GAGS root. Copy `pages/05_VIC_Assumption_Validation.py` into the existing `pages/` folder.

Run from the GAGS project directory:

```powershell
python -m unittest -v tests_gags_venture_viability tests_gags_vic_market_intelligence tests_gags_vic_assumption_validation
streamlit run Home.py
```

## Use

1. Export a Phase 1 financial JSON report for the same product.
2. Export a Phase 2 market evidence JSON report for that product.
3. Open **VIC Assumption Validation** in Streamlit, upload both reports.
4. Add links using the editable table or upload `example_assumption_links.csv`.
5. Select `supports`, `contradicts`, or `context`. Mark `comparable` true **only** after verifying that numerical units, periods, and populations match. The tool cannot establish those semantics automatically.
6. Reconcile and export the assessment JSON.

## Link CSV columns

`assumption,evidence_id,relation,comparable,note`

Valid assumptions: `price`, `variable_cost`, `fixed_monthly_cost`, `starting_customers`, `monthly_new_customers`, `monthly_churn_rate`, `acquisition_cost_per_new_customer`, `initial_investment`.

The sample CSV uses IDs `p1` and `c1` from the included sample market evidence JSON. Do not apply it to unrelated evidence reports.

## Critical limitations

- No live web search, competitor research, independent source verification, or automatic currency conversion.
- Evidence records are user-supplied and self-declared. `transactional` is a label, **not verified authentication**.
- A numeric comparison requires the analyst to ensure identical units, period, and population.
- A link does not automatically change a financial forecast.
- Readiness gates are decision-support warnings, not investment recommendations or probabilities.
- Digests detect accidental edits to report contents but are not signatures or tamper-proof attestations.
