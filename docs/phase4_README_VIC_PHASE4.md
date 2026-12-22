# GAGS-VIC Phase 4 — Competitive Intelligence

## Installation
Copy `gags_vic_competitive_intelligence.py` into the GAGS project root and `pages/06_VIC_Competitive_Intelligence.py` into the existing `pages/` folder. Keep Phases 1–3 unchanged. Requires Python standard library, pandas and Streamlit (already present in GAGS).

## Run tests

```powershell
python -m unittest -v tests_gags_vic_competitive_intelligence
python -m unittest -v tests_gags_venture_viability tests_gags_vic_market_intelligence tests_gags_vic_assumption_validation tests_gags_vic_competitive_intelligence
streamlit run Home.py
```

## Workflow
1. Open **VIC Competitive Intelligence**.
2. Optionally provide a Brave Search API key to discover *unverified research leads*. This calls the external Brave Search API when you click the discovery button. Do not paste confidential product information into the query.
3. Independently examine primary sources, record the observation date and the actual claim. Enter or upload CSV evidence.
4. Specify a currency and price unit; comparisons occur only for exactly matching labels, without FX conversion or product-equivalence assumptions.
5. Analyze, review gaps and download the JSON report.

`example_competitor_evidence.csv` is entirely fictional. `example.org` is a placeholder, **not a competitor source**. It tests CSV parsing and warnings, not verification or commercial viability.

## Constraints
- Verification statuses are user declarations. Even `independently_checked` is not independently verified by the software.
- API search snippets are not automatically promoted to evidence.
- No web scraping, market share inference, automatic TAM/SAM/SOM, financial profitability prediction, or evidence-to-financial assumption reconciliation occurs in Phase 4.
- URL validation checks format, not safety or authenticity. Do not implement server-side URL fetching of arbitrary user-supplied URLs without SSRF protections.
- Use actual commercial documents and source URLs before relying on the findings.
