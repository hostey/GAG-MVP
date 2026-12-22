# GAGS-VIC Phase 1 — Venture Viability Foundation

An **add-on**, not a replacement for GAGS 3.0. No existing source files are modified.

## Install on Windows / PyCharm

Copy `gags_venture_viability.py` and `tests_gags_venture_viability.py` into the project root (beside `Home.py`). Copy `pages/03_Venture_Intelligence.py` into the existing `pages` folder.

```powershell
python -m unittest -v tests_gags_venture_viability
streamlit run Home.py
```

The page appears in Streamlit's multipage navigation. Requires existing `streamlit` and `pandas` dependencies.

## What is implemented

- Product input and evidence status intake (self-declared).
- Deterministic monthly customer, revenue, cost and cash flow projection.
- Contribution margin, simple break-even, NPV, within-horizon payback and cash runway checks.
- One-at-a-time sensitivity analysis.
- Transparent screening gates (REVISE, VALIDATE, PILOT REVIEW).
- Downloadable JSON evidence and CSV forecast; deterministic input SHA-256 fingerprint.

## Key limitations

This is **not** a trained product-success predictor, an investment recommendation, a live market intelligence engine, a regulatory opinion, or a complete accounting model. No customer or market evidence is independently verified. Cash flows omit working capital, financing, depreciation, capital replacements, receipt timing and terminal value. Tax is a simplified positive-surplus assumption. Churn generates fractional expected customer counts. Break-even excludes acquisition costs and taxes. For hardware products, unit sales and inventory require a separate model; do not treat active subscriptions as hardware sales.

## Next engineering gates

1. Distinct SaaS, hardware and service business-model contracts.
2. Cohort-level customer acquisition/retention and validated market data.
3. Realistic 3-statement projections, taxes, working capital, capex and funding schedules.
4. Structured evidence attachments, citations, approval workflow and persistent registry.
5. Independent financial reconciliation and domain-expert review.
