# GAGS-VIC Sprint 3 — Project-connected modular workflow

## Scope
A small add-on for the **GAGS 3.0 Unified Workspace Sprints 1–2** baseline. It does not replace the whole application. The VIC pages continue to use the white UI theme.

## Installation
Extract into your existing GAGS project root, preserving folder paths. Back up the five existing VIC pages before replacing them. Do not delete `gags_platform/workspace.py` or existing VIC engines.

## Contents
- `gags_vic/workflow/report_service.py`: report validation, persistence, workflow status and integrated screening from saved reports
- `gags_vic/workflow/project_context.py`: shared Streamlit project picker and save controls
- `gags_vic/workflow/workflow_status.py`: status compatibility export
- `pages/03_Venture_Intelligence.py`: save a financial report to selected venture
- `pages/04_VIC_Market_Evidence.py`: use saved financial report and save market evidence
- `pages/05_VIC_Assumption_Validation.py`: load saved financial and market reports and save reconciliation
- `pages/06_VIC_Competitive_Intelligence.py`: save competition assessment
- `pages/07_VIC_Integrated_Intelligence.py`: integrate all four saved reports directly and persist result
- `tests/vic/test_workflow.py`: service integration tests

## Use
1. Run `python -m streamlit run Home.py` and create a **venture** in `GAGS Workspace`.
2. In each VIC page select the same venture in the sidebar.
3. Generate a report and click **Save assessment to selected venture**.
4. Complete financial → market → assumption → competition (competition may be prepared earlier).
5. Open Integrated Intelligence and click **Run assessment from saved venture reports**.
6. Open GAGS Workspace to review stored versions and export the integrated JSON.

## Tests
From project root:
```
python -m unittest -v tests.vic.test_workflow
```
If you have the full consolidated baseline, run its existing tests as well.

## Known constraints
- This is project-scoped storage and *structural* integrity validation, not independent market evidence verification.
- The UI still supports manual JSON upload for legacy workflows.
- The sidebar selector shares a Streamlit session key with the workspace; selecting another venture changes the active context, not the stored records.
- Existing reports remain immutable versions; changing a financial input requires regenerating downstream linked market/reconciliation reports.
- No user authentication or multi-tenant authorization; do not deploy publicly with sensitive venture data.
- No automatic test of the actual browser rendering on Windows is included.
