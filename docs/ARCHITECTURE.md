# Architecture and migration notes

## Runtime
`Home.py` → Streamlit `pages/` → existing `components/` / `utils/` and VIC root compatibility modules → `gags_vic/engines/`.

## VIC pipeline
Financial model (1) → market evidence (2) → assumption reconciliation (3) → competitive analysis (4) → integrated assessment (5). Reports are supplied as JSON inputs; not every stage automatically invokes the others.

## Known limitations
- Legacy domain code has not been normalized into packages; preserve original imports until regression tests cover it.
- `app.py` is preserved as provided; prefer `streamlit run Home.py` for launching.
- Two legacy Economic Justice pages may overlap. Neither was deleted.
- Streamlit page rendering and platform-specific SQLite tests require local verification.
- No external competitor-source authentication is claimed.
- Do not treat the integrated screening gate as proof of profitability.

## Future cleanup
1. Add end-to-end Streamlit smoke tests and dependency pinning.
2. Resolve duplicate domain pages only after comparison.
3. Move legacy components into namespaced packages with import migration.
4. Add persistent evidence store and formal schema/version migrations.
