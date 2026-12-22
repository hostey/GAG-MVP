# GAGS-VIC White Theme — Phases 1–4

This is a presentation-only update. It changes the application background, sidebar and page hero to white, with blue accents and light card borders. It does not change the financial or market intelligence engines.

## Installation
1. Back up the four existing VIC pages and `vic_ui_theme.py`.
2. Copy `vic_ui_theme.py` into your GAGS project root.
3. Copy the four `.py` files from `pages/` into your GAGS `pages/` directory.
4. Start Streamlit: `streamlit run Home.py`.

If your global Streamlit theme is dark, add the following to `.streamlit/config.toml` in the GAGS project root:

```toml
[theme]
base = "light"
primaryColor = "#245caa"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f7faff"
textColor = "#172a42"
```

Note: the optional config affects all Streamlit pages, not just GAGS-VIC. The CSS and Streamlit version may interact differently; visually verify in your installation.
