"""Single, explicit public page registry for every GAGS entry point.

Keeping the old pages on disk is intentional: they are not registered as
public navigation destinations, and their specialist equivalents remain
accessible inside the Scientific Intelligence Studio.
"""
from pathlib import Path

# Tuple order is the public navigation order. Paths are relative to the
# project root, not to this module; titles do not depend on file names.
SECTIONS = {
    "": (
        ("gags_platform/home_view.py", "Home", True),
    ),
    "GAGS assurance pathway": (
        ("pages/00_GAGS_Workspace.py", "01 · Submit & Register", False),
        ("pages/03_Innovation_Gateway.py", "02 · Scope & Versions", False),
        ("pages/04_GAGS_Scientific_Intelligence_Studio.py", "03 · Scientific & AI Assurance", False),
        ("pages/06_GAGS_Review_Reports.py", "04 · Independent Review & Reports", False),
    ),
    "GAGS Centre operations": (
        ("pages/07_GAGS_Admin_Onboarding.py", "05 · Admin & Reviewer Onboarding", False),
    ),
    "Separate venture intelligence · Hi2e": (
        ("pages/02_Venture_Intelligence_Hub.py", "Venture Intelligence · Hi2e", False),
    ),
    "GAGS research laboratories": (
        ("pages/02_Healthcare_Equity.py", "Healthcare Equity", False),
        ("pages/3_Sustainable_Agrotech.py", "Sustainable Agrotech", False),
        ("pages/Education_equity.py", "Education Equity", False),
        ("pages/Financial_Inclusion.py", "Financial Inclusion", False),
        ("pages/11_Economic_Justice.py", "Economic Justice", False),
        ("pages/2_National_Security.py", "National Security", False),
        ("pages/judicial_system.py", "Judicial Systems", False),
        ("pages/Disinformation_Misinformation.py", "Disinformation & Misinformation", False),
        ("pages/Peace_Conflict.py", "Peace & Conflict", False),
    ),
    "Research utilities": (
        ("pages/05_Scenario_Library.py", "Scenario Library", False),
        ("pages/Comparison_Mode.py", "Comparison Mode", False),
        ("pages/Real_Time_Monitor.py", "Real-Time Monitor", False),
    ),
}

ROOT = Path(__file__).resolve().parents[1]


def missing_pages(root=ROOT):
    """Return absent registered sources, without opening databases."""
    return [
        path
        for items in SECTIONS.values()
        for path, _, _ in items
        if not (root / path).is_file()
    ]


def run_navigation():
    """Authenticate once at entry and expose only the pages allowed by role."""
    import streamlit as st
    from packaging.version import Version

    if Version(st.__version__) < Version("1.49.0"):
        st.error(
            'This navigation requires Streamlit 1.49 or newer. '
            'In the project interpreter run: '
            'python -m pip install "streamlit>=1.49,<2"'
        )
        st.stop()
        return

    st.set_page_config(
        page_title="GAGS · Global AI Governance Framework",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    from gags_platform.flow_ui import inject_workflow_style
    from gags_platform.identity import identity_email, identity_email_verified, identity_issuer, identity_key
    inject_workflow_style(sidebar_brand=True)

    user = getattr(st, "user", None)
    if not (user is not None and getattr(user, "is_logged_in", False)):
        st.markdown("## Sign in to GAGS")
        st.write("Choose an available sign-in method. GAGS opens the workspace that matches your role.")
        st.caption("Your sign-in identity is used to protect submissions and assign role-based access. Sign-in details are available only to authorised administrators for onboarding.")
        login = getattr(st, "login", None)
        try:
            auth_settings = st.secrets.get("auth", {})
            named_providers = [
                name for name, value in auth_settings.items()
                if hasattr(value, "get") and value.get("client_id")
                and value.get("client_secret") and value.get("server_metadata_url")
            ]
            default_provider_configured = all(
                auth_settings.get(key) for key in ("client_id", "client_secret", "server_metadata_url")
            )
        except Exception:
            named_providers, default_provider_configured = [], False

        options = []
        if named_providers:
            ordered = sorted(named_providers, key=lambda name: (name not in ("google", "email"), name))
            options = [(name, "Sign in with Google" if name == "google" else
                        "Sign in with email code" if name == "email" else
                        "Sign in with " + name.replace("_", " ").title()) for name in ordered]
        elif default_provider_configured:
            metadata = str(auth_settings.get("server_metadata_url", ""))
            label = "Sign in with Google" if "accounts.google.com" in metadata else "Sign in with your account"
            options = [(None, label)]

        if not callable(login):
            st.error("This Streamlit installation does not support OIDC sign-in. Use the configured Streamlit 1.49+ environment.")
        elif not options:
            st.error("No complete OIDC provider is configured. Add a provider to .streamlit/secrets.toml, then restart GAGS.")
        else:
            columns = st.columns(min(3, len(options)))
            for index, (provider, label) in enumerate(options):
                if columns[index % len(columns)].button(label, type="primary" if index == 0 else "secondary", key="gags_login_" + str(provider or "default")):
                    try:
                        login(provider) if provider else login()
                    except Exception as exc:
                        st.error("Sign-in could not start. Check the selected OIDC provider settings and restart Streamlit.")
                        st.caption(type(exc).__name__)
        st.stop()
        return

    actor_name = str(getattr(user, "name", "") or "GAGS user").strip()
    email = identity_email(user)
    email_verified = identity_email_verified(user)
    if email and not email_verified:
        st.error("Your identity provider returned an email address that it has not marked as verified. GAGS requires verified email claims for account onboarding.")
        st.stop()
        return
    try:
        actor_sub = identity_key(user)
        issuer = identity_issuer(user)
    except ValueError as exc:
        st.error("The identity provider did not return the OIDC issuer and subject GAGS needs to determine your role.")
        st.caption(str(exc))
        st.stop()
        return

    previous_subject = st.session_state.get("gags_bound_subject")
    if previous_subject and previous_subject != actor_sub:
        # Never carry another person's selected case or an armed intake form
        # into a different OIDC identity in a shared browser.
        for key in list(st.session_state):
            if key.startswith(("gags_", "gateway_", "studio_", "binary_", "submitter_")):
                st.session_state.pop(key, None)
    st.session_state["gags_bound_subject"] = actor_sub

    try:
        configured_admins = st.secrets.get("gags", {}).get("platform_admin_subjects", [])
        platform_admin = actor_sub in {str(subject).strip() for subject in configured_admins}
    except Exception:
        platform_admin = False

    assigned_roles = set()
    has_case_assignments = False
    workspace_db = None
    try:
        from gags_vic.workflow.venture_sync import database_path
        from gags_platform.workspace import connect
        workspace_db = database_path()
        if workspace_db.is_file():
            with connect(workspace_db) as connection:
                has_access = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vic_evidence_access'"
                ).fetchone()
                if has_access:
                    assigned_roles = {row["role"] for row in connection.execute(
                        "SELECT role FROM vic_evidence_access WHERE subject=?", (actor_sub,)
                    )}
                has_assignments_table = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gags_expert_assignments'"
                ).fetchone()
                has_experts_table = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gags_expert_applications'"
                ).fetchone()
                if has_assignments_table and has_experts_table:
                    has_case_assignments = bool(connection.execute(
                        "SELECT 1 FROM gags_expert_assignments a JOIN gags_expert_applications x ON x.subject=a.subject "
                        "WHERE a.subject=? AND a.status='active' AND x.status='approved' LIMIT 1",
                        (actor_sub,),
                    ).fetchone())
    except Exception:
        # A new contributor with no existing venture roles still gets the
        # restricted submission portal. Internal routes remain hidden.
        assigned_roles = set()

    try:
        from gags_vic.workflow.evidence_access import record_identity
        if workspace_db is None:
            from gags_vic.workflow.venture_sync import database_path
            workspace_db = database_path()
        record_identity(workspace_db, actor_sub, actor_name, email, issuer, email_verified)
    except Exception:
        st.warning("GAGS could not update the staff onboarding directory. Your sign-in is active, but administrators may need to provision Centre roles manually.")

    if platform_admin:
        allowed_sections = dict(SECTIONS)
        allowed_sections["GAGS Centre operations"] = SECTIONS["GAGS Centre operations"] + (
            ("pages/08_GAGS_Expert_Onboarding.py", "Expert onboarding guide & applications", False),
        )
        st.success(f"Administrator access confirmed. Welcome, {actor_name}. The full GAGS workspace is available.")
    elif assigned_roles.intersection({"reviewer", "admin"}):
        # The shared Home page is available across roles so its public
        # intelligence rail is not hidden from submitters or reviewers.
        allowed_sections = {
            "": SECTIONS[""],
            "GAGS assurance pathway": SECTIONS["GAGS assurance pathway"],
        }
        allowed_sections["GAGS Centre operations"] = (("pages/08_GAGS_Expert_Onboarding.py", "Expert onboarding guide", False),)
        if "admin" in assigned_roles:
            allowed_sections["GAGS Centre operations"] = SECTIONS["GAGS Centre operations"] + (
                ("pages/08_GAGS_Expert_Onboarding.py", "Expert onboarding guide", False),
            )
            st.success(f"Venture administrator access confirmed for {actor_name}. Centre workflow and assigned venture administration are available.")
        else:
            st.info(f"Centre reviewer access confirmed for {actor_name}. GAGS workflow pages are available; venture data remains role-scoped.")
    elif has_case_assignments:
        allowed_sections = {
            "": SECTIONS[""],
            # A case specialist may submit and track their own work as a
            # contributor. The Step 04 route remains restricted to active
            # case assignments; submitting does not grant review access.
            "My GAGS portal": (
                ("pages/00_GAGS_Workspace.py", "Submit and track my innovations", False),
            ),
            # Keep case-specific reviewers inside the same visible pathway
            # hierarchy as Venture Reviewers, while exposing only the one
            # page their assignment authorizes.
            "GAGS assurance pathway": (
                ("pages/06_GAGS_Review_Reports.py", "04 · Independent Review & Reports", True),
            ),
            "GAGS Centre operations": (("pages/08_GAGS_Expert_Onboarding.py", "Expert onboarding guide", False),),
        }
        st.info(f"Expert case assignment found for {actor_name}. You can submit and track your own innovations, and review only the cases assigned to you.")
    else:
        allowed_sections = {
            "": SECTIONS[""],
            "My GAGS portal": (("pages/00_GAGS_Workspace.py", "Submit and track my innovations", True),),
            "Expert onboarding": (("pages/08_GAGS_Expert_Onboarding.py", "Guide & apply to be a GAGS expert", False),),
        }
        st.success(f"Welcome, {actor_name}. Your GAGS workspace is limited to submitting and tracking your own innovations.")

    st.sidebar.caption("Your sign-in identity protects your cases and supports role-based access. Only administrators can view the staff onboarding directory.")

    st.sidebar.button("Sign out", key="gags_global_logout", on_click=st.logout)

    needed = [path for items in allowed_sections.values() for path, _, _ in items]
    # Home uses this allow-list to avoid showing links to routes hidden by
    # role-based navigation while remaining available to every signed-in user.
    st.session_state["gags_allowed_page_paths"] = tuple(needed)
    missing = [path for path in needed if not (ROOT / path).is_file()]
    if missing:
        st.error("The GAGS installation is missing registered pages:")
        st.code("\n".join(missing))
        st.stop()
        return

    # Streamlit receives only role-appropriate routes. Merely knowing an
    # internal page path does not add it to a submitter's navigation surface.
    pages = {}
    has_default = False
    for section, items in allowed_sections.items():
        pages[section] = []
        for path, title, default in items:
            use_default = bool(default and not has_default)
            pages[section].append(st.Page(path, title=title, default=use_default))
            has_default = has_default or use_default
    if pages and not has_default:
        first_section = next(iter(pages))
        path, title, _ = next(iter(allowed_sections.values()))[0]
        pages[first_section][0] = st.Page(path, title=title, default=True)
    st.navigation(pages, position="sidebar").run()
