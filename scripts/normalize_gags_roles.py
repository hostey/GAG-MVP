"""Review and, with --apply, normalize legacy GAGS venture-role grants.

Default mode is read-only. The apply mode creates a timestamped byte-for-byte
backup before removing only the identified legacy grants.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sqlite3
import sys
import uuid

try:
    import tomllib
except ImportError as exc:  # pragma: no cover - depends on local Python version
    raise SystemExit("This script requires Python 3.11+ (tomllib is part of Python).") from exc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "gags_workspace.sqlite3"
DEFAULT_SECRETS = ROOT / ".streamlit" / "secrets.toml"
SUPERADMIN_EMAIL = "brostbag@gmail.com"
LEGACY_VENTURE_ADMIN_EMAIL = "baidoot@veritas.edu.ng"
INVALID_PLACEHOLDER_SUBJECT = "PASTE_YOUR_GOOGLE_SUB_HERE"


def fail(message: str) -> None:
    raise SystemExit(f"ERROR: {message}")


def one_identity(conn: sqlite3.Connection, email: str) -> sqlite3.Row:
    rows = conn.execute(
        "SELECT subject, display_name, email FROM gags_user_directory WHERE lower(email)=lower(?)",
        (email,),
    ).fetchall()
    if len(rows) != 1:
        fail(f"Expected exactly one directory identity for {email}; found {len(rows)}. No changes made.")
    return rows[0]


def load_admin_allowlist(path: Path) -> set[str]:
    if not path.is_file():
        fail(f"Secrets file not found: {path}")
    with path.open("rb") as handle:
        settings = tomllib.load(handle)
    values = settings.get("gags", {}).get("platform_admin_subjects", [])
    if not isinstance(values, list):
        fail("[gags].platform_admin_subjects must be a TOML list.")
    return {str(value).strip() for value in values}


def backup_path(db_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = db_path.with_name(f"{db_path.name}.pre_role_cleanup_{stamp}.bak")
    suffix = 1
    while candidate.exists():
        candidate = db_path.with_name(f"{db_path.name}.pre_role_cleanup_{stamp}_{suffix}.bak")
        suffix += 1
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="GAGS workspace SQLite database")
    parser.add_argument("--secrets", type=Path, default=DEFAULT_SECRETS, help="Streamlit secrets.toml")
    parser.add_argument("--apply", action="store_true", help="Apply the reviewed cleanup; default is read-only preview")
    args = parser.parse_args()
    db_path = args.db.expanduser().resolve()
    secrets_path = args.secrets.expanduser().resolve()
    if not db_path.is_file():
        fail(f"Database not found: {db_path}")

    allowlist = load_admin_allowlist(secrets_path)
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vic_evidence_access'").fetchone()
        if not table:
            fail("vic_evidence_access table is missing.")
        superadmin = one_identity(conn, SUPERADMIN_EMAIL)
        if superadmin["subject"] not in allowlist:
            fail(f"{SUPERADMIN_EMAIL} is not in [gags].platform_admin_subjects. No changes made.")
        legacy_admin = one_identity(conn, LEGACY_VENTURE_ADMIN_EMAIL)
        has_audit = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gags_role_audit'").fetchone()
        if not has_audit:
            fail("gags_role_audit table is missing. No changes made.")
        rows = conn.execute(
            """SELECT a.project_id,p.name AS venture,a.subject,a.display_name,a.role,a.granted_at
               FROM vic_evidence_access a JOIN projects p ON p.id=a.project_id
               WHERE (a.subject=? AND a.role='admin') OR a.subject=?
               ORDER BY p.name,a.subject""",
            (legacy_admin["subject"], INVALID_PLACEHOLDER_SUBJECT),
        ).fetchall()
    finally:
        conn.close()

    print(f"Database: {db_path}")
    print(f"Platform Admin verified from secrets: {SUPERADMIN_EMAIL}")
    print(f"Legacy Venture Admin grants to clear: {LEGACY_VENTURE_ADMIN_EMAIL}")
    if not rows:
        print("No matching legacy grants found; nothing to do.")
        return
    print("Rows selected for removal (all other rows are preserved):")
    for row in rows:
        subject_label = LEGACY_VENTURE_ADMIN_EMAIL if row["subject"] == legacy_admin["subject"] else "invalid placeholder subject"
        print(f"  {row['venture']} | {subject_label} | {row['role']} | {row['granted_at']}")
    if not args.apply:
        print("Preview only: no changes made. Review this list, then rerun with --apply to create a backup and apply it.")
        return

    backup = backup_path(db_path)
    shutil.copy2(db_path, backup)
    actor_name = str(superadmin["display_name"] or "GAGS Platform Admin")
    now = datetime.now(timezone.utc).isoformat()
    writable = sqlite3.connect(db_path)
    writable.row_factory = sqlite3.Row
    try:
        writable.execute("PRAGMA foreign_keys=ON")
        with writable:
            for row in rows:
                target_name = str(row["display_name"] or row["subject"])
                detail = (
                    "Role normalization directed by platform administrator. "
                    "Any future venture role must be explicitly granted in the GAGS role assignment panel."
                )
                action = "legacy_placeholder_role_removed" if row["subject"] == INVALID_PLACEHOLDER_SUBJECT else "venture_admin_revoked"
                writable.execute(
                    """INSERT INTO gags_role_audit
                       (audit_id,project_id,actor_sub,actor_name,target_sub,target_name,action,old_role,new_role,detail,occurred_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (str(uuid.uuid4()), row["project_id"], superadmin["subject"], actor_name,
                     row["subject"], target_name, action, row["role"], None, detail, now),
                )
                writable.execute(
                    "DELETE FROM vic_evidence_access WHERE project_id=? AND subject=? AND role=?",
                    (row["project_id"], row["subject"], row["role"]),
                )
    except Exception:
        writable.close()
        # Keep the backup for recovery; do not silently restore over a file that may be in use.
        fail(f"Cleanup failed. A pre-change backup is available at {backup}")
    writable.close()
    print(f"Cleanup applied. Backup: {backup}")
    print("Submitter records and unrelated venture roles were preserved.")


if __name__ == "__main__":
    main()
