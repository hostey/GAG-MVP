
import sqlite3
from pathlib import Path
from datetime import datetime

project = Path(
    r"C:\Users\Enesi\PycharmProjects\PythonProject"
)

source = project / "data" / "gags_workspace.sqlite3"

backup_dir = project / "backups"
backup_dir.mkdir(exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

destination = backup_dir / (
    f"gags_workspace_before_rbac_{timestamp}.sqlite3"
)

if not source.is_file() or source.stat().st_size == 0:
    raise RuntimeError("Source database is missing or empty.")

with sqlite3.connect(
    source.as_uri() + "?mode=ro",
    uri=True
) as src:
    with sqlite3.connect(destination) as dst:
        src.backup(dst)

with sqlite3.connect(destination) as check:
    integrity = check.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    ventures = check.execute(
        "SELECT COUNT(*) FROM projects"
    ).fetchone()[0]

print("Backup:", destination)
print("Integrity:", integrity)
print("Ventures:", ventures)

if integrity != "ok":
    raise RuntimeError("Backup integrity check failed.")

print("DATABASE BACKUP SUCCESSFUL")
