"""Saves and restores copies of the database.

    python -m broker.backup save             while the service runs
    python -m broker.backup restore <file>   only while the service is stopped

A running service keeps its state in memory and would overwrite a restored file.
"""

import argparse
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from broker.service import Settings
from broker.store import SCHEMA_VERSION

KEEP = 7


def timestamp() -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"


def check(path: Path) -> None:
    """Raise an error unless the file is a complete database of this version."""
    if not path.is_file():
        raise SystemExit(f"no such file: {path}")
    try:
        with closing(sqlite3.connect(path)) as db:
            result = db.execute("PRAGMA integrity_check").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError as error:
        raise SystemExit(f"{path} is not a usable database: {error}")
    if result != "ok" or version != SCHEMA_VERSION:
        raise SystemExit(f"{path} is not usable: {result}, schema version {version}")


def save(db_path: Path) -> Path:
    check(db_path)
    folder = db_path.parent / "backups"
    folder.mkdir(exist_ok=True)
    target = folder / f"broker-{timestamp()}.db"
    # SQLite's own backup is safe while the service writes. Copying the file is not.
    with closing(sqlite3.connect(db_path)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
    check(target)
    for old in sorted(folder.glob("broker-*.db"))[:-KEEP]:
        old.unlink()
    return target


def restore(backup: Path, db_path: Path) -> Path:
    """Returns the copy of the replaced database, to undo the restore if needed."""
    check(backup)
    replaced = db_path.with_name(f"before-restore-{timestamp()}.db")
    if db_path.exists():
        shutil.copy2(db_path, replaced)
    temporary = db_path.with_suffix(".restoring")
    shutil.copy2(backup, temporary)
    # A journal belongs to the old file and would damage the restored one.
    Path(f"{db_path}-journal").unlink(missing_ok=True)
    os.replace(temporary, db_path)  # one step: never a half-written database
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser(description="Save or restore the database.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("save")
    commands.add_parser("restore").add_argument("file", type=Path)
    args = parser.parse_args()
    db_path = Path(Settings.from_env().db_path)
    if args.command == "save":
        print(save(db_path))
    else:
        replaced = restore(args.file, db_path)
        print(f"restored {args.file}, the replaced database is {replaced}")


if __name__ == "__main__":
    main()
