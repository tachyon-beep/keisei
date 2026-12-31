"""SQLite connection helper used by every db submodule."""

from __future__ import annotations

import sqlite3
from typing import Literal


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA wal_autocheckpoint = 1000")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _begin_claim(
    conn: sqlite3.Connection,
    table: Literal["showcase_queue", "tournament_pairing_queue", "tournament_gauntlet_queue"],
) -> bool:
    """Reserve the writer only when a polling queue has work.

    The indexed read is a hint, not a claim. Callers reselect pending work
    under the reservation. If a writer outlasts the busy timeout, leave the
    work pending for the next poll rather than terminating the sidecar.
    """
    if conn.execute(f"SELECT 1 FROM {table} WHERE status = 'pending' LIMIT 1").fetchone() is None:
        return False
    try:
        conn.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
            raise
        return False
    return True
