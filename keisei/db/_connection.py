"""SQLite connection helper used by every db submodule."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from random import SystemRandom
from typing import Literal

logger = logging.getLogger(__name__)
TELEMETRY_BUSY_TIMEOUT_MS = 100
_jitter = SystemRandom()  # Lock contention must not advance the learner's seeded RNG.


class WriterBusy(sqlite3.OperationalError):
    """SQLite declined a writer reservation. No transaction body has run."""


def _connect(db_path: str, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=busy_timeout_ms / 1000, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint = 1000")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _begin_write(conn: sqlite3.Connection, operation: str, *, attempts: int = 1) -> None:
    """Retry only a busy BEGIN, never statements or a possibly successful COMMIT.

    Each attempt also respects the connection's busy timeout. Log wall time
    including SQLite's internal waits, not just the backoff between attempts.
    """
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", 0) & 0xff != sqlite3.SQLITE_BUSY:
                raise
            logger.warning(
                "SQLite writer busy: operation=%s pid=%d wait=%.3fs attempt=%d/%d",
                operation, os.getpid(), time.monotonic() - started, attempt, attempts,
            )
            if attempt == attempts:
                raise WriterBusy(f"{operation}: {exc}") from exc
            time.sleep(_jitter.uniform(0.025, min(0.05 * 2 ** (attempt - 1), 0.5)))
        else:
            elapsed = time.monotonic() - started
            if attempt > 1 or elapsed >= 0.25:
                logger.info(
                    "SQLite writer acquired: operation=%s pid=%d wait=%.3fs attempts=%d",
                    operation, os.getpid(), elapsed, attempt,
                )
            return
    raise ValueError("attempts must be positive")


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
        _begin_write(conn, f"claim {table}")
    except WriterBusy:
        return False
    return True
