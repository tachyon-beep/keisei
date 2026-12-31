"""Process-wide league writer sessions and a durable, synchronous JSON inbox.

Clients hold a shared liveness lock, not a database transaction. The elected
subprocess inherits a separate exclusive lock and can outlive its launcher.
Only that process consumes jobs; it must never run inside a client session.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from keisei.db._connection import WriterBusy, _begin_write, _connect

logger = logging.getLogger(__name__)

# In the LEAGUE database. A new league at the same path must not inherit work
# from its predecessor. An inbox recreated for this league gets fresh job UUIDs.
DDL = """
CREATE TABLE IF NOT EXISTS league_writer_receipt (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    league_id  TEXT NOT NULL,
    request_id TEXT,
    reply      TEXT
);
INSERT OR IGNORE INTO league_writer_receipt (id, league_id)
VALUES (1, lower(hex(randomblob(16))));
"""

# In the INBOX only. SQLite serializes inserts, so rowid gives commit order.
# The index orders pending jobs by rowid and bounds the cost of reply expiry.
_INBOX_DDL = """
CREATE TABLE IF NOT EXISTS jobs (
    request_id  TEXT PRIMARY KEY NOT NULL,
    league_id   TEXT NOT NULL,
    operation   TEXT NOT NULL,
    payload     TEXT,
    reply       TEXT,
    finished_at INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_finished ON jobs(finished_at);
"""

_ACK_TIMEOUT = 120.0
_LOCK_TIMEOUT = 30.0
_REMOTE_ERRORS: dict[str, type[Exception]] = {
    exc.__name__: exc for exc in (
        WriterBusy, sqlite3.IntegrityError, sqlite3.OperationalError, sqlite3.DatabaseError,
        ValueError, KeyError, RuntimeError, TypeError,
    )
}


class AcknowledgementError(RuntimeError):
    """The durable command may have committed. Do not submit it again."""


@dataclass
class _Session:
    league_id: str
    users: int = 0


_sessions: dict[str, _Session] = {}
_sessions_lock = threading.Lock()


def inbox_path(db_path: str) -> Path:
    return Path(os.path.realpath(db_path) + ".writer.db")


def writer_active(db_path: str) -> bool:
    """Include all threads of the trainer/worker, but not the writer itself."""
    return bool(_sessions) and os.path.realpath(db_path) in _sessions


@contextmanager
def _durable_connection(path: str | Path) -> Iterator[sqlite3.Connection]:
    with closing(_connect(str(path))) as conn:
        conn.execute("PRAGMA synchronous=FULL")
        yield conn


def _try_lock(fd: int, mode: int) -> bool:
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextmanager
def _hold_lock(path: str, mode: int) -> Iterator[None]:
    with open(path, "ab") as lock:
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while not _try_lock(lock.fileno(), mode):
            if time.monotonic() >= deadline:
                raise WriterBusy(f"Timed out acquiring {path}")
            time.sleep(0.025)
        yield


@contextmanager
def publication_lock(db_path: str) -> Iterator[None]:
    """Serialize a file-bound local publication with the writer's transaction.

    Acquire before BEGIN; never submit a command while holding this lock.
    """
    with _hold_lock(os.path.realpath(db_path) + ".publish.lock", fcntl.LOCK_EX):
        yield


def _spawn(db_path: str, lock_fd: int) -> subprocess.Popen[bytes]:
    # Never inherit a trainer's CUDA state, pipes, or shared client lock.
    with open(db_path + ".writer.log", "ab") as errors:
        return subprocess.Popen(
            [sys.executable, "-m", "keisei.db._writer_process", db_path, str(lock_fd)],
            pass_fds=(lock_fd,), start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )


def _reap(process: subprocess.Popen[bytes]) -> None:
    status = process.wait()
    if status:
        logger.error("League writer pid=%d exited with status %d; unacknowledged jobs remain queued", process.pid, status)


def _ensure_writer(db_path: str) -> bool:
    with open(db_path + ".writer.lock", "ab") as election:
        if not _try_lock(election.fileno(), fcntl.LOCK_EX):
            return False
        process = _spawn(db_path, election.fileno())
        # Close our copy, NOT LOCK_UN: the child owns the same open file description.
    threading.Thread(target=_reap, args=(process,), daemon=True, name="league-writer-reaper").start()
    return True


def _await_reply(db_path: str, inbox: sqlite3.Connection, request_id: str) -> str:
    deadline = time.monotonic() + _ACK_TIMEOUT
    next_probe = time.monotonic() + 0.25
    delay = 0.005
    restarts = 0
    while True:
        row = inbox.execute("SELECT reply FROM jobs WHERE request_id = ?", (request_id,)).fetchone()
        if row is None:
            raise AcknowledgementError(f"Missing league writer reply for {request_id}")
        if row[0] is not None:
            return str(row[0])
        now = time.monotonic()
        if now >= deadline:
            raise AcknowledgementError(f"Timed out waiting for league writer job {request_id}; it may still commit")
        if now >= next_probe:
            if _ensure_writer(db_path):
                restarts += 1
                if restarts > 3:
                    raise AcknowledgementError(f"League writer repeatedly exited while processing {request_id}")
            next_probe = now + 0.5
        time.sleep(delay)
        delay = min(delay * 2, 0.05)


@contextmanager
def writer_session(db_path: str) -> Iterator[None]:
    """Join the writer for an initialized league, draining pre-crash work first."""
    path = os.path.realpath(db_path)
    with _hold_lock(path + ".writer.clients", fcntl.LOCK_SH):
        # Serialize the initial WAL mode change across simultaneous CLI starts.
        with publication_lock(path):
            with closing(_connect(path)) as league:
                league_id = league.execute("SELECT league_id FROM league_writer_receipt WHERE id = 1").fetchone()[0]
            with _durable_connection(inbox_path(path)) as inbox:
                inbox.executescript(_INBOX_DDL)
                tail = inbox.execute(
                    "SELECT request_id FROM jobs WHERE finished_at IS NULL ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
        _ensure_writer(path)
        if tail is not None:
            # Acknowledging the tail proves the entire prior FIFO has drained.
            with _durable_connection(inbox_path(path)) as inbox:
                _await_reply(path, inbox, tail[0])
        with _sessions_lock:
            session = _sessions.setdefault(path, _Session(league_id))
            if session.league_id != league_id:
                raise RuntimeError("League replaced during an active writer session")
            session.users += 1
        try:
            yield
        finally:
            with _sessions_lock:
                session.users -= 1
                if not session.users:
                    del _sessions[path]


def submit(db_path: str, operation: str, payload: dict[str, Any]) -> Any:
    """Enqueue once and await a committed reply. Never fall back to direct writes."""
    path = os.path.realpath(db_path)
    session = _sessions.get(path)
    if session is None:
        raise RuntimeError("submit requires an active writer_session for this league")
    request_id = uuid4().hex
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    _ensure_writer(path)
    with _durable_connection(inbox_path(path)) as inbox:
        _begin_write(inbox, "enqueue " + operation, attempts=3)
        inbox.execute(
            "INSERT INTO jobs(request_id, league_id, operation, payload) VALUES (?, ?, ?, ?)",
            (request_id, session.league_id, operation, encoded),
        )
        try:
            inbox.commit()
            reply = _await_reply(path, inbox, request_id)
        except (sqlite3.Error, OSError, subprocess.SubprocessError) as exc:
            raise AcknowledgementError(f"Unknown outcome for {operation} job {request_id}: {exc}") from exc
    message = json.loads(reply)
    if "error" in message:
        error = _REMOTE_ERRORS.get(message["error"], RuntimeError)
        raise error(message["message"])
    return message["result"]
