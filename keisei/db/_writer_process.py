"""Dedicated league writer. Launched with an inherited exclusive election lock."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import sqlite3
import sys
import time

from keisei.db._connection import WriterBusy, _begin_write
from keisei.db.writer import _durable_connection, _try_lock, inbox_path, publication_lock
from keisei.training.league_commands import apply_job

# Keep responses past the client deadline, then prune on the next ack. Payloads
# are released immediately; neither polling nor consuming a reply needs a write.
_REPLY_TTL = 300


def _failure(exc: Exception) -> str:
    return json.dumps({"error": type(exc).__name__, "message": str(exc)})


def _apply(path: str, league: sqlite3.Connection, job: sqlite3.Row) -> str | None:
    # Only this process can advance the receipt. Check before taking locks or
    # loading handlers: an already committed request must always return its reply.
    receipt = league.execute("SELECT league_id, request_id, reply FROM league_writer_receipt WHERE id = 1").fetchone()
    if receipt["league_id"] != job["league_id"]:
        return _failure(RuntimeError("Discarded a job for a replaced league database"))
    if receipt["request_id"] == job["request_id"]:
        return str(receipt["reply"])

    operation = job["operation"]
    payload = json.loads(job["payload"])
    if operation.startswith("result."):
        # Load rating dependencies, potentially including torch, before BEGIN.
        importlib.import_module("keisei.training.league_results")
    try:
        with publication_lock(path):
            _begin_write(league, operation, attempts=3)
            try:
                result = apply_job(path, league, operation, payload)
                reply = json.dumps({"result": result}, separators=(",", ":"), allow_nan=False)
                league.execute(
                    "UPDATE league_writer_receipt SET request_id = ?, reply = ? WHERE id = 1",
                    (job["request_id"], reply),
                )
            except Exception as exc:
                # A rejected command must roll back as a unit, not poison the FIFO.
                league.rollback()
                return _failure(exc)
            # An ambiguous COMMIT must terminate the writer, not generate a false
            # failure ack. Its successor resolves the outcome from the receipt.
            league.commit()
            return reply
    except WriterBusy:
        # No transaction body ran. Keep ownership of this FIFO head even if
        # the submitter exits before an external SQLite lock is released.
        return None


def _serve(path: str, lock_fd: int) -> None:
    original = os.stat(path)
    # On idle exit release the election lock *before* admitting new clients.
    with (
        open(path + ".writer.clients", "ab") as clients,
        os.fdopen(lock_fd, "ab"),
        _durable_connection(inbox_path(path)) as inbox,
        _durable_connection(path) as league,
    ):
        delay = 0.005
        while True:
            job = inbox.execute("SELECT * FROM jobs WHERE finished_at IS NULL ORDER BY rowid LIMIT 1").fetchone()
            if job is None:
                if _try_lock(clients.fileno(), fcntl.LOCK_EX):
                    # A final producer could have committed and died since SELECT.
                    if inbox.execute("SELECT 1 FROM jobs WHERE finished_at IS NULL LIMIT 1").fetchone() is None:
                        with inbox:
                            inbox.execute("DELETE FROM jobs")
                        return
                    fcntl.flock(clients, fcntl.LOCK_UN)
                    continue
                time.sleep(delay)
                delay = min(delay * 2, 0.05)
                continue
            delay = 0.005
            if not os.path.samestat(original, os.stat(path)):
                # Do not continue acknowledging writes to an unlinked file.
                return
            reply = _apply(path, league, job)
            if reply is None:
                continue
            # No further job can replace the singleton receipt until this ack
            # is durable. Any failure here leaves the same job at the FIFO head.
            with inbox:
                _begin_write(inbox, "acknowledge " + job["operation"], attempts=3)
                inbox.execute(
                    "UPDATE jobs SET payload = NULL, reply = ?, finished_at = unixepoch() WHERE request_id = ?",
                    (reply, job["request_id"]),
                )
                inbox.execute("DELETE FROM jobs WHERE finished_at < unixepoch() - ?", (_REPLY_TTL,))


if __name__ == "__main__":
    _serve(sys.argv[1], int(sys.argv[2]))
