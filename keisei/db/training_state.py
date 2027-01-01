"""Training-state singleton table — current run config, progress, heartbeat."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from keisei.db._connection import TELEMETRY_BUSY_TIMEOUT_MS, _begin_write, _connect
from keisei.db.metrics import insert_metrics
from keisei.db.telemetry import connect_telemetry
from keisei.db.writer import submit, writer_active

DDL = """
CREATE TABLE IF NOT EXISTS training_state (
    id               INTEGER PRIMARY KEY CHECK (id = 1),
    config_json      TEXT NOT NULL,
    display_name     TEXT NOT NULL,
    model_arch       TEXT NOT NULL,
    algorithm_name   TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    current_epoch    INTEGER NOT NULL DEFAULT 0,
    current_step     INTEGER NOT NULL DEFAULT 0,
    checkpoint_path  TEXT,
    total_epochs     INTEGER,
    status           TEXT NOT NULL DEFAULT 'running',
    phase            TEXT NOT NULL DEFAULT 'init',
    heartbeat_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    learner_entry_id INTEGER
);
"""


def sample_time() -> str:
    """Timestamp a sample at collection, not when an async writer finally runs."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _write(db_path: str, operation: str, payload: dict[str, Any]) -> None:
    if writer_active(db_path):
        submit(db_path, operation, payload)
        return
    optional = operation == "trainer.total"
    timeout = TELEMETRY_BUSY_TIMEOUT_MS if optional else 5000
    with closing(_connect(db_path, busy_timeout_ms=timeout)) as conn, conn:
        _begin_write(conn, operation, attempts=1 if optional else 3)
        apply_training_job(conn, operation, payload)


def apply_training_job(conn: sqlite3.Connection, operation: str, payload: dict[str, Any]) -> None:
    """Run inside the caller's transaction; metrics and their cursor are inseparable."""
    if operation == "trainer.state":
        conn.execute(
            """INSERT OR REPLACE INTO training_state
               (id, config_json, display_name, model_arch, algorithm_name,
                started_at, current_epoch, current_step, checkpoint_path,
                total_epochs, status, phase, learner_entry_id, heartbeat_at)
               VALUES (1, :config_json, :display_name, :model_arch, :algorithm_name,
                :started_at, :current_epoch, :current_step, :checkpoint_path,
                :total_epochs, :status, :phase, :learner_entry_id, :heartbeat_at)""",
            {
                "current_epoch": 0, "current_step": 0, "checkpoint_path": None,
                "total_epochs": None, "status": "running", "phase": "init",
                "learner_entry_id": None, **payload, "heartbeat_at": sample_time(),
            },
        )
    elif operation == "trainer.total":
        conn.execute("UPDATE training_state SET total_epochs = ? WHERE id = 1", (payload["total_epochs"],))
    elif operation in ("trainer.summary", "trainer.progress"):
        if operation == "trainer.summary":
            # A crash can leave published summaries ahead of the checkpoint.
            # Replace a replayed epoch atomically, with a fresh dashboard cursor.
            conn.execute("DELETE FROM metrics WHERE epoch = ?", (payload["metrics"]["epoch"],))
            insert_metrics(conn, payload["metrics"])
        _record_progress(
            conn, payload["epoch"], payload["step"], payload["checkpoint_path"],
            payload["phase"], payload.get("learner_entry_id"),
        )
    else:
        raise ValueError(f"Unknown training operation: {operation!r}")


def write_training_state(db_path: str, state: dict[str, Any]) -> None:
    _write(db_path, "trainer.state", state)


def read_training_state(db_path: str, *, live: bool = True) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM training_state WHERE id = 1").fetchone()
    if row is None:
        return None
    state = dict(row)
    if not live:
        return state
    # A restore can move backwards, even to the exact same epoch and step.
    # Only accept a cursor sampled against this particular durable publication.
    with closing(connect_telemetry(db_path)) as telemetry:
        sample = telemetry.execute(
            "SELECT heartbeat_at, current_epoch, current_step, phase FROM training_heartbeat "
            "WHERE id = 1 AND durable_at = ?",
            (state["heartbeat_at"],),
        ).fetchone()
    if sample is not None:
        state.update(sample)
    return state


def set_total_epochs(db_path: str, total_epochs: int) -> None:
    """Record the total planned epochs for the run so the dashboard can
    display progress.  Caller is responsible for choosing what to do with
    transient errors (the training_state row is created elsewhere in run
    setup; this helper assumes it already exists)."""
    _write(db_path, "trainer.total", {"total_epochs": total_epochs})


def update_heartbeat(
    db_path: str, *, progress: tuple[int, int, str] | None = None, sampled_at: str | None = None,
) -> None:
    """Publish liveness and optional rollout progress without reserving the league writer."""
    sampled_at = sampled_at or sample_time()
    with closing(connect_telemetry(db_path)) as live, live:
        _begin_write(live, "update_heartbeat")
        with closing(_connect(db_path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)) as conn:
            durable = conn.execute(
                "SELECT heartbeat_at, current_epoch, current_step, phase FROM training_state WHERE id = 1"
            ).fetchone()
        if durable is None:
            return
        durable_at = durable["heartbeat_at"]
        # Legacy publications had whole-second UTC timestamps.
        if sampled_at < (durable_at[:-1] + ".000000Z" if len(durable_at) == 20 else durable_at):
            return
        if progress is None:
            # A liveness-only tick must preserve this cursor, but not resurrect
            # a previous run's progress when its checkpoint was restored.
            if live.execute(
                "UPDATE training_heartbeat SET heartbeat_at = MAX(heartbeat_at, ?) WHERE id = 1 AND durable_at = ?",
                (sampled_at, durable_at),
            ).rowcount:
                return
            progress = (durable["current_epoch"], durable["current_step"], durable["phase"])
        epoch, step, phase = progress
        if epoch < durable["current_epoch"] or step < durable["current_step"]:
            return
        live.execute(
            """INSERT INTO training_heartbeat
               (id, durable_at, heartbeat_at, current_epoch, current_step, phase)
               VALUES (1, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET durable_at = excluded.durable_at,
                   heartbeat_at = excluded.heartbeat_at, current_epoch = excluded.current_epoch,
                   current_step = excluded.current_step, phase = excluded.phase
               WHERE durable_at <> excluded.durable_at
                  OR (current_epoch <= excluded.current_epoch AND current_step <= excluded.current_step
                      AND heartbeat_at <= excluded.heartbeat_at)""",
            (durable_at, sampled_at, epoch, step, phase),
        )


def _record_progress(
    conn: sqlite3.Connection, epoch: int, step: int, checkpoint_path: str | None,
    phase: str | None, learner_entry_id: int | None = None,
) -> None:
    # Unlike a heartbeat, an authoritative checkpoint restore can move backwards.
    conn.execute(
        """UPDATE training_state
           SET current_epoch = ?, current_step = ?,
               heartbeat_at = ?,
               checkpoint_path = COALESCE(?, checkpoint_path),
               phase = COALESCE(?, phase),
               learner_entry_id = COALESCE(?, learner_entry_id)
           WHERE id = 1""",
        (epoch, step, sample_time(), checkpoint_path, phase, learner_entry_id),
    )


def update_training_progress(
    db_path: str, epoch: int, step: int, checkpoint_path: str | None = None,
    phase: str | None = None, learner_entry_id: int | None = None,
) -> None:
    _write(db_path, "trainer.progress", {
        "epoch": epoch, "step": step, "checkpoint_path": checkpoint_path,
        "phase": phase, "learner_entry_id": learner_entry_id,
    })


def write_epoch_summary(
    db_path: str,
    metrics: dict[str, Any],
    epoch: int,
    step: int,
    checkpoint_path: str | None = None,
    *,
    phase: str | None = None,
) -> None:
    """Commit metrics and the completed-epoch cursor together; let SQLite checkpoint automatically."""
    _write(db_path, "trainer.summary", {
        "epoch": epoch, "step": step, "checkpoint_path": checkpoint_path,
        "phase": phase, "metrics": metrics,
    })
