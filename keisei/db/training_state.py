"""Training-state singleton table — current run config, progress, heartbeat."""

from __future__ import annotations

import sqlite3
from typing import Any

from keisei.db._connection import TELEMETRY_BUSY_TIMEOUT_MS, _begin_write, _connect
from keisei.db.metrics import insert_metrics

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


def write_training_state(db_path: str, state: dict[str, Any]) -> None:
    conn = _connect(db_path)
    try:
        _begin_write(conn, "write_training_state", attempts=3)
        conn.execute(
            """INSERT OR REPLACE INTO training_state
               (id, config_json, display_name, model_arch, algorithm_name,
                started_at, current_epoch, current_step, checkpoint_path,
                total_epochs, status, phase, learner_entry_id)
               VALUES (1, :config_json, :display_name, :model_arch, :algorithm_name,
                :started_at, :current_epoch, :current_step, :checkpoint_path,
                :total_epochs, :status, :phase, :learner_entry_id)""",
            {
                "config_json": state["config_json"], "display_name": state["display_name"],
                "model_arch": state["model_arch"], "algorithm_name": state["algorithm_name"],
                "started_at": state["started_at"],
                "current_epoch": state.get("current_epoch", 0),
                "current_step": state.get("current_step", 0),
                "checkpoint_path": state.get("checkpoint_path"),
                "total_epochs": state.get("total_epochs"),
                "status": state.get("status", "running"),
                "phase": state.get("phase", "init"),
                "learner_entry_id": state.get("learner_entry_id"),
            },
        )
        conn.commit()
    finally:
        conn.close()


def read_training_state(db_path: str) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM training_state WHERE id = 1").fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def set_total_epochs(db_path: str, total_epochs: int) -> None:
    """Record the total planned epochs for the run so the dashboard can
    display progress.  Caller is responsible for choosing what to do with
    transient errors (the training_state row is created elsewhere in run
    setup; this helper assumes it already exists)."""
    conn = _connect(db_path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)
    try:
        _begin_write(conn, "set_total_epochs")
        conn.execute(
            "UPDATE training_state SET total_epochs = ? WHERE id = 1",
            (total_epochs,),
        )
        conn.commit()
    finally:
        conn.close()


def update_heartbeat(db_path: str, *, progress: tuple[int, int, str] | None = None) -> None:
    """Refresh liveness, optionally publishing an asynchronous (epoch, step, phase)."""
    conn = _connect(db_path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)
    try:
        _begin_write(conn, "update_heartbeat")
        if progress is None:
            conn.execute(
                "UPDATE training_state SET heartbeat_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') "
                "WHERE id = 1"
            )
        else:
            # A completed epoch advances the durable cursor even when its last
            # step equals the update-phase heartbeat. Compare inside the write
            # transaction so a delayed sample cannot undo that transition.
            epoch, step, phase = progress
            conn.execute(
                """UPDATE training_state
                   SET current_epoch = ?, current_step = ?, phase = ?,
                       heartbeat_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                   WHERE id = 1 AND current_epoch <= ? AND current_step <= ?""",
                (epoch, step, phase, epoch, step),
            )
        conn.commit()
    finally:
        conn.close()


def _record_progress(
    conn: sqlite3.Connection, epoch: int, step: int, checkpoint_path: str | None,
    phase: str | None, learner_entry_id: int | None = None,
) -> None:
    # Unlike a heartbeat, an authoritative checkpoint restore can move backwards.
    conn.execute(
        """UPDATE training_state
           SET current_epoch = ?, current_step = ?,
               heartbeat_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now'),
               checkpoint_path = COALESCE(?, checkpoint_path),
               phase = COALESCE(?, phase),
               learner_entry_id = COALESCE(?, learner_entry_id)
           WHERE id = 1""",
        (epoch, step, checkpoint_path, phase, learner_entry_id),
    )


def update_training_progress(
    db_path: str, epoch: int, step: int, checkpoint_path: str | None = None,
    phase: str | None = None, learner_entry_id: int | None = None,
) -> None:
    conn = _connect(db_path)
    try:
        _begin_write(conn, "update_training_progress", attempts=3)
        _record_progress(conn, epoch, step, checkpoint_path, phase, learner_entry_id)
        conn.commit()
    finally:
        conn.close()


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
    conn = _connect(db_path)
    try:
        _begin_write(conn, "write_epoch_summary", attempts=3)
        insert_metrics(conn, metrics)
        _record_progress(conn, epoch, step, checkpoint_path, phase)
        conn.commit()
    finally:
        conn.close()
