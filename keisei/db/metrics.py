"""Metrics table — per-step training metrics."""

from __future__ import annotations

import sqlite3
from typing import Any

from keisei.db._connection import _connect

DDL = """
CREATE TABLE IF NOT EXISTS metrics (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch              INTEGER NOT NULL,
    step               INTEGER NOT NULL,
    policy_loss        REAL,
    value_loss         REAL,
    score_loss         REAL,
    value_accuracy     REAL,
    value_ece          REAL,
    value_label_coverage REAL,
    approx_kl          REAL,
    clip_fraction      REAL,
    explained_variance REAL,
    entropy_coeff      REAL,
    entropy            REAL,
    win_rate           REAL,
    loss_rate          REAL,
    black_win_rate     REAL,
    white_win_rate     REAL,
    draw_rate          REAL,
    truncation_rate    REAL,
    avg_episode_length REAL,
    gradient_norm      REAL,
    episodes_completed INTEGER,
    timestamp          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_metrics_epoch ON metrics(epoch);
CREATE INDEX IF NOT EXISTS idx_metrics_id ON metrics(id);
"""


_FIELDS = (
    "policy_loss", "value_loss", "score_loss", "value_accuracy", "value_ece",
    "value_label_coverage", "approx_kl", "clip_fraction", "explained_variance",
    "entropy_coeff", "entropy", "win_rate", "loss_rate", "black_win_rate", "white_win_rate",
    "draw_rate", "truncation_rate", "avg_episode_length", "gradient_norm", "episodes_completed",
)
_INSERT = f"INSERT INTO metrics (epoch, step, {', '.join(_FIELDS)}) VALUES (?, ?, {', '.join('?' for _ in _FIELDS)})"


def insert_metrics(conn: sqlite3.Connection, metrics: dict[str, Any]) -> None:
    conn.execute(_INSERT, (metrics.get("epoch", 0), metrics.get("step", 0), *(metrics.get(k) for k in _FIELDS)))


def write_metrics(db_path: str, metrics: dict[str, Any]) -> None:
    conn = _connect(db_path)
    try:
        insert_metrics(conn, metrics)
        conn.commit()
    finally:
        conn.close()


def read_metrics_since(db_path: str, since_id: int, limit: int = 500) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM metrics WHERE id > ? ORDER BY id LIMIT ?", (since_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()
