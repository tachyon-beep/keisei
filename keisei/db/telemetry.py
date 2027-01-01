"""Disposable dashboard samples. Never attach this database to a league transaction."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing

from keisei.db._connection import TELEMETRY_BUSY_TIMEOUT_MS, _begin_write, _connect

# Registration in the league DB and liveness in the display DB have identical
# columns but different lifetimes. Only registration establishes job ownership.
WORKER_HEARTBEAT_DDL = """
CREATE TABLE IF NOT EXISTS tournament_worker_heartbeat (
    worker_id      TEXT PRIMARY KEY,
    pid            INTEGER NOT NULL,
    device         TEXT NOT NULL,
    last_seen      TEXT NOT NULL,
    pairings_done  INTEGER NOT NULL DEFAULT 0
);
"""

_DDL = WORKER_HEARTBEAT_DDL + """
CREATE TABLE IF NOT EXISTS telemetry_source (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    league_id   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS training_heartbeat (
    id             INTEGER PRIMARY KEY CHECK (id = 1),
    durable_at     TEXT NOT NULL,
    heartbeat_at   TEXT NOT NULL,
    current_epoch  INTEGER NOT NULL,
    current_step   INTEGER NOT NULL,
    phase          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS game_snapshots (
    game_id           INTEGER PRIMARY KEY,
    board_json        TEXT NOT NULL,
    hands_json        TEXT NOT NULL,
    current_player    TEXT NOT NULL,
    ply               INTEGER NOT NULL,
    is_over           INTEGER NOT NULL,
    result            TEXT NOT NULL,
    sfen              TEXT NOT NULL,
    in_check          INTEGER NOT NULL,
    move_history_json TEXT NOT NULL,
    value_estimate    REAL NOT NULL DEFAULT 0.0,
    game_type         TEXT NOT NULL DEFAULT 'live',
    demo_slot         INTEGER,
    opponent_id       INTEGER,
    updated_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE IF NOT EXISTS tournament_stats (
    id                  INTEGER PRIMARY KEY CHECK (id = 1),
    run_id              TEXT NOT NULL,
    round_duration_s    REAL NOT NULL DEFAULT 0,
    pairings_requested  INTEGER NOT NULL DEFAULT 0,
    pairings_completed  INTEGER NOT NULL DEFAULT 0,
    total_games         INTEGER NOT NULL DEFAULT 0,
    total_plies         INTEGER NOT NULL DEFAULT 0,
    active_slots        INTEGER NOT NULL DEFAULT 0,
    model_load_time_s   REAL NOT NULL DEFAULT 0,
    model_load_count    INTEGER NOT NULL DEFAULT 0,
    games_per_min       REAL NOT NULL DEFAULT 0,
    updated_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE TABLE IF NOT EXISTS showcase_heartbeat (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    last_heartbeat  TEXT NOT NULL,
    runner_pid      INTEGER
);
"""


def telemetry_path(db_path: str) -> str:
    return os.path.realpath(db_path) + ".telemetry.db"


def connect_telemetry(db_path: str, *, league_id: str | None = None) -> sqlite3.Connection:
    """Open the display DB, installing its schema even if lost after startup.

    init_db supplies the durable identity on every startup so replacing only
    the league file cannot leak samples from the previous league. Ordinary
    polls and snapshots don't need to open the league file to validate it.
    """
    path = telemetry_path(db_path)
    # Bootstrap must survive another process opening or checkpointing the WAL.
    # Only a routine display sample can be dropped after the short timeout.
    conn = _connect(path) if league_id is not None else _connect(path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)
    try:
        # Losing the last display samples on power failure is acceptable. Don't
        # force a disk sync under the writer lock on every heartbeat.
        conn.execute("PRAGMA synchronous=NORMAL")
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            if league_id is None:
                with closing(_connect(db_path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)) as league:
                    league_id = league.execute("SELECT league_id FROM league_writer_receipt WHERE id = 1").fetchone()[0]
            with conn:
                # Publish a complete schema atomically, including when several
                # producers arrive together after the display file was removed.
                conn.executescript("BEGIN IMMEDIATE;\n" + _DDL + "PRAGMA user_version = 1;")
                conn.execute("INSERT OR IGNORE INTO telemetry_source VALUES (1, ?)", (league_id,))
        if league_id is not None and conn.execute(
            "SELECT league_id FROM telemetry_source WHERE id = 1"
        ).fetchone()[0] != league_id:
            with conn:
                _begin_write(conn, "reset telemetry", attempts=3)
                conn.execute("DELETE FROM training_heartbeat")
                conn.execute("DELETE FROM game_snapshots")
                conn.execute("DELETE FROM tournament_stats")
                conn.execute("DELETE FROM tournament_worker_heartbeat")
                conn.execute("DELETE FROM showcase_heartbeat")
                conn.execute("UPDATE telemetry_source SET league_id = ? WHERE id = 1", (league_id,))
        return conn
    except sqlite3.Error:
        conn.close()
        raise
