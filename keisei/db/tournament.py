"""Tournament throughput and live sidecar queue progress for the dashboard."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from keisei.db._connection import TELEMETRY_BUSY_TIMEOUT_MS, _begin_write, _connect

DDL = """
CREATE TABLE IF NOT EXISTS tournament_stats (
    id                  INTEGER PRIMARY KEY CHECK (id = 1),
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

CREATE TABLE IF NOT EXISTS tournament_totals (
    id                INTEGER PRIMARY KEY CHECK (id = 1),
    completed_rounds  INTEGER NOT NULL DEFAULT 0,
    result_floor      INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO tournament_totals (id) VALUES (1);

-- A round counts iff it has at least one pairing and every pairing is done.
-- Only the last unfinished pairing can change that on a status transition.
CREATE INDEX IF NOT EXISTS idx_pairing_unfinished_round
    ON tournament_pairing_queue (round_id) WHERE status <> 'done';
CREATE TRIGGER IF NOT EXISTS pairing_completion_changed
AFTER UPDATE OF status ON tournament_pairing_queue
WHEN (OLD.status = 'done') <> (NEW.status = 'done')
 AND NOT EXISTS (SELECT 1 FROM tournament_pairing_queue
                 WHERE round_id = NEW.round_id AND status <> 'done' AND id <> NEW.id)
BEGIN
    UPDATE tournament_totals
    SET completed_rounds = completed_rounds + (NEW.status = 'done') - (OLD.status = 'done');
END;

-- Adding a pairing can reopen a completed round. Removing one can finish
-- it or remove the last pairing. Ignore rounds with other unfinished work.
CREATE TRIGGER IF NOT EXISTS pairing_added
AFTER INSERT ON tournament_pairing_queue
WHEN NOT EXISTS (SELECT 1 FROM tournament_pairing_queue
                 WHERE round_id = NEW.round_id AND status <> 'done' AND id <> NEW.id)
BEGIN
    UPDATE tournament_totals
    SET completed_rounds = completed_rounds + (NEW.status = 'done')
        - EXISTS (SELECT 1 FROM tournament_pairing_queue WHERE round_id = NEW.round_id AND id <> NEW.id);
END;
CREATE TRIGGER IF NOT EXISTS pairing_removed
AFTER DELETE ON tournament_pairing_queue
WHEN NOT EXISTS (SELECT 1 FROM tournament_pairing_queue
                 WHERE round_id = OLD.round_id AND status <> 'done')
BEGIN
    UPDATE tournament_totals
    SET completed_rounds = completed_rounds - (OLD.status = 'done')
        + EXISTS (SELECT 1 FROM tournament_pairing_queue WHERE round_id = OLD.round_id);
END;
"""


def start_tournament_run(db_path: str, *, mode: str | None) -> None:
    """Publish the trainer's mode even on resume, preserving checkpoint metadata."""
    settings = {"league": {"tournament_enabled": mode is not None, "tournament_mode": mode}}
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE training_state SET config_json = json_patch(config_json, ?) WHERE id = 1",
                (json.dumps(settings),),
            )
            # A previous worker batch is not the new in-process round (or vice versa).
            conn.execute("DELETE FROM tournament_stats")
            conn.execute(
                "UPDATE tournament_totals SET result_floor = (SELECT COALESCE(MAX(id), 0) FROM league_results)"
            )
    finally:
        conn.close()


def _tournament_mode(conn: sqlite3.Connection) -> str | None:
    """None means a legacy DB or standalone worker with no trainer declaration."""
    row = conn.execute(
        """SELECT CASE WHEN json_extract(config_json, '$.league.tournament_enabled') = 0
                       THEN 'disabled' ELSE json_extract(config_json, '$.league.tournament_mode') END
           FROM training_state WHERE id = 1 AND json_valid(config_json)"""
    ).fetchone()
    return row[0] if row else None


def write_tournament_stats(db_path: str, stats: object, *, mode: str = "in_process") -> None:
    """Store the last in-process round or sidecar batch."""
    conn = _connect(db_path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)
    try:
        _begin_write(conn, "tournament statistics")
        if _tournament_mode(conn) not in (None, mode):
            return
        duration = getattr(stats, "round_duration_s", 0.0)
        total_games = getattr(stats, "total_games", 0)
        gpm = (total_games / duration * 60) if duration > 0 else 0.0
        conn.execute(
            """INSERT INTO tournament_stats
               (id, round_duration_s, pairings_requested, pairings_completed,
                total_games, total_plies, active_slots,
                model_load_time_s, model_load_count, games_per_min, updated_at)
               VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
               ON CONFLICT(id) DO UPDATE SET
                 round_duration_s   = excluded.round_duration_s,
                 pairings_requested = excluded.pairings_requested,
                 pairings_completed = excluded.pairings_completed,
                 total_games        = excluded.total_games,
                 total_plies        = excluded.total_plies,
                 active_slots       = excluded.active_slots,
                 model_load_time_s  = excluded.model_load_time_s,
                 model_load_count   = excluded.model_load_count,
                 games_per_min      = excluded.games_per_min,
                 updated_at         = excluded.updated_at""",
            (duration, getattr(stats, "pairings_requested", 0),
             getattr(stats, "pairings_completed", 0), total_games,
             getattr(stats, "total_plies", 0), getattr(stats, "active_slots", 0),
             getattr(stats, "model_load_time_s", 0.0),
             getattr(stats, "model_load_count", 0), gpm),
        )
        conn.commit()
    finally:
        conn.close()


def read_tournament_stats(db_path: str) -> dict[str, Any] | None:
    """Keep last-batch speed distinct from progress across all workers."""
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN")
        mode = _tournament_mode(conn)
        if mode == "disabled":
            return None
        row = conn.execute("SELECT * FROM tournament_stats WHERE id = 1").fetchone()
        stats = dict(row) if row else {}
        if mode == "in_process":
            return stats or None
        workers = conn.execute(
            "SELECT COUNT(*) AS known, COUNT(*) FILTER (WHERE datetime(last_seen) >= datetime('now', '-60 seconds')) "
            "AS online FROM tournament_worker_heartbeat"
        ).fetchone()
        # One pass over active work only. Prefer the oldest playing round,
        # then pending work, then the latest round via the round_id index.
        queue = conn.execute(
            """SELECT COUNT(*) FILTER (WHERE status = 'pending') AS pending,
                      COUNT(*) FILTER (WHERE status = 'playing') AS claimed,
                      COALESCE(MIN(round_id) FILTER (WHERE status = 'playing'), MIN(round_id),
                               (SELECT MAX(round_id) FROM tournament_pairing_queue)) AS round_id
               FROM tournament_pairing_queue WHERE status IN ('pending', 'playing')"""
        ).fetchone()
        if mode == "sidecar" or workers["known"] or queue["round_id"] is not None:
            progress = conn.execute(
                """SELECT round_id, COUNT(*) AS requested,
                          SUM(status = 'done') AS completed, SUM(status = 'failed') AS failed,
                          SUM(status = 'expired') AS expired
                   FROM tournament_pairing_queue WHERE round_id = ? GROUP BY round_id""",
                (queue["round_id"],),
            ).fetchone()
            benchmark = conn.execute(
                "SELECT MIN(epoch) FROM tournament_gauntlet_queue WHERE status='playing'"
            ).fetchone()[0]
            totals = conn.execute(
                "SELECT completed_rounds, result_floor FROM tournament_totals WHERE id = 1"
            ).fetchone()
            # Count games actually recorded across workers. A latest batch is
            # neither an aggregate nor representative of idle workers.
            games_last_5m = conn.execute(
                """SELECT COALESCE(SUM(num_games) FILTER (WHERE id > ?), 0) FROM league_results
                   WHERE recorded_at > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-5 minutes')
                     AND recorded_at <= strftime('%Y-%m-%dT%H:%M:%SZ', 'now')""",
                (totals["result_floor"],),
            ).fetchone()[0]
            stats["sidecar"] = {
                "online_workers": workers["online"],
                "games_last_5m": games_last_5m,
                "completed_rounds": totals["completed_rounds"],
                "round": dict(progress) if progress else None,
                "pending": queue["pending"],
                "claimed": queue["claimed"],
                "benchmark_epoch": benchmark,
            }
        return stats or None
    finally:
        conn.close()
