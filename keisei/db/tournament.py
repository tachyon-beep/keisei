"""Tournament throughput and live sidecar queue progress for the dashboard."""

from __future__ import annotations

from typing import Any

from keisei.db._connection import _connect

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
"""


def write_tournament_stats(db_path: str, stats: object) -> None:
    """Store the last in-process round or sidecar batch."""
    conn = _connect(db_path)
    try:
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
        row = conn.execute("SELECT * FROM tournament_stats WHERE id = 1").fetchone()
        stats = dict(row) if row else {}
        workers = conn.execute(
            "SELECT COUNT(*) AS known, COUNT(*) FILTER (WHERE datetime(last_seen) >= datetime('now', '-60 seconds')) "
            "AS online FROM tournament_worker_heartbeat"
        ).fetchone()
        # Prefer an active round, then waiting work, then the latest result.
        # A sidecar can claim multiple batches for one round or mix rounds.
        progress = conn.execute(
            """SELECT round_id, COUNT(*) AS requested,
                      SUM(status = 'done') AS completed, SUM(status = 'failed') AS failed,
                      SUM(status = 'expired') AS expired
               FROM tournament_pairing_queue
               WHERE round_id = COALESCE(
                   (SELECT MIN(round_id) FROM tournament_pairing_queue WHERE status = 'playing'),
                   (SELECT MIN(round_id) FROM tournament_pairing_queue WHERE status = 'pending'),
                   (SELECT MAX(round_id) FROM tournament_pairing_queue))
               GROUP BY round_id"""
        ).fetchone()
        if workers["known"] or progress:
            queue = conn.execute(
                "SELECT COUNT(*) FILTER (WHERE status='pending') AS pending, "
                "COUNT(*) FILTER (WHERE status='playing') AS claimed "
                "FROM tournament_pairing_queue WHERE status IN ('pending', 'playing')"
            ).fetchone()
            benchmark = conn.execute(
                "SELECT MIN(epoch) FROM tournament_gauntlet_queue WHERE status='playing'"
            ).fetchone()[0]
            # Several rounds can be dispatched for one epoch after a restart.
            # COUNT(DISTINCT epoch) also includes partially finished rounds.
            completed_rounds = conn.execute(
                "SELECT COUNT(*) FROM (SELECT round_id FROM tournament_pairing_queue "
                "GROUP BY round_id HAVING MIN(status = 'done') = 1)"
            ).fetchone()[0]
            # Count games actually recorded across workers. A latest batch is
            # neither an aggregate nor representative of idle workers.
            games_last_5m = conn.execute(
                """SELECT COALESCE(SUM(num_games), 0) FROM league_results
                   WHERE recorded_at > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-5 minutes')
                     AND recorded_at <= strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"""
            ).fetchone()[0]
            stats["sidecar"] = {
                "online_workers": workers["online"],
                "games_last_5m": games_last_5m,
                "completed_rounds": completed_rounds,
                "round": dict(progress) if progress else None,
                "pending": queue["pending"],
                "claimed": queue["claimed"],
                "benchmark_epoch": benchmark,
            }
        return stats or None
    finally:
        conn.close()
