"""Showcase queue/games/moves/heartbeat tables — sidecar for the dashboard showcase tab."""

from __future__ import annotations

import os
import random
import sqlite3
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from keisei.db._connection import _begin_claim, _connect

DDL = """
CREATE TABLE IF NOT EXISTS showcase_queue (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id_1  TEXT NOT NULL,
    entry_id_2  TEXT NOT NULL,
    speed       TEXT NOT NULL DEFAULT 'normal',
    status      TEXT NOT NULL DEFAULT 'pending',
    requested_at TEXT NOT NULL,
    started_at  TEXT,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_showcase_queue_status ON showcase_queue(status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_showcase_queue_one_running
    ON showcase_queue(status) WHERE status = 'running';

CREATE TABLE IF NOT EXISTS showcase_tournament_games (
    queue_id        INTEGER PRIMARY KEY REFERENCES showcase_queue(id),
    tournament_id   INTEGER NOT NULL REFERENCES showcase_queue(id),
    name_black      TEXT NOT NULL,
    name_white      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_showcase_tournament_games_tournament
    ON showcase_tournament_games(tournament_id);

CREATE TABLE IF NOT EXISTS showcase_games (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    queue_id        INTEGER NOT NULL REFERENCES showcase_queue(id),
    entry_id_black  TEXT NOT NULL,
    entry_id_white  TEXT NOT NULL,
    elo_black       REAL,
    elo_white       REAL,
    name_black      TEXT,
    name_white      TEXT,
    status          TEXT NOT NULL DEFAULT 'in_progress',
    abandon_reason  TEXT,
    started_at      TEXT NOT NULL,
    completed_at    TEXT,
    total_ply       INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_showcase_games_status ON showcase_games(status);
CREATE INDEX IF NOT EXISTS idx_showcase_games_queue ON showcase_games(queue_id);

CREATE TABLE IF NOT EXISTS showcase_moves (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id         INTEGER NOT NULL REFERENCES showcase_games(id),
    ply             INTEGER NOT NULL,
    action_index    INTEGER NOT NULL,
    usi_notation    TEXT NOT NULL,
    board_json      TEXT NOT NULL,
    hands_json      TEXT NOT NULL,
    current_player  TEXT NOT NULL,
    in_check        INTEGER NOT NULL DEFAULT 0,
    value_estimate  REAL,
    evaluation_json TEXT,
    top_candidates  TEXT,
    move_heatmap_json TEXT,
    move_usi        TEXT,
    move_time_ms    INTEGER,
    created_at      TEXT NOT NULL,
    UNIQUE(game_id, ply)
);
CREATE INDEX IF NOT EXISTS idx_showcase_moves_game_ply ON showcase_moves(game_id, ply);

CREATE TABLE IF NOT EXISTS showcase_heartbeat (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    last_heartbeat  TEXT NOT NULL,
    runner_pid      INTEGER
);
"""

_INSERT_MATCH = (
    "INSERT INTO showcase_queue (entry_id_1, entry_id_2, speed, status, requested_at) "
    "VALUES (?, ?, ?, 'pending', ?)"
)

VALID_SPEEDS = frozenset({"slow", "normal", "fast"})
MAX_SHOWCASE_QUEUE_DEPTH = 5
MAX_SAVED_GAME_MOVES = 2048
MAX_RETRIES = 3
RETRY_BASE_DELAY = 0.1


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _retry_write(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] | dict[str, Any] = ()) -> sqlite3.Cursor:
    """Execute a write with retry on SQLITE_BUSY."""
    for attempt in range(MAX_RETRIES):
        try:
            cursor = conn.execute(sql, params)
            conn.commit()
            return cursor
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e) and attempt < MAX_RETRIES - 1:
                delay = RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 0.05)
                time.sleep(delay)
            else:
                raise
    raise RuntimeError("unreachable")  # pragma: no cover


def parse_showcase_id(value: object) -> int | None:
    """Accept positive SQLite IDs, without coercing booleans or floats."""
    if isinstance(value, str) and len(value) <= 19 and value.isascii() and value.isdecimal():
        value = int(value)
    return value if type(value) is int and 0 < value <= 2**63 - 1 else None


def _require_pending_slots(conn: sqlite3.Connection, slots: int, max_pending: int) -> None:
    pending = conn.execute("SELECT COUNT(*) FROM showcase_queue WHERE status = 'pending'").fetchone()[0]
    if pending + slots > max_pending:
        raise ValueError("Queue is full" if slots == 1 else "A tournament needs three free queue slots")


def queue_match(
    db_path: str, entry_id_1: str, entry_id_2: str, speed: str,
    *, max_pending: int | None = None, validate_entries: bool = False,
) -> int:
    conn = _connect(db_path)
    try:
        # Serialize validation and insertion so simultaneous requests cannot
        # exceed the pending limit or queue an entry removed between reads.
        conn.execute("BEGIN IMMEDIATE")
        if validate_entries:
            found = conn.execute(
                "SELECT COUNT(*) FROM league_entries WHERE id IN (?, ?) AND status = 'active'",
                (entry_id_1, entry_id_2),
            ).fetchone()[0]
            if found != 2:
                raise ValueError("Both league entries must be active")
        if max_pending is not None:
            _require_pending_slots(conn, 1, max_pending)
        cursor = _retry_write(conn, _INSERT_MATCH, (entry_id_1, entry_id_2, speed, _now_iso()))
        assert cursor.lastrowid is not None
        return cursor.lastrowid
    finally:
        conn.close()


def queue_tournament(db_path: str, entry_ids: Sequence[int | str], speed: str) -> tuple[int, list[int]]:
    """Reserve an entire unrated, color-balanced round robin in one transaction."""
    if not isinstance(speed, str) or speed not in VALID_SPEEDS:
        raise ValueError("Invalid speed")
    if not isinstance(entry_ids, (list, tuple)) or len(entry_ids) != 3:
        raise ValueError("Choose exactly three players")
    a, b, c = map(parse_showcase_id, entry_ids)
    if a is None or b is None or c is None:
        raise ValueError("Player IDs must be positive integers")
    if len({a, b, c}) != 3:
        raise ValueError("Choose three different players")

    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute(
            "SELECT 1 FROM showcase_queue q JOIN showcase_tournament_games t ON t.queue_id = q.id "
            "WHERE q.status IN ('pending', 'running') LIMIT 1"
        ).fetchone():
            raise ValueError("A showcase tournament is already in progress")
        _require_pending_slots(conn, 3, MAX_SHOWCASE_QUEUE_DEPTH)
        names = {
            row["id"]: row["display_name"] or row["architecture"] or f"#{row['id']}"
            for row in conn.execute(
                "SELECT id, display_name, architecture FROM league_entries "
                "WHERE id IN (?, ?, ?) AND status = 'active'", (a, b, c),
            )
        }
        if len(names) != 3:
            raise ValueError("All three league entries must be active")

        # FIFO queue IDs fix the schedule order. The first ID also identifies
        # the tournament, and the names survive later roster changes.
        now = _now_iso()
        queue_ids: list[int] = []
        for black, white in ((a, b), (b, c), (c, a)):
            cursor = conn.execute(_INSERT_MATCH, (str(black), str(white), speed, now))
            assert cursor.lastrowid is not None
            queue_ids.append(cursor.lastrowid)
            conn.execute(
                "INSERT INTO showcase_tournament_games (queue_id, tournament_id, name_black, name_white) "
                "VALUES (?, ?, ?, ?)", (cursor.lastrowid, queue_ids[0], names[black], names[white]),
            )
        conn.commit()
        return queue_ids[0], queue_ids
    finally:
        conn.close()


def claim_next_match(db_path: str) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        if not _begin_claim(conn, "showcase_queue"):
            return None
        now = _now_iso()
        row = conn.execute(
            """UPDATE showcase_queue SET status = 'running', started_at = ?
               WHERE id = (SELECT id FROM showcase_queue WHERE status = 'pending' ORDER BY id ASC LIMIT 1)
               AND NOT EXISTS (SELECT 1 FROM showcase_queue WHERE status = 'running')
               RETURNING id, entry_id_1, entry_id_2, speed, status, requested_at, started_at""",
            (now,)).fetchone()
        conn.commit()
        return dict(row) if row else None
    finally:
        conn.close()


def _read_queue(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM showcase_queue WHERE status IN ('pending', 'running') ORDER BY id")
    return [dict(row) for row in rows]


def read_queue(db_path: str) -> list[dict[str, Any]]:
    """Read active queue entries (pending + running). Cancelled/completed are excluded."""
    conn = _connect(db_path)
    try:
        return _read_queue(conn)
    finally:
        conn.close()


def read_queue_and_tournament(db_path: str) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Read active slots and the latest schedule (including finished games) together."""
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN")
        queue = _read_queue(conn)
        # The runner finishes a queue row even if loading the models failed
        # before a game existed. Only a recorded outcome can score points.
        rows = conn.execute(
            """SELECT t.queue_id, q.entry_id_1, q.entry_id_2, t.name_black, t.name_white,
                      g.id AS game_id,
                      CASE WHEN g.status IN ('black_win', 'white_win', 'draw', 'abandoned') THEN g.status
                           WHEN q.status IN ('pending', 'running', 'cancelled') THEN q.status
                           ELSE 'failed' END AS status
               FROM showcase_tournament_games t
               JOIN showcase_queue q ON q.id = t.queue_id
               LEFT JOIN showcase_games g ON g.queue_id = t.queue_id
               WHERE t.tournament_id = (SELECT MAX(tournament_id) FROM showcase_tournament_games)
               ORDER BY t.queue_id"""
        )
        games = [dict(row) for row in rows]
        tournament = {"id": games[0]["queue_id"], "games": games} if games else None
        return queue, tournament
    finally:
        conn.close()


def cancel_match(db_path: str, queue_id: int) -> bool:
    conn = _connect(db_path)
    try:
        cursor = _retry_write(
            conn,
            "UPDATE showcase_queue SET status = 'cancelled', completed_at = ? "
            "WHERE id = ? AND status = 'pending'",
            (_now_iso(), queue_id),
        )
        return cursor.rowcount == 1
    finally:
        conn.close()


def update_queue_speed(db_path: str, queue_id: int, speed: str) -> bool:
    conn = _connect(db_path)
    try:
        cursor = _retry_write(
            conn, "UPDATE showcase_queue SET speed = ? WHERE id = ? AND status IN ('pending', 'running')",
            (speed, queue_id),
        )
        return cursor.rowcount == 1
    finally:
        conn.close()


def create_showcase_game(db_path: str, *, queue_id: int, entry_id_black: str, entry_id_white: str,
                          elo_black: float, elo_white: float, name_black: str, name_white: str) -> int:
    conn = _connect(db_path)
    try:
        cursor = _retry_write(conn,
            """INSERT INTO showcase_games (queue_id, entry_id_black, entry_id_white, elo_black, elo_white,
               name_black, name_white, status, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'in_progress', ?)""",
            (queue_id, entry_id_black, entry_id_white, elo_black, elo_white, name_black, name_white, _now_iso()))
        assert cursor.lastrowid is not None
        return cursor.lastrowid
    finally:
        conn.close()


def complete_queue_entry(db_path: str, queue_id: int) -> None:
    """Mark a running queue entry as completed. Uses retry logic."""
    conn = _connect(db_path)
    try:
        _retry_write(conn,
            "UPDATE showcase_queue SET status = 'completed', completed_at = ? WHERE id = ? AND status = 'running'",
            (_now_iso(), queue_id))
    finally:
        conn.close()


def read_active_showcase_game(db_path: str) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM showcase_games WHERE status = 'in_progress' ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None
    finally:
        conn.close()



def read_showcase_game(db_path: str, game_id: int) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM showcase_games WHERE id = ?", (game_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def read_latest_showcase_game(db_path: str) -> dict[str, Any] | None:
    """Return the last game, including its final result for spectators."""
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM showcase_games ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def write_showcase_move(db_path: str, *, game_id: int, ply: int, action_index: int,
                         usi_notation: str, board_json: str, hands_json: str,
                         current_player: str, in_check: bool, value_estimate: float,
                         top_candidates: str, move_time_ms: int,
                         move_heatmap_json: str | None = None,
                         move_usi: str | None = None,
                         evaluation_json: str | None = None) -> None:
    """Atomic write: INSERT move + UPDATE total_ply in one transaction."""
    conn = _connect(db_path)
    try:
        now = _now_iso()
        for attempt in range(MAX_RETRIES):
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """INSERT OR IGNORE INTO showcase_moves
                       (game_id, ply, action_index, usi_notation, board_json, hands_json,
                        current_player, in_check, value_estimate, top_candidates,
                        move_heatmap_json, move_usi, move_time_ms, created_at, evaluation_json)
                       VALUES (:game_id, :ply, :action_index, :usi_notation, :board_json, :hands_json,
                               :current_player, :in_check, :value_estimate, :top_candidates,
                               :move_heatmap_json, :move_usi, :move_time_ms, :created_at, :evaluation_json)""",
                    {
                        "game_id": game_id, "ply": ply, "action_index": action_index,
                        "usi_notation": usi_notation, "board_json": board_json,
                        "hands_json": hands_json, "current_player": current_player,
                        "in_check": int(in_check), "value_estimate": value_estimate,
                        "top_candidates": top_candidates, "move_heatmap_json": move_heatmap_json,
                        "move_usi": move_usi,
                        "move_time_ms": move_time_ms, "created_at": now,
                        "evaluation_json": evaluation_json,
                    })
                conn.execute("UPDATE showcase_games SET total_ply = MAX(total_ply, ?) WHERE id = ?", (ply, game_id))
                conn.commit()
                return
            except sqlite3.OperationalError as e:
                conn.rollback()
                if "database is locked" in str(e) and attempt < MAX_RETRIES - 1:
                    delay = RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 0.05)
                    time.sleep(delay)
                else:
                    raise
    finally:
        conn.close()


def read_showcase_moves_since(db_path: str, game_id: int, since_ply: int) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM showcase_moves WHERE game_id = ? AND ply > ? ORDER BY ply", (game_id, since_ply)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def read_all_showcase_moves(db_path: str, game_id: int) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM showcase_moves WHERE game_id = ? ORDER BY ply", (game_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def read_saved_showcase_game(db_path: str, game_id: int) -> dict[str, Any] | None:
    """Read a consistent saved-game snapshot without writes or unbounded moves.

    Games exceeding the 2048-move legacy/corrupt-data ceiling are rejected,
    never truncated. URI read-only mode also prevents creating a missing DB.
    """
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        game = conn.execute("SELECT * FROM showcase_games WHERE id = ?", (game_id,)).fetchone()
        if game is None:
            return None
        moves = conn.execute(
            "SELECT * FROM showcase_moves WHERE game_id = ? ORDER BY ply LIMIT ?",
            (game_id, MAX_SAVED_GAME_MOVES + 1),
        ).fetchall()
        if len(moves) > MAX_SAVED_GAME_MOVES:
            raise ValueError(f"Saved match exceeds the {MAX_SAVED_GAME_MOVES}-move response limit")
        return {"game": dict(game), "moves": [dict(move) for move in moves]}
    finally:
        conn.close()


def mark_game_completed(db_path: str, game_id: int, result: str, total_ply: int) -> None:
    conn = _connect(db_path)
    try:
        _retry_write(conn, "UPDATE showcase_games SET status = ?, completed_at = ?, total_ply = ? WHERE id = ?",
                      (result, _now_iso(), total_ply, game_id))
    finally:
        conn.close()


def mark_game_abandoned(db_path: str, game_id: int, reason: str) -> None:
    conn = _connect(db_path)
    try:
        _retry_write(conn, "UPDATE showcase_games SET status = 'abandoned', abandon_reason = ?, completed_at = ? WHERE id = ?",
                      (reason, _now_iso(), game_id))
    finally:
        conn.close()


def write_heartbeat(db_path: str, pid: int) -> None:
    conn = _connect(db_path)
    try:
        _retry_write(conn,
            """INSERT INTO showcase_heartbeat (id, last_heartbeat, runner_pid)
               VALUES (1, ?, ?) ON CONFLICT(id) DO UPDATE SET last_heartbeat = excluded.last_heartbeat, runner_pid = excluded.runner_pid""",
            (_now_iso(), pid))
    finally:
        conn.close()


def read_heartbeat(db_path: str) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM showcase_heartbeat WHERE id = 1").fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def cleanup_orphaned_games(db_path: str, stale_after_s: float = 60.0) -> int:
    """Recover games unless their recent heartbeat belongs to a living runner."""
    conn = _connect(db_path)
    try:
        now = _now_iso()
        hb = conn.execute("SELECT last_heartbeat, runner_pid FROM showcase_heartbeat WHERE id = 1").fetchone()
        if hb:
            try:
                last_hb = datetime.fromisoformat(hb["last_heartbeat"].replace("Z", "+00:00"))
                age = (datetime.now(timezone.utc) - last_hb).total_seconds()
                if age < stale_after_s:
                    pid = hb["runner_pid"]
                    if isinstance(pid, int) and pid > 0:
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            pass  # A recent heartbeat does not keep a dead runner alive.
                        except PermissionError:
                            return 0  # The process exists but belongs to another user.
                        else:
                            return 0
            except (ValueError, TypeError):
                pass
        cursor = conn.execute(
            "UPDATE showcase_games SET status = 'abandoned', abandon_reason = 'crash_recovery', "
            "completed_at = ? WHERE status = 'in_progress'",
            (now,))
        count = cursor.rowcount
        conn.execute("UPDATE showcase_queue SET status = 'cancelled', completed_at = ? WHERE status = 'running'", (now,))
        conn.commit()
        return count
    finally:
        conn.close()
