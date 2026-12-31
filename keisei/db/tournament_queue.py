"""Tournament pairing queue + worker heartbeat tables — concurrent-worker scheduling.

All operations use atomic SQL patterns (conditional UPDATE, BEGIN IMMEDIATE)
to guarantee correctness under concurrent workers sharing the same SQLite
database in WAL mode.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from keisei.db._connection import TELEMETRY_BUSY_TIMEOUT_MS, _begin_claim, _begin_write, _connect

DDL = """
CREATE TABLE IF NOT EXISTS tournament_pairing_queue (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id       INTEGER NOT NULL,
    entry_a_id     INTEGER NOT NULL REFERENCES league_entries(id),
    entry_b_id     INTEGER NOT NULL REFERENCES league_entries(id),
    games_target   INTEGER NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending',
    worker_id      TEXT,
    claimed_at     TEXT,
    completed_at   TEXT,
    enqueued_epoch INTEGER NOT NULL,
    priority       REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_pairing_queue_pending
    ON tournament_pairing_queue (status, priority DESC, id);
CREATE INDEX IF NOT EXISTS idx_pairing_queue_round
    ON tournament_pairing_queue (round_id);
CREATE INDEX IF NOT EXISTS idx_pairing_queue_staleness
    ON tournament_pairing_queue (status, enqueued_epoch);

CREATE TABLE IF NOT EXISTS tournament_gauntlet_queue (
    epoch             INTEGER PRIMARY KEY,
    learner_entry_id  INTEGER NOT NULL REFERENCES league_entries(id),
    games_per_matchup INTEGER NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending',
    worker_id         TEXT,
    claimed_at        TEXT,
    completed_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_gauntlet_queue_pending
    ON tournament_gauntlet_queue (status, epoch);
CREATE TABLE IF NOT EXISTS tournament_gauntlet_slots (
    epoch               INTEGER NOT NULL REFERENCES tournament_gauntlet_queue(epoch),
    slot_index          INTEGER NOT NULL,
    historical_entry_id INTEGER NOT NULL REFERENCES league_entries(id),
    target_epoch        INTEGER NOT NULL,
    actual_epoch        INTEGER NOT NULL,
    selection_mode      TEXT NOT NULL,
    PRIMARY KEY (epoch, slot_index)
);

CREATE TABLE IF NOT EXISTS tournament_worker_heartbeat (
    worker_id      TEXT PRIMARY KEY,
    pid            INTEGER NOT NULL,
    device         TEXT NOT NULL,
    last_seen      TEXT NOT NULL,
    pairings_done  INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass(frozen=True)
class ClaimedPairing:
    id: int
    round_id: int
    entry_a_id: int
    entry_b_id: int
    games_target: int
    worker_id: str
    status: str
    enqueued_epoch: int


@dataclass(frozen=True)
class ClaimedGauntlet:
    epoch: int
    learner_entry_id: int
    games_per_matchup: int
    slots: list[dict[str, Any]]


@dataclass(frozen=True)
class WorkerHealth:
    worker_id: str
    pid: int
    device: str
    last_seen: str
    pairings_done: int


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── Pairing queue ────────────────────────────────────────────────────


def enqueue_pairings(
    db_path: str,
    *,
    round_id: int,
    epoch: int,
    pairings: list[tuple[int, int, int]],
    priorities: list[float] | None = None,
) -> None:
    """Insert a batch of pairings for a round.

    Each pairing is ``(entry_a_id, entry_b_id, games_target)``.
    ``priorities`` is optional; when provided it must have the same length
    as ``pairings`` and governs claim order (highest first).
    """
    if not pairings:
        return
    if priorities is not None and len(priorities) != len(pairings):
        raise ValueError("priorities length must match pairings length")
    conn = _connect(db_path)
    try:
        with conn:
            _begin_write(conn, "enqueue pairings", attempts=3)
            conn.executemany(
                "INSERT INTO tournament_pairing_queue "
                "(round_id, entry_a_id, entry_b_id, games_target, "
                "priority, enqueued_epoch, status) "
                "VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                [
                    (
                        round_id, a, b, gt,
                        (priorities[i] if priorities is not None else 0.0),
                        epoch,
                    )
                    for i, (a, b, gt) in enumerate(pairings)
                ],
            )
    finally:
        conn.close()


def claim_next_pairing(
    db_path: str, *, worker_id: str,
) -> ClaimedPairing | None:
    """Atomically claim the highest-priority pending pairing.

    Uses BEGIN IMMEDIATE to serialize the SELECT + UPDATE against other
    workers under WAL. Returns None if no pending pairings remain.
    """
    conn = _connect(db_path)
    try:
        if not _begin_claim(conn, "tournament_pairing_queue"):
            return None
        try:
            row = conn.execute(
                "SELECT id FROM tournament_pairing_queue "
                "WHERE status = 'pending' "
                "ORDER BY priority DESC, id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None
            now = _now_iso()
            conn.execute(
                "UPDATE tournament_pairing_queue "
                "SET status = 'playing', worker_id = ?, claimed_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (worker_id, now, row["id"]),
            )
            full = conn.execute(
                "SELECT * FROM tournament_pairing_queue WHERE id = ?",
                (row["id"],),
            ).fetchone()
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return ClaimedPairing(
            id=full["id"], round_id=full["round_id"],
            entry_a_id=full["entry_a_id"], entry_b_id=full["entry_b_id"],
            games_target=full["games_target"], worker_id=full["worker_id"],
            status=full["status"], enqueued_epoch=full["enqueued_epoch"],
        )
    finally:
        conn.close()


def claim_next_pairings_batch(
    db_path: str,
    *,
    worker_id: str,
    limit: int,
    current_epoch: int,
    max_staleness_epochs: int,
) -> list[ClaimedPairing]:
    """Atomically claim up to ``limit`` pending pairings in priority order.

    Stale pairings — those with ``current_epoch - enqueued_epoch >
    max_staleness_epochs`` — are marked ``'expired'`` within the same
    transaction and never returned.  Returns fresh claims ordered by
    ``priority DESC, id ASC``.  A single ``BEGIN IMMEDIATE`` serialises
    the expiry sweep, selection, and claim UPDATE against other workers.
    """
    if limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    if limit == 0:
        return []
    stale_cutoff_enqueued = current_epoch - max_staleness_epochs
    conn = _connect(db_path)
    try:
        if not _begin_claim(conn, "tournament_pairing_queue"):
            return []
        try:
            now = _now_iso()
            # Expire stale pending rows first so they never appear in the
            # selection set below.  Condition: age > max_staleness_epochs,
            # i.e. enqueued_epoch < current_epoch - max_staleness_epochs.
            conn.execute(
                "UPDATE tournament_pairing_queue "
                "SET status = 'expired', completed_at = ? "
                "WHERE status = 'pending' AND enqueued_epoch < ?",
                (now, stale_cutoff_enqueued),
            )
            rows = conn.execute(
                "SELECT id FROM tournament_pairing_queue "
                "WHERE status = 'pending' "
                "ORDER BY priority DESC, id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            if not rows:
                conn.execute("COMMIT")
                return []
            ids = [r["id"] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"UPDATE tournament_pairing_queue "
                f"SET status = 'playing', worker_id = ?, claimed_at = ? "
                f"WHERE id IN ({placeholders}) AND status = 'pending'",
                (worker_id, now, *ids),
            )
            full_rows = conn.execute(
                f"SELECT * FROM tournament_pairing_queue "
                f"WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        row_by_id = {r["id"]: r for r in full_rows}
        return [
            ClaimedPairing(
                id=row["id"], round_id=row["round_id"],
                entry_a_id=row["entry_a_id"], entry_b_id=row["entry_b_id"],
                games_target=row["games_target"], worker_id=row["worker_id"],
                status=row["status"], enqueued_epoch=row["enqueued_epoch"],
            )
            for row in (row_by_id[i] for i in ids)
        ]
    finally:
        conn.close()


def complete_claim(
    conn: sqlite3.Connection, claim: ClaimedPairing, *, status: Literal["done", "failed"] = "done",
) -> bool:
    """Finish only the caller's still-playing pairing, inside its result transaction."""
    return conn.execute(
        "UPDATE tournament_pairing_queue SET status = ?, completed_at = ? "
        "WHERE id = ? AND status = 'playing' AND worker_id = ?",
        (status, _now_iso(), claim.id, claim.worker_id),
    ).rowcount == 1


def release_pairings(
    db_path: str, claims: list[ClaimedPairing], *, status: Literal["pending", "failed"],
) -> None:
    """Return unrated work or report a simulation failure without touching a new owner."""
    with closing(_connect(db_path)) as conn, conn:
        _begin_write(conn, "release tournament pairings")
        if status == "pending":
            conn.executemany(
                "UPDATE tournament_pairing_queue SET status = 'pending', worker_id = NULL, claimed_at = NULL "
                "WHERE id = ? AND status = 'playing' AND worker_id = ?",
                ((claim.id, claim.worker_id) for claim in claims),
            )
        else:
            for claim in claims:
                complete_claim(conn, claim, status="failed")


def mark_pairing_done(
    db_path: str, pairing_id: int, *, status: str = "done",
) -> None:
    """Mark a pairing as 'done', 'failed', or 'expired'. Sets completed_at."""
    if status not in ("done", "failed", "expired"):
        raise ValueError(f"invalid status: {status!r}")
    now = _now_iso()
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE tournament_pairing_queue "
                "SET status = ?, completed_at = ? WHERE id = ?",
                (status, now, pairing_id),
            )
    finally:
        conn.close()


def get_round_status(db_path: str, round_id: int) -> dict[str, int]:
    """Return {status: count} for a given round."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT status, COUNT(*) as n FROM tournament_pairing_queue "
            "WHERE round_id = ? GROUP BY status",
            (round_id,),
        ).fetchall()
        return {r["status"]: r["n"] for r in rows}
    finally:
        conn.close()


def get_active_queue_depth(db_path: str) -> int:
    """Count pending + playing pairings across all rounds."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) as n FROM tournament_pairing_queue "
            "WHERE status IN ('pending', 'playing')"
        ).fetchone()
        return int(row["n"])
    finally:
        conn.close()


def _worker_alive(pid: int | None, last_seen: str) -> bool:
    """A slow game or delayed heartbeat is not evidence of a dead local worker."""
    if pid is None or pid <= 0:
        return False
    if sys.platform == "linux":
        # A recycled PID (notably after reboot) or an unreaped zombie also
        # passes kill(0). /proc stat fields 3 and 22 follow the parenthesized
        # command, which can itself contain spaces and parentheses.
        try:
            fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        except (FileNotFoundError, PermissionError):
            pass  # procfs may be hidden; check the PID below.
        else:
            boot = time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
            started = boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
            # Heartbeats are stored at whole-second precision.
            return fields[0] != b"Z" and int(started) <= datetime.fromisoformat(last_seen).timestamp()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def _recovery_transaction(db_path: str) -> Iterator[sqlite3.Connection]:
    with closing(_connect(db_path)) as conn, conn:
        # Standalone workers can restart against a pre-gauntlet DB before
        # the trainer has called init_db. Only install additive queue DDL.
        conn.executescript(DDL)
        # No other worker may register, claim or finish between the liveness
        # check and the updates to both queues.
        _begin_write(conn, "tournament worker recovery", attempts=3)
        yield conn


def _requeue_interrupted(conn: sqlite3.Connection, worker_id: str | None = None) -> int:
    owners = conn.execute(
        "SELECT owner.worker_id, h.pid, h.last_seen FROM ("
        "SELECT worker_id FROM tournament_pairing_queue WHERE status = 'playing' "
        "UNION SELECT worker_id FROM tournament_gauntlet_queue WHERE status = 'playing'"
        ") AS owner LEFT JOIN tournament_worker_heartbeat h USING (worker_id) "
        "WHERE ? IS NULL OR owner.worker_id = ?",
        (worker_id, worker_id),
    )
    interrupted = [r["worker_id"] for r in owners if not _worker_alive(r["pid"], r["last_seen"])]
    if not interrupted:
        return 0
    placeholders = ",".join("?" for _ in interrupted)
    count = 0
    for table in ("tournament_pairing_queue", "tournament_gauntlet_queue"):
        count += conn.execute(
            f"UPDATE {table} SET status = 'pending', worker_id = NULL, claimed_at = NULL "
            f"WHERE status = 'playing' AND worker_id IN ({placeholders})",
            interrupted,
        ).rowcount
    return count


def reset_stale_playing(
    db_path: str, *, worker_id: str | None = None,
) -> int:
    """Requeue interrupted pairings and gauntlets, optionally for just one worker."""
    with _recovery_transaction(db_path) as conn:
        return _requeue_interrupted(conn, worker_id)


def register_worker(db_path: str, *, worker_id: str, pid: int, device: str) -> int:
    """Recover all abandoned work before publishing this worker's first heartbeat."""
    with _recovery_transaction(db_path) as conn:
        previous = conn.execute(
            "SELECT pid, last_seen FROM tournament_worker_heartbeat WHERE worker_id = ?",
            (worker_id,),
        ).fetchone()
        if previous and previous["pid"] != pid and _worker_alive(previous["pid"], previous["last_seen"]):
            raise RuntimeError(f"Tournament worker {worker_id} is already running (pid {previous['pid']})")
        # A smaller pool may never start a replacement with the old owner's ID.
        count = _requeue_interrupted(conn)
        _upsert_heartbeat(conn, worker_id, pid, device, 0)
        return count


# ── Historical gauntlets ─────────────────────────────────────────────


def gauntlet_scheduled(conn: sqlite3.Connection, epoch: int) -> bool:
    """Check under the trainer's writer reservation, before creating a checkpoint."""
    return conn.execute(
        "SELECT 1 FROM tournament_gauntlet_queue WHERE epoch = ? "
        "UNION ALL SELECT 1 FROM gauntlet_results WHERE epoch = ? LIMIT 1",
        (epoch, epoch),
    ).fetchone() is not None


def enqueue_gauntlet(
    conn: sqlite3.Connection, *, epoch: int, learner_entry_id: int,
    games_per_matchup: int, num_slots: int,
) -> None:
    """Pin the learner and slot assignments in the trainer's snapshot transaction."""
    conn.execute(
        "INSERT INTO tournament_gauntlet_queue (epoch, learner_entry_id, games_per_matchup) "
        "VALUES (?, ?, ?)",
        (epoch, learner_entry_id, games_per_matchup),
    )
    conn.execute(
        "INSERT INTO tournament_gauntlet_slots "
        "(epoch, slot_index, historical_entry_id, target_epoch, actual_epoch, selection_mode) "
        "SELECT ?, slot_index, entry_id, target_epoch, actual_epoch, selection_mode "
        "FROM historical_library WHERE slot_index < ? AND entry_id IS NOT NULL",
        (epoch, num_slots),
    )


def claim_next_gauntlet(db_path: str, *, worker_id: str) -> ClaimedGauntlet | None:
    """Claim a whole benchmark, never subject to round-robin staleness or depth.

    An earlier learner may be a later benchmark's anchor, so only one
    benchmark may update historical Elo at a time. After a restart, only
    replay slots whose result and Elo update did not commit.
    """
    conn = _connect(db_path)
    try:
        with conn:
            # Avoid reserving the writer on every idle poll behind a long
            # benchmark. Recheck under the reservation to close the race.
            if conn.execute(
                "SELECT 1 FROM tournament_gauntlet_queue WHERE status = 'playing' LIMIT 1"
            ).fetchone() is not None:
                return None
            if not _begin_claim(conn, "tournament_gauntlet_queue"):
                return None
            row = conn.execute(
                "UPDATE tournament_gauntlet_queue "
                "SET status = 'playing', worker_id = ?, claimed_at = ? "
                "WHERE epoch = (SELECT epoch FROM tournament_gauntlet_queue "
                "WHERE status = 'pending' ORDER BY epoch LIMIT 1) "
                "AND NOT EXISTS (SELECT 1 FROM tournament_gauntlet_queue WHERE status = 'playing') "
                "RETURNING epoch, learner_entry_id, games_per_matchup",
                (worker_id, _now_iso()),
            ).fetchone()
            if row is None:
                return None
            slots = conn.execute(
                "SELECT slot_index, historical_entry_id AS entry_id, "
                "target_epoch, actual_epoch, selection_mode "
                "FROM tournament_gauntlet_slots s WHERE epoch = ? AND NOT EXISTS ("
                "SELECT 1 FROM gauntlet_results r WHERE r.epoch = s.epoch "
                "AND r.entry_id = ? AND r.historical_slot = s.slot_index) "
                "ORDER BY slot_index",
                (row["epoch"], row["learner_entry_id"]),
            )
            return ClaimedGauntlet(
                epoch=row["epoch"], learner_entry_id=row["learner_entry_id"],
                games_per_matchup=row["games_per_matchup"],
                slots=[dict(slot) for slot in slots],
            )
    finally:
        conn.close()


def finish_gauntlet(
    db_path: str, *, epoch: int, worker_id: str, status: Literal["pending", "done", "failed"],
) -> None:
    """Finish a claim or release it after a graceful interruption."""
    conn = _connect(db_path)
    try:
        with conn:
            _begin_write(conn, "finish historical benchmark")
            if status == "pending":
                conn.execute(
                    "UPDATE tournament_gauntlet_queue "
                    "SET status = 'pending', worker_id = NULL, claimed_at = NULL "
                    "WHERE epoch = ? AND worker_id = ? AND status = 'playing'",
                    (epoch, worker_id),
                )
            else:
                conn.execute(
                    "UPDATE tournament_gauntlet_queue SET status = ?, completed_at = ? "
                    "WHERE epoch = ? AND worker_id = ? AND status = 'playing'",
                    (status, _now_iso(), epoch, worker_id),
                )
    finally:
        conn.close()


# ── Worker heartbeat ─────────────────────────────────────────────────


def _upsert_heartbeat(
    conn: sqlite3.Connection, worker_id: str, pid: int, device: str, pairings_done: int,
) -> None:
    conn.execute(
        "INSERT INTO tournament_worker_heartbeat "
        "(worker_id, pid, device, last_seen, pairings_done) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(worker_id) DO UPDATE SET "
        "pid = excluded.pid, device = excluded.device, "
        "last_seen = excluded.last_seen, "
        "pairings_done = excluded.pairings_done",
        (worker_id, pid, device, _now_iso(), pairings_done),
    )


def write_worker_heartbeat(
    db_path: str, *,
    worker_id: str, pid: int, device: str, pairings_done: int = 0,
) -> None:
    """Upsert a worker heartbeat row. Sets last_seen to now."""
    with closing(_connect(db_path, busy_timeout_ms=TELEMETRY_BUSY_TIMEOUT_MS)) as conn, conn:
        _begin_write(conn, "tournament heartbeat")
        _upsert_heartbeat(conn, worker_id, pid, device, pairings_done)


def get_worker_health(
    db_path: str, *, stale_after_seconds: int = 60,
) -> list[WorkerHealth]:
    """Return workers whose last_seen is newer than now - stale_after_seconds."""
    conn = _connect(db_path)
    try:
        cutoff = datetime.now(timezone.utc).timestamp() - stale_after_seconds
        rows = conn.execute(
            "SELECT * FROM tournament_worker_heartbeat"
        ).fetchall()
        alive = []
        for r in rows:
            try:
                last = datetime.fromisoformat(r["last_seen"]).timestamp()
            except ValueError:
                continue
            if last >= cutoff:
                alive.append(WorkerHealth(
                    worker_id=r["worker_id"], pid=r["pid"],
                    device=r["device"], last_seen=r["last_seen"],
                    pairings_done=r["pairings_done"],
                ))
        return alive
    finally:
        conn.close()


# ── DynamicTrainer single-writer claim ───────────────────────────────


def claim_dynamic_update(
    db_path: str, *, entry_id: int, worker_id: str,
) -> bool:
    """Atomically claim the Dynamic update slot for an entry.

    Returns True if this worker successfully claimed the slot, False if
    another worker already holds it.
    """
    conn = _connect(db_path)
    try:
        with conn:
            cur = conn.execute(
                "UPDATE league_entries SET dynamic_update_worker = ? "
                "WHERE id = ? AND dynamic_update_worker IS NULL",
                (worker_id, entry_id),
            )
            return cur.rowcount == 1
    finally:
        conn.close()


def release_dynamic_update(
    db_path: str, *, entry_id: int, worker_id: str,
) -> None:
    """Release the Dynamic update claim. No-op if held by a different worker."""
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE league_entries SET dynamic_update_worker = NULL "
                "WHERE id = ? AND dynamic_update_worker = ?",
                (entry_id, worker_id),
            )
    finally:
        conn.close()
