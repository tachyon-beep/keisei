"""Tournament pairing queue + worker heartbeat tables — concurrent-worker scheduling.

Queue mutations run in the league writer's transaction or, for standalone
library callers, a local transaction. Idle workers only read the queue.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from keisei.db import writer
from keisei.db._connection import WriterBusy, _begin_claim, _begin_write, _connect
from keisei.db.telemetry import WORKER_HEARTBEAT_DDL, connect_telemetry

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
""" + WORKER_HEARTBEAT_DDL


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


_RECOVERY_OPERATIONS = ("queue.register_worker", "queue.reset_stale_playing")


def _queue_write(db_path: str, operation: str, **payload: Any) -> Any:
    if writer.writer_active(db_path):
        if operation in _RECOVERY_OPERATIONS:
            # A worker can submit a result *behind* this sweep, then die before
            # it runs. Only owners already dead before enqueue are safe to
            # recover: their final submissions are necessarily ahead of us.
            with closing(_connect(db_path)) as conn:
                payload["dead_before_enqueue"] = {
                    row["worker_id"]: row["pid"]
                    for row in conn.execute("SELECT worker_id, pid, last_seen FROM tournament_worker_heartbeat")
                    if not _worker_alive(row["pid"], row["last_seen"])
                }
        return writer.submit(db_path, operation, payload)
    with closing(_connect(db_path)) as conn, conn:
        attempts = 3 if operation in _RECOVERY_OPERATIONS or operation == "queue.enqueue_pairings" else 1
        _begin_write(conn, operation, attempts=attempts)
        return apply_queue_job(conn, operation, payload)


def _queue_claim(db_path: str, operation: str, **payload: Any) -> Any:
    """Avoid both the writer reservation and a durable request on an idle poll."""
    table: Literal["tournament_pairing_queue", "tournament_gauntlet_queue"] = (
        "tournament_gauntlet_queue" if operation == "queue.claim_next_gauntlet" else "tournament_pairing_queue"
    )
    with closing(_connect(db_path)) as conn, conn:
        if table == "tournament_gauntlet_queue" and conn.execute(
            "SELECT 1 FROM tournament_gauntlet_queue WHERE status = 'playing' LIMIT 1"
        ).fetchone() is not None:
            return None
        if not writer.writer_active(db_path):
            if not _begin_claim(conn, table):
                return None
            return apply_queue_job(conn, operation, payload)
        # This is only a hint: the writer reselects under BEGIN IMMEDIATE.
        if conn.execute(f"SELECT 1 FROM {table} WHERE status = 'pending' LIMIT 1").fetchone() is None:
            return None
    try:
        return writer.submit(db_path, operation, payload)
    except WriterBusy:
        # As with _begin_claim, a declined reservation left the work pending.
        # An ambiguous acknowledgement must still propagate to the owner.
        return None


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
    _queue_write(
        db_path, "queue.enqueue_pairings", round_id=round_id, epoch=epoch,
        pairings=pairings, priorities=priorities,
    )


def _enqueue_pairings(
    conn: sqlite3.Connection, *, round_id: int, epoch: int,
    pairings: list[tuple[int, int, int]], priorities: list[float] | None = None,
) -> None:
    if priorities is not None and len(priorities) != len(pairings):
        raise ValueError("priorities length must match pairings length")
    conn.executemany(
        "INSERT INTO tournament_pairing_queue "
        "(round_id, entry_a_id, entry_b_id, games_target, priority, enqueued_epoch, status) "
        "VALUES (?, ?, ?, ?, ?, ?, 'pending')",
        (
            (round_id, a, b, games, priorities[i] if priorities is not None else 0.0, epoch)
            for i, (a, b, games) in enumerate(pairings)
        ),
    )


def claim_next_pairing(
    db_path: str, *, worker_id: str,
) -> ClaimedPairing | None:
    """Atomically claim the highest-priority pending pairing, if any."""
    row = _queue_claim(db_path, "queue.claim_next_pairing", worker_id=worker_id)
    return ClaimedPairing(**row) if row is not None else None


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
    rows = _queue_claim(
        db_path, "queue.claim_next_pairings_batch", worker_id=worker_id, limit=limit,
        current_epoch=current_epoch, max_staleness_epochs=max_staleness_epochs,
    )
    return [ClaimedPairing(**row) for row in rows] if rows else []


def _claim_pairings(
    conn: sqlite3.Connection, worker_id: str, limit: int, stale_cutoff: int | None = None,
) -> list[dict[str, Any]]:
    now = _now_iso()
    if stale_cutoff is not None:
        conn.execute(
            "UPDATE tournament_pairing_queue SET status = 'expired', completed_at = ? "
            "WHERE status = 'pending' AND enqueued_epoch < ?",
            (now, stale_cutoff),
        )
    # The reservation protects this order through the UPDATEs; RETURNING
    # alone would not preserve priority order.
    claims = [
        dict(row, worker_id=worker_id, status="playing")
        for row in conn.execute(
            "SELECT id, round_id, entry_a_id, entry_b_id, games_target, enqueued_epoch "
            "FROM tournament_pairing_queue WHERE status = 'pending' "
            "ORDER BY priority DESC, id ASC LIMIT ?",
            (limit,),
        )
    ]
    if claims:
        conn.executemany(
            "UPDATE tournament_pairing_queue SET status = 'playing', worker_id = ?, claimed_at = ? "
            "WHERE id = ? AND status = 'pending'",
            ((worker_id, now, claim["id"]) for claim in claims),
        )
    return claims


_OWNED_PAIRING = (
    "WHERE id = :id AND status = 'playing' AND worker_id = :worker_id "
    "AND round_id = :round_id AND enqueued_epoch = :enqueued_epoch "
    "AND entry_a_id = :entry_a_id AND entry_b_id = :entry_b_id AND games_target = :games_target"
)


def complete_claim(
    conn: sqlite3.Connection, claim: ClaimedPairing, *, status: Literal["done", "failed"] = "done",
) -> bool:
    """Finish only the caller's still-playing pairing, inside its result transaction."""
    return conn.execute(
        "UPDATE tournament_pairing_queue SET status = :status, completed_at = :completed_at " + _OWNED_PAIRING,
        {**vars(claim), "status": status, "completed_at": _now_iso()},
    ).rowcount == 1


def release_pairings(
    db_path: str, claims: list[ClaimedPairing], *, status: Literal["pending", "failed"],
) -> None:
    """Return unrated work or report a simulation failure without touching a new owner."""
    if claims:
        _queue_write(db_path, "queue.release_pairings", claims=[vars(c) for c in claims], status=status)


def _release_pairings(
    conn: sqlite3.Connection, *, claims: list[dict[str, Any]], status: Literal["pending", "failed"],
) -> None:
    if status == "pending":
        conn.executemany(
            "UPDATE tournament_pairing_queue SET status = 'pending', worker_id = NULL, claimed_at = NULL "
            + _OWNED_PAIRING,
            claims,
        )
    elif status == "failed":
        now = _now_iso()
        conn.executemany(
            "UPDATE tournament_pairing_queue SET status = 'failed', completed_at = :completed_at " + _OWNED_PAIRING,
            ({**claim, "completed_at": now} for claim in claims),
        )
    else:
        raise ValueError(f"invalid status: {status!r}")


def mark_pairing_done(
    db_path: str, pairing_id: int, *, status: str = "done",
) -> None:
    """Mark a pairing as 'done', 'failed', or 'expired'. Sets completed_at."""
    _queue_write(db_path, "queue.mark_pairing_done", pairing_id=pairing_id, status=status)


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


def _requeue_interrupted(
    conn: sqlite3.Connection, worker_id: str | None = None, *, dead_before_enqueue: dict[str, int] | None = None,
) -> int:
    owners = conn.execute(
        "SELECT owner.worker_id, h.pid, h.last_seen FROM ("
        "SELECT worker_id FROM tournament_pairing_queue WHERE status = 'playing' "
        "UNION SELECT worker_id FROM tournament_gauntlet_queue WHERE status = 'playing'"
        ") AS owner LEFT JOIN tournament_worker_heartbeat h USING (worker_id) "
        "WHERE ? IS NULL OR owner.worker_id = ?",
        (worker_id, worker_id),
    )
    interrupted = [
        r["worker_id"] for r in owners
        if (dead_before_enqueue is None or dead_before_enqueue.get(r["worker_id"]) == r["pid"])
        and not _worker_alive(r["pid"], r["last_seen"])
    ]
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
    return int(_queue_write(db_path, "queue.reset_stale_playing", worker_id=worker_id))


def register_worker(db_path: str, *, worker_id: str, pid: int, device: str) -> int:
    """Recover abandoned work and register the client PID as the durable owner."""
    return int(_queue_write(db_path, "queue.register_worker", worker_id=worker_id, pid=pid, device=device))


def _register_worker(
    conn: sqlite3.Connection, *, worker_id: str, pid: int, device: str, dead_before_enqueue: dict[str, int] | None = None,
) -> int:
    previous = conn.execute(
        "SELECT pid, last_seen FROM tournament_worker_heartbeat WHERE worker_id = ?",
        (worker_id,),
    ).fetchone()
    if previous and previous["pid"] != pid and (
        (dead_before_enqueue is not None and dead_before_enqueue.get(worker_id) != previous["pid"])
        or _worker_alive(previous["pid"], previous["last_seen"])
    ):
        raise RuntimeError(f"Tournament worker {worker_id} is already running (pid {previous['pid']})")
    # A smaller pool may never start a replacement with the old owner's ID.
    count = _requeue_interrupted(conn, dead_before_enqueue=dead_before_enqueue)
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
    row = _queue_claim(db_path, "queue.claim_next_gauntlet", worker_id=worker_id)
    return ClaimedGauntlet(**row) if row is not None else None


def _claim_next_gauntlet(conn: sqlite3.Connection, *, worker_id: str) -> dict[str, Any] | None:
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
    return dict(row, slots=[dict(slot) for slot in slots])


def finish_gauntlet(
    db_path: str, *, epoch: int, worker_id: str, status: Literal["pending", "done", "failed"],
) -> None:
    """Finish a claim or release it after a graceful interruption."""
    _queue_write(db_path, "queue.finish_gauntlet", epoch=epoch, worker_id=worker_id, status=status)


def _finish_gauntlet(
    conn: sqlite3.Connection, *, epoch: int, worker_id: str, status: Literal["pending", "done", "failed"],
) -> None:
    if status == "pending":
        conn.execute(
            "UPDATE tournament_gauntlet_queue "
            "SET status = 'pending', worker_id = NULL, claimed_at = NULL "
            "WHERE epoch = ? AND worker_id = ? AND status = 'playing'",
            (epoch, worker_id),
        )
    elif status in ("done", "failed"):
        conn.execute(
            "UPDATE tournament_gauntlet_queue SET status = ?, completed_at = ? "
            "WHERE epoch = ? AND worker_id = ? AND status = 'playing'",
            (status, _now_iso(), epoch, worker_id),
        )
    else:
        raise ValueError(f"invalid status: {status!r}")


def apply_queue_job(conn: sqlite3.Connection, operation: str, payload: dict[str, Any]) -> Any:
    """Execute one queue command inside the caller's writer transaction."""
    if operation in _RECOVERY_OPERATIONS:
        # Standalone workers may start against a pre-gauntlet DB. Run the
        # additive CREATE statements individually: executescript would commit
        # the caller's transaction before checking and recovering ownership.
        for statement in DDL.strip().removesuffix(";").split(";"):
            conn.execute(statement)
        if operation == "queue.register_worker":
            return _register_worker(conn, **payload)
        return _requeue_interrupted(conn, **payload)

    match operation:
        case "queue.enqueue_pairings":
            _enqueue_pairings(conn, **payload)
        case "queue.claim_next_pairing":
            rows = _claim_pairings(conn, payload["worker_id"], 1)
            return rows[0] if rows else None
        case "queue.claim_next_pairings_batch":
            return _claim_pairings(
                conn, payload["worker_id"], payload["limit"],
                payload["current_epoch"] - payload["max_staleness_epochs"],
            )
        case "queue.release_pairings":
            _release_pairings(conn, **payload)
        case "queue.mark_pairing_done":
            status = payload["status"]
            if status not in ("done", "failed", "expired"):
                raise ValueError(f"invalid status: {status!r}")
            conn.execute(
                "UPDATE tournament_pairing_queue SET status = ?, completed_at = ? WHERE id = ?",
                (status, _now_iso(), payload["pairing_id"]),
            )
        case "queue.claim_next_gauntlet":
            return _claim_next_gauntlet(conn, **payload)
        case "queue.finish_gauntlet":
            _finish_gauntlet(conn, **payload)
        case "queue.claim_dynamic_update":
            return conn.execute(
                "UPDATE league_entries SET dynamic_update_worker = :worker_id "
                "WHERE id = :entry_id AND dynamic_update_worker IS NULL",
                payload,
            ).rowcount == 1
        case "queue.release_dynamic_update":
            conn.execute(
                "UPDATE league_entries SET dynamic_update_worker = NULL "
                "WHERE id = :entry_id AND dynamic_update_worker = :worker_id",
                payload,
            )
        case _:
            raise ValueError(f"Unknown queue operation: {operation!r}")
    return None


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
    """Refresh the display sample only. Ownership is established by register_worker."""
    with closing(connect_telemetry(db_path)) as conn, conn:
        _begin_write(conn, "tournament heartbeat")
        _upsert_heartbeat(conn, worker_id, pid, device, pairings_done)


def get_worker_health(
    db_path: str, *, stale_after_seconds: int = 60,
) -> list[WorkerHealth]:
    """Return workers whose last_seen is newer than now - stale_after_seconds."""
    conn = connect_telemetry(db_path)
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
    return bool(_queue_write(db_path, "queue.claim_dynamic_update", entry_id=entry_id, worker_id=worker_id))


def release_dynamic_update(
    db_path: str, *, entry_id: int, worker_id: str,
) -> None:
    """Release the Dynamic update claim. No-op if held by a different worker."""
    _queue_write(db_path, "queue.release_dynamic_update", entry_id=entry_id, worker_id=worker_id)
