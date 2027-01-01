"""Tests for tournament pairing queue, worker heartbeat, and dynamic claim ops."""

from __future__ import annotations

import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from keisei.db import SCHEMA_VERSION, _connect, init_db
from keisei.db._connection import WriterBusy
from keisei.db.telemetry import telemetry_path
from keisei.db.tournament_queue import (
    ClaimedPairing,
    apply_queue_job,
    claim_dynamic_update,
    claim_next_gauntlet,
    claim_next_pairing,
    claim_next_pairings_batch,
    complete_claim,
    enqueue_gauntlet,
    enqueue_pairings,
    finish_gauntlet,
    get_active_queue_depth,
    get_round_status,
    get_worker_health,
    mark_pairing_done,
    register_worker,
    release_dynamic_update,
    release_pairings,
    reset_stale_playing,
    write_worker_heartbeat,
)
from keisei.db.writer import writer_session


@pytest.fixture
def db(tmp_path: Path) -> str:
    path = str(tmp_path / "test.db")
    init_db(path)
    return path


def _seed_entries(db: str, n: int = 3) -> list[int]:
    """Insert minimal league_entries rows and return their IDs."""
    conn = _connect(db)
    try:
        ids = []
        for i in range(n):
            cur = conn.execute(
                "INSERT INTO league_entries "
                "(display_name, architecture, model_params, "
                "checkpoint_path, elo_rating, created_epoch, "
                "games_played, created_at, flavour_facts, "
                "role, status, update_count) "
                "VALUES (?, 'resnet', '{}', ?, 1000.0, ?, 0, "
                "'2026-01-01', '[]', 'dynamic', 'active', 0)",
                (f"entry{i}", f"/p/{i}.pt", i),
            )
            ids.append(cur.lastrowid)
        conn.commit()
        return ids
    finally:
        conn.close()


def test_busy_inbox_defers_claim_without_losing_the_pairing(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = _seed_entries(db, 2)
    enqueue_pairings(db, round_id=1, epoch=1, pairings=[(a, b, 2)])

    def busy(*args: object, **kwargs: object) -> None:
        raise WriterBusy("inbox reservation declined")

    with writer_session(db):
        with monkeypatch.context() as patch:
            patch.setattr("keisei.db.writer._begin_write", busy)
            assert claim_next_pairings_batch(db, worker_id="w", limit=2, current_epoch=1, max_staleness_epochs=5) == []
        claim = claim_next_pairing(db, worker_id="w")
        assert claim is not None and (claim.entry_a_id, claim.entry_b_id) == (a, b)


# ── Schema tests ─────────────────────────────────────────────────────


class TestTournamentQueueSchema:
    def test_schema_version_matches_constant(self, db: str) -> None:
        conn = _connect(db)
        try:
            row = conn.execute("SELECT version FROM schema_version").fetchone()
            assert row["version"] == SCHEMA_VERSION
        finally:
            conn.close()

    def test_pairing_queue_table_exists(self, db: str) -> None:
        conn = _connect(db)
        try:
            conn.execute(
                "SELECT id, round_id, entry_a_id, entry_b_id, games_target, "
                "status, worker_id, claimed_at, completed_at, enqueued_epoch, "
                "priority FROM tournament_pairing_queue LIMIT 0"
            )
        finally:
            conn.close()

    def test_pairing_queue_indexes_exist(self, db: str) -> None:
        conn = _connect(db)
        try:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' "
                "AND tbl_name='tournament_pairing_queue'"
            ).fetchall()
            names = {r["name"] for r in rows}
            assert "idx_pairing_queue_pending" in names
            assert "idx_pairing_queue_round" in names
        finally:
            conn.close()

    def test_worker_heartbeat_table_exists(self, db: str) -> None:
        conn = _connect(db)
        try:
            conn.execute(
                "SELECT worker_id, pid, device, last_seen, "
                "pairings_done FROM tournament_worker_heartbeat LIMIT 0"
            )
        finally:
            conn.close()

    def test_league_entries_has_dynamic_update_worker(self, db: str) -> None:
        conn = _connect(db)
        try:
            cols = {
                r["name"] for r in conn.execute(
                    "PRAGMA table_info(league_entries)"
                ).fetchall()
            }
            assert "dynamic_update_worker" in cols
        finally:
            conn.close()


# ── Pairing queue ops ────────────────────────────────────────────────


class TestPairingQueueOps:
    def test_enqueue_inserts_rows(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        conn = _connect(db)
        try:
            rows = conn.execute(
                "SELECT * FROM tournament_pairing_queue ORDER BY id"
            ).fetchall()
            assert len(rows) == 2
            assert rows[0]["round_id"] == 1
            assert rows[0]["status"] == "pending"
            assert rows[0]["games_target"] == 3
            assert rows[0]["enqueued_epoch"] == 5
        finally:
            conn.close()

    def test_enqueue_empty_is_noop(self, db: str) -> None:
        enqueue_pairings(db, round_id=1, epoch=0, pairings=[])
        assert get_active_queue_depth(db) == 0

    def test_enqueue_with_priorities(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
            priorities=[1.0, 5.0],
        )
        claimed = claim_next_pairing(db, worker_id="w0")
        assert claimed is not None
        assert claimed.entry_a_id == ids[0]
        assert claimed.entry_b_id == ids[2]

    def test_claim_returns_one(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        claimed = claim_next_pairing(db, worker_id="w0")
        assert claimed is not None
        assert claimed.worker_id == "w0"
        assert claimed.status == "playing"
        claimed2 = claim_next_pairing(db, worker_id="w1")
        assert claimed2 is not None
        assert claimed2.id != claimed.id
        assert claim_next_pairing(db, worker_id="w2") is None

    def test_claim_is_atomic_under_concurrent_workers(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 1) for _ in range(100)],
        )
        claimed_by: dict[str, list[int]] = {f"w{i}": [] for i in range(4)}
        lock = threading.Lock()

        def worker_loop(wid: str) -> None:
            while True:
                claim = claim_next_pairing(db, worker_id=wid)
                if claim is None:
                    return
                with lock:
                    claimed_by[wid].append(claim.id)

        threads = [threading.Thread(target=worker_loop, args=(w,)) for w in claimed_by]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        all_ids = [i for lst in claimed_by.values() for i in lst]
        assert len(all_ids) == 100
        assert len(set(all_ids)) == 100

    def test_mark_done_updates_status(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(ids[0], ids[1], 3)])
        claim = claim_next_pairing(db, worker_id="w0")
        assert claim is not None
        mark_pairing_done(db, claim.id, status="done")
        conn = _connect(db)
        try:
            row = conn.execute(
                "SELECT status, completed_at FROM tournament_pairing_queue WHERE id = ?",
                (claim.id,),
            ).fetchone()
            assert row["status"] == "done"
            assert row["completed_at"] is not None
        finally:
            conn.close()

    def test_mark_done_rejects_invalid_status(self, db: str) -> None:
        with pytest.raises(ValueError, match="invalid status"):
            mark_pairing_done(db, 1, status="nonsense")

    def test_get_round_status(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=7, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3), (ids[1], ids[2], 3)],
        )
        claim = claim_next_pairing(db, worker_id="w0")
        assert claim is not None
        mark_pairing_done(db, claim.id, status="done")
        claim2 = claim_next_pairing(db, worker_id="w0")
        assert claim2 is not None
        status = get_round_status(db, round_id=7)
        assert status == {"pending": 1, "playing": 1, "done": 1}

    def test_get_active_queue_depth(self, db: str) -> None:
        ids = _seed_entries(db)
        assert get_active_queue_depth(db) == 0
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 1) for _ in range(5)],
        )
        assert get_active_queue_depth(db) == 5
        claim = claim_next_pairing(db, worker_id="w0")
        assert claim is not None
        assert get_active_queue_depth(db) == 5
        mark_pairing_done(db, claim.id, status="done")
        assert get_active_queue_depth(db) == 4

    def test_reset_stale_playing_by_worker(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(db, round_id=1, epoch=0, pairings=[(ids[0], ids[1], 1)])
        claim = claim_next_pairing(db, worker_id="w0")
        assert claim is not None
        reset_count = reset_stale_playing(db, worker_id="w0")
        assert reset_count == 1
        reclaimed = claim_next_pairing(db, worker_id="w1")
        assert reclaimed is not None
        assert reclaimed.worker_id == "w1"

    def test_reset_stale_playing_all(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 1), (ids[0], ids[2], 1)],
        )
        claim_next_pairing(db, worker_id="w0")
        claim_next_pairing(db, worker_id="w1")
        reset_count = reset_stale_playing(db)
        assert reset_count == 2
        assert get_active_queue_depth(db) == 2


def _enqueue_benchmarks(db: str) -> None:
    later, earlier = _seed_entries(db, 2)
    with closing(_connect(db)) as conn, conn:
        for epoch, learner in ((10, later), (5, earlier)):
            enqueue_gauntlet(conn, epoch=epoch, learner_entry_id=learner, games_per_matchup=4, num_slots=1)
    enqueue_pairings(db, round_id=1, epoch=5, pairings=[(earlier, later, 1)])


def test_gauntlets_serialize_in_epoch_order_without_blocking_pairings(db: str) -> None:
    _enqueue_benchmarks(db)
    ready = threading.Barrier(2)

    def claim(worker_id: str) -> tuple[str, int | None]:
        ready.wait()
        benchmark = claim_next_gauntlet(db, worker_id=worker_id)
        return worker_id, benchmark.epoch if benchmark else None

    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = dict(workers.map(claim, ("a", "b")))
    owner, other = ("a", "b") if claims["a"] else ("b", "a")
    assert claims == {owner: 5, other: None}
    batch = claim_next_pairings_batch(db, worker_id=other, limit=1, current_epoch=5, max_staleness_epochs=1)
    assert len(batch) == 1

    finish_gauntlet(db, epoch=5, worker_id=owner, status="pending")
    resumed = claim_next_gauntlet(db, worker_id=other)
    assert resumed is not None and resumed.epoch == 5
    assert claim_next_gauntlet(db, worker_id=owner) is None
    finish_gauntlet(db, epoch=5, worker_id=other, status="done")
    later = claim_next_gauntlet(db, worker_id=owner)
    assert later is not None and later.epoch == 10


# ── Batch claim ──────────────────────────────────────────────────────


def _read_only(path: str) -> sqlite3.Connection:
    conn = _connect(path)
    conn.execute("PRAGMA query_only = ON")
    return conn


@pytest.mark.parametrize("blocked", [False, True])
def test_idle_polls_need_no_writer(db: str, monkeypatch: pytest.MonkeyPatch, blocked: bool) -> None:
    if blocked:
        _enqueue_benchmarks(db)
        assert claim_next_gauntlet(db, worker_id="busy") is not None
        assert claim_next_pairing(db, worker_id="other") is not None

    monkeypatch.setattr("keisei.db.tournament_queue._connect", _read_only)
    assert claim_next_pairing(db, worker_id="idle") is None
    assert claim_next_gauntlet(db, worker_id="idle") is None
    assert claim_next_pairings_batch(
        db, worker_id="idle", limit=4, current_epoch=5, max_staleness_epochs=10,
    ) == []


class TestBatchClaim:
    def test_completion_requires_the_claimed_pair_and_epoch(self, db: str) -> None:
        a, b, c = _seed_entries(db)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 1)])
        claim = claim_next_pairing(db, worker_id="owner")
        assert claim is not None
        with closing(_connect(db)) as conn, conn:
            assert not complete_claim(conn, replace(claim, entry_b_id=c))
            assert not complete_claim(conn, replace(claim, enqueued_epoch=6))
            assert complete_claim(conn, claim)
        assert get_round_status(db, 1) == {"done": 1}

    @pytest.mark.parametrize("status", ["pending", "failed"])
    def test_late_cleanup_never_reopens_completed_or_reassigned_jobs(self, db: str, status: str) -> None:
        a, b = _seed_entries(db, 2)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 1), (a, b, 1)])
        old = claim_next_pairings_batch(db, worker_id="old", limit=2, current_epoch=5, max_staleness_epochs=1)
        mark_pairing_done(db, old[0].id)
        release_pairings(db, old, status="pending")
        new = claim_next_pairing(db, worker_id="new")
        assert new is not None and new.id == old[1].id
        release_pairings(db, old, status=status)
        assert get_round_status(db, 1) == {"done": 1, "playing": 1}
        with closing(_connect(db)) as conn:
            assert conn.execute("SELECT worker_id FROM tournament_pairing_queue WHERE id=?", (new.id,)).fetchone()[0] == "new"

    def test_empty_queue_returns_empty_list(self, db: str) -> None:
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=8,
            current_epoch=0, max_staleness_epochs=50,
        )
        assert batch == []

    def test_returns_up_to_limit(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 3) for _ in range(10)],
        )
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=4,
            current_epoch=0, max_staleness_epochs=50,
        )
        assert len(batch) == 4
        for claim in batch:
            assert isinstance(claim, ClaimedPairing)
            assert claim.worker_id == "w0"
            assert claim.status == "playing"

    def test_marks_claimed_rows_as_playing(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 3) for _ in range(4)],
        )
        claim_next_pairings_batch(
            db, worker_id="w0", limit=2,
            current_epoch=0, max_staleness_epochs=50,
        )
        status = get_round_status(db, round_id=1)
        assert status == {"pending": 2, "playing": 2}

    def test_returns_fewer_than_limit_when_queue_short(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=8,
            current_epoch=0, max_staleness_epochs=50,
        )
        assert len(batch) == 2

    def test_claims_highest_priority_first(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[
                (ids[0], ids[1], 3),
                (ids[0], ids[2], 3),
                (ids[1], ids[2], 3),
            ],
            priorities=[1.0, 5.0, 3.0],
        )
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=2,
            current_epoch=0, max_staleness_epochs=50,
        )
        assert len(batch) == 2
        # Priority order: 5.0 then 3.0
        assert batch[0].entry_a_id == ids[0] and batch[0].entry_b_id == ids[2]
        assert batch[1].entry_a_id == ids[1] and batch[1].entry_b_id == ids[2]

    def test_successive_calls_are_disjoint(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 1) for _ in range(6)],
        )
        b1 = claim_next_pairings_batch(
            db, worker_id="w0", limit=3,
            current_epoch=0, max_staleness_epochs=50,
        )
        b2 = claim_next_pairings_batch(
            db, worker_id="w1", limit=3,
            current_epoch=0, max_staleness_epochs=50,
        )
        b3 = claim_next_pairings_batch(
            db, worker_id="w2", limit=3,
            current_epoch=0, max_staleness_epochs=50,
        )
        all_ids = {c.id for c in b1} | {c.id for c in b2} | {c.id for c in b3}
        assert len(b1) == 3
        assert len(b2) == 3
        assert len(b3) == 0
        assert len(all_ids) == 6

    def test_expires_stale_pairings_and_excludes_them(self, db: str) -> None:
        ids = _seed_entries(db)
        # Two fresh (epoch=100), two stale (epoch=10); current=100, max_stale=50
        enqueue_pairings(
            db, round_id=1, epoch=10,
            pairings=[(ids[0], ids[1], 1), (ids[0], ids[2], 1)],
        )
        enqueue_pairings(
            db, round_id=2, epoch=100,
            pairings=[(ids[1], ids[2], 1), (ids[0], ids[1], 1)],
        )
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=8,
            current_epoch=100, max_staleness_epochs=50,
        )
        # Only the 2 fresh pairings come back
        assert len(batch) == 2
        for claim in batch:
            assert claim.enqueued_epoch == 100
        # Stale ones are marked expired, not pending
        conn = _connect(db)
        try:
            counts = {
                r["status"]: r["n"] for r in conn.execute(
                    "SELECT status, COUNT(*) as n FROM tournament_pairing_queue "
                    "GROUP BY status"
                ).fetchall()
            }
        finally:
            conn.close()
        assert counts.get("expired", 0) == 2
        assert counts.get("playing", 0) == 2
        assert counts.get("pending", 0) == 0

    def test_staleness_boundary_is_inclusive_upper(self, db: str) -> None:
        # current - enqueued == max_staleness_epochs should still be fresh.
        # Exceeding by 1 should expire.
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=50,
            pairings=[(ids[0], ids[1], 1)],  # age == 50 at current=100
        )
        enqueue_pairings(
            db, round_id=2, epoch=49,
            pairings=[(ids[0], ids[2], 1)],  # age == 51 at current=100
        )
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=8,
            current_epoch=100, max_staleness_epochs=50,
        )
        assert len(batch) == 1
        assert batch[0].enqueued_epoch == 50

    def test_limit_zero_claims_nothing(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 1) for _ in range(3)],
        )
        batch = claim_next_pairings_batch(
            db, worker_id="w0", limit=0,
            current_epoch=0, max_staleness_epochs=50,
        )
        assert batch == []
        # Pending rows are untouched
        assert get_active_queue_depth(db) == 3

    def test_concurrent_batch_claims_are_disjoint(self, db: str) -> None:
        ids = _seed_entries(db)
        enqueue_pairings(
            db, round_id=1, epoch=0,
            pairings=[(ids[0], ids[1], 1) for _ in range(200)],
        )
        claimed_by: dict[str, list[int]] = {f"w{i}": [] for i in range(4)}
        lock = threading.Lock()

        def worker_loop(wid: str) -> None:
            while True:
                batch = claim_next_pairings_batch(
                    db, worker_id=wid, limit=7,
                    current_epoch=0, max_staleness_epochs=50,
                )
                if not batch:
                    return
                with lock:
                    claimed_by[wid].extend(c.id for c in batch)

        threads = [threading.Thread(target=worker_loop, args=(w,)) for w in claimed_by]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        all_ids = [i for lst in claimed_by.values() for i in lst]
        assert len(all_ids) == 200
        assert len(set(all_ids)) == 200

    def test_negative_limit_raises(self, db: str) -> None:
        with pytest.raises(ValueError, match="limit"):
            claim_next_pairings_batch(
                db, worker_id="w0", limit=-1,
                current_epoch=0, max_staleness_epochs=50,
            )


# ── Worker heartbeat ─────────────────────────────────────────────────


class TestWorkerHeartbeat:
    def test_registration_and_recovery_rollback_with_the_command(self, db: str) -> None:
        _enqueue_benchmarks(db)
        assert claim_next_pairing(db, worker_id="gone") is not None
        assert claim_next_gauntlet(db, worker_id="gone") is not None
        with closing(_connect(db)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            recovered = apply_queue_job(
                conn, "queue.register_worker", {"worker_id": "new", "pid": os.getpid(), "device": "cpu"},
            )
            assert recovered == 2
            conn.rollback()
            assert conn.execute("SELECT pid FROM tournament_worker_heartbeat").fetchone() is None
        assert get_round_status(db, 1) == {"playing": 1}
        assert claim_next_gauntlet(db, worker_id="other") is None

    def test_writer_recovers_by_client_pid_not_display_heartbeat(
        self, db: str, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _enqueue_benchmarks(db)
        with writer_session(db):
            monkeypatch.setattr("keisei.db.tournament_queue._connect", _read_only)
            register_worker(db, worker_id="live", pid=os.getpid(), device="cpu")
            register_worker(db, worker_id="gone", pid=2**30, device="cpu")
            assert claim_next_pairing(db, worker_id="live") is not None
            benchmark = claim_next_gauntlet(db, worker_id="gone")
            assert benchmark is not None
            # Late display updates must neither steal a live claim nor pin a dead one.
            write_worker_heartbeat(db, worker_id="live", pid=2**30, device="cpu")
            write_worker_heartbeat(db, worker_id="gone", pid=os.getpid(), device="cpu")
            assert reset_stale_playing(db) == 1
            assert get_round_status(db, 1) == {"playing": 1}
            assert claim_next_gauntlet(db, worker_id="live") == benchmark
            finish_gauntlet(db, epoch=benchmark.epoch, worker_id="live", status="done")
        with closing(_connect(db)) as conn:
            assert conn.execute(
                "SELECT pid FROM tournament_worker_heartbeat WHERE worker_id = 'live'",
            ).fetchone()[0] == os.getpid()
            assert conn.execute(
                "SELECT status FROM tournament_gauntlet_queue WHERE epoch = ?", (benchmark.epoch,),
            ).fetchone()[0] == "done"

    def test_duplicate_start_cannot_replace_a_live_owner(self, db: str) -> None:
        a, b = _seed_entries(db, 2)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 3)])
        register_worker(db, worker_id="w0", pid=os.getpid(), device="cpu")
        assert claim_next_pairing(db, worker_id="w0") is not None
        with pytest.raises(RuntimeError, match="already running"):
            register_worker(db, worker_id="w0", pid=2**30, device="cpu")
        assert reset_stale_playing(db, worker_id="w0") == 0
        assert get_round_status(db, 1) == {"playing": 1}

    def test_write_and_read(self, db: str) -> None:
        write_worker_heartbeat(db, worker_id="w0", pid=1234, device="cuda:1")
        health = get_worker_health(db, stale_after_seconds=60)
        assert len(health) == 1
        assert health[0].worker_id == "w0"
        assert health[0].pid == 1234
        assert health[0].device == "cuda:1"

    def test_upserts_not_duplicates(self, db: str) -> None:
        write_worker_heartbeat(db, worker_id="w0", pid=1234, device="cuda:1")
        write_worker_heartbeat(db, worker_id="w0", pid=5678, device="cpu")
        health = get_worker_health(db)
        assert [(worker.worker_id, worker.pid, worker.device) for worker in health] == [("w0", 5678, "cpu")]
        with closing(_connect(db)) as conn:
            assert conn.execute("SELECT pid FROM tournament_worker_heartbeat").fetchone() is None

    def test_pairings_done_tracked(self, db: str) -> None:
        write_worker_heartbeat(
            db, worker_id="w0", pid=1234, device="cuda:1", pairings_done=5,
        )
        health = get_worker_health(db, stale_after_seconds=60)
        assert health[0].pairings_done == 5

    def test_stale_workers_excluded(self, db: str) -> None:
        write_worker_heartbeat(db, worker_id="w0", pid=1234, device="cuda:1")
        with closing(sqlite3.connect(telemetry_path(db))) as conn, conn:
            conn.execute("UPDATE tournament_worker_heartbeat SET last_seen = '2000-01-01T00:00:00Z'")
        health = get_worker_health(db, stale_after_seconds=1)
        assert len(health) == 0


# ── DynamicTrainer claim ─────────────────────────────────────────────


class TestDynamicUpdateClaim:
    def test_claim_returns_true_when_available(self, db: str) -> None:
        ids = _seed_entries(db, 1)
        assert claim_dynamic_update(db, entry_id=ids[0], worker_id="w0") is True

    def test_claim_returns_false_when_held(self, db: str) -> None:
        ids = _seed_entries(db, 1)
        assert claim_dynamic_update(db, entry_id=ids[0], worker_id="w0") is True
        assert claim_dynamic_update(db, entry_id=ids[0], worker_id="w1") is False

    def test_release_allows_reclaim(self, db: str) -> None:
        ids = _seed_entries(db, 1)
        assert claim_dynamic_update(db, entry_id=ids[0], worker_id="w0") is True
        release_dynamic_update(db, entry_id=ids[0], worker_id="w0")
        assert claim_dynamic_update(db, entry_id=ids[0], worker_id="w1") is True

    def test_release_noop_when_wrong_owner(self, db: str) -> None:
        ids = _seed_entries(db, 1)
        claim_dynamic_update(db, entry_id=ids[0], worker_id="w0")
        release_dynamic_update(db, entry_id=ids[0], worker_id="w1")
        assert claim_dynamic_update(db, entry_id=ids[0], worker_id="w2") is False

    def test_concurrent_claim_single_winner(self, db: str) -> None:
        ids = _seed_entries(db, 1)
        winners: list[str] = []
        lock = threading.Lock()

        def attempt(wid: str) -> None:
            got = claim_dynamic_update(db, entry_id=ids[0], worker_id=wid)
            if got:
                with lock:
                    winners.append(wid)

        threads = [threading.Thread(target=attempt, args=(f"w{i}",)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(winners) == 1
