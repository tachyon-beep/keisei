"""Exercise writer recovery using real child processes and temporary leagues."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from keisei.db import init_db, writer
from keisei.db.tournament_queue import claim_next_pairing, get_round_status, register_worker, release_pairings

pytestmark = pytest.mark.integration


def _seed(db: Path) -> None:
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany(
            "INSERT INTO league_entries(architecture, model_params, checkpoint_path, created_epoch) "
            "VALUES ('resnet', '{}', ?, 0)",
            [("a.pt",), ("b.pt",)],
        )


def _enqueue(path: str, opponent: int = 1) -> None:
    writer.submit(path, "queue.enqueue_pairings", {
        "round_id": 1, "epoch": 5, "pairings": [[1, 2, 3], [2, opponent, 3]], "priorities": None,
    })


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 8
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("Writer did not reach the expected state")
        time.sleep(0.01)


def _pending(inbox: sqlite3.Connection) -> int:
    return int(inbox.execute("SELECT COUNT(*) FROM jobs WHERE finished_at IS NULL").fetchone()[0])


@pytest.fixture
def children(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[subprocess.Popen[bytes]]]:
    # Retain only processes launched by this test; never signal a PID read from disk.
    spawned: list[subprocess.Popen[bytes]] = []
    launch = writer._spawn

    def track(path: str, fd: int) -> subprocess.Popen[bytes]:
        child = launch(path, fd)
        spawned.append(child)
        return child

    monkeypatch.setattr(writer, "_spawn", track)
    yield spawned
    for child in spawned:
        child.wait(timeout=5)


def test_failed_batch_rolls_back_and_symlink_sessions_share_one_league(db: Path) -> None:
    _seed(db)
    alias = db.with_name("alias.db")
    alias.symlink_to(db)
    with writer.writer_session(str(alias)):
        with writer.writer_session(str(db)):
            with pytest.raises(sqlite3.IntegrityError):
                _enqueue(str(alias), opponent=999)
        assert writer.writer_active(str(db))
        assert writer.submit(str(db), "queue.claim_next_pairing", {"worker_id": "alice"}) is None
        _enqueue(str(db))
        claim = writer.submit(str(alias), "queue.claim_next_pairing", {"worker_id": "bob"})
        assert (claim["entry_a_id"], claim["entry_b_id"]) == (1, 2)
    assert not writer.writer_active(str(alias))
    with pytest.raises(RuntimeError, match="writer_session"):
        _enqueue(str(db))


def test_crash_after_commit_returns_original_claim_before_next_job(
    db: Path, children: list[subprocess.Popen[bytes]],
) -> None:
    _seed(db)
    path = str(db)
    with writer.writer_session(path), ThreadPoolExecutor(max_workers=2) as pool:
        _enqueue(path)
        with closing(sqlite3.connect(writer.inbox_path(path))) as inbox, closing(sqlite3.connect(db)) as league:
            # Queue two claims in known order. Once the writer can commit the
            # first claim, prevent its ack so we can kill it exactly in the gap.
            with writer.publication_lock(path):
                first = pool.submit(writer.submit, path, "queue.claim_next_pairing", {"worker_id": "alice"})
                _until(lambda: _pending(inbox) == 1)
                second = pool.submit(writer.submit, path, "queue.claim_next_pairing", {"worker_id": "bob"})
                _until(lambda: _pending(inbox) == 2)
                inbox.execute("BEGIN IMMEDIATE")
            try:
                _until(lambda: league.execute(
                    "SELECT worker_id FROM tournament_pairing_queue WHERE id = 1"
                ).fetchone() == ("alice",))
                children[0].kill()
                children[0].wait(timeout=5)
            finally:
                inbox.rollback()
            assert first.result(timeout=8)["id"] == 1
            assert second.result(timeout=8)["id"] == 2
            assert league.execute(
                "SELECT id, worker_id FROM tournament_pairing_queue ORDER BY id"
            ).fetchall() == [(1, "alice"), (2, "bob")]


def test_recovery_cannot_overtake_an_owners_final_submission(db: Path) -> None:
    _seed(db)
    path = str(db)
    with writer.writer_session(path), ThreadPoolExecutor(max_workers=2) as pool:
        _enqueue(path)
        with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as owner:
            register_worker(path, worker_id="first", pid=owner.pid, device="cpu")
            claim = claim_next_pairing(path, worker_id="first")
            assert claim is not None
            with writer.publication_lock(path), closing(sqlite3.connect(writer.inbox_path(path))) as inbox:
                sweep = pool.submit(register_worker, path, worker_id="second", pid=os.getpid(), device="cpu")
                _until(lambda: _pending(inbox) == 1)
                finish = pool.submit(release_pairings, path, [claim], status="failed")
                _until(lambda: _pending(inbox) == 2)
                owner.communicate(b"done", timeout=5)
        assert sweep.result(timeout=5) == 0
        finish.result(timeout=5)
        assert get_round_status(path, 1) == {"failed": 1, "pending": 1}


def test_startup_drains_unacknowledged_work_only_for_original_league(
    db: Path, children: list[subprocess.Popen[bytes]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed(db)
    replacement = db.with_name("replacement.db")
    init_db(str(replacement))
    _seed(replacement)
    path = str(db)
    with writer.writer_session(path), closing(sqlite3.connect(db)) as blocker, blocker:
        blocker.execute("BEGIN IMMEDIATE")
        with monkeypatch.context() as patch:
            patch.setattr(writer, "_ACK_TIMEOUT", 0.0)
            with pytest.raises(writer.AcknowledgementError):
                _enqueue(path)
        children[0].kill()
        children[0].wait(timeout=5)
        # A stale inbox beside a fresh DB must not mutate identically numbered entries.
        with (
            closing(sqlite3.connect(writer.inbox_path(path))) as inbox,
            closing(sqlite3.connect(writer.inbox_path(str(replacement)))) as stale,
        ):
            inbox.backup(stale)

    with writer.writer_session(path), closing(sqlite3.connect(db)) as league:
        # No submit: even the very first resume read must see recovered work.
        assert league.execute("SELECT entry_a_id, entry_b_id FROM tournament_pairing_queue ORDER BY id").fetchall() == [(1, 2), (2, 1)]
    with writer.writer_session(str(replacement)):
        assert writer.submit(str(replacement), "queue.claim_next_pairing", {"worker_id": "new"}) is None


def test_writer_outlives_last_producer_to_drain_and_reclaim_orphaned_replies(db: Path) -> None:
    _seed(db)
    path = str(db)
    with writer.writer_session(path):
        _enqueue(path)
    program = """
import sys
from keisei.db.writer import submit, writer_session
with writer_session(sys.argv[1]):
    submit(sys.argv[1], 'queue.claim_next_pairing', {'worker_id': 'gone'})
"""
    with closing(sqlite3.connect(db)) as league, closing(sqlite3.connect(writer.inbox_path(path))) as inbox:
        with league:
            league.execute("BEGIN IMMEDIATE")
            with subprocess.Popen([sys.executable, "-c", program, path]) as producer:
                try:
                    _until(lambda: _pending(inbox) == 1)
                finally:
                    producer.kill()
        _until(lambda: league.execute(
            "SELECT worker_id FROM tournament_pairing_queue WHERE id = 1"
        ).fetchone() == ("gone",))
        with open(path + ".writer.lock", "ab") as election:
            _until(lambda: writer._try_lock(election.fileno(), fcntl.LOCK_EX))
            assert inbox.execute("SELECT COUNT(*) FROM jobs").fetchone() == (0,)
