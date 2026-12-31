"""Tests for TournamentWorker — batched claim/play/record loop and lifecycle."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from keisei.config import ConcurrencyConfig
from keisei.db import _connect, init_db, read_tournament_stats
from keisei.db.tournament_queue import (
    claim_next_gauntlet,
    claim_next_pairing,
    enqueue_gauntlet,
    enqueue_pairings,
    get_round_status,
    write_worker_heartbeat,
)
from keisei.training.concurrent_matches import MatchResult, RoundStats
from keisei.training.opponent_store import OpponentEntry, OpponentStore
from keisei.training.tournament_runner import TournamentWorker


def _mock_load_opponent(entry: OpponentEntry, device: str = "cpu") -> torch.nn.Module:
    """Return a tiny dummy model instead of loading from disk."""
    m = torch.nn.Linear(4, 4)
    m.eval()
    return m


@pytest.fixture
def db(tmp_path: Path) -> str:
    path = str(tmp_path / "test.db")
    init_db(path)
    return path


@pytest.fixture
def league_dir(tmp_path: Path) -> str:
    d = str(tmp_path / "league")
    Path(d).mkdir(exist_ok=True)
    return d


@pytest.fixture
def store(db: str, league_dir: str) -> OpponentStore:
    return OpponentStore(db_path=db, league_dir=league_dir)


@pytest.fixture
def concurrency() -> ConcurrencyConfig:
    return ConcurrencyConfig(
        parallel_matches=4, envs_per_match=2, total_envs=8,
        max_resident_models=4,
    )


def _seed_entries(db: str, n: int = 3) -> list[int]:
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


def _set_current_epoch(db: str, epoch: int) -> None:
    conn = _connect(db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO training_state "
            "(id, config_json, display_name, model_arch, algorithm_name, "
            "started_at, current_epoch, current_step, status, phase) "
            "VALUES (1, '{}', 'test', 'resnet', 'ppo', "
            "'2026-01-01', ?, 0, 'running', 'rollout')",
            (epoch,),
        )
        conn.commit()
    finally:
        conn.close()


class _FakePool:
    """ConcurrentMatchPool stand-in that returns deterministic results."""

    def __init__(
        self, concurrency: ConcurrencyConfig, *,
        per_pairing_outcome: tuple[int, int, int] = (2, 1, 0),
        raise_on_run: Exception | None = None,
    ) -> None:
        self.config = concurrency
        self._outcome = per_pairing_outcome
        self._raise = raise_on_run
        self.run_round_calls: list[list[tuple[OpponentEntry, OpponentEntry]]] = []

    def run_round(
        self, vecenv: Any,
        pairings: list[tuple[OpponentEntry, OpponentEntry]],
        **kwargs: Any,
    ) -> tuple[list[MatchResult], RoundStats]:
        self.run_round_calls.append(list(pairings))
        if self._raise is not None:
            raise self._raise
        a_wins, b_wins, draws = self._outcome
        results = [
            MatchResult(
                entry_a=a, entry_b=b,
                a_wins=a_wins, b_wins=b_wins, draws=draws,
                rollout=None, feature_tracker=None,
            )
            for a, b in pairings
        ]
        stats = RoundStats(
            pairings_requested=len(pairings),
            pairings_completed=len(pairings),
            total_games=len(pairings) * (a_wins + b_wins + draws),
            active_slots=min(self.config.parallel_matches, len(pairings)),
        )
        return results, stats


def _make_worker(
    db: str, league_dir: str, concurrency: ConcurrencyConfig,
    *, pool: _FakePool | None = None,
    stop_event: threading.Event | None = None,
    **kwargs: Any,
) -> TournamentWorker:
    pool = pool if pool is not None else _FakePool(concurrency)
    worker = TournamentWorker(
        db_path=db, league_dir=league_dir,
        worker_id="test-w0", device="cpu",
        concurrency=concurrency,
        stop_event=stop_event or threading.Event(),
        pool=pool,
        vecenv_factory=lambda: MagicMock(),
        **kwargs,
    )
    worker.store.load_opponent = _mock_load_opponent  # type: ignore[method-assign]
    return worker


class TestBatchedLoop:
    def test_claims_batch_and_runs_round_once(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3), (ids[1], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency)

        def stop_after_run(orig_run_round):  # noqa: ANN001
            def wrapper(*args: Any, **kw: Any) -> Any:
                out = orig_run_round(*args, **kw)
                stop.set()
                return out
            return wrapper
        pool.run_round = stop_after_run(pool.run_round)  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()

        assert len(pool.run_round_calls) == 1
        assert len(pool.run_round_calls[0]) == 3
        status = get_round_status(db, round_id=1)
        assert status.get("done", 0) == 3

    def test_replayed_claim_does_not_rate_games_twice(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        a, b = _seed_entries(db, 2)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 3)])
        worker = _make_worker(db, league_dir, concurrency)
        claim = claim_next_pairing(db, worker_id=worker.worker_id)
        assert claim is not None
        try:
            worker._play_batch(None, [claim])
            worker._play_batch(None, [claim])
            assert get_round_status(db, 1) == {"done": 1}
            assert worker.store.get_entry(a).games_played == 3
            assert worker.store.get_entry(b).games_played == 3
        finally:
            worker.store.close()

    def test_failed_queue_commit_cannot_leave_a_rated_game(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        a, b = _seed_entries(db, 2)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 3)])
        worker = _make_worker(db, league_dir, concurrency)
        claim = claim_next_pairing(db, worker_id=worker.worker_id)
        assert claim is not None
        conn = _connect(db)
        try:
            conn.execute(
                "CREATE TRIGGER fail_completion BEFORE UPDATE OF status ON tournament_pairing_queue "
                "WHEN NEW.status = 'done' BEGIN SELECT RAISE(ABORT, 'write failed'); END"
            )
            worker._play_batch(None, [claim])
            assert get_round_status(db, 1) == {"failed": 1}
            assert conn.execute("SELECT COUNT(*) FROM league_results").fetchone()[0] == 0
            assert conn.execute("SELECT SUM(games_played) FROM league_entries").fetchone()[0] == 0
        finally:
            conn.close()
            worker.store.close()

    def test_batch_size_capped_at_parallel_matches_times_two(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        """Worker claims enough for initial slots + backfill (2× parallel_matches)."""
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        # 20 pairings, parallel_matches=4 -> expect batch of 8 (2×4).
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 1) for _ in range(20)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency)

        def stop_after_first(orig):  # noqa: ANN001
            def wrapper(*args: Any, **kw: Any) -> Any:
                out = orig(*args, **kw)
                stop.set()
                return out
            return wrapper
        pool.run_round = stop_after_first(pool.run_round)  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()

        assert len(pool.run_round_calls) == 1
        # 2 × parallel_matches = 8
        assert len(pool.run_round_calls[0]) == 8
        status = get_round_status(db, round_id=1)
        assert status.get("done", 0) == 8
        assert status.get("pending", 0) == 12
        stats = read_tournament_stats(db)
        assert stats is not None
        assert stats["pairings_completed"] == 8
        assert stats["sidecar"]["pending"] == 12
        assert stats["sidecar"]["completed_rounds"] == 0
        assert stats["sidecar"]["round"] == {
            "round_id": 1, "requested": 20, "completed": 8, "failed": 0, "expired": 0,
        }

    def test_multiple_iterations_drain_queue(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 1) for _ in range(12)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency)
        # Stop after 2 iterations (2 × 8 = 16 but only 12 pending → second batch 4).
        iteration = {"n": 0}

        def counting_run(orig):  # noqa: ANN001
            def wrapper(*args: Any, **kw: Any) -> Any:
                iteration["n"] += 1
                out = orig(*args, **kw)
                if iteration["n"] >= 2:
                    stop.set()
                return out
            return wrapper
        pool.run_round = counting_run(pool.run_round)  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()

        assert iteration["n"] == 2
        assert len(pool.run_round_calls[0]) == 8
        assert len(pool.run_round_calls[1]) == 4
        status = get_round_status(db, round_id=1)
        assert status.get("done", 0) == 12
        stats = read_tournament_stats(db)
        assert stats is not None
        assert stats["sidecar"]["completed_rounds"] == 1
        assert stats["sidecar"]["round"]["completed"] == 12

    def test_elo_updated_for_each_result(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
        store: OpponentStore,
    ) -> None:
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency, per_pairing_outcome=(3, 0, 0))

        def stop_after(orig):  # noqa: ANN001
            def wrapper(*args: Any, **kw: Any) -> Any:
                out = orig(*args, **kw)
                stop.set()
                return out
            return wrapper
        pool.run_round = stop_after(pool.run_round)  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()

        a = store.get_entry(ids[0])
        b = store.get_entry(ids[1])
        c = store.get_entry(ids[2])
        assert a is not None and b is not None and c is not None
        # entry 0 beat 1 and 2 → rating up
        assert a.elo_rating > 1000.0
        assert b.elo_rating < 1000.0
        assert c.elo_rating < 1000.0

    def test_elo_compounds_when_entry_shared_across_batch(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
        store: OpponentStore,
    ) -> None:
        """Shared entries across one claimed batch must use fresh Elo per result.

        Regression: when a single claimed batch contains pairings (A,B) and
        (A,C), recording the second result from the snapshot captured at
        batch-claim time re-reads A's pre-batch rating, so the second
        update_elo() overwrites the first instead of composing it.  A must
        end with the compounded gain from beating both B and C, not just
        one of them.
        """
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency, per_pairing_outcome=(3, 0, 0))

        def stop_after(orig):  # noqa: ANN001
            def wrapper(*args: Any, **kw: Any) -> Any:
                out = orig(*args, **kw)
                stop.set()
                return out
            return wrapper
        pool.run_round = stop_after(pool.run_round)  # type: ignore[method-assign]

        worker = _make_worker(
            db, league_dir, concurrency, pool=pool, stop_event=stop,
            k_factor=16.0,
        )
        worker.run()

        a = store.get_entry(ids[0])
        assert a is not None
        # Single win against a 1000-rated opponent at k=16 yields 1008.0.
        # Compounding both wins yields ~1015.82.  If the second record used
        # A's stale pre-batch rating, the DB ends at 1008 (bug).
        assert a.elo_rating == pytest.approx(1015.82, abs=0.05)

        # league_results.elo_before_a for the second match must equal the
        # first match's elo_after_a — the second result cannot see A at 1000
        # after the first result already moved A to 1008.
        conn = _connect(db)
        try:
            rows = conn.execute(
                "SELECT elo_before_a, elo_after_a FROM league_results "
                "WHERE entry_a_id = ? ORDER BY id ASC",
                (ids[0],),
            ).fetchall()
        finally:
            conn.close()
        assert len(rows) == 2
        first_after = rows[0]["elo_after_a"]
        second_before = rows[1]["elo_before_a"]
        # Result rows report contextual Dynamic Elo (default K=24), while
        # the composite rating above retains the worker's configured K=16.
        assert first_after == pytest.approx(1012.0, abs=1e-6)
        assert second_before == pytest.approx(first_after, abs=1e-6)

    def test_result_epoch_tracks_claim_enqueued_epoch(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
        store: OpponentStore,
    ) -> None:
        """Each result row's epoch must equal the claim's enqueued_epoch.

        Regression for keisei-b978c553da: the worker previously read
        ``store.get_current_epoch()`` once per batch and stamped that on
        every result row.  When a single batch straddles two queued rounds
        (different ``enqueued_epoch`` values) and the trainer epoch has
        advanced since the round was queued, this produced misleading
        epoch labels in ``league_results``, ``head_to_head.last_epoch``,
        and ``elo_history.epoch``.  Each result must carry the epoch that
        was on the queue row, not the worker's current_epoch at write-time.
        """
        ids = _seed_entries(db)
        # Worker reads current_epoch=20 — simulates trainer having
        # advanced past the rounds being recorded.
        _set_current_epoch(db, 20)
        # Round 1 was queued at epoch 5; round 2 at epoch 7.  The worker
        # must record league_results.epoch=5 for round 1's pairing and
        # league_results.epoch=7 for round 2's pairing — never 20.
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3)],
        )
        enqueue_pairings(
            db, round_id=2, epoch=7,
            pairings=[(ids[0], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency, per_pairing_outcome=(2, 1, 0))

        def stop_after(orig):  # noqa: ANN001
            def wrapper(*args: Any, **kw: Any) -> Any:
                out = orig(*args, **kw)
                stop.set()
                return out
            return wrapper
        pool.run_round = stop_after(pool.run_round)  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()

        assert len(pool.run_round_calls) == 1
        assert len(pool.run_round_calls[0]) == 2

        conn = _connect(db)
        try:
            # league_results: epoch must match each pairing's enqueued_epoch.
            results = {
                (row["entry_a_id"], row["entry_b_id"]): row["epoch"]
                for row in conn.execute(
                    "SELECT entry_a_id, entry_b_id, epoch FROM league_results"
                ).fetchall()
            }
            assert results[(ids[0], ids[1])] == 5
            assert results[(ids[0], ids[2])] == 7

            # head_to_head.last_epoch: max of contributing rounds' enqueued
            # epochs — for the (0,1) pair only round 1 contributed (epoch 5),
            # for (0,2) only round 2 contributed (epoch 7).  Neither should
            # equal 20.
            h2h = {
                (row["entry_a_id"], row["entry_b_id"]): row["last_epoch"]
                for row in conn.execute(
                    "SELECT entry_a_id, entry_b_id, last_epoch FROM head_to_head"
                ).fetchall()
            }
            assert h2h[(ids[0], ids[1])] == 5
            assert h2h[(ids[0], ids[2])] == 7

            # elo_history: each per-result update_elo() call writes an
            # elo_history row with the same epoch as the result.  Both
            # entries have rows at epochs {5, 7} (entry 0 played in both
            # rounds; entries 1 and 2 each in one round).  None at epoch 20.
            history_epochs = {
                row["epoch"]
                for row in conn.execute(
                    "SELECT DISTINCT epoch FROM elo_history"
                ).fetchall()
            }
            assert 20 not in history_epochs
            assert history_epochs == {5, 7}
        finally:
            conn.close()

    def test_marks_batch_failed_on_exception(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency, raise_on_run=RuntimeError("boom"))

        orig = pool.run_round

        def one_shot(*args: Any, **kw: Any) -> Any:
            try:
                return orig(*args, **kw)
            finally:
                stop.set()
        pool.run_round = one_shot  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()
        status = get_round_status(db, round_id=1)
        assert status.get("failed", 0) == 2

    def test_stale_pairings_expired_via_batch_claim(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        ids = _seed_entries(db)
        _set_current_epoch(db, 100)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency)
        worker = _make_worker(
            db, league_dir, concurrency, pool=pool, stop_event=stop,
            max_staleness_epochs=50,
        )
        # Background run: there's nothing fresh to play, loop will poll forever.
        t = threading.Thread(target=worker.run)
        t.start()
        t.join(timeout=5.0)
        stop.set()
        t.join(timeout=2.0)

        assert pool.run_round_calls == []
        status = get_round_status(db, round_id=1)
        assert status.get("expired", 0) == 2

    def test_missing_result_marks_pairing_failed(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        """If run_round returns fewer MatchResults than pairings claimed,
        the unplayed pairings must be marked 'failed' (e.g. load_fn failure
        inside the pool)."""
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5,
            pairings=[(ids[0], ids[1], 3), (ids[0], ids[2], 3)],
        )
        stop = threading.Event()
        pool = _FakePool(concurrency)

        def partial_results(vecenv: Any, pairings: list[Any], **kw: Any) -> Any:
            pool.run_round_calls.append(list(pairings))
            stop.set()
            # Return only the first pairing's result
            a, b = pairings[0]
            res = MatchResult(
                entry_a=a, entry_b=b, a_wins=2, b_wins=1, draws=0,
                rollout=None, feature_tracker=None,
            )
            return [res], RoundStats(pairings_requested=2, pairings_completed=1)
        pool.run_round = partial_results  # type: ignore[method-assign]

        worker = _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop)
        worker.run()
        status = get_round_status(db, round_id=1)
        assert status.get("done", 0) == 1
        assert status.get("failed", 0) == 1
        stats = read_tournament_stats(db)
        assert stats is not None
        assert stats["sidecar"]["round"]["failed"] == 1
        assert stats["sidecar"]["round"]["completed"] == 1


class TestLifecycle:
    def test_heartbeat_continues_during_play(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from keisei.training import tournament_runner

        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(ids[0], ids[1], 3)])
        refreshed = threading.Event()
        stop = threading.Event()
        pool = _FakePool(concurrency)
        run = pool.run_round
        write = tournament_runner.write_worker_heartbeat

        def heartbeat(*args: Any, **kwargs: Any) -> None:
            write(*args, **kwargs)
            if get_round_status(db, 1) == {"playing": 1}:
                refreshed.set()

        def play(*args: Any, **kwargs: Any) -> Any:
            try:
                assert refreshed.wait(3)
                return run(*args, **kwargs)
            finally:
                stop.set()

        monkeypatch.setattr(tournament_runner, "HEARTBEAT_INTERVAL_SECONDS", 0.02)
        monkeypatch.setattr(tournament_runner, "write_worker_heartbeat", heartbeat)
        monkeypatch.setattr(pool, "run_round", play)
        _make_worker(db, league_dir, concurrency, pool=pool, stop_event=stop).run()
        assert get_round_status(db, 1) == {"done": 1}
        assert refreshed.is_set()

    def test_graceful_stop_on_event(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        stop = threading.Event()
        stop.set()
        worker = _make_worker(db, league_dir, concurrency, stop_event=stop)
        worker.run()
        assert worker._pairings_done == 0

    @pytest.mark.parametrize(
        ("owner", "pid", "stale_heartbeat"),
        [
            ("worker-5", None, False),  # No replacement worker or heartbeat.
            ("worker-5", 2**30, False),  # Crash immediately after publishing.
            ("worker-5", 2**30, True),
            pytest.param(
                "worker-5", os.getpid(), True, id="recycled-pid",
                marks=pytest.mark.skipif(sys.platform != "linux", reason="requires Linux process start time"),
            ),
            ("test-w0", 2**30, False),  # Inspect the old PID before registering.
        ],
    )
    def test_restart_recovers_interrupted_jobs(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
        owner: str, pid: int | None, stale_heartbeat: bool,
    ) -> None:
        a, b = _seed_entries(db, 2)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 3)])
        with closing(_connect(db)) as conn, conn:
            enqueue_gauntlet(conn, epoch=5, learner_entry_id=a, games_per_matchup=4, num_slots=1)
        if pid is not None:
            write_worker_heartbeat(db, worker_id=owner, pid=pid, device="cpu")
        pairing = claim_next_pairing(db, worker_id=owner)
        benchmark = claim_next_gauntlet(db, worker_id=owner)
        assert pairing is not None and benchmark is not None
        if stale_heartbeat:
            with closing(_connect(db)) as conn, conn:
                conn.execute("UPDATE tournament_worker_heartbeat SET last_seen = '2000-01-01T00:00:00Z'")

        worker = _make_worker(db, league_dir, concurrency)
        try:
            worker._startup_sweep()
            reclaimed = claim_next_pairing(db, worker_id=worker.worker_id)
            assert reclaimed is not None and reclaimed.id == pairing.id
            assert claim_next_gauntlet(db, worker_id=worker.worker_id) == benchmark
        finally:
            worker.store.close()

    def test_restart_leaves_live_workers_slow_matches_alone(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        a, b = _seed_entries(db, 2)
        enqueue_pairings(db, round_id=1, epoch=5, pairings=[(a, b, 3), (a, b, 3)])
        with closing(_connect(db)) as conn, conn:
            enqueue_gauntlet(conn, epoch=5, learner_entry_id=a, games_per_matchup=4, num_slots=1)
        write_worker_heartbeat(db, worker_id="live", pid=os.getpid(), device="cpu")
        assert claim_next_pairing(db, worker_id="live") is not None
        assert claim_next_gauntlet(db, worker_id="live") is not None
        with closing(_connect(db)) as conn, conn:
            for table in ("tournament_pairing_queue", "tournament_gauntlet_queue"):
                conn.execute(f"UPDATE {table} SET claimed_at = '2000-01-01T00:00:00Z' WHERE status = 'playing'")
        write_worker_heartbeat(db, worker_id="removed", pid=2**30, device="cpu")
        lost = claim_next_pairing(db, worker_id="removed")
        assert lost is not None

        worker = _make_worker(db, league_dir, concurrency)
        try:
            worker._startup_sweep()
            recovered = claim_next_pairing(db, worker_id=worker.worker_id)
            assert recovered is not None and recovered.id == lost.id
            assert claim_next_pairing(db, worker_id=worker.worker_id) is None
            assert claim_next_gauntlet(db, worker_id=worker.worker_id) is None
        finally:
            worker.store.close()

    @pytest.mark.parametrize("legacy_queue", [False, True])
    def test_startup_sweep_resets_own_pairings(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig, legacy_queue: bool,
    ) -> None:
        if legacy_queue:
            conn = _connect(db)
            try:
                conn.executescript("DROP TABLE tournament_gauntlet_slots; DROP TABLE tournament_gauntlet_queue;")
            finally:
                conn.close()
        ids = _seed_entries(db)
        _set_current_epoch(db, 5)
        enqueue_pairings(
            db, round_id=1, epoch=5, pairings=[(ids[0], ids[1], 3)],
        )
        claim = claim_next_pairing(db, worker_id="test-w0")
        assert claim is not None
        assert get_round_status(db, round_id=1) == {"playing": 1}

        stop = threading.Event()
        stop.set()
        worker = _make_worker(db, league_dir, concurrency, stop_event=stop)
        worker.run()
        assert get_round_status(db, round_id=1) == {"pending": 1}


class TestConstruction:
    def test_pool_constructed_from_concurrency_when_not_injected(
        self, db: str, league_dir: str, concurrency: ConcurrencyConfig,
    ) -> None:
        """When no pool is injected, worker builds a real ConcurrentMatchPool
        from the provided ConcurrencyConfig."""
        from keisei.training.concurrent_matches import ConcurrentMatchPool

        worker = TournamentWorker(
            db_path=db, league_dir=league_dir,
            worker_id="test-w0", device="cpu",
            concurrency=concurrency,
            stop_event=threading.Event(),
            vecenv_factory=lambda: MagicMock(),
        )
        assert isinstance(worker._pool, ConcurrentMatchPool)
        assert worker._pool.config is concurrency
