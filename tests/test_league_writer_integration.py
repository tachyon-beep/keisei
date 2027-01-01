"""Contended sidecar results and trainer writes against the same isolated league."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from keisei.config import ConcurrencyConfig
from keisei.db import (
    _connect,
    read_metrics_since,
    read_style_profiles,
    read_tournament_stats,
    read_training_state,
    update_training_progress,
    write_epoch_summary,
    write_style_profiles,
)
from keisei.db.tournament import start_tournament_run
from keisei.db.tournament_queue import claim_next_pairing, enqueue_pairings, get_round_status
from keisei.db.writer import writer_session
from keisei.training.concurrent_matches import MatchResult, RoundStats
from keisei.training.game_feature_tracker import NO_CAPTURE, GameFeatureTracker
from keisei.training.opponent_store import OpponentStore, compute_elo_update
from keisei.training.tournament_runner import TournamentWorker
from tests.test_tournament_sidecar_integration import _seed_db


@pytest.mark.integration
def test_ten_workers_rate_the_same_entries_while_trainer_advances(db: Path, tmp_path: Path) -> None:
    """Each worker reads the *same* pre-match Elo before any worker can publish."""
    path, directory = str(db), str(tmp_path / "league")
    a, b = _seed_db(path, directory, n_entries=2)
    count = 10
    ready = threading.Barrier(count + 1, timeout=20)
    config = ConcurrencyConfig(parallel_matches=1, envs_per_match=2, total_envs=2)

    def rate(index: int) -> int:
        worker = TournamentWorker(
            db_path=path, league_dir=directory, worker_id=f"worker-{index}",
            device="cpu", concurrency=config, games_per_match=1, k_factor=16.0,
        )
        with worker.store:
            worker._startup_sweep()
            claim = claim_next_pairing(path, worker_id=worker.worker_id)
            assert claim is not None
            first, second = worker.store.get_entry(a), worker.store.get_entry(b)
            assert first is not None and second is not None
            tracker = GameFeatureTracker(1, a, b, epoch=claim.enqueued_epoch)
            tracker.record_step(
                actions=np.array([0]), captured_piece=np.array([NO_CAPTURE]),
                termination_reason=np.array([1]), ply_count=np.array([1]),
                pre_step_players=np.array([0]), terminated=np.array([True]),
                truncated=np.array([False]), rewards=np.array([1.0]),
            )
            result = MatchResult(first, second, 1, 0, 0, None, tracker)
            stats = RoundStats(pairings_requested=1, pairings_completed=1, total_games=1)
            ready.wait()
            worker._record_results([result], [(first, second)], [claim], stats)
            assert stats.pairings_completed == 1
            if index == 0:
                # Re-delivery after a successful commit must not append features either.
                worker._record_results([result], [(first, second)], [claim], stats)
            return claim.id

    with writer_session(path), OpponentStore(path, directory) as store:
        start_tournament_run(path, mode="sidecar")
        enqueue_pairings(path, round_id=1, epoch=10, pairings=[(a, b, 1)] * count)
        with ThreadPoolExecutor(max_workers=count) as workers:
            jobs = [workers.submit(rate, i) for i in range(count)]
            ready.wait()
            write_epoch_summary(path, {"epoch": 10, "step": 110, "policy_loss": 0.25}, 11, 110, phase="update")
            update_training_progress(path, 11, 110, "epoch_00010.pt", learner_entry_id=a)
            store.carry_forward_elo(11)
            write_style_profiles(path, [{
                "checkpoint_id": a, "recomputed_at": "2026-01-01", "profile_status": "insufficient", "games_sampled": 0,
            }])
            assert len({job.result() for job in jobs}) == count

    assert get_round_status(path, 1) == {"done": count}
    tournament = read_tournament_stats(path)
    assert tournament is not None and tournament["sidecar"]["completed_rounds"] == 1
    state = read_training_state(path)
    assert state is not None
    assert (state["current_epoch"], state["current_step"]) == (11, 110)
    assert (state["checkpoint_path"], state["learner_entry_id"]) == ("epoch_00010.pt", a)
    assert [row["policy_loss"] for row in read_metrics_since(path, 0)] == [0.25]
    assert [row["checkpoint_id"] for row in read_style_profiles(path)] == [a]
    expected = (1000.0, 1000.0)
    for _ in range(count):
        expected = compute_elo_update(*expected, result=1.0, k=16.0)
    with closing(_connect(path)) as conn:
        players = conn.execute("SELECT games_played, elo_rating FROM league_entries ORDER BY id").fetchall()
        assert [row[0] for row in players] == [count, count]
        assert [row[1] for row in players] == pytest.approx(expected)
        ratings = conn.execute("SELECT elo_before_a, elo_after_a FROM league_results ORDER BY id").fetchall()
        assert len(ratings) == count
        assert all(prev[1] == curr[0] for prev, curr in zip(ratings, ratings[1:]))
        assert conn.execute("SELECT COUNT(*) FROM game_features WHERE epoch=10").fetchone()[0] == 2 * count
        assert conn.execute("SELECT COUNT(*) FROM elo_history WHERE epoch=11").fetchone()[0] == 2


def test_replayed_epoch_replaces_only_its_stale_summary(db: Path, tmp_path: Path) -> None:
    path = str(db)
    _seed_db(path, str(tmp_path / "league"), n_entries=0)
    with writer_session(path):
        write_epoch_summary(path, {"epoch": 10, "step": 110}, 11, 110)
        write_epoch_summary(path, {"epoch": 11, "step": 120}, 12, 120)
        cursor = read_metrics_since(path, 0)[-1]["id"]
        update_training_progress(path, 11, 110)
        write_epoch_summary(path, {"epoch": 11, "step": 121}, 12, 121)
    assert [row["step"] for row in read_metrics_since(path, 0)] == [110, 121]
    assert [row["step"] for row in read_metrics_since(path, cursor)] == [121]


def test_rejected_epoch_rolls_back_metrics_and_keeps_writer_usable(db: Path, tmp_path: Path) -> None:
    path = str(db)
    _seed_db(path, str(tmp_path / "league"), n_entries=0)
    with closing(_connect(path)) as conn, writer_session(path):
        conn.execute(
            "CREATE TRIGGER reject_progress BEFORE UPDATE ON training_state WHEN NEW.current_step = 111 "
            "BEGIN SELECT RAISE(ABORT, 'rejected progress'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="rejected progress"):
            write_epoch_summary(path, {"epoch": 10, "step": 111}, 11, 111)
        assert read_metrics_since(path, 0) == []
        state = read_training_state(path, live=False)
        assert state is not None and state["current_epoch"] == 10
        write_epoch_summary(path, {"epoch": 10, "step": 112}, 11, 112)
    assert [row["step"] for row in read_metrics_since(path, 0)] == [112]
    state = read_training_state(path, live=False)
    assert state is not None and (state["current_epoch"], state["current_step"]) == (11, 112)
