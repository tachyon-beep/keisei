"""End-to-end test for the tournament sidecar architecture.

Verifies the full round-trip: dispatcher enqueues pairings, worker claims
and completes them, all through the real DB layer (no mocks).

Marked @pytest.mark.integration — excluded from default pytest runs.
Run explicitly with: uv run pytest -m integration
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from keisei.config import ConcurrencyConfig, GauntletConfig, HistoricalLibraryConfig, MatchSchedulerConfig, RoleEloConfig
from keisei.db import _connect, init_db
from keisei.db.gauntlet import read_gauntlet_history
from keisei.db.tournament_queue import (
    claim_next_gauntlet,
    enqueue_pairings,
    get_round_status,
    register_worker,
    reset_stale_playing,
)
from keisei.db.writer import writer_session
from keisei.training.concurrent_matches import MatchResult, RoundStats
from keisei.training.historical_library import HistoricalLibrary
from keisei.training.match_scheduler import MatchScheduler
from keisei.training.model_registry import build_model
from keisei.training.opponent_store import EntryStatus, OpponentStore, Role
from keisei.training.tournament_dispatcher import TournamentDispatcher
from keisei.training.tournament_runner import TournamentWorker


def _seed_db(db: str, league_dir: str, n_entries: int = 4) -> list[int]:
    """Seed DB with training_state and league entries."""
    conn = _connect(db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO training_state "
            "(id, config_json, display_name, model_arch, algorithm_name, "
            "started_at, current_epoch, current_step, status, phase) "
            "VALUES (1, '{}', 'test', 'resnet', 'ppo', "
            "'2026-01-01', 10, 0, 'running', 'rollout')",
        )
        ids = []
        for i in range(n_entries):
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


@pytest.mark.integration
def test_dispatcher_and_worker_round_trip(tmp_path: Path) -> None:
    """Dispatcher enqueues a round; worker claims all pairings and
    completes them. Verifies the full dispatcher→queue→worker→DB flow
    without subprocess spawning (both run in-process)."""
    db = str(tmp_path / "test.db")
    league_dir = str(tmp_path / "league")
    Path(league_dir).mkdir()
    init_db(db)

    _seed_db(db, league_dir, n_entries=4)
    store = OpponentStore(db_path=db, league_dir=league_dir)
    sched = MatchScheduler(MatchSchedulerConfig())
    dispatcher = TournamentDispatcher(
        store=store, scheduler=sched, games_per_match=3,
    )

    round_id = dispatcher.enqueue_round(epoch=10)
    assert round_id is not None

    status = get_round_status(db, round_id)
    n_pairings = status.get("pending", 0)
    assert n_pairings == 6

    stop = threading.Event()
    concurrency = ConcurrencyConfig(
        parallel_matches=3, envs_per_match=2, total_envs=6,
        max_resident_models=4,
    )
    completed = 0
    observed_active_slots: list[int] = []

    class _RealRoundPool:
        """Stand-in pool that records active_slots per call, proving the
        worker hands the whole batch to run_round (not one-pairing-at-a-time)."""

        def __init__(self) -> None:
            self.config = concurrency

        def run_round(self, vecenv, pairings, **kwargs):  # noqa: ANN001, ANN201
            nonlocal completed
            observed_active_slots.append(
                min(concurrency.parallel_matches, len(pairings))
            )
            results = [
                MatchResult(
                    entry_a=a, entry_b=b,
                    a_wins=1, b_wins=1, draws=1,
                    rollout=None, feature_tracker=None,
                )
                for a, b in pairings
            ]
            completed += len(results)
            if completed >= n_pairings:
                stop.set()
            return results, RoundStats(
                pairings_requested=len(pairings),
                pairings_completed=len(pairings),
                total_games=3 * len(pairings),
                active_slots=min(concurrency.parallel_matches, len(pairings)),
            )

    worker = TournamentWorker(
        db_path=db, league_dir=league_dir,
        worker_id="itest-w0", device="cpu",
        concurrency=concurrency,
        games_per_match=3,
        stop_event=stop,
        pool=_RealRoundPool(),
        vecenv_factory=lambda: MagicMock(),
    )
    worker.store.load_opponent = lambda entry, device="cpu": torch.nn.Linear(4, 4)  # type: ignore[method-assign]

    t = threading.Thread(target=worker.run)
    t.start()
    t.join(timeout=30.0)
    if t.is_alive():
        stop.set()
        t.join(timeout=5.0)

    final_status = get_round_status(db, round_id)
    assert final_status.get("done", 0) == n_pairings, (
        f"Expected {n_pairings} done, got {final_status}"
    )
    assert dispatcher.check_round_completion(round_id) is True
    # Regression guard for the single-slot-at-a-time bug: at least one
    # run_round call must have been handed > 1 pairing.  Without batching,
    # every call would see exactly 1 slot active.
    assert max(observed_active_slots) > 1, (
        f"Worker never ran multiple slots concurrently: "
        f"observed active_slots = {observed_active_slots}"
    )


_MODEL_PARAMS: dict[str, object] = {
    "channels": 2, "num_blocks": 1, "se_reduction": 1,
    "policy_channels": 2, "global_pool_channels": 2, "value_fc_size": 2, "score_fc_size": 2,
}


def _policy(action: int) -> torch.nn.Module:
    """Tiny checkpoint with a deterministic preference between two legal moves."""
    model = build_model("se_resnet", _MODEL_PARAMS)
    with torch.no_grad():
        model.policy_conv2.weight.zero_()
        model.policy_conv2.bias.zero_()
        model.policy_conv2.bias[action] = 1000.0
    return model


class _OnePlyGames:
    """Action zero wins for the mover, action one loses, regardless of color."""

    num_envs = 2

    def __init__(self, stop: threading.Event, stop_after_batches: int) -> None:
        self.stop = stop
        self.remaining = stop_after_batches
        self.observations = np.zeros((2, 50, 9, 9), dtype=np.float32)
        self.legal_masks = np.zeros((2, 9 * 9 * 139), dtype=bool)
        self.legal_masks[:, :2] = True

    def reset(self) -> SimpleNamespace:
        return SimpleNamespace(observations=self.observations, legal_masks=self.legal_masks)

    def step(self, actions: np.ndarray, active_mask: np.ndarray | None = None) -> SimpleNamespace:
        self.remaining -= 1
        if self.remaining == 0:
            self.stop.set()
        return SimpleNamespace(
            observations=self.observations, legal_masks=self.legal_masks,
            current_players=np.zeros(2, dtype=np.uint8),
            rewards=np.where(actions == 0, 1.0, -1.0).astype(np.float32),
            terminated=np.ones(2, dtype=bool), truncated=np.zeros(2, dtype=bool),
        )


def _run_sidecar(store: OpponentStore, stop_after_batches: int) -> None:
    stop = threading.Event()
    worker = TournamentWorker(
        db_path=store.db_path, league_dir=str(store.league_dir), worker_id="test-worker",
        device="cpu", concurrency=ConcurrencyConfig(parallel_matches=1, envs_per_match=2, total_envs=2),
        games_per_match=1, max_ply=1, max_staleness_epochs=1, stop_event=stop,
        role_elo_config=RoleEloConfig(historical_k=10.0),
        vecenv_factory=lambda: _OnePlyGames(stop, stop_after_batches),
    )
    # Bound idle time on a dispatch regression without replacing Event.wait:
    # the heartbeat thread also waits on this event during active games.
    timeout = threading.Timer(10.0, stop.set)
    timeout.start()
    try:
        worker.run()
    finally:
        timeout.cancel()
        worker.store.close()


@pytest.fixture
def benchmark_store(tmp_path: Path):
    db = str(tmp_path / "test.db")
    init_db(db)
    with OpponentStore(db, str(tmp_path / "league")) as store:
        _seed_db(db, str(store.league_dir), n_entries=0)  # Worker sees epoch 10.
        yield store


def _dispatcher(
    store: OpponentStore, *, slots: int = 1, enabled: bool = True, history_enabled: bool = True,
) -> TournamentDispatcher:
    return TournamentDispatcher(
        store=store, scheduler=MatchScheduler(MatchSchedulerConfig()),
        gauntlet_config=GauntletConfig(enabled=enabled, interval_epochs=4, games_per_matchup=4),
        historical_library=HistoricalLibrary(
            store, HistoricalLibraryConfig(enabled=history_enabled, slots=slots, min_epoch_for_selection=2),
        ),
    )


@pytest.mark.integration
@pytest.mark.parametrize("snapshot_kind", ["missing", "stale", "periodic"])
def test_sidecar_uses_scheduled_weights_and_slots_despite_backlog_and_later_refresh(
    benchmark_store: OpponentStore, snapshot_kind: str,
) -> None:
    store = benchmark_store
    old = store.add_entry(_policy(1), "se_resnet", _MODEL_PARAMS, epoch=1, role=Role.RECENT_FIXED)
    changing = store.add_entry(_policy(0), "se_resnet", _MODEL_PARAMS, epoch=3, role=Role.DYNAMIC)
    model = _policy(0)
    snapshot = old if snapshot_kind == "stale" else None
    if snapshot_kind == "periodic":
        snapshot = store.add_entry(model, "se_resnet", _MODEL_PARAMS, epoch=4, role=Role.RECENT_FIXED)
    enqueue_pairings(store.db_path, round_id=1, epoch=4, pairings=[(old.id, changing.id, 1)])
    dispatcher = _dispatcher(store)
    assert dispatcher.enqueue_gauntlet_if_due(
        epoch=4, learner_snapshot=snapshot, model=model, architecture="se_resnet", model_params=_MODEL_PARAMS,
    )
    # Replaying the same training boundary must not even create a duplicate checkpoint.
    assert not _dispatcher(store).enqueue_gauntlet_if_due(
        epoch=4, learner_snapshot=None, model=model, architecture="se_resnet", model_params=_MODEL_PARAMS,
    )
    (learner,) = [e for e in store.list_all_entries() if e.created_epoch == 4]
    if snapshot_kind == "periodic":
        assert snapshot is not None and learner.id == snapshot.id
    else:
        assert learner.status == EntryStatus.RETIRED
    model.load_state_dict(_policy(1).state_dict())
    later = store.add_entry(model, "se_resnet", _MODEL_PARAMS, epoch=10, role=Role.RECENT_FIXED)
    HistoricalLibrary(store, HistoricalLibraryConfig(slots=1)).refresh(10)

    with writer_session(store.db_path):
        _run_sidecar(store, stop_after_batches=2)

    (row,) = read_gauntlet_history(store.db_path)["results"]
    assert (row["epoch"], row["entry_id"], row["historical_entry_id"]) == (4, learner.id, old.id)
    assert (row["wins"], row["losses"], row["draws"]) == (4, 0, 0)
    assert (row["elo_before"], row["elo_after"]) == pytest.approx((1000.0, 1005.0))
    assert store.get_entry(learner.id).elo_historical == pytest.approx(1005.0)
    assert store.get_entry(learner.id).elo_rating == 1000.0
    assert store.get_entry(old.id).elo_historical == store.get_entry(later.id).elo_historical == 1000.0
    assert get_round_status(store.db_path, 1) == {"pending": 1}
    with closing(_connect(store.db_path)) as conn:
        assert conn.execute("SELECT status FROM tournament_gauntlet_queue").fetchone()[0] == "done"
        assert conn.execute("SELECT COUNT(*) FROM league_results").fetchone()[0] == 0


@pytest.mark.integration
def test_crash_and_interruption_recover_only_unrated_slots(benchmark_store: OpponentStore) -> None:
    store = benchmark_store
    for epoch in (1, 2):
        store.add_entry(_policy(1), "se_resnet", _MODEL_PARAMS, epoch=epoch, role=Role.RECENT_FIXED)
    assert _dispatcher(store, slots=2).enqueue_gauntlet_if_due(
        epoch=4, learner_snapshot=None, model=_policy(0), architecture="se_resnet", model_params=_MODEL_PARAMS,
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = list(workers.map(lambda wid: claim_next_gauntlet(store.db_path, worker_id=wid), ("alpha", "beta")))
    (claim,) = [c for c in claims if c is not None]
    assert len(claim.slots) == 2
    assert reset_stale_playing(store.db_path, worker_id="unrelated") == 0
    assert reset_stale_playing(store.db_path, worker_id="alpha" if claims[0] else "beta") == 1

    _run_sidecar(store, stop_after_batches=3)  # One full slot, one half-finished matchup.
    (first,) = read_gauntlet_history(store.db_path)["results"]
    assert first["historical_slot"] == 0
    assert first["wins"] == 4

    # The old pool crashed while a worker absent from the new pool owned
    # the unfinished benchmark. Its committed slot must not be rated again.
    register_worker(store.db_path, worker_id="worker-5", pid=2**30, device="cpu")
    abandoned = claim_next_gauntlet(store.db_path, worker_id="worker-5")
    assert abandoned is not None and [slot["slot_index"] for slot in abandoned.slots] == [1]
    _run_sidecar(store, stop_after_batches=2)
    row0, row1 = read_gauntlet_history(store.db_path)["results"]
    assert row0 == first
    assert row1["historical_slot"] == 1
    assert row1["wins"] == 4
    assert row1["elo_before"] == first["elo_after"]
    assert row1["elo_after"] > row1["elo_before"]
    assert claim_next_gauntlet(store.db_path, worker_id="late") is None


@pytest.mark.integration
def test_failed_history_write_does_not_advance_gauntlet_elo(benchmark_store: OpponentStore) -> None:
    store = benchmark_store
    store.add_entry(_policy(1), "se_resnet", _MODEL_PARAMS, epoch=1, role=Role.RECENT_FIXED)
    assert _dispatcher(store).enqueue_gauntlet_if_due(
        epoch=4, learner_snapshot=None, model=_policy(0), architecture="se_resnet", model_params=_MODEL_PARAMS,
    )
    with closing(_connect(store.db_path)) as conn:
        conn.execute(
            "CREATE TRIGGER fail_history BEFORE INSERT ON gauntlet_results "
            "BEGIN SELECT RAISE(ABORT, 'history unavailable'); END",
        )
        _run_sidecar(store, stop_after_batches=2)
        learner_id, status = conn.execute("SELECT learner_entry_id, status FROM tournament_gauntlet_queue").fetchone()
    assert status == "failed"
    assert store.get_entry(learner_id).elo_historical == 1000.0
    assert not read_gauntlet_history(store.db_path)["results"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("epoch", "enabled", "history_enabled", "has_anchor"),
    [(0, True, True, True), (3, True, True, True), (4, False, True, True), (4, True, False, True), (4, True, True, False)],
)
def test_unscheduled_or_empty_gauntlet_does_not_publish_a_checkpoint(
    benchmark_store: OpponentStore, epoch: int, enabled: bool, history_enabled: bool, has_anchor: bool,
) -> None:
    store = benchmark_store
    if has_anchor:
        store.add_entry(_policy(1), "se_resnet", _MODEL_PARAMS, epoch=1, role=Role.RECENT_FIXED)
    before = store.list_all_entries()
    dispatcher = _dispatcher(store, enabled=enabled, history_enabled=history_enabled)
    assert not dispatcher.enqueue_gauntlet_if_due(
        epoch=epoch, learner_snapshot=None, model=_policy(0), architecture="se_resnet", model_params=_MODEL_PARAMS,
    )
    assert store.list_all_entries() == before
    assert claim_next_gauntlet(store.db_path, worker_id="idle") is None
