"""League durability and disposable display samples have independent writers."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Timer
from types import SimpleNamespace

import pytest

from keisei.db import (
    SCHEMA_VERSION,
    init_db,
    read_game_snapshots,
    read_game_snapshots_since,
    read_metrics_since,
    read_tournament_stats,
    read_training_state,
    telemetry_path,
    update_heartbeat,
    update_training_progress,
    write_epoch_summary,
    write_game_snapshots,
    write_tournament_stats,
    write_training_state,
)
from keisei.db.showcase import read_heartbeat, write_heartbeat
from keisei.db.tournament import start_tournament_run
from keisei.db.tournament_queue import get_worker_health, register_worker, write_worker_heartbeat


@pytest.fixture
def league(tmp_path: Path) -> str:
    path = str(tmp_path / "league.db")
    init_db(path)
    write_training_state(path, {
        "config_json": "{}", "display_name": "learner", "model_arch": "resnet",
        "algorithm_name": "ppo", "started_at": "2026-01-01T00:00:00Z",
        "current_epoch": 4, "current_step": 40, "checkpoint_path": "epoch4.pt",
    })
    start_tournament_run(path, mode="sidecar")
    return path


def _publish(db: str) -> None:
    update_heartbeat(db, progress=(4, 47, "rollout"))
    write_game_snapshots(db, [{
        "game_id": 7, "board_json": "[]", "hands_json": "{}", "current_player": "white",
        "ply": 11, "is_over": 0, "result": "in_progress", "sfen": "startpos", "in_check": 0,
        "move_history_json": '[{"action":17}]', "opponent_id": 987654,
    }])
    write_worker_heartbeat(db, worker_id="worker", pid=567, device="cpu", pairings_done=3)
    write_tournament_stats(db, SimpleNamespace(total_games=8, round_duration_s=4), mode="sidecar")
    write_heartbeat(db, pid=456)


def test_all_samples_flow_through_an_alias_while_league_writer_is_busy(league: str, tmp_path: Path) -> None:
    alias = tmp_path / "alias.db"
    alias.symlink_to(league)
    register_worker(league, worker_id="worker", pid=123, device="cuda")
    with closing(sqlite3.connect(league)) as owner:
        owner.execute("BEGIN IMMEDIATE")
        _publish(str(alias))
        state = read_training_state(league)
        assert state["current_step"] == 47 and state["checkpoint_path"] == "epoch4.pt"
        (game,), ts, gid = read_game_snapshots_since(league, "")
        assert game["move_history_json"] == '[{"action":17}]' and game["opponent_id"] == 987654
        assert read_game_snapshots_since(league, ts, gid)[0] == []
        assert read_heartbeat(league)["runner_pid"] == 456
        (worker,) = get_worker_health(league)
        assert (worker.pid, worker.pairings_done) == (567, 3)
        stats = read_tournament_stats(league)
        assert stats["games_per_min"] == 120 and stats["sidecar"]["online_workers"] == 1
        assert owner.execute("SELECT current_epoch, current_step FROM training_state").fetchone() == (4, 40)
        assert owner.execute("SELECT pid, device, pairings_done FROM tournament_worker_heartbeat").fetchone() == (
            123, "cuda", 0,
        )
    assert not Path(f"{alias}.telemetry.db").exists()
    with closing(sqlite3.connect(f"{league}.telemetry.db")) as live:
        assert live.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert live.execute("SELECT current_step FROM training_heartbeat").fetchone() == (47,)


def test_telemetry_writer_cannot_block_or_undo_durable_commits(league: str) -> None:
    _publish(league)
    with closing(sqlite3.connect(telemetry_path(league))) as live:
        live.execute("BEGIN IMMEDIATE")
        write_epoch_summary(league, {"epoch": 4, "step": 48}, 5, 48, phase="rollout")
        assert read_training_state(league)["current_epoch"] == 5
        assert [row["step"] for row in read_metrics_since(league, 0)] == [48]
        start_tournament_run(league, mode="sidecar")
        stats = read_tournament_stats(league)
        assert "games_per_min" not in stats and stats["sidecar"]["games_last_5m"] == 0
        start_tournament_run(league, mode="in_process")
        assert read_tournament_stats(league) is None
    write_tournament_stats(league, SimpleNamespace(total_games=5), mode="sidecar")
    assert read_tournament_stats(league) is None


def test_restore_disowns_an_ahead_cursor_and_its_delayed_samples(league: str) -> None:
    update_heartbeat(league, progress=(4, 47, "update"))
    update_heartbeat(league, progress=(4, 43, "rollout"))
    update_heartbeat(league)
    before = read_training_state(league)
    assert (before["current_step"], before["phase"]) == (47, "update")
    update_training_progress(league, 4, 40, "epoch4.pt", phase="rollout")
    update_heartbeat(league, progress=(4, 48, "update"), sampled_at=before["heartbeat_at"])
    update_heartbeat(league)
    after = read_training_state(league)
    assert (after["current_step"], after["phase"]) == (40, "rollout")
    update_heartbeat(league, progress=(4, 41, "rollout"))
    assert read_training_state(league)["current_step"] == 41


@pytest.mark.parametrize("restart", [False, True])
def test_missing_display_file_rebuilds_without_touching_checkpoint(league: str, restart: bool) -> None:
    _publish(league)
    Path(telemetry_path(league)).unlink()
    with closing(sqlite3.connect(league)) as owner:
        owner.execute("BEGIN IMMEDIATE")
        if restart:
            init_db(league)
        assert read_game_snapshots(league) == []
        assert read_heartbeat(league) is None and get_worker_health(league) == []
        assert read_tournament_stats(league)["sidecar"]["online_workers"] == 0
        state = read_training_state(league)
        assert (state["current_step"], state["checkpoint_path"]) == (40, "epoch4.pt")
        _publish(league)
    init_db(league)
    assert read_training_state(league)["current_step"] == 47
    assert read_game_snapshots(league)[0]["ply"] == 11


def test_replacing_only_the_league_discards_old_display_rows(league: str) -> None:
    _publish(league)
    Path(league).unlink()
    init_db(league)
    assert read_training_state(league) is None
    assert read_game_snapshots(league) == [] and read_heartbeat(league) is None
    assert get_worker_health(league) == [] and read_tournament_stats(league) is None


def test_legacy_league_rows_do_not_supply_live_statistics(league: str) -> None:
    with closing(sqlite3.connect(league)) as old:
        old.executescript("""
            UPDATE schema_version SET version = 11;
            CREATE TABLE tournament_stats (id INTEGER PRIMARY KEY, total_games INTEGER);
            INSERT INTO tournament_stats VALUES (1, 8000);
            INSERT INTO tournament_worker_heartbeat VALUES ('retired', 12, 'cpu', datetime('now'), 42);
            CREATE TABLE showcase_heartbeat (id INTEGER PRIMARY KEY, runner_pid INTEGER);
            INSERT INTO showcase_heartbeat VALUES (1, 999);
            CREATE TABLE game_snapshots (game_id INTEGER PRIMARY KEY);
            INSERT INTO game_snapshots VALUES (999);
        """)
    init_db(league)
    stats = read_tournament_stats(league)
    assert "total_games" not in stats and stats["sidecar"]["online_workers"] == 0
    assert get_worker_health(league) == [] and read_heartbeat(league) is None
    assert read_game_snapshots(league) == []
    assert read_training_state(league)["checkpoint_path"] == "epoch4.pt"


def test_worker_startup_waits_out_exclusive_display_open(league: str) -> None:
    # Force contention during journal_mode negotiation, not the first INSERT.
    _publish(league)
    with closing(sqlite3.connect(telemetry_path(league), check_same_thread=False)) as owner:
        owner.execute("PRAGMA journal_mode=DELETE")
        owner.execute("BEGIN EXCLUSIVE")
        release = Timer(0.3, owner.rollback)
        release.start()
        try:
            init_db(league)
        finally:
            release.join()
    write_worker_heartbeat(league, worker_id="second", pid=890, device="cpu")
    assert {worker.worker_id for worker in get_worker_health(league)} == {"worker", "second"}
    assert read_training_state(league)["current_step"] == 47


def test_concurrent_bootstrap_publishes_one_schema_and_one_display_store(tmp_path: Path) -> None:
    path = str(tmp_path / "new.db")
    start = Barrier(4)

    def initialize(i: int) -> None:
        start.wait(timeout=3)
        init_db(path)
        write_worker_heartbeat(path, worker_id=f"worker-{i}", pid=i + 1, device="cpu")

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(initialize, range(4)))
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(SCHEMA_VERSION,)]
    assert {worker.worker_id for worker in get_worker_health(path)} == {f"worker-{i}" for i in range(4)}
