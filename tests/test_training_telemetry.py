"""Ordering and contention at the trainer's dashboard/database boundary."""

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from keisei.db import (
    read_game_snapshots,
    read_metrics_since,
    read_training_state,
    telemetry_path,
    update_heartbeat,
    update_training_progress,
    write_epoch_summary,
    write_game_snapshots,
    write_training_state,
)
from keisei.training import telemetry


@pytest.fixture(name="db")
def _training_db(db):
    path = str(db)
    write_training_state(path, {
        "config_json": "{}", "display_name": "training", "model_arch": "se_resnet",
        "algorithm_name": "katago_ppo", "started_at": "2026-01-01T00:00:00Z",
    })
    return path


def test_backlog_keeps_latest_of_each_kind_and_heartbeat_goes_first(db, monkeypatch):
    with closing(sqlite3.connect(telemetry_path(db))) as conn:
        conn.executescript("""
            CREATE TABLE publications (kind TEXT, step INTEGER);
            CREATE TRIGGER published_game AFTER INSERT ON game_snapshots BEGIN
                INSERT INTO publications VALUES ('snapshot', NEW.ply);
            END;
            CREATE TRIGGER published_progress AFTER INSERT ON training_heartbeat BEGIN
                INSERT INTO publications VALUES (NEW.phase, NEW.current_step);
            END;
        """)

    started = threading.Event()
    resume = threading.Event()
    timed_out = threading.Event()

    def slow_write(path, snapshots):
        started.set()
        if not resume.wait(2):
            timed_out.set()
        write_game_snapshots(path, snapshots)

    monkeypatch.setattr(telemetry, "write_game_snapshots", slow_write)
    with closing(telemetry.TelemetryWriter(db)) as writer:
        try:
            writer.snapshots([{"ply": 1}], [0.0], None)
            assert started.wait(2)
            values = [0.25]
            for step in range(2, 101):
                writer.heartbeat(0, step, "rollout")
                writer.snapshots([{"ply": step, "board": [[step]], "move_history": [{"action": step}]}], values, None)
            writer.heartbeat(0, 100, "update")
            values[0] = -0.75
        finally:
            resume.set()

    assert not timed_out.is_set()
    with closing(sqlite3.connect(telemetry_path(db))) as conn:
        assert conn.execute("SELECT * FROM publications ORDER BY rowid").fetchall() == [
            ("snapshot", 1), ("update", 100), ("snapshot", 100),
        ]
    game = read_game_snapshots(db)[0]
    assert json.loads(game["board_json"]) == [[100]]
    assert json.loads(game["move_history_json"]) == [{"action": 100}]
    assert game["value_estimate"] == 0.25


@pytest.mark.parametrize("later_write", ["summary", "checkpoint", "rotation", "later_step"])
def test_in_flight_heartbeat_cannot_rewind_durable_progress(db, monkeypatch, later_write):
    started = threading.Event()
    resume = threading.Event()
    timed_out = threading.Event()

    def slow_heartbeat(path, *, progress, sampled_at):
        started.set()
        if not resume.wait(2):
            timed_out.set()
        update_heartbeat(path, progress=progress, sampled_at=sampled_at)

    monkeypatch.setattr(telemetry, "update_heartbeat", slow_heartbeat)
    with closing(telemetry.TelemetryWriter(db)) as writer:
        try:
            writer.heartbeat(2, 12, "update")
            assert started.wait(2)
            if later_write == "summary":
                write_epoch_summary(db, {"epoch": 2, "step": 12}, 3, 12, phase="rollout")
            elif later_write == "checkpoint":
                update_training_progress(db, 3, 12, "checkpoint.pt", phase="rollout")
            elif later_write == "rotation":
                update_training_progress(db, 3, 12, phase="rollout", learner_entry_id=8)
            else:
                update_training_progress(db, 2, 13, phase="rollout")
        finally:
            resume.set()

    assert not timed_out.is_set()
    state = read_training_state(db)
    expected = (2, 13) if later_write == "later_step" else (3, 12)
    assert (state["current_epoch"], state["current_step"]) == expected
    assert state["phase"] == "rollout"
    if later_write == "checkpoint":
        assert state["checkpoint_path"] == "checkpoint.pt"
    if later_write == "rotation":
        assert state["learner_entry_id"] == 8


@pytest.mark.parametrize("failure", ["busy", "constraint"])
def test_failed_samples_do_not_block_recovery_on_the_same_writer(db, monkeypatch, failure):
    attempted = threading.Event()

    def signal_snapshot(path, snapshots):
        try:
            write_game_snapshots(path, snapshots)
        finally:
            attempted.set()

    monkeypatch.setattr(telemetry, "write_game_snapshots", signal_snapshot)
    with closing(telemetry.TelemetryWriter(db)) as writer:
        with closing(sqlite3.connect(telemetry_path(db))) as blocker:
            if failure == "busy":
                blocker.execute("BEGIN IMMEDIATE")
            else:
                blocker.executescript("""
                    CREATE TRIGGER reject_heartbeat BEFORE INSERT ON training_heartbeat
                    WHEN NEW.current_step = 1 BEGIN SELECT RAISE(ABORT, 'bad heartbeat'); END;
                    CREATE TRIGGER reject_snapshot BEFORE INSERT ON game_snapshots
                    WHEN NEW.ply = 1 BEGIN SELECT RAISE(ABORT, 'bad snapshot'); END;
                """)
            writer.heartbeat(0, 1, "rollout")
            writer.snapshots([{"ply": 1}], [0.5], None)
            # Both attempts must finish while the competing writer still owns the lock.
            assert attempted.wait(2)
            assert read_training_state(db)["current_step"] == 0
            assert read_game_snapshots(db) == []

        writer.heartbeat(0, 2, "update")
        writer.snapshots([{"ply": 2}], [0.25], None)
    assert read_training_state(db)["current_step"] == 2
    assert read_game_snapshots(db)[0]["ply"] == 2


def test_summary_commits_without_waiting_for_a_pinned_wal_reader(db):
    with closing(sqlite3.connect(db)) as reader, ThreadPoolExecutor(max_workers=1) as pool:
        reader.execute("BEGIN")
        assert reader.execute("SELECT current_epoch FROM training_state").fetchone() == (0,)
        summary = pool.submit(write_epoch_summary, db, {"epoch": 0, "step": 8}, 1, 8, phase="rollout")
        try:
            summary.result(timeout=2)
            assert reader.execute("SELECT current_epoch FROM training_state").fetchone() == (0,)
            assert read_training_state(db)["current_epoch"] == 1
            assert [row["step"] for row in read_metrics_since(db, 0)] == [8]
        finally:
            reader.rollback()
