"""Audit only tiny standalone SQLite backups and isolated copies, never a writer session."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from keisei.db import _DDL
from keisei.db.writer import _INBOX_DDL
from scripts.league_bench.audit import audit, main

_ID = "0123456789abcdef0123456789abcdef"


@dataclass(frozen=True)
class _Backup:
    league: Path
    inbox: Path
    source: Path
    copy: Path

    def inspect(self, **kwargs: Any) -> dict[str, Any]:
        return audit(self.league, inbox=self.inbox, source_root=self.source, copy_root=self.copy, **kwargs)

    def sql(self, statements: str) -> None:
        with closing(sqlite3.connect(self.league)) as conn:
            conn.executescript(statements)


@pytest.fixture
def backup(tmp_path: Path) -> _Backup:
    b = _Backup(tmp_path / "league ?#1.db", tmp_path / "inbox.db", tmp_path / "absent" / "checkpoints", tmp_path / "copy")
    entry = Path("league/entries/000001")
    (b.copy / entry).mkdir(parents=True)
    (b.copy / entry / "weights.pt").write_bytes(b"opaque model bytes")
    (b.copy / entry / "metadata.json").write_text('{"entry_id": 1}')
    (b.copy / "epoch_00004.pt").write_bytes(b"opaque trainer bytes")
    with closing(sqlite3.connect(tmp_path / "fixture.db")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(_DDL)
        db.execute("INSERT INTO schema_version VALUES (12)")
        db.execute("UPDATE league_writer_receipt SET league_id=?, request_id='kept', reply=?", (_ID, '{"result":true}'))
        db.execute(
            """INSERT INTO league_entries (architecture, model_params, checkpoint_path, created_epoch, created_at, role)
               VALUES ('net', '{}', ?, 1, '', 'recent_fixed')""", (str(b.source / entry / "weights.pt"),),
        )
        db.execute(
            """INSERT INTO training_state (id, config_json, display_name, model_arch, algorithm_name, started_at, current_epoch,
                                         current_step, checkpoint_path, learner_entry_id)
               VALUES (1, ?, 'trainer', 'net', 'ppo', '2026-01-01T04:05:06.123+04:00', 5, 100, ?, 1)""",
            (json.dumps({"seeded_from": "/old/seed.pt"}), str(b.source / "epoch_00004.pt")),
        )
        db.execute("INSERT INTO metrics(epoch,step) VALUES(4,100)")
        db.commit()
        with closing(sqlite3.connect(b.league)) as dest:
            db.backup(dest)
    with closing(sqlite3.connect(b.inbox)) as inbox:
        inbox.executescript(_INBOX_DDL)
    return b


@pytest.mark.parametrize("upgraded", [False, True])
def test_standalone_snapshots_preserve_receipt_cursor_and_separate_live_remnants(
    backup: _Backup, upgraded: bool, capsys: pytest.CaptureFixture[str],
) -> None:
    if upgraded:
        backup.sql("""
            CREATE TABLE game_snapshots (id INTEGER); INSERT INTO game_snapshots VALUES(1);
            CREATE TABLE tournament_stats (id INTEGER); CREATE TABLE showcase_heartbeat (runner_pid INTEGER);
            INSERT INTO tournament_worker_heartbeat VALUES ('registered', 42, 'cpu', '2026-01-01T00:00:00Z', 2);
            INSERT INTO metrics(id,epoch,step) VALUES (77,5,101); DELETE FROM metrics WHERE id=77;
            INSERT INTO showcase_queue(entry_id_1, entry_id_2, status, requested_at)
                VALUES ('opaque A', 'opaque B', 'completed', '2026-01-01T00:00:00Z');
            INSERT INTO showcase_games(queue_id,entry_id_black,entry_id_white,status,started_at)
                VALUES (1,'opaque A','opaque B','draw','2026-01-01T00:00:01Z');
        """)
    before = {p: p.read_bytes() for p in backup.league.parent.iterdir() if p.is_file()}
    result = main([
        str(backup.league), "--inbox", str(backup.inbox), "--source-root", str(backup.source), "--copy-root", str(backup.copy),
    ])
    report = json.loads(capsys.readouterr().out)
    assert result == 0, report["blockers"]
    assert report["league_uuid"] == "01234567-89ab-cdef-0123-456789abcdef"
    assert report["trainer"]["checkpoint_completed_epoch"] == 5
    assert report["inbox"]["unfinished"] == 0
    assert "sqlite_sequence" in report["internal_tables"]
    if upgraded:
        assert report["identity_watermarks"]["metrics"] == 77
        assert report["tables"]["game_snapshots"] == {"treatment": "ignore", "rows": 1}
        assert report["tables"]["tournament_worker_heartbeat"] == {"treatment": "retire registrations", "rows": 1}
    assert {p: p.read_bytes() for p in backup.league.parent.iterdir() if p.is_file()} == before
    assert not backup.source.parent.exists()


def test_v10_inventoried_without_upgrade_or_implicit_inbox(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript('''
            CREATE TABLE schema_version(version INTEGER); INSERT INTO schema_version VALUES (10);
            CREATE TABLE game_snapshots(id INTEGER); INSERT INTO game_snapshots VALUES (1),(2);
            CREATE TABLE "unclassified""old"(id INTEGER); INSERT INTO "unclassified""old" VALUES (3);
        ''')
    Path(f"{path}.writer.db").write_bytes(b"not an authorized input")
    before = path.read_bytes()
    assert main([str(path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 10 and report["tables"]["game_snapshots"]["rows"] == 2
    assert report["tables"]['unclassified"old']["treatment"] == "unknown"
    reasons = " ".join(report["blockers"])
    assert "upgrade" in reasons and "identity" in reasons and "--inbox" in reasons
    assert "inbox" not in report and path.read_bytes() == before


@pytest.mark.parametrize(("target", "suffix"), [("league", "-wal"), ("inbox", "-journal"), ("inbox", "-shm")])
def test_sidecar_refused_before_opening_either_snapshot(backup: _Backup, target: str, suffix: str) -> None:
    path = backup.league if target == "league" else backup.inbox
    sidecar = Path(f"{path}{suffix}")
    sidecar.write_bytes(b"unresolved")
    report = backup.inspect()
    assert not report["ready"] and suffix in " ".join(report["blockers"])
    assert "tables" not in (report if target == "league" else report["inbox"])
    assert sidecar.read_bytes() == b"unresolved"


def test_unfinished_inbox_foreign_finished_jobs_and_divergent_receipt_all_block(backup: _Backup) -> None:
    with closing(sqlite3.connect(backup.inbox)) as db, db:
        db.executemany(
            "INSERT INTO jobs (request_id,league_id,operation,reply,finished_at) VALUES (?,?,'result.batch',?,?)",
            [("queued", _ID, None, None), ("old", "0" * 32, "{}", 23), ("kept", _ID, '{"result":false}', 24)],
        )
    report = backup.inspect()
    assert not report["ready"] and report["inbox"]["unfinished"] == report["inbox"]["mismatched_league"] == 1
    assert "reply disagrees" in " ".join(report["blockers"])
    missing = backup.inbox.with_name("missing")
    assert "Cannot audit inbox" in " ".join(audit(backup.league, inbox=missing)["blockers"])
    assert not missing.exists()


def test_owner_remnants_duplicate_business_keys_and_broken_foreign_keys_are_independent(backup: _Backup) -> None:
    backup.sql("""
        PRAGMA foreign_keys=OFF;
        UPDATE league_entries SET dynamic_update_worker='worker', parent_entry_id=99;
        INSERT INTO tournament_pairing_queue(round_id,entry_a_id,entry_b_id,games_target,status,enqueued_epoch)
            VALUES (1,1,1,4,'playing',3);
        INSERT INTO tournament_gauntlet_queue(epoch,learner_entry_id,games_per_matchup,status) VALUES(5,1,4,'playing');
        INSERT INTO tournament_gauntlet_slots VALUES(5,0,1,1,1,'fallback');
        INSERT INTO gauntlet_results(epoch,entry_id,historical_slot,historical_entry_id,wins,losses,draws)
            VALUES (5,1,0,1,1,0,3),(5,1,0,1,2,0,1);
        INSERT INTO showcase_queue(entry_id_1,entry_id_2,status,requested_at) VALUES('1','opaque','running','2026-01-01T01:01:01Z');
        INSERT INTO showcase_games(queue_id,entry_id_black,entry_id_white,status,started_at)
            VALUES(1,'1','opaque','in_progress','2026-01-01T01:01:02Z'),(1,'1','opaque','draw','2026-01-01T01:01:03Z');
    """)
    report = backup.inspect()
    assert report["foreign_key_violations"] == 1
    reasons = " ".join(report["blockers"])
    for detail in ("dynamic_update_worker", "tournament_pairing_queue", "tournament_gauntlet_queue", "running", "in_progress",
                   "Duplicate logical", "game count", "Duplicate showcase", "live participant"):
        assert detail in reasons


def test_cursor_step_and_checkpoint_are_not_live_telemetry_or_one_based_file_names(backup: _Backup) -> None:
    backup.sql("""
        UPDATE training_state SET current_epoch=4, learner_entry_id=42, config_json='broken';
        UPDATE metrics SET epoch=3, step=99;
    """)
    reasons = " ".join(backup.inspect()["blockers"])
    assert "expected epoch_00003.pt" in reasons and "epoch=3, step=100" in reasons
    assert "missing league entries" in reasons and "invalid types" in reasons


def test_relative_paths_need_recorded_cwd_and_cannot_escape_copy(backup: _Backup) -> None:
    backup.sql("UPDATE training_state SET checkpoint_path='checkpoints/epoch_00004.pt'")
    assert "--source-cwd" in " ".join(backup.inspect()["blockers"])
    assert backup.inspect(source_cwd=backup.source.parent)["ready"]
    trainer = backup.copy / "epoch_00004.pt"
    trainer.unlink()
    trainer.symlink_to(backup.source / "unknown.pt")
    (backup.copy / "optimizer.pt.rollback-bak").write_bytes(b"old")
    backup.sql("UPDATE league_entries SET optimizer_path='checkpoints/../untrusted.pt'")
    reasons = " ".join(backup.inspect(source_cwd=backup.source.parent)["blockers"])
    assert "Unsafe link" in reasons and "staging/rollback" in reasons and "traversal" in reasons
    assert "missing or empty" in reasons


def test_explicit_pruning_cannot_exempt_a_retired_benchmark_anchor(backup: _Backup) -> None:
    backup.sql("""
        INSERT INTO league_entries (architecture,model_params,checkpoint_path,created_epoch,status,role,parent_entry_id)
            VALUES ('net','{}','checkpoints/retired.pt',1,'retired','dynamic',1);
    """)
    assert not backup.inspect(source_cwd=backup.source.parent)["ready"]
    assert backup.inspect(pruned_entries=[2])["ready"]
    backup.sql("""
        INSERT INTO tournament_gauntlet_queue(epoch,learner_entry_id,games_per_matchup) VALUES(5,1,4);
        INSERT INTO tournament_gauntlet_slots VALUES(5,0,2,1,1,'fallback');
    """)
    report = backup.inspect(source_cwd=backup.source.parent, pruned_entries=[2])
    assert "still loadable" in " ".join(report["blockers"]) and not report["artifacts"]["pruned_retired_ids"]
