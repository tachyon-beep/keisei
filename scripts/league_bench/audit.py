"""Offline SQLite migration preflight. Supply standalone backup-API snapshots, never live files.

Inventory is available without the inbox or artifact copy, but cannot establish readiness.
Source paths are lexical labels only. Enumerate an independently frozen copy instead of
opening names from the database. No trainer, writer, telemetry or model code is imported.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import stat
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

_VERSION = 12
_PRESERVE = {
    "training_state", "metrics", "league_entries", "league_results", "elo_history", "league_transitions", "league_meta",
    "head_to_head", "historical_library", "gauntlet_results", "game_features", "style_profiles", "tournament_pairing_queue",
    "tournament_gauntlet_queue", "tournament_gauntlet_slots", "tournament_run", "tournament_totals", "showcase_queue",
    "showcase_tournament_games", "showcase_games", "showcase_moves",
}
_OBSOLETE = {"game_snapshots", "tournament_stats", "showcase_heartbeat"}
_TREATMENT = {
    **dict.fromkeys(_PRESERVE, "preserve"),
    **dict.fromkeys(_OBSOLETE, "ignore"),
    "schema_version": "translate",
    "league_writer_receipt": "translate",
    "tournament_worker_heartbeat": "retire registrations",
}
_IDENTITIES = {
    "metrics", "league_entries", "league_results", "elo_history", "league_transitions", "gauntlet_results",
    "game_features", "tournament_pairing_queue", "showcase_queue", "showcase_games", "showcase_moves",
}
_JSON_COLUMNS = {"model_params", "flavour_facts", "secondary_traits", "top_candidates"}
_BOOLEAN_COLUMNS = {"training_enabled", "bootstrapped", "in_check"}
Report = dict[str, Any]


@contextmanager
def _snapshot(path: Path) -> Iterator[sqlite3.Connection]:
    # A backup made with sqlite3_backup can retain a WAL-mode header. mode=ro alone
    # could create a new WAL/SHM. Never use immutable to bypass an existing journal.
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("supply a standalone regular backup file, not a link")
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        raise ValueError(f"found {suffix} sidecar; supply a standalone SQLite backup-API snapshot")
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA query_only = ON")
        yield conn


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _inventory(
    conn: sqlite3.Connection, report: Report, treatment: dict[str, str], blockers: list[str], label: str,
) -> set[str]:
    tables: dict[str, Any] = {}
    internal: dict[str, int] = {}
    report.update(tables=tables, internal_tables=internal)
    names: set[str] = set()
    for schema, name, kind, *_ in conn.execute("PRAGMA table_list"):
        if schema != "main" or name == "sqlite_schema" or kind == "view":
            continue
        if kind != "table":
            blockers.append(f"{label}: unsupported {kind} table {name}")
            continue
        rows = conn.execute(f"SELECT COUNT(*) FROM {_quote(name)}").fetchone()[0]
        if name.startswith("sqlite_"):
            internal[name] = rows
            continue
        names.add(name)
        tables[name] = {"rows": rows, "treatment": treatment.get(name, "unknown")}
        if name not in treatment:
            blockers.append(f"{label}: classify unknown application table {name} before transfer")

    integrity = [row[0] for row in conn.execute("PRAGMA integrity_check")]
    report["integrity_check"] = integrity
    if integrity != ["ok"]:
        blockers.append(f"{label}: failed integrity_check; obtain a clean backup")
    violations = 0
    for table, rowid, parent, _ in conn.execute("PRAGMA foreign_key_check"):
        if not violations:
            blockers.append(f"{label}: foreign_key_check failed (first: {table} row {rowid} references {parent})")
        violations += 1
    report["foreign_key_violations"] = violations
    return names


def _watermarks(conn: sqlite3.Connection, tables: set[str], report: Report) -> None:
    # A deleted tail may leave sqlite_sequence ahead of the largest surviving row.
    sequences: dict[str, int] = {}
    if "sqlite_sequence" in report["internal_tables"]:
        for name, seq in conn.execute("SELECT name, seq FROM sqlite_sequence"):
            if name in sequences or type(seq) is not int:
                report["blockers"].append("Reconcile duplicate or invalid sqlite_sequence high-water marks")
            else:
                sequences[name] = seq
    marks: dict[str, int] = {}
    for table in sorted(_IDENTITIES & tables):
        maximum = conn.execute(f"SELECT COALESCE(MAX(id),0) FROM {table}").fetchone()[0]
        if type(maximum) is not int:
            report["blockers"].append(f"{table}: invalid maximum identity")
        else:
            marks[table] = max(maximum, sequences.get(table, 0), 0)
    report["identity_watermarks"] = marks


def _identity(conn: sqlite3.Connection, tables: set[str], report: Report) -> tuple[str, str | None, str | None] | None:
    blockers = report["blockers"]
    versions = conn.execute("SELECT version FROM schema_version LIMIT 2").fetchall() if "schema_version" in tables else []
    if len(versions) != 1 or type(versions[0][0]) is not int:
        blockers.append("Missing or invalid schema_version singleton")
    else:
        version = versions[0][0]
        report["schema_version"] = version
        if version < _VERSION:
            blockers.append(f"v{version} requires upgrade to v{_VERSION} on an isolated copy with matching writer state; then re-audit")
        elif version > _VERSION:
            blockers.append(f"Unsupported v{version}; this audit covers v{_VERSION}")
    missing = sorted(_TREATMENT.keys() - _OBSOLETE - tables)
    report["missing_tables"] = missing
    if missing and report["schema_version"] == _VERSION:
        blockers.append(f"Incomplete v{_VERSION} schema: missing {', '.join(missing)}")

    receipt = "league_writer_receipt"
    rows = conn.execute(f"SELECT id, league_id, request_id, reply FROM {receipt} LIMIT 2").fetchall() if receipt in tables else []
    if len(rows) != 1 or rows[0][0] != 1:
        blockers.append("Missing or ambiguous league identity: expected one league_writer_receipt row with id=1")
        return None
    _, league_id, request, reply = rows[0]
    if not isinstance(league_id, str) or not re.fullmatch("[0-9a-fA-F]{32}", league_id):
        blockers.append("Invalid league_writer_receipt.league_id: expected exactly 32 hexadecimal digits")
        return None
    report["league_uuid"] = str(UUID(hex=league_id))
    if (request is None) != (reply is None) or (
        reply is not None and not conn.execute("SELECT json_valid(?)", (reply,)).fetchone()[0]
    ):
        blockers.append("Incomplete or invalid last writer receipt; reconcile it with the drained inbox")
    return league_id, request, reply


def _inbox(path: Path, receipt: tuple[str, str | None, str | None] | None, report: Report) -> None:
    inbox: Report = {}
    report["inbox"] = inbox
    blockers = report["blockers"]
    with _snapshot(path) as conn:
        if "jobs" not in _inventory(conn, inbox, {"jobs": "archive"}, blockers, "inbox"):
            blockers.append("Inbox backup has no jobs table")
            return
        unfinished = conn.execute("SELECT COUNT(*) FROM jobs WHERE finished_at IS NULL").fetchone()[0]
        inbox["unfinished"] = unfinished
        if unfinished:
            blockers.append(f"Drain {unfinished} unfinished inbox jobs on SQLite before freezing new backups")
        if receipt:
            league_id, request, reply = receipt
            foreign = conn.execute("SELECT COUNT(*) FROM jobs WHERE league_id IS NOT ?", (league_id,)).fetchone()[0]
            inbox["mismatched_league"] = foreign
            if foreign:
                blockers.append(f"Inbox identity mismatch: {foreign} jobs belong to another league")
            # The drainer prunes finished replies, including the last receipt. Absence is normal.
            if request is not None and conn.execute(
                "SELECT 1 FROM jobs WHERE request_id = ? AND finished_at IS NOT NULL AND reply IS NOT ?", (request, reply),
            ).fetchone():
                blockers.append("Inbox reply disagrees with the league's retained receipt")


def _valid_instant(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def _conversions(conn: sqlite3.Connection, tables: set[str], report: Report) -> None:
    # SQLite affinity is not a type constraint. Use a single pass per table and leave
    # nullable diagnostics null. Only legacy league_entries.created_at may be empty.
    conn.create_function("valid_instant", 1, _valid_instant, deterministic=True)
    for table in sorted(tables & _PRESERVE):
        checks: list[str] = []
        for name, kind in conn.execute("SELECT name, type FROM pragma_table_info(?)", (table,)):
            column = _quote(name)
            if kind.upper() == "REAL":
                invalid = (
                    f"typeof({column}) NOT IN ('real','integer') "
                    f"OR {column} NOT BETWEEN -1.7976931348623157e308 AND 1.7976931348623157e308"
                )
            elif kind.upper() == "INTEGER":
                invalid = f"typeof({column}) <> 'integer'"
                if name in _BOOLEAN_COLUMNS:
                    invalid += f" OR {column} NOT IN (0,1)"
            elif kind.upper() == "TEXT":
                invalid = f"typeof({column}) <> 'text' OR instr({column}, char(0)) > 0"
                if name.endswith("_json") or name in _JSON_COLUMNS:
                    invalid += f" OR NOT json_valid({column})"
                if name.endswith("_at") or name == "timestamp":
                    allow_empty = f"{column} <> '' AND " if (table, name) == ("league_entries", "created_at") else ""
                    invalid += f" OR ({allow_empty}NOT valid_instant({column}))"
            else:
                report["blockers"].append(f"Unsupported storage type for {table}.{name}: {kind}")
                continue
            checks.append(f"({column} IS NOT NULL AND ({invalid}))")
        invalid_rows = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {' OR '.join(checks)}").fetchone()[0]
        if invalid_rows:
            report["blockers"].append(f"{table}: {invalid_rows} rows with invalid types, booleans, JSON, numbers or UTC instants")


def _problem(conn: sqlite3.Connection, report: Report, message: str, query: str) -> None:
    count = conn.execute(f"SELECT COUNT(*) FROM ({query})").fetchone()[0]
    if count:
        report["blockers"].append(f"{message}: {count}")


def _work(conn: sqlite3.Connection, tables: set[str], report: Report) -> set[int]:
    """Return entries pinned by work, including retired snapshots still needed by a sidecar."""
    pins: set[int] = set()
    states = {
        "tournament_pairing_queue": ("playing", "pending", "done", "failed", "expired"),
        "tournament_gauntlet_queue": ("playing", "pending", "done", "failed"),
        "showcase_queue": ("running", "pending", "completed", "cancelled"),
        "showcase_games": ("in_progress", "black_win", "white_win", "draw", "abandoned"),
    }
    report["work"] = {}
    for table, allowed in states.items():
        if table not in tables:
            continue
        counts = {str(s): n for s, n in conn.execute(f"SELECT status, COUNT(*) FROM {table} GROUP BY status")}
        report["work"][table] = counts
        if counts.keys() - set(allowed):
            report["blockers"].append(f"{table}: reconcile unrecognized statuses")
        if occupied := counts.get(allowed[0]):
            report["blockers"].append(f"{table}: resolve {occupied} {allowed[0]} rows before cutover")
        if table.startswith("tournament_"):
            _problem(
                conn, report, f"{table} pending rows retaining claims",
                f"SELECT 1 FROM {table} WHERE status='pending' AND (worker_id IS NOT NULL OR claimed_at IS NOT NULL)",
            )
    if "league_entries" in tables:
        _problem(conn, report, "Release dynamic_update_worker reservations",
                 "SELECT 1 FROM league_entries WHERE dynamic_update_worker IS NOT NULL")
        _problem(conn, report, "Broken parent_entry_id references",
                 "SELECT 1 FROM league_entries WHERE parent_entry_id NOT IN (SELECT id FROM league_entries)")
    if "tournament_pairing_queue" in tables:
        for a, b in conn.execute("SELECT entry_a_id, entry_b_id FROM tournament_pairing_queue WHERE status IN ('pending','playing')"):
            pins.update((a, b))
        completed = conn.execute(
            "SELECT COUNT(*) FROM (SELECT round_id FROM tournament_pairing_queue GROUP BY round_id HAVING MIN(status='done')=1)"
        ).fetchone()[0]
        report["completed_rounds"] = completed
        if "tournament_totals" in tables:
            totals = conn.execute("SELECT completed_rounds FROM tournament_totals WHERE id=1").fetchone()
            if not totals or totals[0] != completed:
                report["blockers"].append("Reconcile tournament_totals.completed_rounds with all-done rounds")
    if "historical_library" in tables:
        pins.update(r[0] for r in conn.execute("SELECT entry_id FROM historical_library WHERE entry_id IS NOT NULL"))
    if "tournament_gauntlet_queue" in tables:
        pins.update(r[0] for r in conn.execute("SELECT learner_entry_id FROM tournament_gauntlet_queue WHERE status <> 'done'"))
        _problem(conn, report, "Repair failed historical benchmarks", "SELECT 1 FROM tournament_gauntlet_queue WHERE status='failed'")
    if {"tournament_gauntlet_slots", "tournament_gauntlet_queue"} <= tables:
        pins.update(r[0] for r in conn.execute(
            "SELECT historical_entry_id FROM tournament_gauntlet_slots "
            "JOIN tournament_gauntlet_queue USING(epoch) WHERE status <> 'done'"
        ))
    if "showcase_queue" in tables:
        for request, black, white in conn.execute(
            "SELECT id, entry_id_1, entry_id_2 FROM showcase_queue WHERE status IN ('pending','running')"
        ):
            # Only live requests resolve IDs. Old game history may have opaque text IDs.
            for value in (black, white):
                if isinstance(value, str) and re.fullmatch("[0-9]{1,19}", value) and 0 < int(value) < 2**63:
                    pins.add(int(value))
                else:
                    report["blockers"].append(f"showcase_queue {request}: invalid live participant ID")
    return pins


def _history(conn: sqlite3.Connection, tables: set[str], report: Report) -> None:
    for table, key in (
        ("historical_library", "slot_index"),
        ("tournament_gauntlet_slots", "epoch, slot_index"),
        ("gauntlet_results", "epoch, entry_id, historical_slot"),
        ("showcase_tournament_games", "queue_id"),
        ("showcase_moves", "game_id, ply"),
    ):
        if table in tables:
            _problem(conn, report, f"Duplicate logical keys in {table} ({key})",
                     f"SELECT 1 FROM {table} GROUP BY {key} HAVING COUNT(*) > 1")
    if {"tournament_gauntlet_slots", "tournament_gauntlet_queue", "gauntlet_results"} <= tables:
        _problem(conn, report, "Benchmarks missing frozen slots or completed results", """
            SELECT 1 FROM tournament_gauntlet_queue q LEFT JOIN tournament_gauntlet_slots s USING(epoch)
            LEFT JOIN gauntlet_results r ON r.epoch=q.epoch AND r.entry_id=q.learner_entry_id AND r.historical_slot=s.slot_index
            WHERE s.slot_index IS NULL OR (q.status='done' AND r.id IS NULL)
        """)
        # Legacy in-process results need not have a queue row. Never infer one.
        _problem(conn, report, "Benchmark results inconsistent with frozen learner, opponent or game count", """
            SELECT 1 FROM gauntlet_results r JOIN tournament_gauntlet_queue q USING(epoch)
            LEFT JOIN tournament_gauntlet_slots s ON s.epoch=r.epoch AND s.slot_index=r.historical_slot
            WHERE r.entry_id <> q.learner_entry_id OR s.historical_entry_id IS NOT r.historical_entry_id
               OR r.wins + r.losses + r.draws <> q.games_per_matchup
        """)
    if "showcase_games" in tables:
        _problem(conn, report, "Duplicate showcase queue links",
                 "SELECT 1 FROM showcase_games WHERE queue_id IS NOT NULL GROUP BY queue_id HAVING COUNT(*) > 1")
    if "league_results" in tables:
        _problem(conn, report, "Invalid league game counts", """
            SELECT 1 FROM league_results WHERE num_games <> wins_a+wins_b+draws OR num_games <= 0 OR MIN(wins_a,wins_b,draws) < 0
        """)
    if {"league_results", "head_to_head"} <= tables:
        _problem(conn, report, "Reconcile head_to_head with league_results", """
            WITH expected AS (
                SELECT MIN(entry_a_id,entry_b_id) a, MAX(entry_a_id,entry_b_id) b,
                       SUM(CASE WHEN entry_a_id < entry_b_id THEN wins_a ELSE wins_b END) w,
                       SUM(CASE WHEN entry_a_id < entry_b_id THEN wins_b ELSE wins_a END) l,
                       SUM(draws) d, SUM(num_games) g, MAX(epoch) e
                FROM league_results WHERE entry_a_id <> entry_b_id GROUP BY a,b
            ), actual AS (SELECT entry_a_id,entry_b_id,wins_a,wins_b,draws,games,last_epoch FROM head_to_head)
            SELECT * FROM (SELECT * FROM expected EXCEPT SELECT * FROM actual)
            UNION ALL SELECT * FROM (SELECT * FROM actual EXCEPT SELECT * FROM expected)
        """)


class _Artifacts:
    """Index only the explicit isolated copy; resolve database references purely in memory."""

    def __init__(self, report: Report, source: Path | None, copy: Path | None, cwd: Path | None) -> None:
        self.blockers: list[str] = report["blockers"]
        self.source = source
        self.cwd = cwd
        self.files: set[Path] = set()
        self.metadata: dict[Path, dict[str, Any]] = {}
        self.references: dict[Path, str] = {}
        self.summary: Report = {"copy_checked": False, "pruned_retired_ids": [], "config_paths": []}
        report["artifacts"] = self.summary
        if not source or not copy:
            self.blockers.append("Supply --source-root and --copy-root to check the isolated artifact copy")
            return
        if any(not p.is_absolute() or ".." in p.parts or p.anchor != "/" for p in (source, copy, cwd) if p is not None):
            self.blockers.append("Use absolute, normalized roots and recorded --source-cwd")
            return
        if source.is_relative_to(copy) or copy.is_relative_to(source):
            self.blockers.append("Source and isolated copy roots must be disjoint")
            return
        # Do not resolve() a symlink even to check its destination: it may point at production.
        try:
            for parent in (*reversed(copy.parents), copy):
                if not stat.S_ISDIR(parent.lstat().st_mode):
                    self.blockers.append("Isolated copy root and its ancestors must be directories, not symlinks")
                    return
            self._scan(copy)
        except OSError as exc:
            self.blockers.append(f"Cannot inspect isolated artifact copy: {exc}")
            return
        self.summary["copy_checked"] = True
        self.summary["nonempty_files"] = len(self.files)
        for directory, data in self.metadata.items():
            self.config(data, str(directory / "metadata.json"))

    def _scan(self, root: Path) -> None:
        stack = [root]
        while stack:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    key = path.relative_to(root)
                    info = entry.stat(follow_symlinks=False)
                    if entry.name.endswith((".tmp", ".rollback-bak", ".rollback", ".staging", ".partial")) or re.fullmatch(
                        r"tmp[a-z0-9_]{8}", entry.name,
                    ):
                        self.blockers.append(f"Reconcile staging/rollback artifact {key}")
                    if stat.S_ISDIR(info.st_mode):
                        stack.append(path)
                    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        self.blockers.append(f"Unsafe link or special file in isolated copy: {key}")
                    elif entry.name == "metadata.json":
                        try:
                            data = json.loads(path.read_bytes())
                        except ValueError:
                            data = None
                        if not isinstance(data, dict):
                            self.blockers.append(f"Invalid metadata.json at {key}")
                            continue
                        self.metadata[key.parent] = data
                    elif info.st_size:
                        self.files.add(key)

    def _key(self, raw: object, label: str) -> Path | None:
        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw or "\\" in raw or raw.startswith(("~", "//")) or ":" in raw:
            self.blockers.append(f"{label}: missing or ambiguous artifact path")
            return None
        path = Path(raw)
        if ".." in path.parts:
            self.blockers.append(f"{label}: path traversal is not permitted")
            return None
        if not path.is_absolute():
            if self.cwd is None:
                if not self.summary.get("relative_paths"):
                    self.blockers.append("Legacy relative artifact paths require the recorded --source-cwd")
                self.summary["relative_paths"] = self.summary.get("relative_paths", 0) + 1
                return None
            path = self.cwd / path
        if not self.source:
            return None
        if not path.is_relative_to(self.source):
            self.blockers.append(f"{label}: outside the recorded source root")
            return None
        return path.relative_to(self.source)

    def config(self, data: object, label: str) -> None:
        if isinstance(data, list):
            for item in data:
                self.config(item, label)
        elif isinstance(data, dict):
            for name, value in data.items():
                if name in ("db_path", "seeded_from", "checkpoint_dir", "checkpoint_path", "optimizer_path") and value is not None:
                    field = f"{label}.{name}"
                    self.summary["config_paths"].append(field)
                    # A database path must be replaced, and seed provenance made inert;
                    # neither is an operational file reference in the new artifact root.
                    if name not in ("db_path", "seeded_from"):
                        key = self._key(value, field)
                        if key is not None and name != "checkpoint_dir" and key not in self.files and self.summary["copy_checked"]:
                            self.blockers.append(f"{field}: missing file in isolated copy")
                else:
                    self.config(value, label)

    def require(self, raw: object, label: str) -> Path | None:
        key = self._key(raw, label)
        if key is not None:
            if self.summary["copy_checked"] and key not in self.files:
                self.blockers.append(f"{label}: missing or empty required file in isolated copy")
            if key in self.references:
                self.blockers.append(f"{label} and {self.references[key]} alias one artifact")
            self.references[key] = label
        return key


def _trainer(conn: sqlite3.Connection, tables: set[str], report: Report, artifacts: _Artifacts, pins: set[int]) -> None:
    if "training_state" not in tables:
        return
    rows = conn.execute(
        "SELECT id, current_epoch, current_step, learner_entry_id, checkpoint_path, config_json FROM training_state LIMIT 2"
    ).fetchall()
    if len(rows) != 1 or rows[0][0] != 1:
        report["blockers"].append("No unique durable training_state: cannot establish the resume boundary")
        return
    _, epoch, step, learner, path, config_json = rows[0]
    artifacts.require(path, "training_state.checkpoint_path")
    if type(epoch) is not int or type(step) is not int:
        report["blockers"].append("Invalid training_state epoch or step")
        return
    trainer: Report = {"current_epoch": epoch, "current_step": step}
    report["trainer"] = trainer
    if epoch <= 0 or step <= 0:
        report["blockers"].append("Expected a positive completed training epoch and step; verify seed/SL transitions separately")
    if type(learner) is not int or learner <= 0:
        report["blockers"].append("Missing or invalid training_state.learner_entry_id")
    else:
        trainer["learner_entry_id"] = learner
        pins.add(learner)
    match = re.fullmatch(r"epoch_([0-9]{1,19})\.pt", Path(path).name) if isinstance(path, str) else None
    trainer["checkpoint_completed_epoch"] = int(match[1]) + 1 if match else None
    if trainer["checkpoint_completed_epoch"] != epoch:
        report["blockers"].append(f"Checkpoint name must match {epoch} completed epochs (expected epoch_{epoch - 1:05d}.pt)")
    if "metrics" in tables:
        latest = conn.execute("SELECT epoch, step FROM metrics ORDER BY epoch DESC, id DESC LIMIT 2").fetchall()
        if not latest or latest[0] != (epoch - 1, step) or (len(latest) == 2 and latest[1][0] == epoch - 1):
            report["blockers"].append(f"Reconcile latest metrics with durable trainer: expected one epoch={epoch - 1}, step={step}")
    if isinstance(config_json, str) and conn.execute("SELECT json_valid(?)", (config_json,)).fetchone()[0]:
        config = json.loads(config_json)
        if not isinstance(config, dict):
            report["blockers"].append("training_state.config_json must be an object")
        else:
            artifacts.config(config, "training_state.config_json")
            settings = config.get("league")
            if isinstance(settings, dict):
                mode = settings.get("tournament_mode") if settings.get("tournament_enabled", True) else "disabled"
                if mode in (None, "sidecar", "in_process", "disabled"):
                    trainer["tournament_mode"] = mode
                else:
                    report["blockers"].append("Unrecognized tournament mode in training_state.config_json")


def _entries(
    conn: sqlite3.Connection, report: Report, artifacts: _Artifacts, pins: set[int], pruned: set[int],
) -> None:
    for entry, status, role, parent, updates, path, optimizer in conn.execute(
        "SELECT id, status, role, parent_entry_id, update_count, checkpoint_path, optimizer_path FROM league_entries ORDER BY id"
    ):
        label = f"league_entries {entry}"
        # Original fixed snapshots remain eligible for future historical selection even
        # when retired. A missing file is never by itself evidence of intentional pruning.
        original = parent is None and role != "dynamic" and not updates
        if entry in pruned and status == "retired" and entry not in pins and not original:
            artifacts.summary["pruned_retired_ids"].append(entry)
            pruned.remove(entry)
            continue
        pins.discard(entry)
        weights = artifacts.require(path, f"{label}.checkpoint_path")
        if optimizer is not None or (role == "dynamic" and updates):
            artifacts.require(optimizer, f"{label}.optimizer_path")
        if weights is not None and artifacts.summary["copy_checked"]:
            metadata = artifacts.metadata.get(weights.parent)
            if weights.name == "weights.pt" and metadata is None:
                report["blockers"].append(f"{label}: missing metadata.json in flat bundle")
            if metadata is not None:
                if metadata.get("entry_id") != entry:
                    report["blockers"].append(f"{label}: metadata.json identifies a different entry")
                for field, expected in (("optimizer_path", optimizer), ("checkpoint_path", path)):
                    if field in metadata and metadata[field] != expected:
                        report["blockers"].append(f"{label}: metadata.json {field} disagrees with the durable pointer")
    if pins:
        report["blockers"].append(f"Trainer or scheduled work references {len(pins)} missing league entries")
    if pruned:
        report["blockers"].append(f"Cannot mark missing or still loadable entries as pruned: {sorted(pruned)}")
    artifacts.summary["mapped_references"] = len(artifacts.references)


def audit(
    backup: Path, *, inbox: Path | None = None, source_root: Path | None = None, copy_root: Path | None = None,
    source_cwd: Path | None = None, pruned_entries: Sequence[int] = (),
) -> Report:
    """Report offline preflight findings, not permission to import or start a trainer."""
    blockers: list[str] = []
    report: Report = {
        "schema_version": None, "required_schema_version": _VERSION, "blockers": blockers,
        "telemetry": "ignored; no telemetry database opened",
        "manual_checks": [
            "Confirm the backups form one frozen recovery set, especially when the writer inbox is empty.",
            "Verify producers stopped; retire worker registrations and reconcile shutdown-induced failures.",
            "Rebase copied operational paths, replace database paths and make seeded_from inert before any clone startup.",
            "Verify hashes and load checkpoint/model state, epoch, step and learner on an isolated clone; no weights opened here.",
        ],
    }
    receipt = None
    try:
        with _snapshot(backup) as conn:
            tables = _inventory(conn, report, _TREATMENT, blockers, "league")
            receipt = _identity(conn, tables, report)
            _watermarks(conn, tables, report)
            _conversions(conn, tables, report)
            pins = _work(conn, tables, report)
            _history(conn, tables, report)
            artifacts = _Artifacts(report, source_root, copy_root, source_cwd)
            _trainer(conn, tables, report, artifacts, pins)
            if "league_entries" in tables:
                _entries(conn, report, artifacts, pins, set(pruned_entries))
    except (OSError, sqlite3.Error, ValueError) as exc:
        blockers.append(f"Cannot audit league backup or isolated artifact copy: {exc}")
    if inbox is None:
        blockers.append("Supply the matching --inbox backup to verify writer drain; no adjacent files are inferred")
    else:
        try:
            _inbox(inbox, receipt, report)
        except (OSError, sqlite3.Error, ValueError) as exc:
            blockers.append(f"Cannot audit inbox backup: {exc}")
    report["ready"] = not blockers
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path, help="standalone league backup-API snapshot")
    parser.add_argument("--inbox", type=Path, help="standalone matching writer inbox backup")
    parser.add_argument("--source-root", type=Path, help="recorded absolute checkpoint root (never opened)")
    parser.add_argument("--source-cwd", type=Path, help="recorded absolute working directory for legacy relative paths")
    parser.add_argument("--copy-root", type=Path, help="absolute root of an isolated, frozen checkpoint copy")
    parser.add_argument(
        "--pruned-entry", type=int, action="append", default=[], help="explicitly pruned, unreferenced retired ID (repeatable)",
    )
    args = parser.parse_args(argv)
    report = audit(
        args.backup, inbox=args.inbox, source_root=args.source_root, copy_root=args.copy_root,
        source_cwd=args.source_cwd, pruned_entries=args.pruned_entry,
    )
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
