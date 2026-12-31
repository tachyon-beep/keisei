"""SQLite database layer — schema, migrations, read/write helpers.

League tables are initialized together, with migrations registered in
:mod:`keisei.db._migrations`. Disposable dashboard samples have an independent
WAL and schema in :mod:`keisei.db.telemetry`.

The public read/write API is re-exported from this package, so every existing
``from keisei.db import …`` site keeps working.
"""

from __future__ import annotations

import re
from contextlib import closing

from keisei.db import (
    _migrations,
    game_features,
    gauntlet,
    head_to_head,
    historical,
    league,
    metrics,
    showcase,
    style_profiles,
    tournament,
    tournament_queue,
    training_state,
    writer,
)
from keisei.db._connection import _connect
from keisei.db.game_features import (
    read_all_game_features,
    read_game_features_for_checkpoint,
    write_game_features,
)
from keisei.db.head_to_head import backfill_head_to_head, read_head_to_head
from keisei.db.league import read_elo_history, read_league_data
from keisei.db.metrics import read_metrics_since, write_metrics
from keisei.db.snapshots import (
    read_game_snapshots,
    read_game_snapshots_since,
    write_game_snapshots,
)
from keisei.db.style_profiles import (
    read_style_profiles,
    write_style_profile,
    write_style_profiles,
)
from keisei.db.telemetry import connect_telemetry, telemetry_path
from keisei.db.tournament import read_tournament_stats, write_tournament_stats
from keisei.db.training_state import (
    read_training_state,
    set_total_epochs,
    update_heartbeat,
    update_training_progress,
    write_epoch_summary,
    write_training_state,
)

SCHEMA_VERSION = 12

# The pairing queue must exist before the round accounting triggers.
_SCHEMA_VERSION_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);\n"
)
_DDL_MODULES = (
    metrics,
    training_state,
    league,
    head_to_head,
    historical,
    gauntlet,
    tournament_queue,
    tournament,
    game_features,
    showcase,
    style_profiles,
    writer,
)
_DDL = _SCHEMA_VERSION_DDL + "".join(module.DDL for module in _DDL_MODULES)
# Even an INSERT OR IGNORE seed takes a writer reservation. Detect missing
# additive DDL without running those seeds on every worker or dashboard start.
_SCHEMA_OBJECTS = frozenset(re.findall(r"CREATE (?:UNIQUE )?(?:TABLE|INDEX|TRIGGER) IF NOT EXISTS (\w+)", _DDL))


def init_db(db_path: str) -> None:
    """Bootstrap both stores, serializing startup with other publishers."""
    # Migrations may own transactions themselves, so serialize across the
    # entire version check, schema install, migration chain and version bump.
    with writer.publication_lock(db_path), closing(_connect(db_path)) as conn:
        objects = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        row = conn.execute("SELECT version FROM schema_version").fetchone() if "schema_version" in objects else None
        db_version = row[0] if row else 0
        if db_version > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema version {db_version} is newer than "
                f"expected version {SCHEMA_VERSION}. "
                f"Upgrade the application or delete the database."
            )
        if db_version < SCHEMA_VERSION or not _SCHEMA_OBJECTS.issubset(objects):
            conn.executescript(_DDL)
        if db_version < SCHEMA_VERSION:
            _migrations.apply_migrations(conn, db_version, SCHEMA_VERSION)
            if row is None:
                conn.execute(
                    "INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,)
                )
            else:
                conn.execute(
                    "UPDATE schema_version SET version = ?", (SCHEMA_VERSION,)
                )
            conn.commit()
        league_id = conn.execute("SELECT league_id FROM league_writer_receipt WHERE id = 1").fetchone()[0]
        connect_telemetry(db_path, league_id=league_id).close()


def wal_checkpoint(db_path: str) -> tuple[int, int, int]:
    """Force a WAL checkpoint to prevent unbounded WAL growth.

    Uses TRUNCATE mode: merges the WAL back into the main DB and resets the
    WAL file to zero length.  This is safe to call while other connections
    are reading — SQLite will checkpoint as many pages as possible and report
    the remainder.

    Returns (busy, log_pages, checkpointed_pages).
    """
    conn = _connect(db_path)
    try:
        row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        return (row[0], row[1], row[2]) if row else (0, 0, 0)
    finally:
        conn.close()


__all__ = [
    "SCHEMA_VERSION",
    "_connect",
    "init_db",
    "telemetry_path",
    "wal_checkpoint",
    "write_metrics",
    "read_metrics_since",
    "write_game_snapshots",
    "read_game_snapshots",
    "read_game_snapshots_since",
    "write_training_state",
    "read_training_state",
    "set_total_epochs",
    "update_heartbeat",
    "update_training_progress",
    "write_epoch_summary",
    "read_league_data",
    "read_elo_history",
    "read_head_to_head",
    "backfill_head_to_head",
    "write_tournament_stats",
    "read_tournament_stats",
    "write_game_features",
    "read_game_features_for_checkpoint",
    "read_all_game_features",
    "write_style_profile",
    "write_style_profiles",
    "read_style_profiles",
]
