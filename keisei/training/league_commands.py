"""The league writer's command boundary. The caller owns transaction and receipt."""

from __future__ import annotations

import sqlite3
from typing import Any

from keisei.db.league import carry_forward_elo
from keisei.db.style_profiles import upsert_profiles
from keisei.db.tournament import _start_tournament_run
from keisei.db.tournament_queue import apply_queue_job
from keisei.db.training_state import apply_training_job


def apply_job(db_path: str, conn: sqlite3.Connection, operation: str, payload: dict[str, Any]) -> Any:
    """Apply one domain command; never accept client-supplied SQL or callables."""
    if operation.startswith("queue."):
        return apply_queue_job(conn, operation, payload)
    if operation.startswith("result."):
        from keisei.training.league_results import apply_result_job

        return apply_result_job(db_path, conn, operation, payload)
    if operation == "trainer.tournament":
        _start_tournament_run(conn, payload["mode"])
    elif operation == "trainer.elo":
        carry_forward_elo(conn, payload["epoch"])
    elif operation == "trainer.profiles":
        upsert_profiles(conn, payload["rows"])
    elif operation.startswith("trainer."):
        apply_training_job(conn, operation, payload)
    else:
        raise ValueError(f"Unknown league writer operation: {operation!r}")
    return None
