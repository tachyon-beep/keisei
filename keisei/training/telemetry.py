"""Best-effort dashboard writes, isolated from the training thread."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from typing import Any

from keisei.db import update_heartbeat, write_game_snapshots
from keisei.db._connection import WriterBusy
from keisei.db.telemetry import connect_telemetry
from keisei.db.training_state import sample_time

logger = logging.getLogger(__name__)


def _write_snapshots(
    db_path: str, games: list[dict[str, Any]], values: tuple[float, ...], opponent_ids: tuple[int | None, ...] | None,
) -> None:
    snapshots = [
        {
            "game_id": i,
            "board_json": json.dumps(game.get("board", [])),
            "hands_json": json.dumps(game.get("hands", {})),
            "current_player": game.get("current_player", "black"),
            "ply": game.get("ply", 0),
            "is_over": int(game.get("is_over", False)),
            "result": game.get("result", "in_progress"),
            "sfen": game.get("sfen", ""),
            "in_check": int(game.get("in_check", False)),
            "move_history_json": json.dumps(game.get("move_history", [])),
            "value_estimate": values[i] if i < len(values) else 0.0,
            "opponent_id": opponent_ids[i] if opponent_ids is not None else None,
        }
        for i, game in enumerate(games)
    ]
    write_game_snapshots(db_path, snapshots)


class TelemetryWriter:
    """One in-flight job and one replaceable pending slot per kind, for one run."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._ready = threading.Condition()
        self._heartbeat: Callable[[], None] | None = None
        self._snapshots: Callable[[], None] | None = None
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="training-telemetry")
        self._thread.start()

    def heartbeat(self, epoch: int, step: int, phase: str) -> None:
        with self._ready:
            self._heartbeat = partial(
                update_heartbeat, self._db_path, progress=(epoch, step, phase), sampled_at=sample_time(),
            )
            self._ready.notify()

    def snapshots(self, games: list[dict[str, Any]], values: list[float], opponent_ids: tuple[int | None, ...] | None) -> None:
        """Take ownership of VecEnv's fresh spectator dictionaries, not the environment."""
        batch = partial(_write_snapshots, self._db_path, games, tuple(values), opponent_ids)
        with self._ready:
            self._snapshots = batch
            self._ready.notify()

    def close(self) -> None:
        """Finish the latest pending samples and stop before the trainer can resume."""
        with self._ready:
            self._closing = True
            self._ready.notify()
        self._thread.join()

    def _run(self) -> None:
        with ExitStack() as resources:
            self._drain(resources)

    def _drain(self, resources: ExitStack) -> None:
        # Keep the WAL open between short-lived dashboard writes. Otherwise the
        # last close repeatedly takes an exclusive lock to checkpoint and unlink
        # the WAL while other processes are opening it. Never pin a read transaction.
        anchor = None
        while True:
            with self._ready:
                while self._heartbeat is None and self._snapshots is None and not self._closing:
                    self._ready.wait()
                # Recheck heartbeat priority after every job, including a slow snapshot.
                if self._heartbeat is not None:
                    write, self._heartbeat = self._heartbeat, None
                    kind = "heartbeat"
                elif self._snapshots is not None:
                    write, self._snapshots = self._snapshots, None
                    kind = "snapshot"
                else:
                    return

            try:
                if anchor is None:
                    anchor = connect_telemetry(self._db_path)
                    resources.callback(anchor.close)
                write()
            except WriterBusy:
                # The reservation helper already logged the contention. Never retry stale samples.
                continue
            except (sqlite3.Error, OSError, TypeError, ValueError):
                logger.exception("Dropping training %s after telemetry write failure", kind)
            finally:
                del write  # Release even a large spectator batch before waiting for the next sample.
