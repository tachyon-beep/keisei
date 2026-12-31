"""Tournament result commands shared by standalone stores and the league writer."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

from keisei.config import RoleEloConfig
from keisei.db.game_features import insert_game_features
from keisei.db.tournament_queue import ClaimedPairing, complete_claim
from keisei.db.writer import submit, writer_active
from keisei.training.match_scheduler import is_training_match
from keisei.training.opponent_store import OpponentStore, compute_elo_update
from keisei.training.role_elo import RoleEloTracker
from keisei.training.tournament import majority_wins_result

if TYPE_CHECKING:
    from keisei.training.concurrent_matches import MatchResult

logger = logging.getLogger(__name__)


class _PlayedPairing(TypedDict):
    claim: dict[str, Any]
    a_wins: int
    b_wins: int
    draws: int
    features: list[dict[str, Any]]


@dataclass(frozen=True)
class HistoricalResult:
    epoch: int
    learner_id: int
    slot_index: int
    historical_id: int
    wins: int
    losses: int
    draws: int
    worker_id: str | None


def _feature_rows(result: MatchResult, epoch: int) -> list[dict[str, Any]]:
    """Encode before reserving the writer. Bad optional data must not lose a rating."""
    if result.feature_tracker is None:
        return []
    try:
        rows = []
        for feature in result.feature_tracker.completed_rows:
            row = feature.to_dict()
            row["epoch"] = epoch
            if any(v is not None and not isinstance(v, (int, str)) for v in row.values()):
                raise ValueError("Expected scalar game feature values")
            rows.append(row)
        return rows
    except Exception:
        logger.warning("Failed to encode game features at epoch %d", epoch, exc_info=True)
        return []


def record_pairing_batch(
    tracker: RoleEloTracker, *, worker_id: str, k_factor: float,
    matched: list[tuple[MatchResult, ClaimedPairing]], missing: Iterable[ClaimedPairing],
) -> list[MatchResult]:
    """Keep rollouts local and return only matches whose ratings committed."""
    played = [
        _PlayedPairing(
            claim=vars(claim), a_wins=result.a_wins, b_wins=result.b_wins, draws=result.draws,
            features=_feature_rows(result, claim.enqueued_epoch),
        )
        for result, claim in matched
    ]
    unmatched = [vars(claim) for claim in missing]
    store = tracker.store
    if writer_active(store.db_path):
        accepted: list[int] = submit(store.db_path, "result.batch", {
            "worker_id": worker_id, "k_factor": k_factor, "role_elo": vars(tracker.config),
            "played": played, "unmatched": unmatched,
        })
    else:
        with store.transaction(immediate=True, operation="tournament ratings"):
            accepted = _apply_batch(tracker, worker_id, k_factor, played, unmatched)
    return [matched[i][0] for i in accepted]


def record_historical_result(tracker: RoleEloTracker, result: HistoricalResult) -> bool:
    """Commit one complete matchup, including the restart marker and historical Elo."""
    store = tracker.store
    if writer_active(store.db_path):
        recorded: bool = submit(store.db_path, "result.gauntlet", {
            "role_elo": vars(tracker.config), "result": vars(result),
        })
        return recorded
    with store.transaction(immediate=True, operation="historical benchmark result"):
        return _apply_historical_result(tracker, result)


def apply_result_job(
    db_path: str, conn: sqlite3.Connection, operation: str, payload: dict[str, Any],
) -> Any:
    """Apply a typed command inside the writer's existing league transaction."""
    if operation not in ("result.batch", "result.gauntlet"):
        raise ValueError(f"Unknown league result operation: {operation!r}")
    store = OpponentStore.for_writer(db_path, conn)
    tracker = RoleEloTracker(store, RoleEloConfig(**payload["role_elo"]))
    if operation == "result.batch":
        return _apply_batch(
            tracker, payload["worker_id"], payload["k_factor"], payload["played"], payload["unmatched"],
        )
    return _apply_historical_result(tracker, HistoricalResult(**payload["result"]))


@contextmanager
def _savepoint(conn: sqlite3.Connection) -> Iterator[None]:
    """Isolate a rejected pairing or feature set, never an aborted outer transaction."""
    conn.execute("SAVEPOINT result_row")
    try:
        yield
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK TO result_row")
        raise
    finally:
        if conn.in_transaction:
            conn.execute("RELEASE result_row")


def _apply_batch(
    tracker: RoleEloTracker, worker_id: str, k_factor: float,
    played: list[_PlayedPairing], unmatched: list[dict[str, Any]],
) -> list[int]:
    conn = tracker.store._conn
    accepted = []
    for index, result in enumerate(played):
        claim = ClaimedPairing(**result["claim"])
        try:
            with _savepoint(conn):
                if claim.worker_id != worker_id or not complete_claim(conn, claim):
                    logger.warning("Pairing %d is no longer owned; skipping result", claim.id)
                    continue
                _rate_pairing(tracker, k_factor, claim, result)
        except (sqlite3.IntegrityError, LookupError, ValueError):
            if not conn.in_transaction:
                raise
            logger.exception("Failed to record pairing %d", claim.id)
            complete_claim(conn, claim, status="failed")
            continue
        if result["features"]:
            try:
                with _savepoint(conn):
                    insert_game_features(conn, result["features"])
            except (sqlite3.Error, KeyError, OverflowError, TypeError, ValueError):
                if not conn.in_transaction:
                    raise
                logger.warning("Failed to write game features for pairing %d", claim.id, exc_info=True)
        accepted.append(index)
    for row in unmatched:
        claim = ClaimedPairing(**row)
        if claim.worker_id == worker_id:
            complete_claim(conn, claim, status="failed")
    return accepted


def _rate_pairing(
    tracker: RoleEloTracker, k_factor: float, claim: ClaimedPairing, result: _PlayedPairing,
) -> None:
    store = tracker.store
    current_a = store.get_entry(claim.entry_a_id)
    current_b = store.get_entry(claim.entry_b_id)
    if current_a is None or current_b is None:
        raise LookupError(f"Missing opponent for pairing {claim.id}")
    a_wins, b_wins, draws = result["a_wins"], result["b_wins"], result["draws"]
    if min(a_wins, b_wins, draws) < 0 or not (a_wins or b_wins or draws):
        raise ValueError(f"Invalid game counts for pairing {claim.id}")
    score = majority_wins_result(a_wins, b_wins, draws)
    new_a, new_b = compute_elo_update(current_a.elo_rating, current_b.elo_rating, score, k_factor)
    context = tracker.determine_match_context(current_a, current_b)
    column_a, column_b = tracker.columns_for_context(current_a, current_b, context)
    column_b = column_b or column_a
    tracker.update_from_result(current_a, current_b, score, context)
    updated_a = store.get_entry(current_a.id)
    updated_b = store.get_entry(current_b.id)
    assert updated_a is not None and updated_b is not None
    store.record_result(
        epoch=claim.enqueued_epoch, entry_a_id=current_a.id, entry_b_id=current_b.id,
        wins_a=a_wins, wins_b=b_wins, draws=draws,
        match_type="train" if is_training_match(current_a, current_b) else "calibration",
        role_a=current_a.role, role_b=current_b.role,
        elo_before_a=getattr(current_a, column_a.value), elo_after_a=getattr(updated_a, column_a.value),
        elo_before_b=getattr(current_b, column_b.value), elo_after_b=getattr(updated_b, column_b.value),
        training_updates_a=current_a.update_count, training_updates_b=current_b.update_count,
    )
    store.update_elo(current_a.id, new_a, epoch=claim.enqueued_epoch)
    store.update_elo(current_b.id, new_b, epoch=claim.enqueued_epoch)


def _apply_historical_result(tracker: RoleEloTracker, result: HistoricalResult) -> bool:
    store = tracker.store
    conn = store._conn
    games = result.wins + result.losses + result.draws
    if games <= 0 or min(result.wins, result.losses, result.draws) < 0:
        raise ValueError("Invalid historical game counts")
    # A local tournament has no queue row. Sidecars must still own the exact
    # scheduled learner/anchor pair, not a later refresh of the live library.
    scheduled = conn.execute(
        "SELECT q.status, q.worker_id, q.learner_entry_id, q.games_per_matchup, s.historical_entry_id "
        "FROM tournament_gauntlet_queue q LEFT JOIN tournament_gauntlet_slots s "
        "ON s.epoch = q.epoch AND s.slot_index = ? WHERE q.epoch = ?",
        (result.slot_index, result.epoch),
    ).fetchone()
    if result.worker_id is None:
        owned = scheduled is None
    else:
        owned = (
            scheduled is not None and scheduled["status"] == "playing"
            and scheduled["worker_id"] == result.worker_id and scheduled["learner_entry_id"] == result.learner_id
            and scheduled["games_per_matchup"] == games and scheduled["historical_entry_id"] == result.historical_id
        )
    if not owned:
        logger.warning("Ignoring stale gauntlet result at epoch %d, slot %d", result.epoch, result.slot_index)
        return False
    previous = conn.execute(
        "SELECT historical_entry_id, wins, losses, draws FROM gauntlet_results "
        "WHERE epoch = ? AND entry_id = ? AND historical_slot = ?",
        (result.epoch, result.learner_id, result.slot_index),
    ).fetchone()
    if previous is not None:
        # A duplicate delivery succeeds only if this exact result is durable.
        return tuple(previous) == (result.historical_id, result.wins, result.losses, result.draws)
    learner = store.get_entry(result.learner_id)
    anchor = store.get_entry(result.historical_id)
    if learner is None or anchor is None:
        logger.warning("Missing gauntlet participant at epoch %d, slot %d", result.epoch, result.slot_index)
        return False
    score = (result.wins + 0.5 * result.draws) / games
    tracker.update_from_result(learner, anchor, score, "historical")
    updated = store.get_entry(learner.id)
    assert updated is not None
    store.record_gauntlet_result(
        epoch=result.epoch, entry_id=learner.id, historical_slot=result.slot_index,
        historical_entry_id=anchor.id, wins=result.wins, losses=result.losses, draws=result.draws,
        elo_before=learner.elo_historical, elo_after=updated.elo_historical,
    )
    return True
