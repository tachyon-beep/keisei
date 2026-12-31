"""Training-side tournament dispatcher.

Generates round-robin pairings from the league pool and enqueues them
into the ``tournament_pairing_queue`` table for worker processes to
claim.  Lives inside the training process; called once per epoch
boundary. Scheduled historical benchmarks have a separate queue, so
ordinary round-robin backpressure cannot drop an evaluation interval.
Owns ``MatchScheduler`` and ``PriorityScorer`` — workers never touch these.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from keisei.db import _connect
from keisei.db.tournament_queue import enqueue_gauntlet, enqueue_pairings, gauntlet_scheduled, get_round_status
from keisei.training.historical_gauntlet import is_gauntlet_due
from keisei.training.opponent_store import Role

if TYPE_CHECKING:
    from torch.nn import Module

    from keisei.config import GauntletConfig
    from keisei.training.historical_library import HistoricalLibrary
    from keisei.training.match_scheduler import MatchScheduler
    from keisei.training.opponent_store import OpponentEntry, OpponentStore
    from keisei.training.priority_scorer import PriorityScorer

logger = logging.getLogger(__name__)


class TournamentDispatcher:
    """Generates pairings and enqueues them for sidecar workers."""

    def __init__(
        self,
        *,
        store: OpponentStore,
        scheduler: MatchScheduler,
        games_per_match: int = 3,
        min_pool_size: int = 3,
        priority_scorer: PriorityScorer | None = None,
        recompute_profiles_every: int = 5,
        gauntlet_config: GauntletConfig | None = None,
        historical_library: HistoricalLibrary | None = None,
    ) -> None:
        self.store = store
        self.scheduler = scheduler
        self.games_per_match = games_per_match
        self.min_pool_size = min_pool_size
        self.priority_scorer = priority_scorer
        self.recompute_profiles_every = recompute_profiles_every
        self._round_counter = 0
        self.gauntlet_config = gauntlet_config
        self.historical_library = historical_library

    def enqueue_gauntlet_if_due(
        self, *, epoch: int, learner_snapshot: OpponentEntry | None,
        model: Module, architecture: str, model_params: dict[str, object],
    ) -> bool:
        """Publish one benchmark for this completed epoch, independent of ordinary rounds."""
        config = self.gauntlet_config
        library = self.historical_library
        if config is None or not is_gauntlet_due(config, epoch):
            return False
        if library is None or not library.config.enabled:
            return False
        if epoch < library.config.min_epoch_for_selection:
            logger.info("Gauntlet deferred: historical selection not enabled yet at epoch %d", epoch)
            return False

        # Use the store's transaction connection so a worker can never see a
        # partial schedule or a checkpoint without its corresponding queue row.
        with self.store.transaction(immediate=True, operation="schedule historical benchmark"):
            conn = self.store._conn
            if gauntlet_scheduled(conn, epoch):
                return False
            library.refresh(epoch, prior_only=True)
            if not any(slot.entry_id is not None for slot in library.get_slots()):
                logger.warning("Gauntlet skipped: no earlier frozen checkpoints at epoch %d", epoch)
                return False

            if (learner_snapshot is None or learner_snapshot.created_epoch != epoch
                    or learner_snapshot.role == Role.DYNAMIC):
                # Between rotations/snapshots the live model differs from the
                # learner ID in training_state. Freeze it without admitting a
                # new opponent or displacing any active league member.
                learner_snapshot = self.store.add_entry(
                    model, architecture, model_params, epoch, role=Role.RECENT_FIXED,
                )
                self.store.retire_entry(learner_snapshot.id, "historical gauntlet snapshot")
            enqueue_gauntlet(
                conn, epoch=epoch, learner_entry_id=learner_snapshot.id,
                games_per_matchup=config.games_per_matchup, num_slots=library.config.slots,
            )

        logger.info("Dispatched historical gauntlet for epoch %d, learner %d", epoch, learner_snapshot.id)
        return True

    def _next_round_id(self) -> int:
        """Monotonically increasing round ID derived from the DB."""
        conn = _connect(self.store.db_path)
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(round_id), 0) + 1 AS next_id "
                "FROM tournament_pairing_queue"
            ).fetchone()
            return int(row["next_id"])
        finally:
            conn.close()

    def enqueue_round(self, *, epoch: int) -> int | None:
        """Generate pairings for a full round and enqueue them.

        Returns the round_id on success, or None if the pool is too
        small to generate any pairings.
        """
        entries = self.store.list_entries()
        if len(entries) < self.min_pool_size:
            logger.debug(
                "Pool has %d entries (< %d min) — skipping round",
                len(entries), self.min_pool_size,
            )
            return None

        pairings = self.scheduler.generate_round(entries)
        if not pairings:
            return None

        round_id = self._next_round_id()

        priorities: list[float] | None = None
        if self.priority_scorer is not None:
            priorities = [
                self.priority_scorer.score(a, b)
                for a, b in pairings
            ]

        pairing_tuples = [
            (a.id, b.id, self.games_per_match) for a, b in pairings
        ]

        enqueue_pairings(
            self.store.db_path,
            round_id=round_id,
            epoch=epoch,
            pairings=pairing_tuples,
            priorities=priorities,
        )

        logger.info(
            "Dispatched round %d: %d pairings from %d entries at epoch %d",
            round_id, len(pairings), len(entries), epoch,
        )

        self._round_counter += 1
        if (
            self.recompute_profiles_every > 0
            and self._round_counter % self.recompute_profiles_every == 0
        ):
            self._recompute_style_profiles()

        return round_id

    def _recompute_style_profiles(self) -> None:
        """Re-aggregate game_features into style_profiles.

        Single-owner: only the trainer-side dispatcher calls this. Workers
        write game_features rows independently; multiple writers here would
        race on the style_profiles table.
        """
        try:
            from keisei.training.style_profiler import StyleProfiler
            written = StyleProfiler(self.store.db_path).recompute_all()
            logger.debug(
                "Style profiles recomputed: %d checkpoints", written,
            )
        except Exception:
            logger.debug("Style profiling failed", exc_info=True)

    def check_round_completion(self, round_id: int) -> bool:
        """Check if all pairings in a round are finished.

        When complete, advances the PriorityScorer round if present.
        Returns True if the round is done.
        """
        status = get_round_status(self.store.db_path, round_id)
        pending = status.get("pending", 0)
        playing = status.get("playing", 0)
        if pending > 0 or playing > 0:
            return False
        if self.priority_scorer is not None:
            self.priority_scorer.advance_round()
        return True
