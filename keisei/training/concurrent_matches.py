"""ConcurrentMatchPool — partitioned concurrent match execution.

Replaces the sequential match loop in the tournament with interleaved
execution across multiple VecEnv partitions.  Each partition runs a
different pairing simultaneously, sharing a single VecEnv.step() call
per ply across all active partitions.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import torch

from keisei.config import ConcurrencyConfig
from keisei.training.game_feature_tracker import GameFeatureTracker
from keisei.training.match_utils import MatchPartition, play_partitions
from keisei.training.opponent_store import OpponentEntry

if TYPE_CHECKING:
    from keisei.training.dynamic_trainer import MatchRollout

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:
    """Result of a completed match between two opponents."""

    entry_a: OpponentEntry
    entry_b: OpponentEntry
    a_wins: int
    b_wins: int
    draws: int
    rollout: MatchRollout | None
    feature_tracker: GameFeatureTracker | None = None


@dataclass
class RoundStats:
    """Monitoring metrics for a single run_round execution."""

    round_duration_s: float = 0.0
    pairings_requested: int = 0
    pairings_completed: int = 0
    total_games: int = 0
    total_plies: int = 0
    # Capacity allocated to this round, persisted after run_round returns.
    # This is not a live count of currently running matches.
    active_slots: int = 0
    model_load_time_s: float = 0.0
    model_load_count: int = 0
    cache_hits: int = 0


@dataclass
class _MatchSlot(MatchPartition):
    """A partition assigned to two league entries for the current wave."""

    index: int
    entry_a: OpponentEntry | None = None
    entry_b: OpponentEntry | None = None
    active: bool = False

    def reset_for_pairing(
        self,
        *,
        entry_a: OpponentEntry,
        entry_b: OpponentEntry,
        model_a: torch.nn.Module,
        model_b: torch.nn.Module,
        games_target: int,
        collect_rollout: bool = False,
        epoch: int = 0,
    ) -> None:
        """Reset slot state for a new pairing."""
        self.entry_a = entry_a
        self.entry_b = entry_b
        self.model_a = model_a
        self.model_b = model_b
        self.a_wins = 0
        self.b_wins = 0
        self.draws = 0
        self.games_target = games_target
        self.active = True
        self.collect_rollout = collect_rollout
        self.ply_count = 0
        self._obs.clear()
        self._actions.clear()
        self._rewards.clear()
        self._dones.clear()
        self._terminated.clear()
        self._log_probs.clear()
        self._masks.clear()
        self._perspective.clear()
        num_envs = self.env_end - self.env_start
        self.feature_tracker = GameFeatureTracker(
            num_envs=num_envs,
            entry_a_id=entry_a.id,
            entry_b_id=entry_b.id,
            epoch=epoch,
        )

    def to_result(self) -> MatchResult:
        """Convert a completed slot to a MatchResult before releasing models."""
        assert self.entry_a is not None
        assert self.entry_b is not None
        return MatchResult(
            entry_a=self.entry_a,
            entry_b=self.entry_b,
            a_wins=self.a_wins,
            b_wins=self.b_wins,
            draws=self.draws,
            rollout=self.rollout(),
            feature_tracker=self.feature_tracker,
        )


# ---------------------------------------------------------------------------
# ConcurrentMatchPool
# ---------------------------------------------------------------------------


class ConcurrentMatchPool:
    """Partitioned concurrent match execution pool.

    Divides a VecEnv into contiguous partitions, each running a different
    pairing.  All partitions share a single vecenv.step() call per ply.
    """

    def __init__(self, config: ConcurrencyConfig) -> None:
        self.config = config

    def partition_range(self, partition_idx: int) -> tuple[int, int]:
        """Return (start, end) env indices for a partition slot."""
        if partition_idx < 0 or partition_idx >= self.config.parallel_matches:
            raise ValueError(
                f"partition_idx {partition_idx} out of range "
                f"[0, {self.config.parallel_matches})"
            )
        start = partition_idx * self.config.envs_per_match
        end = start + self.config.envs_per_match
        return (start, end)

    def run_round(
        self,
        vecenv: Any,
        pairings: list[tuple[OpponentEntry, OpponentEntry]],
        *,
        load_fn: Callable[[OpponentEntry], Any],
        release_fn: Callable[[Any, Any], None],
        device: str | torch.device = "cpu",
        games_per_match: int = 64,
        max_ply: int = 512,
        stop_event: threading.Event | None = None,
        trainable_fn: Callable[[OpponentEntry, OpponentEntry], bool] | None = None,
        epoch: int = 0,
    ) -> tuple[list[MatchResult], RoundStats]:
        """Execute pairings with true concurrent partitioned inference.

        Args:
            vecenv: A VecEnv instance with total_envs environments.
            pairings: Priority-ordered list of (entry_a, entry_b).
            load_fn: Callable(entry) -> model. Loads a model for inference.
            release_fn: Callable(model_a, model_b) -> None. Releases models.
            device: Torch device for inference.
            games_per_match: Number of games each pairing must complete.
            max_ply: Maximum ply per game (safety bound).
            stop_event: If set, abort early and return partial results.
            trainable_fn: If provided, called with (entry_a, entry_b) to decide
                if rollout data should be collected for this pairing.

        Returns:
            Tuple of (results, stats). Results is a list of MatchResult for
            successfully completed pairings, ordered by their original index.
            Stats contains timing and throughput metrics for the round.
        """
        stats = RoundStats(pairings_requested=len(pairings))

        if not pairings or games_per_match <= 0:
            return [], stats

        if stop_event is not None and stop_event.is_set():
            logger.warning("run_round: stop_event already set, returning empty results")
            return [], stats

        round_start = time.monotonic()
        results: list[MatchResult] = []
        parallel = min(self.config.effective_parallel, len(pairings))
        stats.active_slots = parallel

        partitions: list[_MatchSlot] = []
        for index in range(parallel):
            start, end = self.partition_range(index)
            partitions.append(_MatchSlot(index=index, env_start=start, env_end=end))

        # A new pairing never inherits a live game. All partitions finish
        # their allocation before the next group gets a fresh global reset.
        for first in range(0, len(pairings), parallel):
            if stop_event is not None and stop_event.is_set():
                break
            slots: list[_MatchSlot] = []
            try:
                for index in range(min(parallel, len(pairings) - first)):
                    pairing_idx = first + index
                    slot = partitions[index]
                    self._assign_pairing(
                        slot, pairing_idx, pairings[pairing_idx], load_fn,
                        games_per_match, trainable_fn, stats=stats, epoch=epoch,
                    )
                    if slot.active:
                        slots.append(slot)

                if not slots:
                    continue
                play_partitions(
                    vecenv, slots, num_envs=self.config.total_envs,
                    device=device, max_ply=max_ply, stop_event=stop_event,
                )
                for slot in slots:
                    stats.total_plies += slot.ply_count
                    if slot.games_completed == games_per_match:
                        results.append(slot.to_result())
            finally:
                for slot in slots:
                    try:
                        release_fn(slot.model_a, slot.model_b)
                    except Exception:
                        logger.exception("Failed to release models for slot %d", slot.index)
                    slot.model_a = slot.model_b = None
                    slot.active = False

        stats.round_duration_s = time.monotonic() - round_start
        stats.pairings_completed = len(results)
        stats.total_games = sum(r.a_wins + r.b_wins + r.draws for r in results)

        if stats.round_duration_s > 0:
            gpm = stats.total_games / stats.round_duration_s * 60
            logger.info(
                "Simulation complete: %d/%d pairings, %d games, %d plies in %.1fs "
                "(%.0f games/min, %d loads in %.2fs)",
                stats.pairings_completed, stats.pairings_requested,
                stats.total_games, stats.total_plies, stats.round_duration_s,
                gpm, stats.model_load_count, stats.model_load_time_s,
            )

        return results, stats

    def _assign_pairing(
        self,
        slot: _MatchSlot,
        pairing_idx: int,
        pairing: tuple[OpponentEntry, OpponentEntry],
        load_fn: Callable[[OpponentEntry], Any],
        games_target: int,
        trainable_fn: Callable[[OpponentEntry, OpponentEntry], bool] | None = None,
        stats: RoundStats | None = None,
        epoch: int = 0,
    ) -> None:
        """Load models and assign a pairing to a slot."""
        entry_a, entry_b = pairing
        try:
            t0 = time.monotonic()
            # A loaded model may still be shared by another partition. On
            # failure, drop our reference rather than moving it off device.
            model_a = load_fn(entry_a)
            model_b = load_fn(entry_b)
        except Exception:
            logger.warning(
                "Failed to load models for pairing %d (%s vs %s), skipping",
                pairing_idx,
                entry_a.display_name,
                entry_b.display_name,
                exc_info=True,
            )
            slot.model_a = None
            slot.model_b = None
            slot.active = False
            return

        load_elapsed = time.monotonic() - t0
        if stats is not None:
            stats.model_load_time_s += load_elapsed
            stats.model_load_count += 2

        collect_rollout = False
        if trainable_fn is not None:
            collect_rollout = trainable_fn(entry_a, entry_b)

        model_a.eval()
        model_b.eval()

        slot.reset_for_pairing(
            entry_a=entry_a,
            entry_b=entry_b,
            model_a=model_a,
            model_b=model_b,
            games_target=games_target,
            collect_rollout=collect_rollout,
            epoch=epoch,
        )
