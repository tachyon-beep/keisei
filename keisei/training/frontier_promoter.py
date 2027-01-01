"""FrontierPromoter — evaluates Dynamic entries for Frontier Static promotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from keisei.config import FrontierStaticConfig
    from keisei.training.opponent_store import OpponentEntry


class FrontierPromoter:
    """Evaluates Dynamic entries for promotion to Frontier Static tier.

    Promotion criteria (ALL must be met):
    1. games_played >= min_games_for_promotion
    2. Entry is in top-K by Elo among Dynamic entries
    3. Entry has held top-K position for >= streak_epochs consecutive epochs
    4. Entry Elo >= weakest Frontier Elo + promotion_margin_elo
    5. No active Frontier clone of the candidate; lineage overlap below the cap.

    An empty Frontier is seeded with the best calibrated entry.

    Streak tracking is IN-MEMORY ONLY — intentionally lost on restart
    (conservative: delays promotion slightly after restart).
    """

    def __init__(self, config: FrontierStaticConfig) -> None:
        self.config = config
        self._last_epoch: int | None = None
        self._topk_streaks: dict[int, int] = {}  # entry ID -> first consecutive epoch

    @property
    def topk_ids(self) -> frozenset[int]:
        """Dynamic entries protected from eviction during their top-K streak."""
        return frozenset(self._topk_streaks)

    def observe(self, dynamic_entries: list[OpponentEntry], epoch: int) -> list[OpponentEntry]:
        """Record this epoch's top-K membership and return the full benchmark ranking."""
        ranked = sorted(dynamic_entries, key=lambda e: e.elo_frontier, reverse=True)
        # A repeated sample cannot add an epoch. Missing or rewound epochs
        # break every streak, even if the same entries are still at the top.
        if self._last_epoch not in (epoch - 1, epoch):
            self._topk_streaks.clear()
        self._topk_streaks = {
            entry.id: self._topk_streaks.get(entry.id, epoch)
            for entry in ranked[: self.config.topk]
        }
        self._last_epoch = epoch
        return ranked

    def evaluate(
        self,
        dynamic_entries: list[OpponentEntry],
        frontier_entries: list[OpponentEntry],
        epoch: int,
    ) -> OpponentEntry | None:
        """Observe a review epoch and find the strongest qualifying candidate."""
        for entry in self.observe(dynamic_entries, epoch):
            if self.should_promote(entry, frontier_entries, epoch):
                return entry

        return None

    def should_promote(
        self,
        candidate: OpponentEntry,
        frontier_entries: list[OpponentEntry],
        epoch: int,
    ) -> bool:
        """Check if a candidate meets all promotion criteria."""
        # 1. Games played threshold (always required, even when seeding)
        if candidate.games_played < self.config.min_games_for_promotion:
            return False

        # Special case: empty Frontier — promote to seed once calibrated.
        # Criteria 2-5 (top-K, streak, elo margin, lineage) are bypassed because
        # there is no benchmark tier to measure consistency against.  The
        # min_games check above ensures the entry has enough calibration matches.
        if not frontier_entries:
            return True

        # 2–3. Count observed epochs inclusively: epochs 1 through 50 are
        # 50 observations. A later query cannot advance an unobserved streak.
        first_seen = self._topk_streaks.get(candidate.id)
        if self._last_epoch != epoch or first_seen is None:
            return False
        if epoch - first_seen + 1 < self.config.streak_epochs:
            return False

        # 4. Elo margin above weakest Frontier
        weakest_frontier_elo = min(e.elo_frontier for e in frontier_entries)
        if candidate.elo_frontier < weakest_frontier_elo + self.config.promotion_margin_elo:
            return False

        # 5. Never replace a source's own frozen clone, even when the
        # lineage limit permits several distinct members of that family.
        if any(e.parent_entry_id == candidate.id for e in frontier_entries):
            return False

        # Match clone_entry's synthetic lineage for ungrouped sources.
        candidate_lineage = candidate.lineage_group or f"lineage-{candidate.id}"
        same_lineage_count = sum(
            1
            for e in frontier_entries
            if (e.lineage_group or f"lineage-{e.parent_entry_id or e.id}")
            == candidate_lineage
        )
        return same_lineage_count < self.config.max_lineage_overlap
