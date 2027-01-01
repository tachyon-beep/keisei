"""Tests for FrontierPromoter — multi-criteria promotion from Dynamic to Frontier Static."""

from __future__ import annotations

import pytest

from keisei.config import FrontierStaticConfig
from keisei.training.frontier_promoter import FrontierPromoter
from keisei.training.opponent_store import OpponentEntry, Role


def _make_frontier_config(**overrides: object) -> FrontierStaticConfig:
    """Helper to build FrontierStaticConfig with sensible defaults and overrides."""
    defaults = dict(
        slots=5,
        review_interval_epochs=250,
        min_tenure_epochs=100,
        promotion_margin_elo=50.0,
        min_games_for_promotion=100,
        topk=3,
        streak_epochs=50,
        max_lineage_overlap=2,
    )
    defaults.update(overrides)
    return FrontierStaticConfig(**defaults)  # type: ignore[arg-type]


def _make_entry(
    id: int,
    elo: float = 1000.0,
    games: int = 0,
    role: Role = Role.DYNAMIC,
    lineage: str | None = None,
    elo_frontier: float | None = None,
) -> OpponentEntry:
    """Helper to build minimal OpponentEntry for promoter tests."""
    return OpponentEntry(
        id=id,
        display_name=f"test-{id}",
        architecture="resnet",
        model_params={},
        checkpoint_path="/tmp/test.pt",
        elo_rating=elo,
        elo_frontier=elo_frontier if elo_frontier is not None else elo,
        created_epoch=0,
        games_played=games,
        created_at="2026-01-01T00:00:00Z",
        flavour_facts=[],
        role=role,
        lineage_group=lineage,
    )


@pytest.fixture
def config() -> FrontierStaticConfig:
    return FrontierStaticConfig(
        slots=5,
        review_interval_epochs=250,
        min_tenure_epochs=100,
        promotion_margin_elo=50.0,
        min_games_for_promotion=100,
        topk=3,
        streak_epochs=50,
        max_lineage_overlap=2,
    )


class TestEvaluate:
    def test_evaluate_returns_none_when_no_candidates(self, config: FrontierStaticConfig) -> None:
        """3 Dynamic entries with games < min_games_for_promotion -> None."""
        promoter = FrontierPromoter(config)
        dynamics = [
            _make_entry(1, elo=1300, games=10),
            _make_entry(2, elo=1250, games=20),
            _make_entry(3, elo=1200, games=30),
        ]
        frontier = [_make_entry(10, elo=1100, role=Role.FRONTIER_STATIC)]

        # Run enough epochs for streak
        for epoch in range(60):
            result = promoter.evaluate(dynamics, frontier, epoch)

        assert result is None

    def test_evaluate_returns_none_below_elo_margin(self, config: FrontierStaticConfig) -> None:
        """Dynamic Elo only 20 above weakest Frontier (below margin of 50) -> None."""
        promoter = FrontierPromoter(config)
        dynamics = [
            _make_entry(1, elo=1120, games=200),  # only 20 above weakest frontier
            _make_entry(2, elo=1110, games=200),
            _make_entry(3, elo=1105, games=200),
        ]
        frontier = [
            _make_entry(10, elo=1200, role=Role.FRONTIER_STATIC),
            _make_entry(11, elo=1100, role=Role.FRONTIER_STATIC),  # weakest
        ]

        for epoch in range(60):
            result = promoter.evaluate(dynamics, frontier, epoch)

        assert result is None

    def test_evaluate_returns_candidate_when_all_criteria_met(
        self, config: FrontierStaticConfig
    ) -> None:
        """Top Dynamic (Elo 1250, games=200) with streak -> returns candidate."""
        promoter = FrontierPromoter(config)
        dynamics = [
            _make_entry(1, elo=1250, games=200, lineage="lineage-a"),
            _make_entry(2, elo=1200, games=200, lineage="lineage-b"),
            _make_entry(3, elo=1150, games=200, lineage="lineage-c"),
        ]
        frontier = [
            _make_entry(10, elo=1100, role=Role.FRONTIER_STATIC, lineage="lineage-x"),
            _make_entry(11, elo=1050, role=Role.FRONTIER_STATIC, lineage="lineage-y"),
            _make_entry(12, elo=1000, role=Role.FRONTIER_STATIC, lineage="lineage-z"),
        ]

        first_promotion_epoch = None
        for epoch in range(60):
            result = promoter.evaluate(dynamics, frontier, epoch)
            if result is not None:
                first_promotion_epoch = epoch
                break

        assert result is not None
        assert result.id == 1
        assert first_promotion_epoch == config.streak_epochs - 1  # started at epoch zero

    def test_streak_tracking_across_reviews(self, config: FrontierStaticConfig) -> None:
        """Build streak, verify qualification, then drop out + reset."""
        promoter = FrontierPromoter(config)
        strong = _make_entry(1, elo=1300, games=200, lineage="lineage-a")
        # Medium and weak are below the elo margin threshold (need >= 1000 + 50)
        medium = _make_entry(2, elo=1040, games=200, lineage="lineage-b")
        weak = _make_entry(3, elo=1020, games=200, lineage="lineage-c")
        frontier = [_make_entry(10, elo=1000, role=Role.FRONTIER_STATIC)]

        # Build streak for 50 epochs
        for epoch in range(50):
            promoter.evaluate([strong, medium, weak], frontier, epoch)

        # At epoch 50, strong should qualify
        result = promoter.evaluate([strong, medium, weak], frontier, 50)
        assert result is not None
        assert result.id == 1

        # Now strong drops out of the pool — replaced by a weaker entry
        replacement = _make_entry(4, elo=1010, games=200, lineage="lineage-d")
        promoter.evaluate([medium, weak, replacement], frontier, 51)

        # Re-introduce strong — streak should be reset
        result = promoter.evaluate([strong, medium, weak], frontier, 52)
        # strong just re-entered at epoch 52, starting a new streak
        # medium/weak are below elo margin, so no one qualifies
        assert result is None

    def test_streak_resets_on_fresh_promoter(self, config: FrontierStaticConfig) -> None:
        """Fresh instance has no streaks even if entry was previously top-K."""
        promoter1 = FrontierPromoter(config)
        dynamics = [_make_entry(1, elo=1300, games=200, lineage="lineage-a")]
        frontier = [_make_entry(10, elo=1000, role=Role.FRONTIER_STATIC)]

        # Build streak in promoter1
        for epoch in range(55):
            promoter1.evaluate(dynamics, frontier, epoch)

        # New promoter — no streak history
        promoter2 = FrontierPromoter(config)
        result = promoter2.evaluate(dynamics, frontier, 55)
        # Even at epoch 55, fresh promoter has no streak data
        assert result is None


class TestShouldPromote:
    @pytest.mark.parametrize(
        ("games", "elo", "expected"),
        [(99, 1200, False), (100, 1149, False), (100, 1150, True), (200, 1200, True)],
    )
    def test_calibration_and_margin_boundaries(
        self, config: FrontierStaticConfig, games: int, elo: float, expected: bool,
    ) -> None:
        promoter = FrontierPromoter(config)
        candidate = _make_entry(1, elo=elo, games=games)
        frontier = [_make_entry(10, elo=1100, role=Role.FRONTIER_STATIC)]
        for epoch in range(1, config.streak_epochs + 1):
            promoter.observe([candidate], epoch)
        assert promoter.should_promote(candidate, frontier, config.streak_epochs) is expected

    def test_only_topk_can_promote(self) -> None:
        promoter = FrontierPromoter(_make_frontier_config(topk=1, streak_epochs=0))
        leader = _make_entry(1, elo=1300, games=0)
        runner_up = _make_entry(2, elo=1200, games=100)
        frontier = [_make_entry(10, elo=1100, role=Role.FRONTIER_STATIC)]
        assert promoter.evaluate([leader, runner_up], frontier, 1) is None
        # Empty tiers have no benchmark, so only calibration matters for seeding.
        assert promoter.evaluate([leader, runner_up], [], 2) is runner_up

    def test_should_promote_when_frontier_empty(
        self, config: FrontierStaticConfig
    ) -> None:
        """Empty frontier with calibrated entry -> True (seed the tier)."""
        promoter = FrontierPromoter(config)
        # Still requires min_games even when seeding
        uncalibrated = _make_entry(1, elo=1000, games=0)
        assert promoter.should_promote(uncalibrated, [], 0) is False
        # Calibrated entry seeds the empty frontier
        calibrated = _make_entry(2, elo=1000, games=100)
        assert promoter.should_promote(calibrated, [], 0) is True

    def test_lineage_overlap_limit(self, config: FrontierStaticConfig) -> None:
        """2 Frontier with same lineage, Dynamic same lineage -> False. Different -> True."""
        promoter = FrontierPromoter(config)
        frontier = [
            _make_entry(10, elo=1100, role=Role.FRONTIER_STATIC, lineage="lineage-x"),
            _make_entry(11, elo=1050, role=Role.FRONTIER_STATIC, lineage="lineage-x"),
            _make_entry(12, elo=1000, role=Role.FRONTIER_STATIC, lineage="lineage-y"),
        ]

        same = _make_entry(1, elo=1200, games=200, lineage="lineage-x")
        different = _make_entry(2, elo=1200, games=200, lineage="lineage-z")
        ungrouped = _make_entry(3, elo=1200, games=200)
        for epoch in range(1, config.streak_epochs + 1):
            promoter.observe([same, different, ungrouped], epoch)
        assert not promoter.should_promote(same, frontier, config.streak_epochs)
        assert promoter.should_promote(different, frontier, config.streak_epochs)
        assert promoter.should_promote(ungrouped, frontier, config.streak_epochs)

        # Unassigned groups use the same synthetic lineage as clone_entry.
        related = [
            _make_entry(i, elo=1000, role=Role.FRONTIER_STATIC, lineage="lineage-3")
            for i in (20, 21)
        ]
        assert not promoter.should_promote(ungrouped, related, config.streak_epochs)


class TestEloFrontierPromotion:
    """should_promote uses elo_frontier, not elo_rating."""

    def test_promotes_on_high_elo_frontier_despite_low_elo_rating(self) -> None:
        config = _make_frontier_config(
            promotion_margin_elo=10.0,
            min_tenure_epochs=0,
            min_games_for_promotion=0,
            streak_epochs=0,
            max_lineage_overlap=10,
        )
        promoter = FrontierPromoter(config)
        frontier = [
            OpponentEntry(
                **{
                    **_make_entry(1, elo=1500.0, role=Role.FRONTIER_STATIC).__dict__,
                    "elo_frontier": 900.0,
                }
            ),
            OpponentEntry(
                **{
                    **_make_entry(2, elo=1500.0, role=Role.FRONTIER_STATIC).__dict__,
                    "elo_frontier": 900.0,
                }
            ),
        ]
        candidate = OpponentEntry(
            **{
                **_make_entry(10, elo=800.0, games=100).__dict__,
                "elo_frontier": 950.0,
            }
        )
        promoter.observe([candidate], epoch=100)
        result = promoter.should_promote(candidate, frontier, epoch=100)
        assert result is True  # 950 >= 900 + 10

    def test_rejects_low_elo_frontier_despite_high_elo_rating(self) -> None:
        config = _make_frontier_config(
            promotion_margin_elo=10.0,
            min_tenure_epochs=0,
            min_games_for_promotion=0,
            streak_epochs=0,
            max_lineage_overlap=10,
        )
        promoter = FrontierPromoter(config)
        frontier = [
            OpponentEntry(
                **{
                    **_make_entry(1, elo=500.0, role=Role.FRONTIER_STATIC).__dict__,
                    "elo_frontier": 1000.0,
                }
            ),
        ]
        candidate = OpponentEntry(
            **{
                **_make_entry(10, elo=2000.0, games=100).__dict__,
                "elo_frontier": 900.0,
            }
        )
        promoter.observe([candidate], epoch=100)
        result = promoter.should_promote(candidate, frontier, epoch=100)
        assert result is False  # 900 < 1000 + 10


class TestEvaluateEdgeCases:
    """Edge cases for evaluate()."""

    def test_evaluate_empty_dynamics(self, config: FrontierStaticConfig) -> None:
        """evaluate([], frontier_entries, epoch) returns None."""
        promoter = FrontierPromoter(config)
        frontier = [_make_entry(10, elo=1100, role=Role.FRONTIER_STATIC)]
        result = promoter.evaluate([], frontier, epoch=50)
        assert result is None

    def test_evaluate_topk_exceeds_dynamics(self) -> None:
        """config.topk=5 but only 2 dynamic entries -> no crash, both tracked."""
        config = _make_frontier_config(
            topk=5,
            streak_epochs=0,
            min_games_for_promotion=0,
            promotion_margin_elo=0.0,
            max_lineage_overlap=10,
        )
        promoter = FrontierPromoter(config)
        dynamics = [
            _make_entry(1, elo=1200, games=200, lineage="a"),
            _make_entry(2, elo=1100, games=200, lineage="b"),
        ]
        frontier = [_make_entry(10, elo=1000, role=Role.FRONTIER_STATIC)]

        result = promoter.evaluate(dynamics, frontier, epoch=0)
        assert promoter.should_promote(dynamics[1], frontier, epoch=0)
        # Best candidate should be promoted (streak_epochs=0 means immediate)
        assert result is not None
        assert result.id == 1


class TestStreakBoundary:
    @pytest.mark.parametrize("next_epoch", [2, 12, 250])
    def test_rewind_or_gap_restarts_streak(self, next_epoch: int) -> None:
        promoter = FrontierPromoter(_make_frontier_config(streak_epochs=2))
        candidate = _make_entry(1, elo=1200, games=200)
        frontier = [_make_entry(10, elo=1000, role=Role.FRONTIER_STATIC)]
        assert promoter.evaluate([candidate], frontier, 10) is None
        assert promoter.evaluate([candidate], frontier, next_epoch) is None
        assert promoter.evaluate([candidate], frontier, next_epoch + 1) is candidate

    def test_duplicate_and_unobserved_epochs_do_not_advance_streak(self) -> None:
        promoter = FrontierPromoter(_make_frontier_config(streak_epochs=2))
        candidate = _make_entry(1, elo=1200, games=200)
        frontier = [_make_entry(10, elo=1000, role=Role.FRONTIER_STATIC)]
        promoter.observe([candidate], 5)
        assert promoter.evaluate([candidate], frontier, 5) is None
        assert not promoter.should_promote(candidate, frontier, 6)
        assert promoter.evaluate([candidate], frontier, 6) is candidate
