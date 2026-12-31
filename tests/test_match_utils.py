"""Tests for keisei.training.match_utils — shared match-execution utilities.

Covers: play_batch win/draw attribution, stop_event interruption, max_ply
limits, rollout collection, play_match lifecycle, and release_models safety.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import numpy as np
import torch

from keisei.training.dynamic_trainer import MatchRollout
from keisei.training.match_utils import play_batch, play_match, release_models
from tests._helpers import TinyModel

# ---------------------------------------------------------------------------
# MockVecEnv variants
# ---------------------------------------------------------------------------

NUM_ENVS = 2
OBS_CHANNELS = 50
ACTION_SPACE = 11259


class MockVecEnv:
    """Deterministic mock: terminates all envs after *terminate_after* steps.

    When a game terminates the reward is *terminal_reward* (default +1.0,
    meaning the last mover wins).  Set terminal_reward=0.0 for draws.
    """

    def __init__(
        self,
        num_envs: int = NUM_ENVS,
        terminate_after: int = 3,
        terminal_reward: float = 1.0,
    ) -> None:
        self.num_envs = num_envs
        self.terminate_after = terminate_after
        self.terminal_reward = terminal_reward
        self._ply = np.zeros(num_envs, dtype=int)

    def reset(self) -> SimpleNamespace:
        self._ply = np.zeros(self.num_envs, dtype=int)
        return SimpleNamespace(
            observations=np.random.randn(self.num_envs, OBS_CHANNELS, 9, 9).astype(
                np.float32
            ),
            legal_masks=np.ones((self.num_envs, ACTION_SPACE), dtype=bool),
        )

    def step(self, actions: np.ndarray, active_mask: list[bool] | None = None) -> SimpleNamespace:
        self._ply += 1 if active_mask is None else np.asarray(active_mask)
        terminated = self._ply >= self.terminate_after
        rewards = np.where(terminated, self.terminal_reward, 0.0).astype(np.float32)
        # Auto-reset terminated envs (like a real VecEnv).
        self._ply[terminated] = 0
        return SimpleNamespace(
            observations=np.random.randn(self.num_envs, OBS_CHANNELS, 9, 9).astype(
                np.float32
            ),
            legal_masks=np.ones((self.num_envs, ACTION_SPACE), dtype=bool),
            current_players=np.zeros(self.num_envs, dtype=np.uint8),
            rewards=rewards,
            terminated=terminated,
            truncated=np.zeros(self.num_envs, dtype=bool),
        )


class NeverTerminatingVecEnv:
    """VecEnv that never terminates games — useful for max_ply / ceiling tests."""

    def __init__(self, num_envs: int = NUM_ENVS) -> None:
        self.num_envs = num_envs

    def reset(self) -> SimpleNamespace:
        return SimpleNamespace(
            observations=np.random.randn(self.num_envs, OBS_CHANNELS, 9, 9).astype(
                np.float32
            ),
            legal_masks=np.ones((self.num_envs, ACTION_SPACE), dtype=bool),
        )

    def step(self, actions: np.ndarray) -> SimpleNamespace:
        return SimpleNamespace(
            observations=np.random.randn(self.num_envs, OBS_CHANNELS, 9, 9).astype(
                np.float32
            ),
            legal_masks=np.ones((self.num_envs, ACTION_SPACE), dtype=bool),
            current_players=np.zeros(self.num_envs, dtype=np.uint8),
            rewards=np.zeros(self.num_envs, dtype=np.float32),
            terminated=np.zeros(self.num_envs, dtype=bool),
            truncated=np.zeros(self.num_envs, dtype=bool),
        )


class CountingVecEnv:
    """VecEnv that counts step() calls, for verifying stop_event mid-ply."""

    def __init__(self, num_envs: int = NUM_ENVS) -> None:
        self.num_envs = num_envs
        self.step_count = 0

    def reset(self) -> SimpleNamespace:
        self.step_count = 0
        return SimpleNamespace(
            observations=np.random.randn(self.num_envs, OBS_CHANNELS, 9, 9).astype(
                np.float32
            ),
            legal_masks=np.ones((self.num_envs, ACTION_SPACE), dtype=bool),
        )

    def step(self, actions: np.ndarray) -> SimpleNamespace:
        self.step_count += 1
        return SimpleNamespace(
            observations=np.random.randn(self.num_envs, OBS_CHANNELS, 9, 9).astype(
                np.float32
            ),
            legal_masks=np.ones((self.num_envs, ACTION_SPACE), dtype=bool),
            current_players=np.zeros(self.num_envs, dtype=np.uint8),
            rewards=np.zeros(self.num_envs, dtype=np.float32),
            terminated=np.zeros(self.num_envs, dtype=bool),
            truncated=np.zeros(self.num_envs, dtype=bool),
        )


# ---------------------------------------------------------------------------
# play_batch tests
# ---------------------------------------------------------------------------


class TestPlayBatchWinAttribution:
    """Verify wins are attributed to the correct player based on pre_step_players."""

    def test_play_batch_wins_attributed_to_correct_player(self) -> None:
        """If Black always wins, each entry must win one game of the pair."""
        num_envs = 2
        vecenv = MockVecEnv(num_envs=num_envs, terminate_after=2, terminal_reward=1.0)
        model_a = TinyModel()
        model_b = TinyModel()

        result = play_batch(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=100,
        )
        a_wins, b_wins, draws = result
        assert (a_wins, b_wins, draws) == (1, 1, 0)

    def test_play_batch_draw_counted(self) -> None:
        """When reward == 0 and done == True, draws are incremented."""
        num_envs = 2
        vecenv = MockVecEnv(num_envs=num_envs, terminate_after=2, terminal_reward=0.0)
        model_a = TinyModel()
        model_b = TinyModel()

        result = play_batch(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=100,
        )
        a_wins, b_wins, draws = result
        assert a_wins == 0, f"Expected 0 a_wins, got {a_wins}"
        assert b_wins == 0, f"Expected 0 b_wins, got {b_wins}"
        assert draws == num_envs


class TestPlayBatchStopEvent:
    """Verify stop_event interrupts play_batch mid-ply."""

    def test_play_batch_stop_event_mid_ply(self) -> None:
        """Set stop_event after N steps via side_effect on the env's step method."""
        num_envs = 2
        stop_after_steps = 3
        vecenv = CountingVecEnv(num_envs=num_envs)
        stop_event = threading.Event()

        # Wrap step to set stop_event after N calls.
        original_step = vecenv.step

        def step_with_stop(actions: np.ndarray) -> SimpleNamespace:
            result = original_step(actions)
            if vecenv.step_count >= stop_after_steps:
                stop_event.set()
            return result

        vecenv.step = step_with_stop  # type: ignore[assignment]

        model_a = TinyModel()
        model_b = TinyModel()

        a_wins, b_wins, draws = play_batch(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=1000,
            stop_event=stop_event,
        )
        # The loop should have exited after approximately stop_after_steps plies.
        # CountingVecEnv never terminates, so no games complete.
        assert vecenv.step_count <= stop_after_steps + 1
        assert a_wins + b_wins + draws == 0


class TestPlayBatchMaxPly:
    """Verify max_ply prevents infinite loops."""

    def test_play_batch_max_ply_limit(self) -> None:
        """NeverTerminatingVecEnv with small max_ply should return after max_ply iterations."""
        num_envs = 2
        max_ply = 5
        vecenv = NeverTerminatingVecEnv(num_envs=num_envs)
        model_a = TinyModel()
        model_b = TinyModel()

        a_wins, b_wins, draws = play_batch(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=max_ply,
        )
        # No games should complete since the env never terminates.
        assert a_wins == 0
        assert b_wins == 0
        assert draws == 0


class TestPlayBatchRollout:
    """Verify rollout collection produces correctly shaped tensors."""

    def test_play_batch_collect_rollout_tensor_shapes(self) -> None:
        """collect_rollout=True returns a 4-tuple with MatchRollout having 6 fields."""
        num_envs = 2
        vecenv = MockVecEnv(num_envs=num_envs, terminate_after=3, terminal_reward=1.0)
        model_a = TinyModel()
        model_b = TinyModel()

        result = play_batch(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=100,
            collect_rollout=True,
        )
        assert len(result) == 4
        a_wins, b_wins, draws, rollout = result
        assert isinstance(rollout, MatchRollout)

        steps = rollout.observations.shape[0]
        assert steps > 0, "Expected at least one step of rollout data"

        # observations: (steps, num_envs, OBS_CHANNELS, 9, 9)
        assert rollout.observations.shape == (steps, num_envs, OBS_CHANNELS, 9, 9)
        # actions: (steps, num_envs)
        assert rollout.actions.shape == (steps, num_envs)
        # rewards: (steps, num_envs)
        assert rollout.rewards.shape == (steps, num_envs)
        # dones: (steps, num_envs)
        assert rollout.dones.shape == (steps, num_envs)
        # legal_masks: (steps, num_envs, ACTION_SPACE)
        assert rollout.legal_masks.shape == (steps, num_envs, ACTION_SPACE)
        # perspective: (steps, num_envs)
        assert rollout.perspective.shape == (steps, num_envs)


# ---------------------------------------------------------------------------
# play_match tests
# ---------------------------------------------------------------------------


class TestPlayMatchBasic:
    """Test play_match returns correct tuple structure."""

    def test_play_match_basic_3tuple(self) -> None:
        """Normal match returns exactly games_target completed games."""
        num_envs = 2
        vecenv = MockVecEnv(num_envs=num_envs, terminate_after=2, terminal_reward=1.0)
        model_a = TinyModel()
        model_b = TinyModel()
        games_target = 4

        result = play_match(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=200,
            games_target=games_target,
        )
        total = result.a_wins + result.b_wins + result.draws
        assert total == games_target, f"Expected {games_target} games, got {total}"
        assert result.rollout is None

    def test_play_match_does_not_overshoot_when_target_below_num_envs(self) -> None:
        """A partial final batch must not count more games than requested."""
        num_envs = 4
        games_target = 1
        vecenv = MockVecEnv(
            num_envs=num_envs, terminate_after=1, terminal_reward=1.0
        )
        model_a = TinyModel()
        model_b = TinyModel()

        result = play_match(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=10,
            games_target=games_target,
        )

        total = result.a_wins + result.b_wins + result.draws
        assert total == games_target


class TestPlayMatchStopEvent:
    """Test that stop_event interrupts play_match."""

    def test_play_match_stop_event_interrupts(self) -> None:
        """stop_event set after first batch returns early with partial counts."""
        num_envs = 2
        # Use NeverTerminatingVecEnv so it doesn't finish naturally.
        vecenv = NeverTerminatingVecEnv(num_envs=num_envs)
        model_a = TinyModel()
        model_b = TinyModel()
        stop_event = threading.Event()

        # Set the stop event immediately — play_match should check before first batch.
        stop_event.set()

        result = play_match(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=10,
            games_target=100,
            stop_event=stop_event,
        )
        total = result.a_wins + result.b_wins + result.draws
        assert total < 100, "stop_event should have interrupted before completing 100 games"


class TestPlayMatchMaxPly:
    """Test that the game horizon bounds the entire wave."""

    def test_play_match_unfinished_wave(self, caplog) -> None:
        """NeverTerminatingVecEnv should hit the ply ceiling and log a warning."""
        num_envs = 2
        vecenv = NeverTerminatingVecEnv(num_envs=num_envs)
        model_a = TinyModel()
        model_b = TinyModel()
        games_target = 2  # small target, but env never finishes

        with caplog.at_level(logging.WARNING, logger="keisei.training.match_utils"):
            result = play_match(
                vecenv, model_a, model_b,
                device=torch.device("cpu"),
                num_envs=num_envs,
                max_ply=5,  # very short to keep test fast
                games_target=games_target,
            )

        total = result.a_wins + result.b_wins + result.draws
        assert total == 0, "NeverTerminatingVecEnv should not produce any completed games"
        assert "ply ceiling" in caplog.text


class TestPlayMatchRollout:
    """Test rollout collection through play_match."""

    def test_play_match_collect_rollout_4tuple(self) -> None:
        """collect_rollout=True returns 4-tuple with MatchRollout."""
        num_envs = 2
        vecenv = MockVecEnv(num_envs=num_envs, terminate_after=2, terminal_reward=1.0)
        model_a = TinyModel()
        model_b = TinyModel()

        result = play_match(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=200,
            games_target=2,
            collect_rollout=True,
        )
        assert result.rollout is not None
        assert isinstance(result.rollout, MatchRollout)
        # Should have observations with ndim == 5: (steps, envs, C, 9, 9)
        assert result.rollout.observations.ndim == 5

    def test_partial_batch_rollout_marks_inactive_lanes(self) -> None:
        """Inactive lanes must not be selected by DynamicTrainer perspective masks."""
        num_envs = 4
        games_target = 1
        vecenv = MockVecEnv(
            num_envs=num_envs, terminate_after=1, terminal_reward=1.0
        )
        model_a = TinyModel()
        model_b = TinyModel()

        result = play_match(
            vecenv, model_a, model_b,
            device=torch.device("cpu"),
            num_envs=num_envs,
            max_ply=10,
            games_target=games_target,
            collect_rollout=True,
        )

        assert result.rollout is not None
        total = result.a_wins + result.b_wins + result.draws
        assert total == games_target
        assert (result.rollout.perspective[:, :games_target] >= 0).all()
        assert (result.rollout.perspective[:, games_target:] == -1).all()

    def test_multiple_waves_preserve_only_real_episode_boundaries(self) -> None:
        result = play_match(
            MockVecEnv(num_envs=3, terminate_after=2), TinyModel(), TinyModel(),
            device=torch.device("cpu"), num_envs=3, max_ply=2,
            games_target=4, collect_rollout=True,
        )
        assert (result.a_wins, result.b_wins, result.draws) == (2, 2, 0)
        rollout = result.rollout
        assert rollout is not None
        assert rollout.perspective.tolist() == [
            [0, 1, 0], [0, 1, 0], [1, -1, -1], [1, -1, -1],
        ]
        assert rollout.dones.tolist() == [
            [False, False, False], [True, True, True],
            [False, False, False], [True, False, False],
        ]
        assert torch.equal(rollout.terminated, rollout.dones)


# ---------------------------------------------------------------------------
# release_models tests
# ---------------------------------------------------------------------------


class TestReleaseModels:
    """Test release_models safety on CPU."""

    def test_release_models_cpu_no_crash(self) -> None:
        """Calling release_models with CPU models should not raise."""
        model = TinyModel()
        # Should be a no-op on CPU (only calls cuda.empty_cache when device_type=="cuda").
        release_models(model, device_type="cpu")

    def test_release_models_multiple_models(self) -> None:
        """Multiple models can be passed without error."""
        m1 = TinyModel()
        m2 = TinyModel()
        release_models(m1, m2, device_type="cpu")
