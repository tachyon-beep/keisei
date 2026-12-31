"""Match results, feature rows and dynamic rollouts must agree on entry identity."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from keisei.config import ConcurrencyConfig
from keisei.training.concurrent_matches import ConcurrentMatchPool
from keisei.training.game_feature_tracker import GameFeatureTracker
from keisei.training.match_utils import play_match
from keisei.training.opponent_store import OpponentEntry, Role
from tests._helpers import TinyModel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_entry(entry_id: int, role: Role = Role.FRONTIER_STATIC) -> OpponentEntry:
    return OpponentEntry(
        id=entry_id,
        display_name=f"test-{entry_id}",
        architecture="resnet",
        model_params={},
        checkpoint_path="/fake/path.pt",
        elo_rating=1000.0,
        created_epoch=0,
        games_played=0,
        created_at="2026-01-01T00:00:00",
        flavour_facts=[],
        role=role,
    )


def _make_pool(
    parallel_matches: int = 1,
    envs_per_match: int = 2,
) -> ConcurrentMatchPool:
    total_envs = parallel_matches * envs_per_match
    config = ConcurrencyConfig(
        parallel_matches=parallel_matches,
        envs_per_match=envs_per_match,
        total_envs=total_envs,
        max_resident_models=parallel_matches * 2,
    )
    return ConcurrentMatchPool(config)


class RewardControlVecEnv:
    """Mock VecEnv that gives precise control over who moves and who wins.

    On each step:
      - current_players alternates based on ply count (even=0, odd=1)
      - After ``terminate_after`` plies, returns done=True with the
        configured ``terminal_reward``.
      - Auto-resets on termination (ply counter resets to 0).
    """

    def __init__(
        self,
        num_envs: int,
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
            observations=np.zeros((self.num_envs, 50, 9, 9), dtype=np.float32),
            legal_masks=np.ones((self.num_envs, 11259), dtype=bool),
        )

    def step(self, actions: np.ndarray) -> SimpleNamespace:
        self._ply += 1
        terminated = self._ply >= self.terminate_after
        rewards = np.where(terminated, self.terminal_reward, 0.0).astype(np.float32)
        # Auto-reset
        self._ply[terminated] = 0
        # current_players alternates: even ply → player 0, odd ply → player 1
        current_players = (self._ply % 2).astype(np.uint8)
        return SimpleNamespace(
            observations=np.zeros((self.num_envs, 50, 9, 9), dtype=np.float32),
            legal_masks=np.ones((self.num_envs, 11259), dtype=bool),
            current_players=current_players,
            rewards=rewards,
            terminated=terminated,
            truncated=np.zeros(self.num_envs, dtype=bool),
        )


class OppositeRewardsEnv(RewardControlVecEnv):
    """The last mover wins lane 0 and loses lane 1 (or vice versa)."""

    def step(self, actions: np.ndarray) -> SimpleNamespace:
        state = super().step(actions)
        state.rewards[1] *= -1
        return state


@pytest.mark.parametrize(
    "plies, reward, expected",
    [
        (1, 1.0, (2, 0, 0)),   # Black moves last: A wins as both Black and White.
        (2, 1.0, (0, 2, 0)),   # White moves last: B wins both.
        (1, -1.0, (0, 2, 0)),
        (2, -1.0, (2, 0, 0)),
        (1, 0.0, (0, 0, 2)),
    ],
)
def test_both_reward_signs_are_relative_to_the_moving_entry(plies, reward, expected):
    results, _ = _make_pool().run_round(
        OppositeRewardsEnv(2, terminate_after=plies, terminal_reward=reward),
        [(_make_entry(1), _make_entry(2))],
        load_fn=lambda _: TinyModel(), release_fn=lambda *_: None,
        games_per_match=2, max_ply=plies,
    )
    result, = results
    assert (result.a_wins, result.b_wins, result.draws) == expected


class EntryPolicy(torch.nn.Module):
    """The chosen move identifies the entry that actually acted."""

    def __init__(self, entry_id: int) -> None:
        super().__init__()
        self.entry_id = entry_id
        self.positions = 0

    def forward(self, obs: torch.Tensor) -> SimpleNamespace:
        self.positions += len(obs)
        logits = torch.full((len(obs), 8), -1000.)
        logits[:, self.entry_id] = 0.
        return SimpleNamespace(policy_logits=logits)


class StaggeredEnv:
    """Auto-reset lanes with different lengths. Black always wins."""

    def __init__(self, lengths: list[int]) -> None:
        self.lengths = np.array(lengths)
        self.plies = np.zeros(len(lengths), dtype=int)
        self.moves = np.zeros_like(self.plies)

    def reset(self) -> SimpleNamespace:
        self.plies.fill(0)
        return SimpleNamespace(
            observations=self.plies[:, None].astype(np.float32),
            legal_masks=np.ones((len(self.plies), 8), dtype=bool),
        )

    def step(self, actions: np.ndarray, active_mask: list[bool] | None = None) -> SimpleNamespace:
        active = np.ones(len(self.plies), dtype=bool) if active_mask is None else np.asarray(active_mask)
        self.moves += active
        self.plies += active
        done = active & (self.plies == self.lengths)
        meta = SimpleNamespace(
            ply_count=self.plies.copy(),
            captured_piece=np.where(self.plies == 1, 3, 255),
            termination_reason=done.astype(np.uint8),
        )
        rewards = np.where(done, np.where(self.plies % 2, 1., -1.), 0.)
        self.plies[done] = 0
        # Poison idle outputs: no legal actions and stale wins must be ignored.
        masks = np.ones((len(self.plies), 8), dtype=bool)
        masks[done | ~active] = False
        return SimpleNamespace(
            observations=self.plies[:, None].astype(np.float32),
            legal_masks=masks,
            current_players=(self.plies % 2).astype(np.uint8),
            rewards=np.where(active, rewards, 1.).astype(np.float32),
            terminated=done | ~active,
            truncated=np.zeros(len(self.plies), dtype=bool),
            step_metadata=meta,
        )


def test_backfilled_pairings_start_clean_and_fast_lanes_do_not_replay() -> None:
    pool = ConcurrentMatchPool(ConcurrencyConfig(parallel_matches=2, envs_per_match=3, total_envs=7))
    env = StaggeredEnv([1, 4, 1, 3, 5, 2, 7])
    pairings = [(_make_entry(i), _make_entry(i + 1)) for i in (1, 3, 5)]
    models = {i: EntryPolicy(i) for i in range(1, 7)}
    results, stats = pool.run_round(
        env, pairings, load_fn=lambda e: models[e.id], release_fn=lambda *_: None,
        trainable_fn=lambda *_: True, epoch=23, games_per_match=2, max_ply=5,
    )
    assert [(r.entry_a, r.entry_b) for r in results] == pairings
    assert env.moves.tolist() == [2, 8, 0, 3, 5, 0, 0]
    assert sum(model.positions for model in models.values()) == stats.total_plies == 18
    assert stats.total_games == 6
    for result, lengths in zip(results, [(1, 4), (3, 5), (1, 4)], strict=True):
        assert (result.a_wins, result.b_wins, result.draws) == (1, 1, 0)
        data = result.rollout
        assert data is not None
        assert data.perspective[0].tolist() == [0, 1, -1]
        assert data.observations[0, :2, 0].tolist() == [0., 0.]
        assert data.dones.sum(dim=0).tolist() == [1, 1, 0]
        assert torch.equal(data.dones, data.terminated)
        assert (data.perspective >= 0).sum(dim=0).tolist() == [*lengths, 0]
        assert not data.rewards[data.perspective == -1].any()
        for owner, entry in enumerate((result.entry_a, result.entry_b)):
            assert (data.actions[data.perspective == owner] == entry.id).all()

        assert result.feature_tracker is not None
        rows = result.feature_tracker.completed_rows
        assert len(rows) == 4
        assert sorted(row.total_plies for row in rows) == sorted(lengths * 2)
        assert {(row.checkpoint_id, row.side) for row in rows} == {
            (entry.id, side) for entry in (result.entry_a, result.entry_b) for side in ("black", "white")
        }
        for row in rows:
            assert row.epoch == 23
            assert {row.checkpoint_id, row.opponent_id} == {result.entry_a.id, result.entry_b.id}
            assert row.result == ("win" if row.side == "black" else "loss")
            assert row.num_captures == int(row.side == "black")
            moved = row.side == "black" or row.total_plies > 1
            assert row.first_action == (row.checkpoint_id if moved else None)


@pytest.mark.parametrize("extra_black", [0, 1])
def test_odd_match_pairs_across_waves_and_randomizes_only_the_extra_game(extra_black: int) -> None:
    env = StaggeredEnv([1, 4, 2])
    tracker = GameFeatureTracker(3, 1, 2, epoch=1)
    with patch("keisei.training.match_utils.random.randrange", return_value=extra_black):
        outcome = play_match(
            env, EntryPolicy(1), EntryPolicy(2), device=torch.device("cpu"),
            num_envs=3, games_target=5, max_ply=4, collect_rollout=True, feature_tracker=tracker,
        )
    assert env.moves.tolist() == [2, 8, 2]
    assert (outcome.a_wins, outcome.b_wins, outcome.draws) == (3 - extra_black, 2 + extra_black, 0)
    assert len(tracker.completed_rows) == 10
    assert all(row.first_action == row.checkpoint_id for row in tracker.completed_rows if row.first_action is not None)
    data = outcome.rollout
    assert data is not None
    assert data.perspective[[0, 4]].tolist() == [[0, 1, 0], [1, extra_black, -1]]
    assert data.dones.sum(dim=0).tolist() == [2, 2, 1]
    assert not data.terminated[data.perspective == -1].any()


def test_partial_wave_cannot_supply_a_biased_match_or_contaminate_the_next_opening() -> None:
    env = StaggeredEnv([1, 4])
    tracker = GameFeatureTracker(2, 1, 2, epoch=1)
    interrupted = play_match(
        env, EntryPolicy(3), EntryPolicy(4), device=torch.device("cpu"),
        num_envs=2, games_target=2, max_ply=2, collect_rollout=True, feature_tracker=tracker,
    )
    assert (interrupted.a_wins, interrupted.b_wins, interrupted.draws) == (0, 0, 0)
    assert interrupted.rollout is None
    assert not tracker.completed_rows
    play_match(
        env, EntryPolicy(1), EntryPolicy(2), device=torch.device("cpu"),
        num_envs=2, games_target=2, max_ply=4, feature_tracker=tracker,
    )
    assert len(tracker.completed_rows) == 4
    assert all(row.first_action == row.checkpoint_id for row in tracker.completed_rows if row.first_action is not None)


class TestRewardAttributionWithRollout:
    """Verify rollout buffers are populated when trainable_fn returns True."""

    def test_rollout_populated_with_correct_shapes(self) -> None:
        """trainable_fn=True → rollout has obs, actions, rewards, dones, masks, perspective."""
        pool = _make_pool(envs_per_match=2)
        vecenv = RewardControlVecEnv(num_envs=2, terminate_after=3, terminal_reward=1.0)
        entries = [_make_entry(1), _make_entry(2)]

        results, _stats = pool.run_round(
            vecenv, [(entries[0], entries[1])],
            load_fn=lambda e: TinyModel(),
            release_fn=lambda ma, mb: None,
            device="cpu",
            games_per_match=2,
            trainable_fn=lambda a, b: True,
        )

        assert len(results) == 1
        rollout = results[0].rollout
        assert rollout is not None, "Rollout should be collected when trainable_fn=True"

        # Rollout should have multiple timesteps
        T = rollout.observations.shape[0]
        assert T > 0, "Rollout should have at least one timestep"

        # Shape checks: (timesteps, envs_per_match, ...)
        assert rollout.observations.shape == (T, 2, 50, 9, 9)
        assert rollout.actions.shape == (T, 2)
        assert rollout.rewards.shape == (T, 2)
        assert rollout.dones.shape == (T, 2)
        assert rollout.legal_masks.shape == (T, 2, 11259)
        assert rollout.perspective.shape == (T, 2)

    def test_rollout_rewards_contain_terminal_signal(self) -> None:
        """Rollout rewards should contain non-zero values at terminal steps."""
        pool = _make_pool(envs_per_match=2)
        vecenv = RewardControlVecEnv(num_envs=2, terminate_after=2, terminal_reward=1.0)
        entries = [_make_entry(1), _make_entry(2)]

        results, _stats = pool.run_round(
            vecenv, [(entries[0], entries[1])],
            load_fn=lambda e: TinyModel(),
            release_fn=lambda ma, mb: None,
            device="cpu",
            games_per_match=2,
            trainable_fn=lambda a, b: True,
        )

        rollout = results[0].rollout
        assert rollout is not None
        # At least some rewards should be non-zero (terminal rewards)
        assert rollout.rewards.abs().sum() > 0, "Rollout should contain terminal rewards"
        # Dones should have some True values
        assert rollout.dones.sum() > 0, "Rollout should contain done flags"

    def test_rollout_perspective_tracks_current_player(self) -> None:
        """Rollout perspective should contain both player 0 and player 1 values."""
        pool = _make_pool(envs_per_match=2)
        vecenv = RewardControlVecEnv(num_envs=2, terminate_after=4, terminal_reward=1.0)
        entries = [_make_entry(1), _make_entry(2)]

        results, _stats = pool.run_round(
            vecenv, [(entries[0], entries[1])],
            load_fn=lambda e: TinyModel(),
            release_fn=lambda ma, mb: None,
            device="cpu",
            games_per_match=2,
            trainable_fn=lambda a, b: True,
        )

        rollout = results[0].rollout
        assert rollout is not None
        # With alternating players, perspective should contain both 0 and 1
        unique_perspectives = rollout.perspective.unique().tolist()
        assert 0 in unique_perspectives, "Perspective should include player 0"
        # Player 1 should also appear since players alternate
        assert 1 in unique_perspectives, "Perspective should include player 1"


class TestStopEventRewardAttribution:
    """Verify that stop_event mid-round releases models without double-release."""

    def test_stop_event_mid_game_releases_models(self) -> None:
        """Setting stop_event after a few steps should release all loaded models."""
        pool = _make_pool(envs_per_match=2)
        stop_event = threading.Event()
        step_count = 0

        class StoppingEnv(RewardControlVecEnv):
            def step(self, actions: np.ndarray) -> SimpleNamespace:
                nonlocal step_count
                step_count += 1
                if step_count >= 2:
                    stop_event.set()
                return super().step(actions)

        vecenv = StoppingEnv(num_envs=2, terminate_after=100, terminal_reward=1.0)
        entries = [_make_entry(1), _make_entry(2)]
        released: list[object] = []

        results, _stats = pool.run_round(
            vecenv, [(entries[0], entries[1])],
            load_fn=lambda e: TinyModel(),
            release_fn=lambda ma, mb: (released.append(ma), released.append(mb)),
            device="cpu",
            games_per_match=1000,
            stop_event=stop_event,
        )

        assert len(results) == 0, "No games should complete when stopped early"
        assert len(released) == 2, f"Both models should be released, got {len(released)}"
