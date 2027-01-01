"""Game identity, credit, and evaluation when both colors can share a policy."""

from __future__ import annotations

import random
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from keisei.db import read_game_snapshots, read_metrics_since
from keisei.training.katago_loop import KataGoTrainingLoop
from keisei.training.opponent_store import Role
from keisei.training.rollout_opponents import RolloutOpponents
from tests.test_katago_loop import _make_mock_katago_vecenv
from tests.test_learner_color_continuity import _config
from tests.test_ppo_episode_boundaries import _capture_updates


def _policy(tmp_path, policy, *, per_env=True):
    base = _config(tmp_path, 50)
    return replace(base, league=replace(
        base.league, opponent_policy=policy, per_env_opponents=per_env, color_randomization=False,
    ))


def _add(loop, role, epoch):
    return loop.store.add_entry(loop._base_model, "se_resnet", loop.config.model.params, epoch, role)


def _cohort(loop, lanes):
    return RolloutOpponents(loop.config.league, loop.scheduler, loop.store, lanes, loop.device)


def _draws(*draws):
    # Control only the policy draws, not the scheduler, engine, or torch RNG.
    rng = random.Random(42)
    sequence = iter(draws)
    rng.randrange = lambda stop: next(sequence)
    return patch("keisei.training.rollout_opponents.random", rng)


@pytest.mark.parametrize("per_env", [False, True])
@pytest.mark.parametrize("policy", ["stable", "league"])
def test_live_lane_keeps_retired_opponent_while_reset_lane_changes(tmp_path, policy, per_env):
    loop = KataGoTrainingLoop(_policy(tmp_path, policy, per_env=per_env), vecenv=_make_mock_katago_vecenv())
    old = _add(loop, Role.DYNAMIC, 1)
    opponents = _cohort(loop, 2)
    opponents.start_epoch(loop.tiered_pool.entries_by_role(), loop._learner_entry_id)
    opponents.finish(1, False, 0.0, play_again=False)
    loop.store.retire_entry(old.id, reason="end of probation")
    new = _add(loop, Role.RECENT_FIXED, 2)
    opponents.start_epoch(loop.tiered_pool.entries_by_role(), loop._learner_entry_id)
    assert opponents.opponent_ids == [old.id if policy == "stable" else new.id, new.id]
    assert all(slot in opponents.models for slot in opponents.slots)
    opponents.finish(0, True, 1.0, play_again=True)
    assert opponents.opponent_ids == [new.id, new.id]
    results = loop.scheduler.challenge_history()
    assert results[Role.DYNAMIC.value] == ([True] if policy == "stable" else [])
    assert results[Role.RECENT_FIXED.value] == []  # Control switched tiers in mid-game.


def test_stable_game_pins_weights_not_just_entry_id(tmp_path):
    loop = KataGoTrainingLoop(_policy(tmp_path, "stable"), vecenv=_make_mock_katago_vecenv())
    entry = _add(loop, Role.DYNAMIC, 1)
    opponents = _cohort(loop, 2)
    pool = loop.tiered_pool.entries_by_role()
    opponents.start_epoch(pool, loop._learner_entry_id)
    opponents.finish(1, True, 1.0, play_again=False)
    original = opponents.models[opponents.slots[0]].score_fc2.bias.item()
    replacement = loop.store.load_opponent(entry)
    with torch.no_grad():
        replacement.score_fc2.bias.add_(1)
    loop.store.save_weights(entry.id, replacement.state_dict())
    opponents.start_epoch(pool, loop._learner_entry_id)
    assert [opponents.models[slot].score_fc2.bias.item() for slot in opponents.slots] == pytest.approx([original, original + 1])
    opponents.finish(0, True, -1.0, play_again=True)
    opponents.start_epoch(pool, loop._learner_entry_id)
    assert len(opponents.models) == 1
    assert all(opponents.models[slot].score_fc2.bias.item() == pytest.approx(original + 1) for slot in opponents.slots)


def test_hybrid_allocates_new_games_by_tenths_and_keeps_live_games(tmp_path):
    loop = KataGoTrainingLoop(_policy(tmp_path, "hybrid"), vecenv=_make_mock_katago_vecenv())
    recent = _add(loop, Role.RECENT_FIXED, 10)
    best = _add(loop, Role.FRONTIER_STATIC, 4)
    _add(loop, Role.FRONTIER_STATIC, 5)
    _add(loop, Role.DYNAMIC, 6)
    loop.store.update_elo(best.id, 1500, epoch=11)
    opponents = _cohort(loop, 10)
    with _draws(*range(10)):
        opponents.start_epoch(loop.tiered_pool.entries_by_role(), loop._learner_entry_id)
        assert opponents.opponent_ids == [None] * 7 + [recent.id] * 2 + [best.id]
        assert opponents.direct.tolist() == [True] * 7 + [False] * 3
        loop.store.retire_entry(best.id, reason="frontier replacement")
        opponents.start_epoch(loop.tiered_pool.entries_by_role(), loop._learner_entry_id)
        assert opponents.opponent_ids == [None] * 7 + [recent.id] * 2 + [best.id]


def test_hybrid_bootstrap_uses_live_policy_for_missing_tiers(tmp_path):
    loop = KataGoTrainingLoop(_policy(tmp_path, "hybrid"), vecenv=_make_mock_katago_vecenv(terminate_at_step=2))
    batches, capture = _capture_updates(loop)
    with _draws(7, 9), capture:
        loop.run(num_epochs=1, steps_per_epoch=2)
    actor, critic = batches[0]
    assert len(actor["actions"]) == 4
    assert critic.value_categories.tolist() == [2, 0]
    row, = read_metrics_since(loop.db_path, 0)
    assert row["win_rate"] is None and row["loss_rate"] is None
    assert row["white_win_rate"] == 1


def test_hybrid_lane_switches_on_reset_credit_both_colors_without_inflating_wins(tmp_path):
    env = _make_mock_katago_vecenv()
    step = env.step.side_effect

    def white_wins(actions, **kwargs):
        result = step(actions, **kwargs)
        if not result.current_players.any():
            result.terminated[:] = True
            result.rewards[:] = 1.0  # White has just moved, Black is the historical game's learner.
        return result

    env.step.side_effect = white_wins
    loop = KataGoTrainingLoop(_policy(tmp_path, "hybrid"), vecenv=env)
    recent = _add(loop, Role.RECENT_FIXED, 1)
    env.get_spectator_data.return_value = [{"ply": 1}, {"ply": 1}]
    loop.moves_per_minute = 1
    loop._last_snapshot_time = -float("inf")
    batches, capture = _capture_updates(loop)
    with _draws(0, 7, 8, 1), capture:
        loop.run(num_epochs=1, steps_per_epoch=4)
    actor, critic = batches[0]
    for lane, expected in enumerate(([0, 1, -1], [-1, 0, 1])):
        assert actor["rewards"][actor["env_ids"] == lane].tolist() == expected
    assert critic.value_categories.tolist() == [2, 0, 2, 2, 2, 0]
    row, = read_metrics_since(loop.db_path, 0)
    assert row["episodes_completed"] == 4 and row["white_win_rate"] == 1
    assert row["win_rate"] == 0 and row["loss_rate"] == 1
    assert loop.scheduler.challenge_history()[Role.RECENT_FIXED.value] == [False, False]
    assert {g["game_id"]: g["opponent_id"] for g in read_game_snapshots(loop.db_path)} == {0: None, 1: recent.id}


@pytest.mark.integration
@pytest.mark.parametrize("policy", ["league", "stable", "self_play", "hybrid"])
def test_native_rollouts_pause_only_for_historical_replies_and_bootstrap_caps(tmp_path, policy):
    config = _policy(tmp_path, policy)
    config = replace(config, training=replace(config.training, max_ply=4))
    loop = KataGoTrainingLoop(config)
    _add(loop, Role.RECENT_FIXED, 1)
    batches, capture = _capture_updates(loop)
    # In hybrid, lane 0 plays the first three plies directly and must not
    # advance on lane 1's extra opponent reply. Both hit the cap at ply 4.
    with _draws(0, 7, 7, 0), capture:
        loop.run(num_epochs=2, steps_per_epoch=3)
    first, second = [actor for actor, _ in batches]
    assert all(critic is None for _, critic in batches)
    assert len(first["actions"]) == {"self_play": 6, "hybrid": 5, "stable": 4, "league": 4}[policy]
    assert int(first["dones"].sum()) == {"self_play": 0, "hybrid": 1, "stable": 2, "league": 2}[policy]
    if policy == "hybrid":
        assert first["env_ids"][first["dones"]].tolist() == [1]
        assert second["env_ids"][second["dones"]].tolist() == [0, 1]
    for actor in (first, second):
        if actor["dones"].any():
            assert np.isfinite(actor["next_value_override"][actor["dones"]].numpy()).all()
    rows = read_metrics_since(loop.db_path, 0)
    assert all(row["truncation_rate"] == 1 and row["value_label_coverage"] == 0 for row in rows if row["episodes_completed"])
