"""Integration tests for KataGoTrainingLoop (real DB, checkpoints, pool store)."""

import dataclasses
import logging
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from keisei.config import AppConfig, DisplayConfig, LeagueConfig, ModelConfig, TrainingConfig
from keisei.db import read_game_snapshots, read_training_state, write_game_snapshots
from keisei.training.katago_loop import KataGoTrainingLoop
from keisei.training.opponent_store import Role
from keisei.training.rollout_opponents import _LearnerMatchups
from tests.test_katago_loop import _make_mock_katago_vecenv

pytestmark = pytest.mark.integration


@pytest.fixture
def katago_config(tmp_path):
    return AppConfig(
        training=TrainingConfig(
            num_games=2,
            max_ply=50,
            algorithm="katago_ppo",
            checkpoint_interval=5,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            algorithm_params={
                "learning_rate": 2e-4,
                "gamma": 0.99,
                "lambda_policy": 1.0,
                "lambda_value": 1.5,
                "lambda_score": 0.02,
                "lambda_entropy": 0.01,
                "score_normalization": 76.0,
                "grad_clip": 1.0,
            },
        ),
        display=DisplayConfig(
            moves_per_minute=0,
            db_path=str(tmp_path / "test.db"),
        ),
        model=ModelConfig(
            display_name="Test-KataGo",
            architecture="se_resnet",
            params={
                "num_blocks": 2,
                "channels": 32,
                "se_reduction": 8,
                "global_pool_channels": 16,
                "policy_channels": 8,
                "value_fc_size": 32,
                "score_fc_size": 16,
                "obs_channels": 50,
            },
        ),
    )


def _with_league(config, tmp_path, snapshot_interval=10, color_randomization=False):
    """Helper to add league config to an existing AppConfig.

    color_randomization defaults to False for deterministic learner turns.
    Tests that exercise randomized colors pass color_randomization=True.
    """
    league = LeagueConfig(

        snapshot_interval=snapshot_interval,
        epochs_per_seat=50,
        elo_floor=500,
        color_randomization=color_randomization,
    )
    return dataclasses.replace(config, league=league)


def _make_league_config(epochs_per_seat=1, snapshot_interval=1):
    """Create a LeagueConfig with given params (no tmp_path needed)."""
    return LeagueConfig(

        snapshot_interval=snapshot_interval,
        epochs_per_seat=epochs_per_seat,
    )


class TestKataGoTrainingLoopInit:
    def test_initialization(self, katago_config):
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        assert loop.num_envs == 2

    def test_model_is_se_resnet(self, katago_config):
        from keisei.training.models.se_resnet import SEResNetModel

        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        base = loop.model.module if hasattr(loop.model, "module") else loop.model
        assert isinstance(base, SEResNetModel)

    def test_db_training_state_written(self, katago_config):
        """Verify init writes training state to DB."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        KataGoTrainingLoop(katago_config, vecenv=mock_env)
        state = read_training_state(katago_config.display.db_path)
        assert state is not None

    def test_bad_architecture_algorithm_raises(self, katago_config):
        """katago_ppo with non-KataGo architecture should raise ValueError."""
        bad_config = dataclasses.replace(
            katago_config,
            model=dataclasses.replace(katago_config.model,
                                       architecture="resnet",
                                       params={"hidden_size": 16, "num_layers": 1}),
        )
        with pytest.raises(ValueError, match="requires a KataGoBaseModel"):
            KataGoTrainingLoop(bad_config, vecenv=_make_mock_katago_vecenv())


class TestKataGoTrainingLoopRun:
    def test_run_one_epoch(self, katago_config):
        """Run one epoch of 4 steps — should complete without error."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        # epoch is 0-indexed: after 1 epoch (range 0..0), epoch remains 0
        assert loop.epoch == 0
        assert loop.global_step == 4

    def test_run_with_terminal_episodes(self, katago_config):
        """Verify training completes when episodes terminate mid-epoch.

        This exercises the value categorization (W/D/L) and score target
        branches which are only active for terminal steps.
        """
        mock_env = _make_mock_katago_vecenv(num_envs=2, terminate_at_step=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4

    def test_run_with_nonzero_material(self, katago_config):
        """Exercise the normalization path with non-zero material balance."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, material_balance=38)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4  # 38/76 = 0.5, well within guard

    def test_metrics_written_to_db(self, katago_config):
        """Verify metrics are persisted after each epoch."""
        from keisei.db import read_metrics_since

        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=2, steps_per_epoch=4)
        metrics = read_metrics_since(katago_config.display.db_path, since_id=0)
        assert [(row["epoch"], row["step"]) for row in metrics] == [(0, 4), (1, 8)]
        state = read_training_state(loop.db_path)
        assert (state["current_epoch"], state["current_step"], state["phase"]) == (2, 8, "rollout")

    def test_blocked_snapshot_does_not_delay_the_next_epoch(self, katago_config):
        env = _make_mock_katago_vecenv()
        loop = KataGoTrainingLoop(katago_config, vecenv=env)
        loop.moves_per_minute = 1
        loop._last_snapshot_time = -float("inf")
        started = threading.Event()
        next_epoch = threading.Event()
        timed_out = threading.Event()
        trainer = threading.current_thread()
        writer_threads = set()
        step = env.step.side_effect

        def capture_games():
            assert threading.current_thread() is trainer
            return [{"ply": loop.global_step, "board": [[1]]}]

        def block_snapshot(*args):
            writer_threads.add(threading.current_thread())
            started.set()
            if not next_epoch.wait(5):
                timed_out.set()
            write_game_snapshots(*args)

        def observe_progress(*args, **kwargs):
            if loop.epoch == 1:
                assert started.wait(2)
                next_epoch.set()
            return step(*args, **kwargs)

        env.get_spectator_data.side_effect = capture_games
        env.step.side_effect = observe_progress
        with patch("keisei.training.telemetry.write_game_snapshots", block_snapshot):
            loop.run(num_epochs=2, steps_per_epoch=2)

        assert not timed_out.is_set()
        assert len(writer_threads) == 1 and not next(iter(writer_threads)).is_alive()
        assert read_game_snapshots(loop.db_path)[0]["ply"] == 1
        state = read_training_state(loop.db_path)
        assert (state["current_epoch"], state["current_step"], state["phase"]) == (2, 4, "rollout")


class TestLeagueIntegration:
    def test_busy_chart_is_disposable_but_other_sql_errors_propagate(self, katago_config, tmp_path):
        from keisei.db import read_metrics_since

        config = _with_league(katago_config, tmp_path)
        loop = KataGoTrainingLoop(config, vecenv=_make_mock_katago_vecenv())
        carry = loop.store.carry_forward_elo

        def contend(epoch):
            with closing(sqlite3.connect(loop.db_path)) as blocker:
                blocker.execute("BEGIN IMMEDIATE")
                carry(epoch)

        with patch.object(loop.store, "carry_forward_elo", contend):
            loop.run(num_epochs=1, steps_per_epoch=2)
        assert read_metrics_since(loop.db_path, 0)[0]["step"] == 2

        with patch.object(loop.store, "carry_forward_elo", side_effect=sqlite3.OperationalError("broken chart SQL")):
            with pytest.raises(sqlite3.OperationalError, match="broken chart SQL"):
                loop.run(num_epochs=1, steps_per_epoch=2)

    def test_bootstrap_snapshot_at_init(self, katago_config, tmp_path):
        """Pool should have one entry after init (the bootstrap snapshot)."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=10)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        assert loop.store is not None
        assert len(loop.store.list_entries()) == 1

    def test_periodic_snapshot(self, katago_config, tmp_path):
        """Pool should gain a snapshot every snapshot_interval epochs."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=4, steps_per_epoch=2)
        assert loop.store is not None
        entries = loop.store.list_entries()
        assert len(entries) >= 3  # bootstrap + 2 periodic

    def test_frozen_opponent_unchanged_across_updates(self, katago_config, tmp_path):
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=5)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        entry = loop.store.list_entries()[0]
        frozen = loop.store.load_opponent_cached(entry, device=str(loop.device), max_cached=4)
        before = {k: v.clone() for k, v in frozen.state_dict().items()}
        loop.run(num_epochs=2, steps_per_epoch=2)
        assert not frozen.training
        for key, value in frozen.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_run_with_split_merge_active(self, katago_config, tmp_path):
        """Run 1 epoch with alternate_players=True — exercises split-merge buffer path."""
        config = _with_league(katago_config, tmp_path, snapshot_interval=50)
        mock_env = _make_mock_katago_vecenv(
            num_envs=2, alternate_players=True, terminate_at_step=3,
        )
        loop = KataGoTrainingLoop(config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step > 0


class TestSplitMergeIntegration:
    def test_run_with_league_completes(self, katago_config, tmp_path):
        """With league enabled, run() should complete without error."""
        mock_env = _make_mock_katago_vecenv(num_envs=4)
        katago_config = dataclasses.replace(
            katago_config, training=dataclasses.replace(katago_config.training, num_games=4),
        )
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=5)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4

    def test_run_with_alternating_players(self, katago_config, tmp_path):
        """W2: exercise the split path with alternating current_players."""
        mock_env = _make_mock_katago_vecenv(num_envs=4, alternate_players=True)
        katago_config = dataclasses.replace(
            katago_config, training=dataclasses.replace(katago_config.training, num_games=4),
        )
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=5)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4

    def test_buffer_stores_learner_only(self, katago_config, tmp_path):
        """W3: with split-merge, buffer should contain fewer samples than total steps * envs."""
        mock_env = _make_mock_katago_vecenv(num_envs=4, alternate_players=True)
        katago_config = dataclasses.replace(
            katago_config, training=dataclasses.replace(katago_config.training, num_games=4),
        )
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=50)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        # Don't run — manually step to inspect buffer
        # With alternating players, ~half the envs are learner each step
        from keisei.training.katago_loop import split_merge_step
        reset_result = loop.vecenv.reset()
        obs = __import__("torch").from_numpy(np.asarray(reset_result.observations)).to(loop.device)
        legal_masks = __import__("torch").from_numpy(np.asarray(reset_result.legal_masks)).to(loop.device)
        current_players = np.array([0, 1, 0, 1], dtype=np.uint8)
        sm = split_merge_step(
            obs=obs, legal_masks=legal_masks,
            current_players=current_players,
            learner_model=loop.model,
            opponent_model=loop.model,  # self-play for test
            learner_side=0,
        )
        # Only 2 of 4 envs are learner
        assert sm.learner_indices.numel() == 2
        assert sm.learner_log_probs.shape == (2,)

    def test_run_without_league_still_works(self, katago_config):
        """Without league config, run() should work as before."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4


@pytest.mark.parametrize("lambda_score, expected_loss, expected_log", [(0.0, None, "n/a"), (0.02, 0.0, "0.0000")])
def test_score_loss_distinguishes_disabled_and_perfect_predictions(
    katago_config, caplog, lambda_score, expected_loss, expected_log,
):
    params = {**katago_config.training.algorithm_params, "lambda_score": lambda_score, "epochs_per_batch": 1}
    training = dataclasses.replace(katago_config.training, algorithm_params=params)
    loop = KataGoTrainingLoop(
        dataclasses.replace(katago_config, training=training), vecenv=_make_mock_katago_vecenv(material_balance=0),
    )
    with torch.no_grad():
        loop._base_model.score_fc2.weight.zero_()
        loop._base_model.score_fc2.bias.zero_()
    with caplog.at_level(logging.INFO, logger="keisei.training.katago_loop"):
        loop.run(num_epochs=1, steps_per_epoch=1)

    with sqlite3.connect(loop.db_path) as db:
        (score_loss,) = db.execute("SELECT score_loss FROM metrics").fetchone()
    assert score_loss == expected_loss
    assert f"score={expected_log}" in caplog.text


def test_mixed_game_endings_share_a_denominator_and_persist_diagnostics(katago_config):
    env = _make_mock_katago_vecenv(terminate_at_step=2)
    step = env.step.side_effect

    def mixed_step(actions):
        result = step(actions)
        if result.terminated[0]:
            result.truncated[1] = True
            env.episodes_completed = 2
            env.mean_episode_length = 2.0
        return result

    env.step.side_effect = mixed_step
    loop = KataGoTrainingLoop(katago_config, vecenv=env)
    loop.run(num_epochs=1, steps_per_epoch=2)
    with sqlite3.connect(loop.db_path) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM metrics").fetchone()
    assert row["win_rate"] is None  # Both colors used the same learner.
    assert row["white_win_rate"] == row["truncation_rate"] == 0.5
    assert row["black_win_rate"] == row["draw_rate"] == 0
    assert row["value_label_coverage"] == 0.5
    assert row["value_loss"] > 0 and row["score_loss"] > 0
    assert 0 <= row["value_ece"] <= 1
    assert row["approx_kl"] >= 0
    assert 0 <= row["clip_fraction"] <= 1


@pytest.mark.parametrize("policy", ["league", "self_play", "hybrid"])
def test_worker_telemetry_lock_does_not_drop_a_tournament_round(katago_config, policy):
    league = LeagueConfig(opponent_policy=policy, tournament_enabled=True, tournament_mode="sidecar", epochs_per_seat=1)
    config = dataclasses.replace(katago_config, league=league)
    loop = KataGoTrainingLoop(config, vecenv=_make_mock_katago_vecenv())
    with patch("keisei.db.tournament_queue.get_worker_health", side_effect=sqlite3.OperationalError("database is locked")):
        loop.run(num_epochs=2, steps_per_epoch=2)
    with closing(sqlite3.connect(loop.db_path)) as db:
        rounds = db.execute("SELECT DISTINCT enqueued_epoch FROM tournament_pairing_queue WHERE status='pending'").fetchall()
        assert rounds == [(1,)]  # The second rotation admits the third player, making the first round eligible.


@pytest.mark.parametrize("policy", ["league", "stable", "self_play", "hybrid"])
@pytest.mark.parametrize("seat_interval", [2, 5])
def test_sidecar_benchmark_uses_completed_epoch_even_when_regular_queue_is_full(katago_config, seat_interval, policy):
    from keisei.config import GauntletConfig, HistoricalLibraryConfig

    league = LeagueConfig(
        opponent_policy=policy, tournament_enabled=True, tournament_mode="sidecar", epochs_per_seat=seat_interval,
        snapshot_interval=10, color_randomization=False, dispatcher_max_queue_depth=1,
        history=HistoricalLibraryConfig(min_epoch_for_selection=1, refresh_interval_epochs=2),
        gauntlet=GauntletConfig(interval_epochs=2),
    )
    training = dataclasses.replace(katago_config.training, checkpoint_interval=2)
    config = dataclasses.replace(katago_config, training=training, league=league)
    loop = KataGoTrainingLoop(config, vecenv=_make_mock_katago_vecenv())
    first_id = loop._learner_entry_id
    with patch("keisei.db.tournament_queue.get_active_queue_depth", return_value=1):
        loop.run(num_epochs=2, steps_per_epoch=2)
    with closing(sqlite3.connect(loop.db_path)) as db:
        epoch, step, total, checkpoint = db.execute(
            "SELECT current_epoch, current_step, total_epochs, checkpoint_path FROM training_state"
        ).fetchone()
        assert (epoch, step, total) == (2, loop.global_step, 2)
        assert Path(checkpoint).is_file()
        assert db.execute("SELECT epoch FROM metrics ORDER BY id").fetchall() == [(0,), (1,)]
        pairings = db.execute(
            "SELECT q.epoch, e.created_epoch, s.historical_entry_id "
            "FROM tournament_gauntlet_queue q JOIN tournament_gauntlet_slots s USING(epoch) "
            "JOIN league_entries e ON e.id=q.learner_entry_id"
        ).fetchall()
    assert pairings == [(2, 2, first_id)]
    assert (loop._learner_entry_id == first_id) == (seat_interval != 2)
    resumed = KataGoTrainingLoop(config, vecenv=_make_mock_katago_vecenv())
    assert (resumed.epoch, resumed.global_step, resumed._learner_entry_id) == (epoch, step, loop._learner_entry_id)


class TestSeatRotation:
    def test_rotation_after_epochs_per_seat(self, katago_config, tmp_path):
        """Scheduled rotation publishes a new learner snapshot."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        katago_config = _with_league(katago_config, tmp_path, snapshot_interval=2)
        league = dataclasses.replace(katago_config.league, epochs_per_seat=3)
        katago_config = dataclasses.replace(katago_config, league=league)

        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        initial_id = loop._learner_entry_id
        loop.run(num_epochs=4, steps_per_epoch=2)
        assert loop._learner_entry_id != initial_id
        assert loop.store.get_entry(loop._learner_entry_id).created_epoch == 3
        state = read_training_state(loop.db_path)
        assert (state["current_epoch"], state["current_step"], state["learner_entry_id"]) == (
            4, loop.global_step, loop._learner_entry_id,
        )

    def test_learner_entry_id_updated(self, katago_config):
        """B5 fix: _learner_entry_id should change after rotation."""
        config = dataclasses.replace(katago_config, league=_make_league_config(epochs_per_seat=1))
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(config, vecenv=mock_env)

        original_id = loop._learner_entry_id
        loop._rotate_seat(epoch=0)
        assert loop._learner_entry_id != original_id


class TestCheckResume:
    """C1: Resume-from-checkpoint branch in _check_resume()."""

    def test_resume_restores_epoch_and_step(self, katago_config, tmp_path):
        """When a checkpoint exists in the DB, _check_resume loads it and
        restores epoch/global_step instead of starting from 0."""
        from keisei.training.checkpoint import save_checkpoint

        mock_env = _make_mock_katago_vecenv(num_envs=2)

        # First: create a loop to initialize the DB and get a model we can save
        loop1 = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        base_model: torch.nn.Module = loop1.model.module if hasattr(loop1.model, "module") else loop1.model  # type: ignore[assignment]

        # Save a checkpoint at epoch=7, step=42
        ckpt_path = tmp_path / "checkpoints" / "resume_test.pt"
        save_checkpoint(
            ckpt_path, base_model, loop1.ppo.optimizer,
            epoch=7, step=42,
            architecture=katago_config.model.architecture,
        )

        # Write checkpoint_path into the DB so _check_resume finds it
        from keisei.db import update_training_progress
        update_training_progress(
            katago_config.display.db_path, epoch=9, step=59,
            checkpoint_path=str(ckpt_path), phase="update",
        )

        # A previous run reported progress beyond the last saved checkpoint.
        mock_env2 = _make_mock_katago_vecenv(num_envs=2)
        loop2 = KataGoTrainingLoop(katago_config, vecenv=mock_env2)
        assert loop2.epoch == 7
        assert loop2.global_step == 42
        state = read_training_state(loop2.db_path)
        assert (state["current_epoch"], state["current_step"], state["phase"]) == (7, 42, "init")
        assert state["checkpoint_path"] == str(ckpt_path)

    def test_no_resume_when_checkpoint_missing_on_disk(self, katago_config, tmp_path):
        """If the DB points to a checkpoint file that doesn't exist on disk,
        _check_resume should NOT crash — it falls through to fresh start."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)

        # Create a loop to initialize the DB
        KataGoTrainingLoop(katago_config, vecenv=mock_env)

        # Point DB at a non-existent file
        from keisei.db import update_training_progress
        update_training_progress(
            katago_config.display.db_path, epoch=5, step=20,
            checkpoint_path=str(tmp_path / "nonexistent.pt"),
        )

        # Second loop should start fresh (epoch=0, step=0)
        mock_env2 = _make_mock_katago_vecenv(num_envs=2)
        loop2 = KataGoTrainingLoop(katago_config, vecenv=mock_env2)
        assert loop2.epoch == 0
        assert loop2.global_step == 0

    def test_resume_sl_mode_skips_optimizer(self, katago_config, tmp_path):
        """When resume_mode='sl', _check_resume should call load_checkpoint with skip_optimizer=True."""
        from keisei.training.checkpoint import save_checkpoint

        mock_env = _make_mock_katago_vecenv(num_envs=2)

        # First: create a loop to initialize the DB and get a model we can save
        loop1 = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        base_model: torch.nn.Module = loop1.model.module if hasattr(loop1.model, "module") else loop1.model  # type: ignore[assignment]

        # Save a checkpoint at epoch=7, step=42
        ckpt_path = tmp_path / "checkpoints" / "sl_resume_test.pt"
        save_checkpoint(
            ckpt_path, base_model, loop1.ppo.optimizer,
            epoch=7, step=42,
            architecture=katago_config.model.architecture,
        )

        # Write checkpoint_path into the DB so _check_resume finds it
        from keisei.db import update_training_progress
        update_training_progress(
            katago_config.display.db_path, epoch=7, step=42,
            checkpoint_path=str(ckpt_path),
        )

        # Now create a loop with resume_mode="sl" and verify skip_optimizer is passed
        mock_env2 = _make_mock_katago_vecenv(num_envs=2)
        with patch("keisei.training.katago_loop.load_checkpoint") as mock_load:
            mock_load.return_value = {"epoch": 7, "step": 42}
            _loop2 = KataGoTrainingLoop(katago_config, vecenv=mock_env2, resume_mode="sl")

            # Verify load_checkpoint was called with skip_optimizer=True
            mock_load.assert_called_once()
            call_kwargs = mock_load.call_args[1]
            assert call_kwargs.get("skip_optimizer") is True
        state = read_training_state(katago_config.display.db_path)
        assert (state["current_epoch"], state["current_step"], state["phase"]) == (0, 0, "init")


class TestRotateSeatIsolation:
    """C2: _rotate_seat() isolation tests."""

    def _make_loop_with_league(self, katago_config, tmp_path):
        """Helper: create a loop with league enabled and LR scheduler."""

        # Add lr_schedule to algorithm_params so LR scheduler is created
        algo_params = dict(katago_config.training.algorithm_params)
        algo_params["lr_schedule"] = {
            "type": "plateau",
            "factor": 0.5,
            "patience": 10,
            "min_lr": 1e-6,
        }
        algo_params["rl_warmup"] = {"epochs": 5, "entropy_bonus": 0.05}
        training = dataclasses.replace(katago_config.training, algorithm_params=algo_params)
        config = dataclasses.replace(katago_config, training=training)

        config = _with_league(config, tmp_path, snapshot_interval=10)
        league = dataclasses.replace(config.league, epochs_per_seat=3)
        config = dataclasses.replace(config, league=league)

        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(config, vecenv=mock_env)
        return loop

    def test_learner_entry_id_updated(self, katago_config, tmp_path):
        """After _rotate_seat, _learner_entry_id points to the new snapshot."""
        loop = self._make_loop_with_league(katago_config, tmp_path)
        old_id = loop._learner_entry_id
        loop._rotate_seat(epoch=2)
        assert loop._learner_entry_id != old_id
        assert loop._learner_entry_id is not None

    def test_rotations_do_not_restart_entropy_decay(self, katago_config, tmp_path):
        loop = self._make_loop_with_league(katago_config, tmp_path)
        for epoch in (2, 5, 8):
            loop._rotate_seat(epoch)
        assert loop.ppo.get_entropy_coeff(9) == loop.ppo.params.lambda_entropy


class TestCheckpointWrittenToDisk:
    """CRIT-1: run() with checkpoint_interval that triggers a .pt file write."""

    def test_checkpoint_file_created_on_disk(self, katago_config, tmp_path):
        """Run enough epochs to trigger checkpoint_interval, assert .pt file exists."""
        # katago_config has checkpoint_interval=5, so epoch_i=4 triggers
        # (epoch_i + 1) % 5 == 0
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=5, steps_per_epoch=2)

        ckpt_dir = tmp_path / "checkpoints"
        expected = ckpt_dir / "epoch_00004.pt"
        assert expected.exists(), f"Checkpoint file not found at {expected}"

        # Verify the checkpoint is loadable and contains expected keys
        ckpt = torch.load(expected, weights_only=False)
        assert "model_state_dict" in ckpt
        assert "optimizer_state_dict" in ckpt
        assert ckpt["epoch"] == 5
        assert ckpt["step"] == 10  # 5 epochs * 2 steps

    def test_checkpoint_path_recorded_in_db(self, katago_config, tmp_path):
        """After checkpoint write, the path should be stored in training_state."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(katago_config, vecenv=mock_env)
        loop.run(num_epochs=5, steps_per_epoch=2)

        state = read_training_state(katago_config.display.db_path)
        assert state is not None
        assert state.get("checkpoint_path") is not None
        assert "epoch_00004.pt" in state["checkpoint_path"]
        assert (state["current_epoch"], state["current_step"], state["phase"]) == (5, 10, "rollout")


class TestRotateSeat:
    """League snapshots should not restart optimization."""

    @pytest.fixture
    def league_config(self, tmp_path):
        return AppConfig(
            training=TrainingConfig(
                num_games=2,
                max_ply=50,
                algorithm="katago_ppo",
                checkpoint_interval=100,
                checkpoint_dir=str(tmp_path / "checkpoints"),
                algorithm_params={
                    "learning_rate": 2e-4,
                    "gamma": 0.99,
                    "lambda_policy": 1.0,
                    "lambda_value": 1.5,
                    "lambda_score": 0.02,
                    "lambda_entropy": 0.01,
                    "score_normalization": 76.0,
                    "grad_clip": 1.0,
                    "lr_schedule": {
                        "type": "plateau",
                        "factor": 0.5,
                        "patience": 50,
                        "min_lr": 1e-5,
                    },
                    "rl_warmup": {"epochs": 3, "entropy_bonus": 0.05},
                },
            ),
            display=DisplayConfig(
                moves_per_minute=0,
                db_path=str(tmp_path / "test.db"),
            ),
            model=ModelConfig(
                display_name="Test-KataGo",
                architecture="se_resnet",
                params={
                    "num_blocks": 2,
                    "channels": 32,
                    "se_reduction": 8,
                    "global_pool_channels": 16,
                    "policy_channels": 8,
                    "value_fc_size": 32,
                    "score_fc_size": 16,
                    "obs_channels": 50,
                },
            ),
            league=LeagueConfig(

                snapshot_interval=10,
                epochs_per_seat=5,
            ),
        )

    def test_rotation_preserves_adam_and_lr_history(self, league_config):
        mock_env = _make_mock_katago_vecenv(num_envs=2, alternate_players=True)
        loop = KataGoTrainingLoop(league_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        param = next(loop.model.parameters())
        state = loop.ppo.optimizer.state[param]
        moment = state["exp_avg"].clone()
        assert moment.abs().sum() > 0
        loop.lr_scheduler.num_bad_epochs = 2
        loop._rotate_seat(epoch=1)
        torch.testing.assert_close(loop.ppo.optimizer.state[param]["exp_avg"], moment)
        assert loop.lr_scheduler.num_bad_epochs == 2
        assert loop.lr_scheduler.optimizer is loop.ppo.optimizer

    def test_rotate_seat_updates_learner_entry(self, league_config):
        """Rotation should create a new pool entry and update the learner ID."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, alternate_players=True)
        loop = KataGoTrainingLoop(league_config, vecenv=mock_env)

        old_id = loop._learner_entry_id
        loop._rotate_seat(epoch=5)
        assert loop._learner_entry_id != old_id, "Learner entry ID should change after rotation"

    def test_rotate_seat_new_entry_starts_at_default_elo(self, league_config):
        """New entry after rotation should have the default Elo (1000.0), not the old Elo."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, alternate_players=True)
        loop = KataGoTrainingLoop(league_config, vecenv=mock_env)

        # Artificially inflate the current learner's Elo
        if loop.store and loop._learner_entry_id:
            loop.store.update_elo(loop._learner_entry_id, 1650.0, epoch=0)

        loop._rotate_seat(epoch=5)

        # The NEW entry should start at the default 1000.0, not 1650.0
        assert loop.store is not None
        assert loop._learner_entry_id is not None
        new_entry = loop.store._get_entry(loop._learner_entry_id)
        assert new_entry is not None
        assert new_entry.elo_rating == 1000.0

    def test_rotate_seat_old_entry_elo_preserved(self, league_config):
        """Old entry's Elo should remain unchanged after rotation."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, alternate_players=True)
        loop = KataGoTrainingLoop(league_config, vecenv=mock_env)

        old_id = loop._learner_entry_id
        if loop.store and old_id:
            loop.store.update_elo(old_id, 1200.0, epoch=0)

        loop._rotate_seat(epoch=5)

        assert loop.store is not None
        assert old_id is not None
        old_entry = loop.store._get_entry(old_id)
        assert old_entry is not None
        assert old_entry.elo_rating == 1200.0

    def test_rotate_seat_no_elo_history_for_new_entry(self, league_config):
        """New entry should have no elo_history rows immediately after rotation."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, alternate_players=True)
        loop = KataGoTrainingLoop(league_config, vecenv=mock_env)

        loop._rotate_seat(epoch=5)

        # Query elo_history directly for the new entry
        conn = sqlite3.connect(league_config.display.db_path)
        rows = conn.execute(
            "SELECT COUNT(*) FROM elo_history WHERE entry_id = ?",
            (loop._learner_entry_id,),
        ).fetchone()
        conn.close()
        assert rows[0] == 0, "New entry should have no elo_history rows after rotation"

    def test_rotate_seat_evicted_old_entry_still_resets(self, league_config):
        """If old entry was evicted, new entry should still start at 1000.0."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, alternate_players=True)
        loop = KataGoTrainingLoop(league_config, vecenv=mock_env)

        # Fill pool beyond recent tier capacity, forcing overflow/eviction
        assert loop.store is not None
        total_slots = (league_config.league.recent.slots
                       + league_config.league.recent.soft_overflow + 2)
        for i in range(total_slots):
            loop.tiered_pool.snapshot_learner(
                loop._base_model, "se_resnet",
                dict(league_config.model.params), epoch=100 + i,
            )

        # Old learner entry may have been evicted
        loop._rotate_seat(epoch=200)
        assert loop._learner_entry_id is not None
        new_entry = loop.store._get_entry(loop._learner_entry_id)
        assert new_entry is not None
        assert new_entry.elo_rating == 1000.0


class TestSLToRLCheckpointHandoff:
    """T7: Verify SL checkpoint loads correctly into RL training."""

    def test_sl_checkpoint_loads_model_weights(self, katago_config, tmp_path):
        """SL-trained weights should survive the handoff to RL."""
        from keisei.training.checkpoint import save_checkpoint
        from keisei.training.models.se_resnet import SEResNetModel, SEResNetParams

        # Create and "train" an SL model
        params = SEResNetParams(
            num_blocks=2, channels=32, se_reduction=8,
            global_pool_channels=16, policy_channels=8,
            value_fc_size=32, score_fc_size=16, obs_channels=50,
        )
        sl_model = SEResNetModel(params)
        sl_optimizer = torch.optim.Adam(sl_model.parameters(), lr=1e-3)

        # Modify weights so they're not default
        obs = torch.randn(2, 50, 9, 9)
        output = sl_model(obs)
        loss = output.policy_logits.sum() + output.value_logits.sum()
        loss.backward()
        sl_optimizer.step()

        sl_model.eval()
        with torch.no_grad():
            _sl_output = sl_model(obs)

        # Save SL checkpoint
        ckpt_path = tmp_path / "checkpoints" / "sl_checkpoint.pt"
        save_checkpoint(ckpt_path, sl_model, sl_optimizer, epoch=1, step=0,
                        architecture="se_resnet")

        # Write training state so the RL loop finds the checkpoint
        from keisei.db import init_db, write_training_state
        db_path = str(tmp_path / "test.db")
        init_db(db_path)
        write_training_state(db_path, {
            "config_json": "{}",
            "display_name": "SL-Test",
            "model_arch": "se_resnet",
            "algorithm_name": "sl",
            "started_at": "2026-01-01T00:00:00Z",
            "current_epoch": 1,
            "current_step": 0,
            "checkpoint_path": str(ckpt_path),
        })

        # Create RL loop — it should resume from the SL checkpoint
        config = dataclasses.replace(katago_config,
            display=dataclasses.replace(katago_config.display, db_path=db_path))
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(config, vecenv=mock_env)

        # Verify all model parameters match (compare on CPU)
        for name, sl_param in sl_model.named_parameters():
            rl_param = dict(loop._base_model.named_parameters())[name]
            assert torch.allclose(sl_param, rl_param.cpu(), atol=1e-7), \
                f"Parameter mismatch for '{name}' after SL→RL handoff"

        # Also verify buffers (BatchNorm running_mean/var)
        for name, sl_buf in sl_model.named_buffers():
            rl_buf = dict(loop._base_model.named_buffers())[name]
            assert torch.allclose(sl_buf, rl_buf.cpu(), atol=1e-7), \
                f"Buffer mismatch for '{name}' after SL→RL handoff"

        # Epoch and step should be restored
        assert loop.epoch == 1
        assert loop.global_step == 0


class TestCheckpointResumeRoundTrip:
    """Test save/resume round-trip through the training loop orchestrator."""

    def test_resume_restores_epoch_and_step(self, katago_config):
        """Run 2 epochs with checkpoint_interval=1, reconstruct, verify resume."""
        config = dataclasses.replace(
            katago_config,
            training=dataclasses.replace(
                katago_config.training, checkpoint_interval=1,
            ),
        )
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(config, vecenv=mock_env)
        loop.run(num_epochs=2, steps_per_epoch=4)

        saved_step = loop.global_step
        # run() stores self.epoch = epoch_i (0-indexed); the checkpoint and DB
        # record epoch_i + 1.  After 2 epochs epoch_i reaches 1, so the
        # checkpoint carries epoch=2 and that is what _check_resume restores.
        expected_epoch_on_resume = loop.epoch + 1
        assert expected_epoch_on_resume > 0

        # Verify checkpoint file exists
        ckpt_dir = Path(config.training.checkpoint_dir)
        ckpt_files = list(ckpt_dir.glob("epoch_*.pt"))
        assert len(ckpt_files) >= 1

        # Reconstruct with the same config and DB — should resume
        mock_env2 = _make_mock_katago_vecenv(num_envs=2)
        loop2 = KataGoTrainingLoop(config, vecenv=mock_env2)
        assert loop2.epoch == expected_epoch_on_resume
        assert loop2.global_step == saved_step

    def test_resume_model_weights_match(self, katago_config):
        """Resumed model should have the same weights as the checkpoint."""
        config = dataclasses.replace(
            katago_config,
            training=dataclasses.replace(
                katago_config.training, checkpoint_interval=1,
            ),
        )
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)

        # Snapshot model weights after training
        original_weights = {
            name: p.clone() for name, p in loop._base_model.named_parameters()
        }

        # Reconstruct — should load checkpoint
        mock_env2 = _make_mock_katago_vecenv(num_envs=2)
        loop2 = KataGoTrainingLoop(config, vecenv=mock_env2)

        for name, p in loop2._base_model.named_parameters():
            torch.testing.assert_close(
                p, original_weights[name],
                msg=f"Weight mismatch after resume: {name}",
            )

    def test_resume_architecture_mismatch_raises(self, katago_config):
        """Resuming from a checkpoint whose architecture tag doesn't match
        the config should raise ValueError via load_checkpoint."""
        config = dataclasses.replace(
            katago_config,
            training=dataclasses.replace(
                katago_config.training, checkpoint_interval=1,
            ),
        )

        # Run 1 epoch so a checkpoint is saved (architecture="se_resnet")
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=2)

        # Tamper with the checkpoint file: overwrite its architecture tag
        # so it no longer matches the config's "se_resnet".
        ckpt_dir = Path(config.training.checkpoint_dir)
        ckpt_files = sorted(ckpt_dir.glob("epoch_*.pt"))
        assert len(ckpt_files) >= 1
        ckpt = torch.load(ckpt_files[-1], weights_only=False)
        ckpt["architecture"] = "tampered_arch"
        torch.save(ckpt, ckpt_files[-1])

        # Constructing a new loop triggers _check_resume → load_checkpoint,
        # which should detect the architecture mismatch and raise ValueError.
        mock_env2 = _make_mock_katago_vecenv(num_envs=2)
        with pytest.raises(ValueError, match="architecture mismatch"):
            KataGoTrainingLoop(config, vecenv=mock_env2)


class TestFairnessInteractions:
    """Interaction tests for Changes 1+2+3 applied together."""

    @pytest.fixture
    def fairness_config(self, tmp_path):
        """Config with all fairness features enabled."""
        return AppConfig(
            training=TrainingConfig(
                num_games=4,
                max_ply=50,
                algorithm="katago_ppo",
                checkpoint_interval=100,
                checkpoint_dir=str(tmp_path / "checkpoints"),
                algorithm_params={
                    "learning_rate": 2e-4,
                    "gamma": 0.99,
                    "lambda_policy": 1.0,
                    "lambda_value": 1.5,
                    "lambda_score": 0.02,
                    "lambda_entropy": 0.01,
                    "score_normalization": 76.0,
                    "grad_clip": 1.0,
                },
            ),
            display=DisplayConfig(
                moves_per_minute=0,
                db_path=str(tmp_path / "test.db"),
            ),
            model=ModelConfig(
                display_name="Test-KataGo",
                architecture="se_resnet",
                params={
                    "num_blocks": 2,
                    "channels": 32,
                    "se_reduction": 8,
                    "global_pool_channels": 16,
                    "policy_channels": 8,
                    "value_fc_size": 32,
                    "score_fc_size": 16,
                    "obs_channels": 50,
                },
            ),
            league=LeagueConfig(

                snapshot_interval=10,
                epochs_per_seat=5,
                color_randomization=True,
                per_env_opponents=True,
            ),
        )

    def test_rotate_seat_new_entry_at_1000_with_all_changes(self, fairness_config):
        """Change 1: new entries start at 1000 even with Changes 2+3 active."""
        mock_env = _make_mock_katago_vecenv(num_envs=4, alternate_players=True)
        loop = KataGoTrainingLoop(fairness_config, vecenv=mock_env)

        if loop.store and loop._learner_entry_id:
            loop.store.update_elo(loop._learner_entry_id, 1500.0, epoch=0)

        loop._rotate_seat(epoch=5)
        assert loop.store is not None
        assert loop._learner_entry_id is not None
        new_entry = loop.store._get_entry(loop._learner_entry_id)
        assert new_entry is not None
        assert new_entry.elo_rating == 1000.0

    @pytest.mark.parametrize("per_env", [False, True])
    @pytest.mark.parametrize("winner", [0, 1])
    def test_terminal_results_change_the_next_tier_mix(self, fairness_config, per_env, winner):
        # Two successive moves end lanes 0,1 then 2,3. The second pair ends
        # on an opponent move; raw rewards are always last-mover relative.
        config = dataclasses.replace(
            fairness_config,
            league=dataclasses.replace(
                fairness_config.league, per_env_opponents=per_env, color_randomization=False,
                scheduler=dataclasses.replace(fairness_config.league.scheduler, challenge_window=2),
            ),
            training=dataclasses.replace(fairness_config.training, checkpoint_interval=1),
        )
        env = _make_mock_katago_vecenv(num_envs=4)
        step = env.step.side_effect

        def endings(actions, active_mask=None):
            result = step(actions, active_mask)
            mover = 1 - int(result.current_players[2])
            lanes = slice(0, 2) if mover == 0 else slice(2, 4)
            result.terminated[lanes] = True
            result.rewards[lanes] = 1 if mover == winner else -1
            return result

        env.step.side_effect = endings
        loop = KataGoTrainingLoop(config, vecenv=env)
        loop.store.add_entry(loop._base_model, "se_resnet", config.model.params, 1, Role.DYNAMIC)
        loop.run(num_epochs=1, steps_per_epoch=2)
        resumed = KataGoTrainingLoop(config, vecenv=_make_mock_katago_vecenv(num_envs=4))
        for trainer in (loop, resumed):
            weights = trainer.scheduler.effective_ratios(trainer.tiered_pool.entries_by_role())
            # Only non-self opponent was Dynamic. The Recent tier keeps its 0.20.
            dynamic = 0.25 if winner == 0 else 0.50
            assert weights[Role.DYNAMIC] == pytest.approx(dynamic / (dynamic + 0.20))

    def test_mixed_tiers_and_timeouts_do_not_distort_challenge(self, fairness_config):
        config = dataclasses.replace(
            fairness_config, league=dataclasses.replace(
                fairness_config.league, scheduler=dataclasses.replace(fairness_config.league.scheduler, challenge_window=2),
            ),
        )
        loop = KataGoTrainingLoop(config, vecenv=_make_mock_katago_vecenv(num_envs=4))
        recent = loop.store.list_entries()[0]
        dynamic = dataclasses.replace(recent, id=recent.id + 1, role=Role.DYNAMIC)
        games = _LearnerMatchups(2, loop.scheduler)
        games.assign(0, recent, None)
        games.assign(0, dynamic, None)
        games.finish(0, True, 1.0)
        games.assign(1, dynamic, None)
        games.finish(1, False, 0.0)
        games.assign(0, dynamic, None)
        games.finish(0, True, 1.0)
        assert loop.scheduler.tier_win_rate(Role.DYNAMIC) is None
        games.assign(0, dynamic, None)
        games.assign(0, dynamic, None)
        games.finish(0, True, 0.0)
        assert loop.scheduler.tier_win_rate(Role.DYNAMIC) == 0.5
        assert loop.scheduler.tier_win_rate(Role.RECENT_FIXED) is None


# ---------------------------------------------------------------------------
# Critical gap: AMP path through training loop
# ---------------------------------------------------------------------------


class TestAMPTrainingPath:
    """Exercise the AMP code path in KataGoTrainingLoop.

    All existing integration tests run with use_amp=False (the default).
    This gap means GradScaler.scale(), unscale_(), step(), update(), and
    the autocast context manager in _run_training_body are never exercised
    end-to-end.

    On CPU, autocast uses bfloat16 and GradScaler is effectively a passthrough,
    but the code path — including branching on scaler.is_enabled() and the
    autocast context wrapping the forward pass — is fully exercised.
    """

    @pytest.fixture
    def amp_config(self, tmp_path):
        """AppConfig with use_amp=True."""
        return AppConfig(
            training=TrainingConfig(
                num_games=2,
                max_ply=50,
                algorithm="katago_ppo",
                checkpoint_interval=5,
                checkpoint_dir=str(tmp_path / "checkpoints"),
                use_amp=True,
                algorithm_params={
                    "learning_rate": 2e-4,
                    "gamma": 0.99,
                    "lambda_policy": 1.0,
                    "lambda_value": 1.5,
                    "lambda_score": 0.02,
                    "lambda_entropy": 0.01,
                    "score_normalization": 76.0,
                    "grad_clip": 1.0,
                },
            ),
            display=DisplayConfig(
                moves_per_minute=0,
                db_path=str(tmp_path / "test.db"),
            ),
            model=ModelConfig(
                display_name="Test-AMP",
                architecture="se_resnet",
                params={
                    "num_blocks": 2,
                    "channels": 32,
                    "se_reduction": 8,
                    "global_pool_channels": 16,
                    "policy_channels": 8,
                    "value_fc_size": 32,
                    "score_fc_size": 16,
                    "obs_channels": 50,
                },
            ),
        )

    def test_amp_training_completes(self, amp_config):
        """Training loop completes with use_amp=True — exercises GradScaler path."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(amp_config, vecenv=mock_env)

        # Verify AMP is requested (scaler only active on CUDA, not CPU)
        assert loop.ppo.params.use_amp is True

        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4

    def test_amp_with_terminal_episodes(self, amp_config):
        """AMP + terminal episodes exercises autocast around value categorization."""
        mock_env = _make_mock_katago_vecenv(num_envs=2, terminate_at_step=2)
        loop = KataGoTrainingLoop(amp_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)
        assert loop.global_step == 4

    def test_amp_checkpoint_includes_scaler_state(self, amp_config, tmp_path):
        """Checkpoint saved during AMP training should include grad_scaler state."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        # Set checkpoint_interval=1 so we get a checkpoint after the first epoch
        amp_config = dataclasses.replace(
            amp_config,
            training=dataclasses.replace(amp_config.training, checkpoint_interval=1),
        )
        loop = KataGoTrainingLoop(amp_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)

        # Find the checkpoint file
        ckpt_dir = Path(amp_config.training.checkpoint_dir)
        ckpts = list(ckpt_dir.glob("*.pt"))
        assert len(ckpts) >= 1, f"Expected checkpoint in {ckpt_dir}"

        # Load and verify scaler state is present
        data = torch.load(ckpts[0], map_location="cpu", weights_only=True)
        assert "grad_scaler_state_dict" in data

    def test_amp_gradients_remain_finite(self, amp_config):
        """After AMP training step, all model parameters should have finite values."""
        mock_env = _make_mock_katago_vecenv(num_envs=2)
        loop = KataGoTrainingLoop(amp_config, vecenv=mock_env)
        loop.run(num_epochs=1, steps_per_epoch=4)

        base_model = loop.model.module if hasattr(loop.model, "module") else loop.model
        for name, param in base_model.named_parameters():
            assert torch.isfinite(param).all(), f"Non-finite values in {name}"
