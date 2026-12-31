"""Head-to-head scoring, checkpoint loading and seeded action sampling."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from keisei.training.checkpoint import save_checkpoint
from keisei.training.demonstrator import _get_policy_flat
from keisei.training.evaluate import EvalResult, _load_model, main, run_evaluation
from keisei.training.model_registry import build_model, validate_model_params


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    # Tiny CPU inference batches are much faster without threaded kernels.
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


class TestEvalResult:
    def test_half_points_without_conflating_draws_and_truncations(self):
        result = EvalResult(wins=60, losses=30, draws=4, truncations=6)
        assert result.total_games == 100
        assert result.win_rate == pytest.approx(0.65)
        assert result.elo_delta() == pytest.approx(107.54, abs=0.01)
        assert EvalResult(30, 60, 4, 6).elo_delta() == pytest.approx(-result.elo_delta())

    def test_sweep_has_unbounded_elo_but_nonzero_uncertainty(self):
        wins = EvalResult(100, 0, 0)
        losses = EvalResult(0, 100, 0)
        assert wins.elo_delta() == float("inf")
        assert losses.elo_delta() == float("-inf")
        assert 0 < wins.win_rate_ci()[0] < 1
        assert wins.win_rate_ci()[1] == pytest.approx(1)
        assert losses.win_rate_ci()[0] == pytest.approx(0)
        assert 0 < losses.win_rate_ci()[1] < 1

    def test_interval_accounts_for_half_points_and_confidence_level(self):
        # Same mean and n, but a W/L split is more variable than all half-points.
        split = EvalResult(wins=200, losses=200, draws=0)
        draws = EvalResult(wins=0, losses=0, draws=400)
        truncated = EvalResult(wins=0, losses=0, draws=0, truncations=400)
        assert split.win_rate == draws.win_rate == truncated.win_rate == 0.5
        assert draws.win_rate_ci() == truncated.win_rate_ci()
        low, high = split.win_rate_ci()
        draw_low, draw_high = draws.win_rate_ci()
        assert low < draw_low < 0.5 < draw_high < high
        assert high - low < 0.15
        assert split.win_rate_ci(0.975)[0] < low
        with pytest.raises(ValueError, match="confidence"):
            split.win_rate_ci(1.0)

    @pytest.mark.parametrize("counts", [(0, 0, 0), (2, -1, 0), (1, 0, 0, -1)])
    def test_invalid_counts_rejected(self, counts):
        with pytest.raises(ValueError, match="counts"):
            EvalResult(*counts)


_MLP = {"hidden_sizes": [4]}
_SE = {"num_blocks": 1, "channels": 16, "global_pool_channels": 4}


def _mlp_weights(action=None):
    """A uniform policy or a policy with a single preferred action."""
    model = build_model("mlp", _MLP)
    with torch.no_grad():
        model.policy_fc.weight.zero_()
        model.policy_fc.bias.zero_()
        if action is not None:
            model.policy_fc.bias[action] = 1000.0
    return model.state_dict()


@pytest.fixture
def players(tmp_path):
    paths = tmp_path / "a.pt", tmp_path / "b.pt"
    for action, path in enumerate(paths):
        torch.save({"model_state_dict": _mlp_weights(action), "architecture": "mlp", "model_params": _MLP}, path)
    return paths


class _Game:
    """Single-lane VecEnv with a specified last-mover reward and game length."""

    def __init__(self):
        self.observations = np.zeros((1, 50, 9, 9), dtype=np.float32)
        self.mask = np.ones((1, 11259), dtype=bool)
        self.actions = []
        self.plies = 1
        self.reward = 1.0
        self.truncated = False
        self.reason = 1

    def reset(self):
        self.actions.append([])
        return SimpleNamespace(observations=self.observations, legal_masks=self.mask)

    def step(self, actions):
        self.actions[-1].append(actions[0])
        ply = len(self.actions[-1])
        done = ply == self.plies
        return SimpleNamespace(
            observations=self.observations,
            legal_masks=self.mask,
            rewards=[self.reward if done else 0.0],
            terminated=[done and not self.truncated],
            truncated=[done and self.truncated],
            current_players=[0 if done else ply % 2],  # auto-reset on completion
            step_metadata=SimpleNamespace(termination_reason=[self.reason if done else 0]),
        )


@pytest.fixture
def game(monkeypatch):
    game = _Game()
    monkeypatch.setitem(sys.modules, "shogi_gym", SimpleNamespace(VecEnv=lambda **kwargs: game))
    return game


@pytest.mark.parametrize(
    "plies,reward,expected",
    [
        (1, 1.0, EvalResult(2, 1, 0)),
        (1, -1.0, EvalResult(1, 2, 0)),
        (2, 1.0, EvalResult(1, 2, 0)),
        (2, -1.0, EvalResult(2, 1, 0)),
        (2, 0.0, EvalResult(0, 0, 3)),
    ],
)
def test_alternating_players_and_last_mover_scoring(players, game, plies, reward, expected):
    game.plies, game.reward = plies, reward
    result = run_evaluation(checkpoint_a=players[0], checkpoint_b=players[1], games=3, device="cpu")
    assert result == expected
    assert game.actions == [[0, 1][:plies], [1, 0][:plies], [0, 1][:plies]]


def test_seed_replays_legal_action_sequence_without_changing_global_rng(tmp_path, game):
    path = tmp_path / "raw.pt"
    torch.save(_mlp_weights(), path)
    game.plies = 5
    game.mask[:, :11000] = False
    before = torch.get_rng_state()
    for seed in (41, 41, 42):
        run_evaluation(path, "mlp", path, "mlp", params_a=_MLP, params_b=_MLP, games=1, seed=seed, device="cpu")
    assert game.actions[0] == game.actions[1]
    assert game.actions[0] != game.actions[2]
    assert all(action >= 11000 for actions in game.actions for action in actions)
    assert torch.equal(before, torch.get_rng_state())


def test_invalid_legal_mask_aborts_instead_of_awarding_points(players, game):
    game.mask.fill(False)
    with pytest.raises(RuntimeError, match="zero legal actions"):
        run_evaluation(checkpoint_a=players[0], checkpoint_b=players[1], games=1, device="cpu")
    assert game.actions == [[]]


def test_engine_panic_is_not_a_draw(players, game):
    game.reason = 0
    game.reward = 0.0
    with pytest.raises(RuntimeError, match="without a terminal result"):
        run_evaluation(checkpoint_a=players[0], checkpoint_b=players[1], games=1, device="cpu")


@pytest.mark.parametrize("kwargs", [{"games": 0}, {"games": -1}, {"max_ply": 0}, {"max_ply": 65536}])
def test_invalid_game_budget_rejected_before_loading(kwargs):
    with pytest.raises(ValueError, match="games|max_ply"):
        run_evaluation(checkpoint_a="a.pt", checkpoint_b="b.pt", **kwargs)


@pytest.mark.parametrize(("architecture", "params"), [
    ("mlp", _MLP),
    ("resnet", {"hidden_size": 4, "num_layers": 1}),
    ("transformer", {"d_model": 4, "nhead": 2, "num_layers": 1}),
    ("se_resnet", _SE),
])
def test_evaluation_reconstructs_registered_checkpoint_without_overrides(tmp_path, architecture, params):
    model = build_model(architecture, params).eval()
    path = tmp_path / "training.pt"
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), epoch=1, step=10)

    restored = _load_model(path, architecture=None, params=None, config=None, device="cpu", side="a")
    assert restored.params == validate_model_params(architecture, params)
    obs = torch.linspace(0, 1, 50 * 9 * 9).reshape(1, 50, 9, 9)
    with torch.inference_mode():
        torch.testing.assert_close(_get_policy_flat(restored(obs), 1), _get_policy_flat(model(obs), 1))


def test_training_and_league_metadata_with_nondefault_models(tmp_path, game):
    training = tmp_path / "training.pt"
    league = tmp_path / "weights.pt"
    torch.save({
        "model_state_dict": build_model("se_resnet", _SE).state_dict(),
        "architecture": "se_resnet",
        "model_params": _SE,
    }, training)
    torch.save(_mlp_weights(5), league)
    (tmp_path / "metadata.json").write_text(json.dumps({"architecture": "mlp", "model_params": _MLP}))
    result = run_evaluation(checkpoint_a=training, checkpoint_b=league, games=2, max_ply=1, device="cpu")
    assert result == EvalResult(wins=1, losses=1, draws=0)
    assert game.actions[1] == [5]


def test_real_engine_max_ply_counts_as_truncation(players):
    pytest.importorskip("shogi_gym", reason="Requires the compiled Rust engine")
    result = run_evaluation(checkpoint_a=players[0], checkpoint_b=players[1], games=2, max_ply=1, device="cpu")
    assert result == EvalResult(wins=0, losses=0, draws=0, truncations=2)
    assert result.win_rate == 0.5


def test_cli_uses_independent_legacy_configs_and_reports_adjudication(tmp_path, game, monkeypatch, capsys):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    config_a, config_b = tmp_path / "a.toml", tmp_path / "b.toml"
    torch.save({"architecture": "se_resnet", "model_state_dict": build_model("se_resnet", _SE).state_dict()}, a)
    torch.save(_mlp_weights(), b)
    config_a.write_text('[model]\narchitecture="se_resnet"\n[model.params]\nnum_blocks=1\nchannels=16\nglobal_pool_channels=4\n')
    config_b.write_text('[model]\narchitecture="mlp"\n[model.params]\nhidden_sizes=[4]\n')
    game.truncated, game.reward, game.reason = True, 0.0, 5
    monkeypatch.setattr(sys, "argv", [
        "keisei-evaluate", "--checkpoint-a", str(a), "--config-a", str(config_a),
        "--checkpoint-b", str(b), "--config-b", str(config_b), "--arch-b", "mlp",
        "--games", "2", "--max-ply", "1", "--seed", "37", "--device", "cpu",
    ])
    main()
    report = capsys.readouterr().out
    assert "draws: 0" in report and "truncations: 2" in report
    assert "seed: 37" in report and "A score: 50.0%" in report
    assert "half a point" in report and "95% CI" in report


def test_cli_rejects_empty_match(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["keisei-evaluate", "--checkpoint-a", "a.pt", "--checkpoint-b", "b.pt", "--games", "0"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "games must be positive" in capsys.readouterr().err


def test_mismatched_metadata_is_not_overridden(players, tmp_path):
    a, b = players
    with pytest.raises(ValueError, match="a.pt: architecture mismatch"):
        run_evaluation(checkpoint_a=a, checkpoint_b=b, arch_a="se_resnet", device="cpu")
    config = tmp_path / "bad.toml"
    config.write_text('[model]\narchitecture="mlp"\n[model.params]\nhidden_sizes=[8]\n')
    with pytest.raises(ValueError, match="b.pt: .*model parameter mismatch"):
        run_evaluation(checkpoint_a=a, checkpoint_b=b, config_b=config, device="cpu")


def test_legacy_shape_mismatch_identifies_checkpoint_and_config_option(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(_mlp_weights(), path)
    with pytest.raises(ValueError, match="legacy.pt: .*--config-a"):
        run_evaluation(checkpoint_a=path, checkpoint_b=path, device="cpu")
    with pytest.raises(ValueError, match="(?s)legacy.pt: .*--config-a.*size mismatch"):
        run_evaluation(checkpoint_a=path, arch_a="mlp", params_a={"hidden_sizes": [8]}, checkpoint_b=path, device="cpu")


class TestGetPolicyFlat:
    """Tests for the _get_policy_flat dispatch function."""

    def test_tuple_output(self):
        """BaseModel returns (policy, value) tuple -- policy is returned as-is."""
        policy = torch.randn(2, 11259)
        value = torch.randn(2, 1)
        result = _get_policy_flat((policy, value), batch_size=2)
        assert torch.equal(result, policy)

    def test_object_output(self):
        """KataGoBaseModel returns an object with .policy_logits shaped (B, 9, 9, 139)."""
        output = MagicMock()
        output.policy_logits = torch.randn(2, 9, 9, 139)
        result = _get_policy_flat(output, batch_size=2)
        assert result.shape == (2, 9 * 9 * 139)  # flattened to (B, 11259)
