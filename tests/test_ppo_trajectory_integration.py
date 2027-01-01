"""Exercise the rollout-to-optimizer trajectory boundary through real PPO."""

import pytest
import torch

import keisei.training.katago_ppo as module
from keisei.training.katago_ppo import KataGoPPOAlgorithm, KataGoPPOParams, KataGoRolloutBuffer
from tests.test_ppo_correctness import _model


@pytest.mark.parametrize("layout", ["dense", "partial", "permuted"])
def test_update_keeps_truncation_trace_and_environment_identity(monkeypatch, layout):
    model = _model()
    ppo = KataGoPPOAlgorithm(KataGoPPOParams(epochs_per_batch=1, batch_size=4), model)
    buffer = KataGoRolloutBuffer(3 if layout == "partial" else 2, (50, 9, 9), 11259)
    for step in range(2):
        env_ids = torch.tensor([1, 0]) if layout == "permuted" and step == 1 else torch.tensor([0, 1])
        reward = torch.tensor([float(step), 0.0])[env_ids]
        done = torch.tensor([True, bool(step)])[env_ids]
        terminal = torch.tensor([bool(step), bool(step)])[env_ids]
        override = torch.tensor([0.5 if step == 0 else float("nan"), float("nan")])[env_ids]
        buffer.add(
            torch.randn(2, 50, 9, 9), torch.zeros(2, dtype=torch.long),
            torch.full((2,), -9.0), torch.zeros(2), reward, done, terminal,
            torch.ones(2, 11259, dtype=torch.bool), torch.full((2,), -1), torch.zeros(2),
            env_ids=env_ids if layout != "dense" else None, next_value_override=override,
        )
    seen = []
    original = module.ppo_clip_loss

    def capture(new_log_probs, old_log_probs, advantages, clip_epsilon):
        seen.append(advantages.detach().clone())
        return original(new_log_probs, old_log_probs, advantages, clip_epsilon)

    monkeypatch.setattr(module, "ppo_clip_loss", capture)
    ppo.update(buffer, torch.zeros(buffer.num_envs))
    expected = torch.tensor([0.495, 0.0, 1.0, 0.0])
    expected = (expected - expected.mean()) / (expected.std() + 1e-8)
    torch.testing.assert_close(seen[0].sort().values, expected.sort().values)


@pytest.mark.parametrize("layout", ["legacy", "direct", "hybrid"])
def test_actor_credit_matches_league_turn_length(monkeypatch, layout):
    ppo = KataGoPPOAlgorithm(KataGoPPOParams(gamma=0.64, gae_lambda=0.25, epochs_per_batch=1), _model())
    mixed = layout == "hybrid"
    buffer = KataGoRolloutBuffer(2 if mixed else 1, (50, 9, 9), 11259)
    # Three continuing direct plies. In hybrid, interleave two historical
    # learner turns in a second lane, permuting the last batch.
    for t, value in enumerate([0.1, 0.25, 0.5]):
        ids = torch.tensor([0] if not mixed or t == 0 else ([1, 0] if t == 1 else [0, 1]))
        n = len(ids)
        values = torch.tensor([value, 0.1 if t == 1 else 0.25])[ids]
        # Distinct old likelihoods let us restore insertion order after shuffling.
        log_probs = -9.0 - 0.1 * torch.arange(buffer._write_offset, buffer._write_offset + n)
        buffer.add(
            torch.zeros(n, 50, 9, 9), torch.zeros(n, dtype=torch.long), log_probs,
            values, torch.zeros(n), torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool),
            torch.ones(n, 11259, dtype=torch.bool), torch.full((n,), -1), torch.zeros(n),
            env_ids=ids if mixed else None, self_play=ids == 0 if mixed else None,
        )
    if layout == "direct":
        buffer.fill_alternating_perspective_overrides(match_league_horizon=True)
    elif layout == "legacy":
        buffer.fill_alternating_perspective_overrides()

    seen = []
    original = module.ppo_clip_loss

    def capture(new_log_probs, old_log_probs, advantages, clip_epsilon):
        seen.append(advantages[old_log_probs.argsort(descending=True)])
        return original(new_log_probs, old_log_probs, advantages, clip_epsilon)

    monkeypatch.setattr(module, "ppo_clip_loss", capture)
    ppo.update(buffer, torch.tensor([-0.5, 0.5] if mixed else [-0.5]))

    # From the final direct bootstrap (-0.5), walk backwards with (-.8, -.4)
    # for league plies, (-.64, -.16) off league and (+.64, +.16) for history.
    expected = torch.tensor({
        "direct": [-0.184, -0.29, -0.9],
        "legacy": [-0.189792, -0.4388, -0.82],
        "hybrid": [-0.184, 0.0712, -0.29, -0.9, 0.07],
    }[layout])
    expected = (expected - expected.mean()) / (expected.std() + 1e-8)
    torch.testing.assert_close(seen[0], expected)
