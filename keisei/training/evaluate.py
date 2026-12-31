"""keisei-evaluate: head-to-head evaluation between two checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import torch

from keisei.config import load_config
from keisei.training.demonstrator import _get_policy_flat
from keisei.training.model_registry import build_model, validate_model_params
from keisei.training.policy import masked_categorical

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalResult:
    """Outcomes from A's perspective, with unfinished games counted separately."""

    wins: int
    losses: int
    draws: int
    truncations: int = 0

    def __post_init__(self) -> None:
        if min(self.wins, self.losses, self.draws, self.truncations) < 0 or self.total_games == 0:
            raise ValueError("Outcome counts must be nonnegative and total games must be positive")

    @property
    def total_games(self) -> int:
        return self.wins + self.losses + self.draws + self.truncations

    @property
    def win_rate(self) -> float:
        """Overall score: one point per win, half per draw or max-ply truncation."""
        return (self.wins + 0.5 * (self.draws + self.truncations)) / self.total_games

    def elo_delta(self) -> float:
        """Estimated Elo difference: positive means A is stronger."""
        wr = self.win_rate
        if wr <= 0.0 or wr >= 1.0:
            return float("inf") if wr >= 1.0 else float("-inf")
        return -400.0 * math.log10(1.0 / wr - 1.0)

    def win_rate_ci(self, confidence: float = 0.95) -> tuple[float, float]:
        """Approximate game-level interval for the score of this fixed matchup.

        Score = (1 + P(win) - P(loss)) / 2. Combine simultaneous Wilson
        intervals (Bonferroni) rather than treating half-points as coin flips.
        This also gives non-degenerate bounds for sweeps and all-draw matches.
        """
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1 exclusive")
        n = self.total_games
        z = -NormalDist().inv_cdf((1 - confidence) / 4)

        def wilson(count: int) -> tuple[float, float]:
            centre = count + z * z / 2
            margin = z * math.sqrt(count * (1 - count / n) + z * z / 4)
            return (centre - margin) / (n + z * z), (centre + margin) / (n + z * z)

        win_lo, win_hi = wilson(self.wins)
        loss_lo, loss_hi = wilson(self.losses)
        return max(0.0, (1 + win_lo - loss_hi) / 2), min(1.0, (1 + win_hi - loss_lo) / 2)


def _load_model(
    path: Path,
    architecture: str | None,
    params: dict[str, Any] | None,
    config: str | Path | None,
    device: str,
    side: str,
) -> torch.nn.Module:
    """Load training checkpoints, league weights with sidecars, or legacy state dicts."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path}: expected a checkpoint or model state dict")

    metadata: dict[str, Any] = {}
    if "model_state_dict" in checkpoint:
        metadata = checkpoint
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
        sidecar = path.with_name("metadata.json")
        if path.name == "weights.pt" and sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError(f"{sidecar}: expected a JSON object")

    if config is not None:
        if params is not None:
            raise ValueError(f"Specify only one of config_{side} and params_{side}")
        model_config = load_config(Path(config)).model
        if architecture is not None and architecture != model_config.architecture:
            raise ValueError(f"{config}: architecture mismatch: {architecture!r} vs {model_config.architecture!r}")
        architecture, params = model_config.architecture, model_config.params

    saved_arch = metadata.get("architecture")
    if saved_arch is not None and architecture is not None and saved_arch != architecture:
        raise ValueError(f"{path}: architecture mismatch: checkpoint has {saved_arch!r}, requested {architecture!r}")
    architecture = saved_arch if saved_arch is not None else architecture
    if not isinstance(architecture, str):
        raise ValueError(f"{path}: missing architecture; supply --config-{side} or --arch-{side}")

    saved_params = metadata.get("model_params")
    if saved_params is not None and not isinstance(saved_params, dict):
        raise ValueError(f"{path}: expected a model_params dictionary")
    try:
        if saved_params is not None:
            if params is not None and validate_model_params(architecture, params) != validate_model_params(architecture, saved_params):
                raise ValueError(f"model parameter mismatch: checkpoint has {saved_params}, requested {params}")
            params = saved_params
        # CPU weight initialization must not advance the caller's sampling stream.
        with torch.random.fork_rng(devices=[]):
            model = build_model(architecture, params or {})
        model.load_state_dict(state)
    except (TypeError, ValueError, RuntimeError) as exc:
        hint = f" Supply the training TOML with --config-{side} for legacy weights." if saved_params is None else ""
        raise ValueError(f"{path}: cannot load {architecture} model.{hint} {exc}") from exc
    return model.to(device).eval()


def run_evaluation(
    checkpoint_a: str | Path,
    arch_a: str | None = None,
    checkpoint_b: str | Path | None = None,
    arch_b: str | None = None,
    games: int = 400,
    max_ply: int = 500,
    params_a: dict[str, Any] | None = None,
    params_b: dict[str, Any] | None = None,
    device: str | None = None,
    *,
    config_a: str | Path | None = None,
    config_b: str | Path | None = None,
    seed: int = 0,
) -> EvalResult:
    """Sample games with alternating colors, starting with A as Black.

    Pass checkpoint_a and checkpoint_b by name to infer both model specs.
    For legacy files provide the matching training TOML or architecture and params.
    """
    if games <= 0:
        raise ValueError("games must be positive")
    if not 1 <= max_ply <= 65535:
        raise ValueError("max_ply must be between 1 and 65535")
    if checkpoint_b is None:
        raise ValueError("checkpoint_b is required")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_a = _load_model(Path(checkpoint_a), arch_a, params_a, config_a, device, "a")
    model_b = _load_model(Path(checkpoint_b), arch_b, params_b, config_b, device, "b")
    with torch.inference_mode():
        return _play_evaluation_games(model_a, model_b, games, max_ply, device, seed)


def _play_evaluation_games(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    games: int,
    max_ply: int,
    device: str,
    seed: int,
) -> EvalResult:
    from shogi_gym import VecEnv

    generator = torch.Generator(device=device).manual_seed(seed)
    env = VecEnv(num_envs=1, max_ply=max_ply,
                 observation_mode="katago",  # type: ignore[call-arg]
                 action_mode="spatial")
    wins = losses = draws = truncations = 0
    for game_i in range(games):
        a_color = game_i % 2
        mover = 0
        start = env.reset()
        observations, masks = start.observations, start.legal_masks
        for _ in range(max_ply):
            model = model_a if mover == a_color else model_b
            obs = torch.from_numpy(observations).to(device)
            logits = _get_policy_flat(model(obs), obs.shape[0])
            dist = masked_categorical(logits, torch.from_numpy(masks).to(device))
            action = torch.multinomial(dist.probs, 1, generator=generator)
            step = env.step([int(action.item())])
            if step.truncated[0]:
                truncations += 1
                break
            if step.terminated[0]:
                # VecEnv recovers from an engine panic with a terminal sentinel,
                # not a genuine draw: the termination reason is NotTerminated.
                if step.step_metadata.termination_reason[0] == 0:
                    raise RuntimeError(f"Evaluation game {game_i + 1}: engine reset without a terminal result")
                reward = float(step.rewards[0])  # From the last mover's perspective.
                a_reward = reward if mover == a_color else -reward
                if a_reward > 0:
                    wins += 1
                elif a_reward < 0:
                    losses += 1
                else:
                    draws += 1
                break
            observations, masks = step.observations, step.legal_masks
            mover = int(step.current_players[0])
        else:
            raise RuntimeError(f"Evaluation game {game_i + 1}: no result after {max_ply} plies")

        if (game_i + 1) % 50 == 0:
            logger.info("Evaluation: %d/%d games (W=%d L=%d D=%d truncated=%d)",
                        game_i + 1, games, wins, losses, draws, truncations)

    return EvalResult(wins=wins, losses=losses, draws=draws, truncations=truncations)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Head-to-head evaluation of two checkpoints")
    for side in ("a", "b"):
        parser.add_argument(f"--checkpoint-{side}", required=True, help="Training checkpoint or league weights.pt")
        parser.add_argument(f"--arch-{side}", help="Architecture for legacy weights with default dimensions")
        parser.add_argument(f"--config-{side}", help="Training TOML with [model] and [model.params] for legacy weights")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--max-ply", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0, help="Policy sampling seed (default: 0)")
    parser.add_argument("--device", help="Device for inference (default: cuda if available)")
    args = parser.parse_args()

    if 0 < args.games < 200:
        logger.warning("--games=%d is below 200: Elo estimates will have wide CIs", args.games)

    try:
        result = run_evaluation(**vars(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    low, high = result.win_rate_ci()
    print(f"\nResults ({result.total_games} games, max ply: {args.max_ply}, seed: {args.seed}):")
    print(f"  A wins: {result.wins}  losses: {result.losses}  draws: {result.draws}  truncations: {result.truncations}")
    print(f"  A score: {result.win_rate:.1%} (approx. 95% CI: [{low:.1%}, {high:.1%}])")
    print("  Draws and max-ply truncations each score half a point.")
    print(f"  Elo delta: {result.elo_delta():+.0f}")


if __name__ == "__main__":
    main()
