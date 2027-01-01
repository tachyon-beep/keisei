"""Offline paired checkpoint benchmark. Emit JSON; never update the league.

Each opening is a block spanning both colours, all frozen references, all
candidates and requested engine caps. Channel 43 is ply / cap: the longer
run's live positions are NOT continuations of the short run's truncations.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from keisei.training.demonstrator import _get_policy_flat
from keisei.training.evaluate import _load_model
from keisei.training.model_registry import get_model_architecture
from keisei.training.policy import masked_categorical

_BATCH = 32
_POINTS = {"win": 1.0, "loss": 0.0, "draw": 0.5, "truncation": 0.5}


@dataclass(frozen=True)
class _Game:
    opening: int
    reference: int
    candidate_color: str
    plies: int
    outcome: str
    # Candidate-relative balance AFTER the short horizon, only if still live.
    material_at_short: int | None
    termination_reason: int = 0


def _env(lanes: int, cap: int, move_count_scale: int | None = None) -> Any:
    from shogi_gym import VecEnv

    return VecEnv(num_envs=lanes, max_ply=cap, move_count_scale=move_count_scale,
                  observation_mode="katago", action_mode="spatial")


def _openings(count: int, length: int, cap: int, seed: int) -> list[list[int]]:
    """Uniform legal moves from startpos; retain distinct, nonterminal prefixes."""
    env = _env(1, cap)
    rng = np.random.default_rng(seed)
    prefixes: dict[tuple[int, ...], None] = {}
    # Bound rejection sampling: e.g. there are only 30 one-ply openings.
    for _ in range(10 * count):
        state = env.reset()
        actions = []
        for _ in range(length):
            action = int(rng.choice(np.flatnonzero(state.legal_masks[0])))
            actions.append(action)
            state = env.step([action])
            if state.terminated[0]:
                if state.step_metadata.termination_reason[0] == 0:
                    raise RuntimeError("Engine reset during opening generation")
                break
        else:
            prefixes[tuple(actions)] = None
            if len(prefixes) == count:
                return [list(prefix) for prefix in prefixes]
    raise ValueError("Could not sample enough distinct live openings; change --opening-plies or reduce --openings")


@torch.inference_mode()
def _play(
    candidate: torch.nn.Module, reference: torch.nn.Module, prefixes: list[list[int]], *,
    offset: int, ref: int, color: int, cap: int, short_ply: int, seed: int,
    move_count_scale: int | None = None,
) -> list[_Game]:
    """One wave per colour: all live lanes need the same model at each ply."""
    n = len(prefixes)
    env = _env(n, cap, move_count_scale)
    state = env.reset()
    for moves in zip(*prefixes, strict=True):
        state = env.step(list(moves))
        if state.terminated.any() or state.truncated.any():
            raise RuntimeError("Engine reset while replaying a live opening")

    # No candidate or cap in these keys: match draws across arms. A lane
    # finishing early must not advance or reseed any other game's stream.
    generators = []
    for i in range(n):
        key = np.random.SeedSequence(seed, spawn_key=(offset + i, ref, color))
        generators.append(torch.Generator().manual_seed(int(key.generate_state(1)[0])))
    active = [True] * n
    lanes = list(range(n))
    actions = [0] * n
    material: list[int | None] = [None] * n
    games = []
    for ply in range(len(prefixes[0]) + 1, cap + 1):
        candidate_moves = (ply - 1) % 2 == color
        model = candidate if candidate_moves else reference
        obs = torch.from_numpy(state.observations)
        masks = torch.from_numpy(state.legal_masks)
        if len(lanes) < n:
            obs, masks = obs[lanes], masks[lanes]
        logits = _get_policy_flat(model(obs), len(lanes))
        probs = masked_categorical(logits, masks).probs
        for row, lane in enumerate(lanes):
            actions[lane] = int(torch.multinomial(probs[row], 1, generator=generators[lane]).item())
        state = env.step(actions, active_mask=active)
        # Both rewards and material are relative to the LAST mover, even
        # when VecEnv has already reset the current player to Black.
        sign = 1 if candidate_moves else -1
        for lane in lanes:
            if state.truncated[lane]:
                outcome = "truncation"
            elif state.terminated[lane]:
                if state.step_metadata.termination_reason[lane] == 0:
                    raise RuntimeError("Engine reset without a terminal result")
                reward = sign * float(state.rewards[lane])
                outcome = "win" if reward > 0 else "loss" if reward < 0 else "draw"
            else:
                if ply == short_ply:
                    material[lane] = sign * int(state.step_metadata.material_balance[lane])
                continue
            games.append(_Game(offset + lane, ref, ("black", "white")[color], ply, outcome, material[lane],
                               int(state.step_metadata.termination_reason[lane])))
            active[lane] = False
        if len(games) == n:
            return games
        if len(lanes) != n - len(games):
            lanes = [lane for lane in lanes if active[lane]]
    raise RuntimeError(f"No result after {cap} plies")


def _counts(games: list[_Game]) -> dict[str, int]:
    counts = Counter(g.outcome for g in games)
    return {"games": len(games), "wins": counts["win"], "losses": counts["loss"], "decisive": counts["win"] + counts["loss"],
            "draws": counts["draw"], "truncations": counts["truncation"]}


def _conversion(games: list[_Game]) -> dict[str, Any]:
    live = [g for g in games if g.material_at_short is not None]
    result: dict[str, Any] = _counts(live)
    for leader, sign, converted in (("candidate", 1, "wins"), ("reference", -1, "losses")):
        counts = _counts([g for g in live if g.material_at_short and sign * g.material_at_short > 0])
        result[f"{leader}_ahead"] = {**counts, "conversion_rate": counts[converted] / counts["games"] if counts["games"] else None}
    result["equal_material"] = _counts([g for g in live if g.material_at_short == 0])
    return result


def _scores(games: list[_Game], openings: int) -> NDArray[np.float64]:
    """One equally weighted observation per opening, never one per game."""
    scores = np.zeros(openings)
    for game in games:
        scores[game.opening] += _POINTS[game.outcome]
    scores /= len(games) // openings  # two colours × fixed panel size
    return scores


def _estimate(values: NDArray[np.float64], *, delta: bool = False) -> dict[str, Any]:
    mean = float(values.mean())
    se = float(values.std(ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else None
    # Don't report a zero-width normal interval for a sweep or all half-points.
    ci = [max(-1.0 if delta else 0.0, mean - 1.96 * se), min(1.0, mean + 1.96 * se)] if se else None
    return {"openings": len(values), "mean": mean, "se": se, "ci95": ci}


def run_benchmark(
    candidates: list[Path], references: list[Path], *, config: Path | None = None,
    openings: int = 100, opening_plies: int = 8, short_ply: int = 512, long_ply: int | None = 768, seed: int = 0,
    include_fixed_scale: bool = False, initial: Path | None = None,
) -> dict[str, Any]:
    """The first candidate remains the paired control even with a separate starting checkpoint."""
    if not candidates or not references:
        raise ValueError("Specify at least one candidate and one reference")
    if openings < 1 or seed < 0:
        raise ValueError("openings must be positive and seed nonnegative")
    if not 1 <= opening_plies < short_ply <= 65535 or (long_ply is not None and not short_ply < long_ply <= 65535):
        raise ValueError("Require 1 <= opening_plies < short_ply [< long_ply] <= 65535")
    if include_fixed_scale and long_ply is None:
        raise ValueError("Fixed-scale comparison requires a long horizon")

    models: dict[str, Any] = {}

    def load(path: Path) -> torch.nn.Module:
        model = _load_model(path, None, None, config, "cpu", "model")
        models[str(path)] = {"architecture": get_model_architecture(model), "params": asdict(getattr(model, "params"))}
        return model

    panel = [load(path) for path in references]
    prefixes = _openings(openings, opening_plies, short_ply, seed)
    conditions = [("short", short_ply, short_ply)]
    if long_ply is not None:
        conditions.append(("long", long_ply, long_ply))
        if include_fixed_scale:
            conditions.append(("long_fixed", long_ply, short_ply))
    baseline: dict[str, NDArray[np.float64]] = {}
    initial_scores: dict[str, NDArray[np.float64]] = {}
    initial_result = None
    results = []
    for path in ([initial, *candidates] if initial is not None else candidates):
        candidate = panel[references.index(path)] if path in references else load(path)
        report: dict[str, Any] = {"candidate": str(path)}
        scores: dict[str, NDArray[np.float64]] = {}
        for name, cap, scale in conditions:
            games = []
            for ref, reference in enumerate(panel):
                for offset in range(0, openings, _BATCH):
                    batch = prefixes[offset:offset + _BATCH]
                    for color in (0, 1):
                        games.extend(_play(candidate, reference, batch, offset=offset, ref=ref, color=color,
                                           cap=cap, short_ply=short_ply, seed=seed, move_count_scale=scale))
            scores[name] = _scores(games, openings)
            report[name] = {**_counts(games), "max_ply": cap, "move_count_scale": scale,
                            "score": _estimate(scores[name]), "records": [vars(g) for g in games]}
            if baseline:
                report[name]["score_minus_first"] = _estimate(scores[name] - baseline[name], delta=True)
            if initial_scores:
                report[name]["score_minus_initial"] = _estimate(scores[name] - initial_scores[name], delta=True)
            if cap == long_ply:
                report[name]["live_at_short"] = _conversion(games)
        if include_fixed_scale:
            report["long_fixed_minus_short_score"] = _estimate(scores["long_fixed"] - scores["short"], delta=True)
        if long_ply is not None:
            report["long_minus_short_score"] = _estimate(scores["long"] - scores["short"], delta=True)
        if initial is not None and initial_result is None:
            initial_result, initial_scores = report, scores
            continue
        if not baseline:
            baseline = scores
        results.append(report)

    return {
        "seed": seed, "openings": openings, "opening_plies": opening_plies, "short_ply": short_ply, "long_ply": long_ply,
        "config": str(config) if config else None, "models": models, "references": [str(p) for p in references],
        "torch": torch.__version__, "numpy": np.__version__, "cpu_threads": torch.get_num_threads(), "batch_size": _BATCH,
        "protocol": "Uniform legal prefixes. Policy seeds matched by opening, reference index and candidate colour. "
                    "Both players use the same clamped ply/scale input in each condition. long_fixed uses the short scale. "
                    "live_at_short follows the respective long run. Material is candidate-relative.",
        "statistics": "Draws and truncations each score 0.5. Average colours and references per opening before paired differences. "
                      "Exploratory normal 95% intervals across openings, not training runs; null if no variation or one opening.",
        "prefixes": prefixes, "results": results, **({"initial": initial_result} if initial_result is not None else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", dest="candidates", action="append", type=Path, required=True, help="Repeat; first is baseline")
    parser.add_argument("--initial", type=Path, help="Also measure paired gains from this starting checkpoint")
    parser.add_argument("--reference", dest="references", action="append", type=Path, required=True, help="Repeat for a panel")
    parser.add_argument("--config", "--config-model", type=Path,
                        help="Shared training TOML for legacy weights; otherwise use checkpoint metadata")
    parser.add_argument("--openings", type=int, default=100)
    parser.add_argument("--opening-plies", type=int, default=8)
    parser.add_argument("--short-ply", type=int, default=512)
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument("--long-ply", type=int, default=768)
    horizon.add_argument("--short-only", dest="long_ply", action="store_const", const=None, help="Play only the short condition")
    parser.add_argument("--include-fixed-scale", action="store_true", help="Also play long games with the short move-count scale")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    args = vars(parser.parse_args())
    threads = args.pop("threads")
    if threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(threads)
    try:
        result = run_benchmark(**args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
