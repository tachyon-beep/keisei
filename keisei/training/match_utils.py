"""Shared match-execution utilities for tournament and gauntlet."""

from __future__ import annotations

import logging
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from keisei.training.policy import masked_categorical

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from keisei.training.dynamic_trainer import MatchRollout
    from keisei.training.game_feature_tracker import GameFeatureTracker


@dataclass
class MatchOutcome:
    """Result of a single match between two entries.

    ``rollout`` is populated only when ``collect_rollout=True`` was passed to
    ``play_match`` / ``_play_match`` and at least one valid game was played.
    """

    a_wins: int
    b_wins: int
    draws: int
    rollout: MatchRollout | None = field(default=None)


@dataclass(kw_only=True)
class MatchPartition:
    """One pairing's lanes and accumulated data across successive game waves."""

    env_start: int
    env_end: int
    model_a: torch.nn.Module | None = None
    model_b: torch.nn.Module | None = None
    games_target: int = 0
    collect_rollout: bool = False
    feature_tracker: GameFeatureTracker | None = None
    a_wins: int = 0
    b_wins: int = 0
    draws: int = 0
    ply_count: int = 0
    _obs: list[torch.Tensor] = field(default_factory=list)
    _actions: list[torch.Tensor] = field(default_factory=list)
    _rewards: list[torch.Tensor] = field(default_factory=list)
    _dones: list[torch.Tensor] = field(default_factory=list)
    _terminated: list[torch.Tensor] = field(default_factory=list)
    _log_probs: list[torch.Tensor] = field(default_factory=list)
    _masks: list[torch.Tensor] = field(default_factory=list)
    _perspective: list[torch.Tensor] = field(default_factory=list)

    @property
    def games_completed(self) -> int:
        return self.a_wins + self.b_wins + self.draws

    @property
    def lanes(self) -> slice:
        return slice(self.env_start, self.env_end)

    def rollout(self) -> MatchRollout | None:
        if not self._obs:
            return None
        from keisei.training.dynamic_trainer import MatchRollout

        return MatchRollout(
            observations=torch.stack(self._obs),
            actions=torch.stack(self._actions),
            rewards=torch.stack(self._rewards),
            dones=torch.stack(self._dones),
            legal_masks=torch.stack(self._masks),
            perspective=torch.stack(self._perspective),
            terminated=torch.stack(self._terminated),
            log_probs=torch.stack(self._log_probs),
            checkpoint_versions=(
                getattr(self.model_a, "_keisei_checkpoint_version", None),
                getattr(self.model_b, "_keisei_checkpoint_version", None),
            ),
        )


@torch.no_grad()
def play_partitions(
    vecenv: Any,
    partitions: Sequence[MatchPartition],
    *,
    num_envs: int,
    device: str | torch.device,
    max_ply: int,
    stop_event: threading.Event | None,
) -> None:
    """Play equal-sized partitions in waves of one fresh game per assigned lane.

    The native environment resets all lanes together. Never start another
    game in a fast lane while a slower lane is still deciding this wave.
    Only partitions that finish their entire allocation can be published.
    """
    width = partitions[0].env_end - partitions[0].env_start
    target = partitions[0].games_target
    for first_game in range(0, target, width):
        if stop_event is not None and stop_event.is_set():
            return
        # Exclude any partition that failed to finish an earlier wave.
        wave = [p for p in partitions if p.games_completed == first_game]
        if not wave:
            return

        count = min(width, target - first_game)
        # 0 = entry A plays Black, 1 = B plays Black, -1 = idle. Pair
        # colours by game ordinal, not lane: a pair can straddle two waves.
        black = np.full(num_envs, -1, dtype=np.int8)
        for p in wave:
            start, end = p.env_start, p.env_start + count
            black[start:end:2] = first_game % 2
            black[start + 1:end:2] = 1 - first_game % 2
            if first_game + count == target and target % 2:
                black[end - 1] = random.randrange(2)

        state = vecenv.reset()
        players = np.zeros(num_envs, dtype=np.int8)  # Black moves first.
        for _ in range(max_ply):
            if stop_event is not None and stop_event.is_set():
                return
            obs = torch.from_numpy(np.asarray(state.observations))
            masks_np = np.asarray(state.legal_masks)
            masks = torch.from_numpy(masks_np)
            # The same cached model can play either colour in several slots.
            batches: dict[int, tuple[torch.nn.Module, list[int]]] = {}
            playing: list[MatchPartition] = []
            perspective = np.full(num_envs, -1, dtype=np.int8)
            for p in wave:
                lanes = p.lanes
                active = black[lanes] >= 0
                if not active.any():
                    continue
                if (active & ~masks_np[lanes].any(axis=-1)).any():
                    logger.warning("Zero legal actions in lanes %s; discarding incomplete match", lanes)
                    black[lanes] = -1
                    continue

                playing.append(p)
                p.ply_count += int(active.sum())
                for i in range(p.env_start, p.env_end):
                    if black[i] < 0:
                        continue
                    # VecEnv reports colours; rollout perspective and checkpoint
                    # versions always use the original entry ordering instead.
                    perspective[i] = players[i] ^ black[i]
                    model = p.model_a if perspective[i] == 0 else p.model_b
                    assert model is not None
                    key = id(model)
                    if key not in batches:
                        batches[key] = (model, [])
                    batches[key][1].append(i)

                if p.collect_rollout:
                    # VecEnv can reuse observation/mask storage on step().
                    p._obs.append(obs[lanes].clone())
                    p._masks.append(masks[lanes].clone())
                    p._perspective.append(torch.from_numpy(perspective[lanes]))

            if not playing:
                break

            actions = torch.zeros(num_envs, dtype=torch.long, device=device)
            log_probs = (
                torch.zeros(num_envs, device=device) if any(p.collect_rollout for p in playing) else None
            )
            for model, indices in batches.values():
                out = model(obs[indices].to(device))
                logits = out.policy_logits.reshape(len(indices), -1)
                dist = masked_categorical(logits, masks[indices].to(device))
                sampled = dist.sample()
                actions[indices] = sampled
                if log_probs is not None:
                    log_probs[indices] = dist.log_prob(sampled)

            actions_cpu = actions.cpu()
            if log_probs is not None:
                log_probs = log_probs.cpu()
            active_mask = black >= 0
            if active_mask.all():
                state = vecenv.step(actions_cpu.numpy())
            else:
                state = vecenv.step(actions_cpu.numpy(), active_mask=active_mask.tolist())

            terminated = np.asarray(state.terminated) & active_mask
            truncated = np.asarray(state.truncated) & active_mask
            done = terminated | truncated
            rewards = np.where(active_mask, np.asarray(state.rewards), 0).astype(np.float32, copy=False)
            meta = getattr(state, "step_metadata", None)
            for p in playing:
                lanes = p.lanes
                if p.collect_rollout:
                    assert log_probs is not None
                    p._actions.append(actions_cpu[lanes])
                    p._log_probs.append(log_probs[lanes])
                    p._rewards.append(torch.from_numpy(rewards[lanes]))
                    p._dones.append(torch.from_numpy(done[lanes]))
                    p._terminated.append(torch.from_numpy(terminated[lanes]))

                if p.feature_tracker is not None and meta is not None:
                    p.feature_tracker.record_step(
                        actions=actions_cpu[lanes].numpy(),
                        captured_piece=np.asarray(meta.captured_piece)[lanes],
                        termination_reason=np.asarray(meta.termination_reason)[lanes],
                        ply_count=np.asarray(meta.ply_count)[lanes],
                        pre_step_players=players[lanes],
                        terminated=terminated[lanes],
                        truncated=truncated[lanes],
                        rewards=rewards[lanes],
                        black_owners=black[lanes],
                    )

                # Reward sign is relative to the last mover, not to Black.
                for local in np.flatnonzero(done[lanes]):
                    i = p.env_start + int(local)
                    if rewards[i] == 0:
                        p.draws += 1
                    elif (rewards[i] > 0) == (perspective[i] == 0):
                        p.a_wins += 1
                    else:
                        p.b_wins += 1

            black[done] = -1
            if not (black >= 0).any():
                break
            players = np.array(state.current_players, dtype=np.int8)
        else:
            logger.warning("Match hit ply ceiling (%d); discarding incomplete pairings", max_ply)


def play_match(
    vecenv: Any,
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    *,
    device: torch.device,
    num_envs: int,
    max_ply: int,
    games_target: int,
    stop_event: threading.Event | None = None,
    collect_rollout: bool = False,
    feature_tracker: GameFeatureTracker | None = None,
) -> MatchOutcome:
    """Play exactly the scheduled games, swapping colours within each pair.

    An interrupted or invalid match supplies neither an Elo sample nor training
    data. In particular, never select only the fastest games in a wave.
    """
    model_a.eval()
    model_b.eval()
    match = MatchPartition(
        env_start=0, env_end=num_envs, model_a=model_a, model_b=model_b,
        games_target=games_target, collect_rollout=collect_rollout, feature_tracker=feature_tracker,
    )
    initial_rows = len(feature_tracker.completed_rows) if feature_tracker is not None else 0
    try:
        play_partitions(
            vecenv, [match], num_envs=num_envs, device=device, max_ply=max_ply, stop_event=stop_event,
        )
    finally:
        if feature_tracker is not None and match.games_completed != games_target:
            del feature_tracker.completed_rows[initial_rows:]
            for acc in feature_tracker.accumulators:
                acc.reset()
    if match.games_completed != games_target:
        return MatchOutcome(0, 0, 0)
    return MatchOutcome(match.a_wins, match.b_wins, match.draws, match.rollout())


def play_batch(
    vecenv: Any,
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    *,
    device: torch.device,
    num_envs: int,
    max_ply: int,
    stop_event: threading.Event | None = None,
    collect_rollout: bool = False,
    feature_tracker: GameFeatureTracker | None = None,
    active_envs: int | None = None,
) -> tuple[int, int, int] | tuple[int, int, int, MatchRollout | None]:
    """Play one wave, with at most one game per active lane."""
    outcome = play_match(
        vecenv, model_a, model_b, device=device, num_envs=num_envs, max_ply=max_ply,
        games_target=num_envs if active_envs is None else max(0, min(active_envs, num_envs)),
        stop_event=stop_event, collect_rollout=collect_rollout, feature_tracker=feature_tracker,
    )
    if collect_rollout:
        return outcome.a_wins, outcome.b_wins, outcome.draws, outcome.rollout
    return outcome.a_wins, outcome.b_wins, outcome.draws


def release_models(*models: torch.nn.Module, device_type: str = "cpu") -> None:
    """Move models to CPU and reclaim cached CUDA allocator blocks.

    Moves each model's weights off GPU before flushing the allocator cache.
    Without the explicit ``.cpu()`` calls the tensors remain on the CUDA
    device until Python GC runs, keeping VRAM pinned.  ``empty_cache()`` is
    also targeted at the specific CUDA device the models lived on (not always
    cuda:0).

    Note: callers still hold references to the model objects — this function
    cannot fully free them, but moving to CPU frees the VRAM immediately.
    """
    if not models:
        return

    # Determine the CUDA device index from the first model that has parameters
    # on CUDA, so we flush the correct allocator.
    cuda_device_idx: int | None = None
    for model in models:
        try:
            param = next(iter(model.parameters()))
            if param.is_cuda:
                cuda_device_idx = param.get_device()
                break
        except StopIteration:
            pass

    # Move all models to CPU to free VRAM immediately.
    for model in models:
        try:
            model.cpu()
        except Exception:
            pass

    if device_type == "cuda" or cuda_device_idx is not None:
        if cuda_device_idx is not None:
            with torch.cuda.device(cuda_device_idx):
                torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()
