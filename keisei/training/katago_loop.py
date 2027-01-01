"""KataGo training loop orchestrator."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from keisei.config import AppConfig, load_config

if TYPE_CHECKING:
    from keisei.training.models.katago_base import KataGoBaseModel
    from keisei.training.value_adapter import ValueHeadAdapter
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from keisei.db import (
    init_db,
    read_training_state,
    update_training_progress,
    write_epoch_summary,
    write_training_state,
)
from keisei.db._connection import WriterBusy
from keisei.db.tournament import start_tournament_run
from keisei.db.writer import inbox_path, writer_session
from keisei.training.algorithm_registry import validate_algorithm_params
from keisei.training.checkpoint import load_checkpoint, save_checkpoint
from keisei.training.concurrent_matches import ConcurrentMatchPool
from keisei.training.distributed import (
    DistributedContext,
    cleanup_distributed,
    get_distributed_context,
    seed_all_ranks,
    setup_distributed,
)

# scalar_value is used in split_merge_step to keep value computation
# centralized — the single source of truth is KataGoPPOAlgorithm.scalar_value.
from keisei.training.historical_gauntlet import HistoricalGauntlet
from keisei.training.katago_ppo import (
    KataGoPPOAlgorithm,
    KataGoPPOParams,
    KataGoRolloutBuffer,
)
from keisei.training.match_scheduler import MatchScheduler, build_match_class_weights
from keisei.training.model_registry import build_model
from keisei.training.opponent_store import OpponentEntry, OpponentStore, Role
from keisei.training.outcomes import GameOutcomeTracker
from keisei.training.policy import masked_categorical
from keisei.training.priority_scorer import PriorityScorer
from keisei.training.telemetry import TelemetryWriter
from keisei.training.tiered_pool import TieredPool
from keisei.training.tournament import LeagueTournament
from keisei.training.tournament_dispatcher import TournamentDispatcher

logger = logging.getLogger(__name__)


@dataclass
class SplitMergeResult:
    """Result of a split-merge step."""

    actions: torch.Tensor  # (num_envs,) merged actions for all envs
    learner_mask: torch.Tensor  # (num_envs,) bool
    opponent_mask: torch.Tensor  # (num_envs,) bool
    learner_log_probs: torch.Tensor  # (n_learner,)
    learner_values: torch.Tensor  # (n_learner,) scalar values for GAE
    learner_indices: torch.Tensor  # (n_learner,) indices into full env array


def _compute_value_cats(
    rewards: torch.Tensor,
    terminal_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Assign value-head categories from terminal rewards.

    Returns a tensor of {-1=ignore, 0=win, 1=draw, 2=loss}.
    Only genuinely terminal positions (not truncated) receive labels.
    Engine produces exact integer-valued rewards (0.0 for draws, ±1.0
    for wins/losses), so float equality with == 0 is safe here.
    """
    cats = torch.full((rewards.numel(),), -1, dtype=torch.long, device=device)
    cats[terminal_mask & (rewards > 0)] = 0
    cats[terminal_mask & (rewards == 0)] = 1
    cats[terminal_mask & (rewards < 0)] = 2
    return cats


def _negate_where(
    values: torch.Tensor,
    condition: np.ndarray,
) -> torch.Tensor:
    """Clone a tensor and negate elements where condition is True.

    Shared implementation for perspective correction functions.
    """
    result = values.clone()
    if result.numel() == 0:
        return result
    mask = torch.tensor(condition, device=values.device, dtype=torch.bool)
    result[mask] = -result[mask]
    return result


def to_learner_perspective(
    rewards: torch.Tensor,
    pre_players: np.ndarray,
    learner_side: int | np.ndarray,
) -> torch.Tensor:
    """Convert rewards from last-mover perspective to learner perspective.

    In split-merge mode, rewards from vecenv.step() are relative to
    whoever just moved (last_mover = pre_players). When the opponent
    moved, the reward sign must be flipped for the learner.
    """
    return _negate_where(rewards, pre_players != learner_side)


def sign_correct_bootstrap(
    next_values: torch.Tensor,
    current_players: np.ndarray,
    learner_side: int | np.ndarray,
) -> torch.Tensor:
    """Correct bootstrap values for learner-centric GAE.

    The value network outputs from current-player perspective. When the
    opponent is to-move, the bootstrap value represents the opponent's
    advantage and must be negated for learner-centric GAE targets.
    """
    return _negate_where(next_values, current_players != learner_side)


class PendingTransitions:
    """Per-env state for learner transitions awaiting outcome resolution.

    In split-merge mode, a learner transition is "opened" when the learner
    moves, but its reward and done flag depend on what happens next (which
    may be an opponent move). This class holds the transition data until
    the outcome resolves.

    Memory footprint: For num_envs=512, obs_shape=(50,9,9), action_space=11259,
    the total allocation is ~90 MB on the device. This is a persistent per-epoch
    cost alongside the rollout buffer. Kept on GPU to avoid device mismatches
    in the finalize-mask logic (dones, valid, learner_next are all on GPU).
    """

    def __init__(
        self,
        num_envs: int,
        obs_shape: tuple[int, ...],
        action_space: int,
        device: torch.device,
    ) -> None:
        self.num_envs = num_envs
        self.obs = torch.zeros(num_envs, *obs_shape, device=device)
        self.actions = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(num_envs, device=device)
        self.values = torch.zeros(num_envs, device=device)
        self.legal_masks = torch.zeros(num_envs, action_space, dtype=torch.bool, device=device)
        self.rewards = torch.zeros(num_envs, device=device)
        self.score_targets = torch.zeros(num_envs, device=device)
        self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def create(
        self,
        env_mask: torch.Tensor,
        obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        values: torch.Tensor,
        legal_masks: torch.Tensor,
        rewards: torch.Tensor,
        score_targets: torch.Tensor,
    ) -> None:
        """Open pending transitions for envs where the learner just moved.

        Raises RuntimeError if any env in env_mask already has a valid
        pending transition (indicates a protocol bug — finalize must be
        called before create for the same env).
        """
        if (env_mask & self.valid).any():
            raise RuntimeError(
                "create() called on env(s) with already-valid pending transition. "
                "finalize() must be called first."
            )
        self.obs[env_mask] = obs[env_mask]
        self.actions[env_mask] = actions[env_mask]
        self.log_probs[env_mask] = log_probs[env_mask]
        self.values[env_mask] = values[env_mask]
        self.legal_masks[env_mask] = legal_masks[env_mask]
        self.rewards[env_mask] = rewards[env_mask]
        self.score_targets[env_mask] = score_targets[env_mask]
        self.valid[env_mask] = True

    def accumulate_reward(self, learner_rewards: torch.Tensor) -> None:
        """Add perspective-corrected rewards to all valid pending transitions.

        Correctness assumption: non-mover envs have reward=0.0 from the engine,
        so accumulating learner_rewards across all valid envs is safe. If the
        engine ever emits shaping rewards for non-movers, this method would
        need to accept a per-env mask of which envs actually stepped.
        """
        self.rewards[self.valid] += learner_rewards[self.valid]

    def finalize(
        self,
        finalize_mask: torch.Tensor,
        dones: torch.Tensor,
        terminated: torch.Tensor,
    ) -> dict[str, torch.Tensor] | None:
        """Close pending transitions and return data for buffer insertion.

        Returns None if no transitions need finalizing. Otherwise returns
        a dict with keys: obs, actions, log_probs, values, rewards, dones,
        terminated, legal_masks, score_targets, env_ids. All tensors are
        indexed by the finalized subset (not full num_envs).

        The finalize_mask may include envs where valid=False — these are
        safely skipped via the internal `to_finalize = finalize_mask & self.valid`
        guard.
        """
        to_finalize = finalize_mask & self.valid
        if not to_finalize.any():
            return None

        indices = to_finalize.nonzero(as_tuple=True)[0]
        result = {
            "obs": self.obs[indices],
            "actions": self.actions[indices],
            "log_probs": self.log_probs[indices],
            "values": self.values[indices],
            "rewards": self.rewards[indices],
            "dones": dones[indices].float(),
            "terminated": terminated[indices].float(),
            "legal_masks": self.legal_masks[indices],
            "score_targets": self.score_targets[indices],
            "env_ids": indices,
        }

        # Clear finalized state
        self.valid[to_finalize] = False
        self.rewards[to_finalize] = 0.0

        return result


def _resolve_opponent_devices(
    opponents: dict[int, torch.nn.Module],
    learner_device: torch.device,
) -> dict[int, torch.device | None]:
    """Pre-compute opponent device map once per epoch.

    Returns a dict mapping opponent ID to its device, or None if same as
    learner (no cross-device transfer needed).  Avoids the per-step cost of
    next(model.parameters()).device inside the hot rollout loop.
    """
    # torch.device("cuda") (index=None) and torch.device("cuda:0") (index=0)
    # resolve to the same physical device but compare as unequal. Model
    # parameter devices always carry an explicit index, so same-device
    # opponents would be mis-classified as cross-device unless we normalize
    # the learner side here.
    if learner_device.type == "cuda" and learner_device.index is None:
        learner_device = torch.device(f"cuda:{torch.cuda.current_device()}")

    result: dict[int, torch.device | None] = {}
    for opp_id, model in opponents.items():
        try:
            opp_device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            opp_device = learner_device
        if isinstance(opp_device, torch.device) and opp_device != learner_device:
            result[opp_id] = opp_device
        else:
            result[opp_id] = None
    return result


def split_merge_step(
    obs: torch.Tensor,
    legal_masks: torch.Tensor,
    current_players: np.ndarray,
    learner_model: torch.nn.Module,
    opponent_model: torch.nn.Module | None = None,
    opponent_models: dict[int, torch.nn.Module] | None = None,
    env_opponent_ids: np.ndarray | None = None,
    learner_side: int | np.ndarray = 0,
    value_adapter: ValueHeadAdapter | None = None,
    opponent_devices: dict[int, torch.device | None] | None = None,
    active_mask: torch.Tensor | None = None,
) -> SplitMergeResult:
    """Execute one step with split learner/opponent forward passes.

    Supports both single-opponent (legacy) and multi-opponent (cohort) modes:
    - Legacy: pass opponent_model=<model>
    - Cohort: pass opponent_models={id: model, ...} and env_opponent_ids=<array>

    Args:
        opponent_devices: Pre-computed device map from _resolve_opponent_devices().
            When provided, skips the per-model next(model.parameters()).device
            probe on every step.  None values mean same device as learner.
        active_mask: Optional full-size mask of lanes to advance. Paused lanes
            are excluded from both learner and opponent inference.

    Returns only learner-side data (log_probs, values, indices). The caller
    stores ONLY learner transitions in the rollout buffer.
    """
    # Normalize to multi-opponent path
    if opponent_models is None and opponent_model is not None:
        active_opponents: dict[int, torch.nn.Module] = {0: opponent_model}
        active_env_ids: np.ndarray | None = None
    elif opponent_models is not None:
        active_opponents = opponent_models
        active_env_ids = env_opponent_ids
    else:
        raise ValueError("Must provide either opponent_model or opponent_models")

    num_envs = obs.shape[0]
    device = obs.device

    # Use from_numpy to avoid the extra allocation that torch.tensor() incurs.
    cmp_result = np.ascontiguousarray(current_players == learner_side)
    learner_mask = torch.from_numpy(cmp_result).to(device=device, dtype=torch.bool)
    opponent_mask = ~learner_mask
    if active_mask is not None:
        if active_mask.shape != (num_envs,):
            raise ValueError("active_mask must have one entry per environment")
        active_mask = active_mask.to(device=device, dtype=torch.bool)
        learner_mask &= active_mask
        opponent_mask &= active_mask
    learner_indices = learner_mask.nonzero(as_tuple=True)[0]

    actions = torch.zeros(num_envs, dtype=torch.long, device=device)
    learner_log_probs = torch.zeros(0, device=device)
    learner_values = torch.zeros(0, device=device)

    # Learner forward pass (eval mode, no_grad for rollout collection).
    # PPO gradient forwards also use eval mode so likelihood ratios compare
    # the same normalization. Autograd remains enabled during optimization.
    if learner_indices.numel() > 0:
        l_obs = obs[learner_indices]
        l_masks = legal_masks[learner_indices]

        learner_model.eval()
        with torch.no_grad():
            l_output = learner_model(l_obs)

        l_flat = l_output.policy_logits.reshape(l_obs.shape[0], -1)
        l_legal_counts = l_masks.sum(dim=-1)
        if (l_legal_counts == 0).any():
            zero_envs = learner_indices[(l_legal_counts == 0).cpu()].tolist()
            raise RuntimeError(
                f"Learner envs {zero_envs} have zero legal actions — "
                f"all-False legal mask would produce NaN"
            )
        l_dist = masked_categorical(l_flat, l_masks)
        l_actions = l_dist.sample()
        learner_log_probs = l_dist.log_prob(l_actions)

        if value_adapter is not None:
            learner_values = value_adapter.scalar_value_blended(
                l_output.value_logits, l_output.score_lead,
            )
        else:
            learner_values = KataGoPPOAlgorithm.scalar_value(l_output.value_logits)

        actions[learner_indices] = l_actions

    # Opponent forward passes (always no_grad, eval mode).
    # Models are set to eval() once at load time and never toggled during
    # rollout, so we skip redundant model.eval() calls here.
    # When the opponent lives on a different GPU (e.g. cuda:1), move
    # observations there for inference, then move actions back.
    opponent_mask_np = opponent_mask.cpu().numpy()
    for opp_id, model in active_opponents.items():
        if active_env_ids is not None:
            opp_env_mask = (active_env_ids == opp_id) & opponent_mask_np
        else:
            opp_env_mask = opponent_mask_np

        if not opp_env_mask.any():
            continue

        indices = np.flatnonzero(opp_env_mask)
        idx_tensor = torch.from_numpy(indices.astype(np.int64)).to(device)

        o_obs = obs[idx_tensor]
        o_masks = legal_masks[idx_tensor]

        # Use pre-computed device map when available (avoids per-step
        # next(model.parameters()).device probe for each opponent).
        if opponent_devices is not None:
            opp_dev = opponent_devices.get(opp_id)
            cross_device = opp_dev is not None
        else:
            try:
                opp_dev = next(model.parameters()).device
            except (StopIteration, AttributeError):
                opp_dev = device
            cross_device = isinstance(opp_dev, torch.device) and opp_dev != device
        if cross_device:
            o_obs = o_obs.to(opp_dev)
            o_masks = o_masks.to(opp_dev)

        with torch.no_grad():
            o_output = model(o_obs)

        o_flat = o_output.policy_logits.reshape(o_obs.shape[0], -1)
        o_legal_counts = o_masks.sum(dim=-1)
        if (o_legal_counts == 0).any():
            zero_envs = indices[(o_legal_counts == 0).cpu().numpy()].tolist()
            raise RuntimeError(
                f"Opponent envs {zero_envs} have zero legal actions — "
                f"all-False legal mask would produce NaN"
            )
        o_dist = masked_categorical(o_flat, o_masks)
        o_actions = o_dist.sample()

        if cross_device:
            o_actions = o_actions.to(device)
        actions[idx_tensor] = o_actions

    return SplitMergeResult(
        actions=actions,
        learner_mask=learner_mask,
        opponent_mask=opponent_mask,
        learner_log_probs=learner_log_probs,
        learner_values=learner_values,
        learner_indices=learner_indices,
    )


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    schedule_type: str = "plateau",
    factor: float = 0.5,
    patience: int = 50,
    min_lr: float = 1e-5,
) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Create an LR scheduler from config parameters.

    Returns the PyTorch scheduler directly — the training loop is responsible
    for extracting the monitored metric and calling scheduler.step(value).
    """
    if schedule_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr,
        )
    else:
        raise ValueError(f"Unknown schedule type '{schedule_type}'")


class _LearnerMatchups:
    """Attribute completed games to tiers, not to the last model in a rollout."""

    def __init__(self, num_envs: int, scheduler: MatchScheduler) -> None:
        self.scheduler = scheduler
        self.roles: list[Role | None] = [None] * num_envs
        self.counts: dict[Role, list[int]] = {}

    def assign(self, lane: int, entry: OpponentEntry, learner_id: int | None) -> None:
        # A bounded resident cohort can change while a game is in progress.
        # Never credit a mixed-tier game or bootstrap self-play to a single tier.
        previous = self.roles[lane]
        if entry.id == learner_id or (previous is not None and previous != entry.role):
            self.roles[lane] = Role.UNASSIGNED
        else:
            self.roles[lane] = entry.role

    def finish(self, lane: int, terminal: bool, reward: float) -> None:
        role = self.roles[lane]
        assert role is not None
        self.roles[lane] = None
        if role not in self.counts:
            self.counts[role] = [0, 0, 0, 0]
        if not terminal:
            self.counts[role][3] += 1
            return
        self.counts[role][0 if reward > 0 else 1 if reward < 0 else 2] += 1
        if role != Role.UNASSIGNED:
            self.scheduler.record_learner_result(role, won=reward > 0)

    def log_epoch(self, epoch: int) -> None:
        for role, counts in self.counts.items():
            logger.info(
                "Epoch %d learner vs %s: W/L/D/cap=%d/%d/%d/%d rolling_win_rate=%s",
                epoch, role.value if role != Role.UNASSIGNED else "mixed/self", *counts,
                self.scheduler.tier_win_rate(role),
            )
        self.counts.clear()


class KataGoTrainingLoop:
    def __init__(
        self, config: AppConfig, vecenv: Any = None,
        resume_mode: str = "rl",
        dist_ctx: DistributedContext | None = None,
    ) -> None:
        if resume_mode not in ("rl", "sl"):
            raise ValueError(f"resume_mode must be 'rl' or 'sl', got '{resume_mode}'")
        self._resume_mode = resume_mode
        self.config = config
        self.db_path = config.display.db_path

        self.dist_ctx = dist_ctx or get_distributed_context()

        if self.dist_ctx.is_main:
            init_db(self.db_path)
        self.device = self.dist_ctx.device

        if config.league is not None and self.dist_ctx.is_distributed:
            raise ValueError(
                "League mode is not yet supported with DDP. "
                "League mode uses split-merge rollout collection where buffer sizes "
                "can differ across ranks, causing NCCL allreduce deadlocks. "
                "Run without torchrun or remove [league] config."
            )

        # Validate architecture-algorithm compatibility BEFORE building the model.
        # build_model() allocates the full weight matrix (potentially ~1.5 GB VRAM
        # for a 40-block model). Catching the mismatch here avoids wasting VRAM
        # on a misconfigured run.
        _KATAGO_ARCHITECTURES = {"se_resnet"}
        if config.training.algorithm == "katago_ppo" and config.model.architecture not in _KATAGO_ARCHITECTURES:
            raise ValueError(
                f"algorithm='katago_ppo' requires a KataGoBaseModel architecture "
                f"(one of {_KATAGO_ARCHITECTURES}), got '{config.model.architecture}'"
            )

        if (self.dist_ctx.is_distributed
                and config.model.architecture in _KATAGO_ARCHITECTURES
                and not config.distributed.find_unused_parameters):
            raise ValueError(
                "Multi-head DDP requires find_unused_parameters=True: WDL labels can be "
                "absent from a minibatch and disabled heads must remain disconnected."
            )

        self.model: torch.nn.Module = build_model(config.model.architecture, config.model.params)
        self.model = self.model.to(self.device)

        if self.dist_ctx.is_distributed:
            if config.distributed.sync_batchnorm:
                self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
                logger.info("Converted BatchNorm layers to SyncBatchNorm")
            self.model = DDP(
                self.model,
                device_ids=[self.dist_ctx.local_rank] if self.device.type == "cuda" else None,
                output_device=self.dist_ctx.local_rank if self.device.type == "cuda" else None,
                find_unused_parameters=config.distributed.find_unused_parameters,
                gradient_as_bucket_view=config.distributed.gradient_as_bucket_view,
            )
            logger.info(
                "DDP wrapping complete: rank=%d, world_size=%d",
                self.dist_ctx.rank, self.dist_ctx.world_size,
            )
        else:
            gpu_count = torch.cuda.device_count()
            if gpu_count > 1:
                logger.info(
                    "Found %d GPUs; DataParallel skipped for KataGo (use DDP instead)",
                    gpu_count,
                )

        param_count = sum(p.numel() for p in self._base_model.parameters())
        logger.info(
            "Model: %s (%s), params: %d, device: %s, world_size: %d",
            config.model.display_name,
            config.model.architecture,
            param_count,
            self.device,
            self.dist_ctx.world_size,
        )

        # Extract nested config sections BEFORE validate_algorithm_params,
        # which constructs KataGoPPOParams(**params) and rejects unknown keys.
        algo_params: dict[str, Any] = dict(config.training.algorithm_params)
        lr_config: dict[str, Any] = algo_params.pop("lr_schedule", {})
        rl_warmup_config: dict[str, Any] = algo_params.pop("rl_warmup", {})
        # Inject use_amp from TrainingConfig so it reaches KataGoPPOParams
        algo_params.setdefault("use_amp", config.training.use_amp)

        ppo_params = validate_algorithm_params(
            config.training.algorithm, algo_params
        )
        if not isinstance(ppo_params, KataGoPPOParams):
            raise TypeError(
                f"Expected KataGoPPOParams, got {type(ppo_params).__name__}"
            )

        rl_warmup_epochs = rl_warmup_config.get("epochs", 0)
        rl_warmup_entropy = rl_warmup_config.get("entropy_bonus", 0.05)

        self.ppo = KataGoPPOAlgorithm(
            ppo_params, cast("KataGoBaseModel", self._base_model), forward_model=self.model,
            warmup_epochs=rl_warmup_epochs, warmup_entropy=rl_warmup_entropy,
        )

        from keisei.training.value_adapter import MultiHeadValueAdapter

        self.value_adapter = MultiHeadValueAdapter(
            lambda_value=ppo_params.lambda_value,
            lambda_score=ppo_params.lambda_score,
            score_blend_alpha=ppo_params.score_blend_alpha,
        )

        # An absolute step is indexed by completed epochs, even when enabled
        # for the first time on a resumed optimizer. No scheduler state to age.
        self.lr_step: tuple[int, float] | None = None
        self.lr_scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        if lr_config.get("type") == "step":
            after, rate = lr_config.get("after_epochs"), lr_config.get("learning_rate")
            if set(lr_config) != {"type", "after_epochs", "learning_rate"}:
                raise ValueError("step lr_schedule requires only type, after_epochs and learning_rate")
            if type(after) is not int or after < 0:
                raise ValueError("lr_schedule.after_epochs must be a nonnegative integer")
            if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0:
                raise ValueError("lr_schedule.learning_rate must be finite and positive")
            self.lr_step = (after, float(rate))
        elif lr_config:
            self.lr_scheduler = (
                create_lr_scheduler(
                    self.ppo.optimizer,
                    schedule_type=lr_config.get("type", "plateau"),
                    factor=lr_config.get("factor", 0.5),
                    patience=lr_config.get("patience", 50),
                    min_lr=lr_config.get("min_lr", 1e-5),
                )
            )

        if vecenv is not None:
            self.vecenv = vecenv
        else:
            from shogi_gym import VecEnv

            self.vecenv = VecEnv(
                num_envs=config.training.num_games,
                max_ply=config.training.max_ply,
                move_count_scale=config.training.move_count_scale,
                observation_mode="katago",
                action_mode="spatial",
            )

        # Fail fast on config mismatch — these must survive python -O
        expected_obs = config.model.params.get("obs_channels", 50)
        if self.vecenv.observation_channels != expected_obs:
            raise ValueError(
                f"VecEnv produces {self.vecenv.observation_channels} observation "
                f"channels but model expects {expected_obs}"
            )
        if self.vecenv.action_space_size != 11259:
            raise ValueError(
                f"Expected spatial action space 11259, "
                f"got {self.vecenv.action_space_size}"
            )

        self.num_envs = config.training.num_games
        obs_channels = self.vecenv.observation_channels
        action_space = self.vecenv.action_space_size
        self.buffer = KataGoRolloutBuffer(
            num_envs=self.num_envs,
            obs_shape=(obs_channels, 9, 9),
            action_space=action_space,
        )

        self.score_norm = ppo_params.score_normalization
        self.moves_per_minute = config.display.moves_per_minute
        self._last_snapshot_time = 0.0
        self.latest_values: list[float] = [0.0] * self.num_envs
        self.epoch = 0
        self.global_step = 0
        self._phase = "init"
        self._last_heartbeat = time.monotonic()
        self._telemetry: TelemetryWriter | None = None

        # League setup (optional — only if [league] config is present)
        self.store: OpponentStore | None = None
        self.tiered_pool: TieredPool | None = None
        self.scheduler: MatchScheduler | None = None
        self._current_opponent: torch.nn.Module | None = None
        self._current_opponent_entry: OpponentEntry | None = None
        self._learner_entry_id: int | None = None
        self._tournament: LeagueTournament | None = None
        self._dispatcher: TournamentDispatcher | None = None

        # Keep model residency bounded even for games spanning multiple rollouts.
        self._opponent_models: dict[int, torch.nn.Module] | None = None
        self._opponent_pool_fingerprint: frozenset[tuple[int, str, str | None]] = frozenset()
        self._opponent_device_map: dict[int, torch.device | None] = {}
        self._env_opponent_ids: np.ndarray | None = None
        self._loaded_by_role: dict[Role, list[OpponentEntry]] = {}
        if config.league is not None:
            weights = build_match_class_weights(config.league.scheduler)
            self.scheduler = MatchScheduler(
                config.league.scheduler, priority_scorer=PriorityScorer(config.league.priority, match_class_weights=weights),
            )

        tournament_mode = config.league.tournament_mode if config.league and config.league.tournament_enabled else None
        # Drain accepted writes before choosing a checkpoint, even when switching
        # away from sidecars. A constructed loop need not ever be run.
        use_writer = self.dist_ctx.is_main and (tournament_mode == "sidecar" or inbox_path(self.db_path).exists())
        with writer_session(self.db_path) if use_writer else nullcontext():
            self._check_resume()
            self._initialize_league(tournament_mode)

    def _initialize_league(self, tournament_mode: str | None) -> None:
        config = self.config
        if self.dist_ctx.is_main:
            start_tournament_run(self.db_path, mode=tournament_mode)

        if config.league is not None:
            league_dir = str(Path(config.training.checkpoint_dir) / "league")
            self.store = OpponentStore(self.db_path, league_dir)
            assert self.scheduler is not None
            self.tiered_pool = TieredPool(
                self.store, config.league, learner_lr=self.ppo.params.learning_rate, scheduler=self.scheduler,
            )
            # Assign roles to any UNASSIGNED entries from a previous run.
            # Idempotent: no-op if already bootstrapped or no UNASSIGNED entries.
            self.tiered_pool.bootstrap_from_flat_pool()
            if (self._learner_entry_id is not None
                    and self.store.get_entry(self._learner_entry_id) is None):
                self._learner_entry_id = None
            # Existing pools retain their membership across restarts. Only an
            # empty pool needs a snapshot of the restored learner to bootstrap.
            if not self.store.list_entries():
                bootstrap_entry = self.tiered_pool.snapshot_learner(
                    self._base_model, config.model.architecture,
                    dict(config.model.params), epoch=self.epoch,
                )
                self._learner_entry_id = bootstrap_entry.id
                update_training_progress(
                    self.db_path, self.epoch, self.global_step,
                    learner_entry_id=self._learner_entry_id,
                )
            logger.info(
                "Tiered league initialized: %d frontier, %d recent, %d dynamic slots",
                config.league.frontier.slots,
                config.league.recent.slots,
                config.league.dynamic.slots,
            )

            # Tournament setup: either in-process thread (legacy) or sidecar
            # dispatcher that enqueues pairings for external worker processes.
            if tournament_mode is not None and self.dist_ctx.is_main:
                if tournament_mode == "in_process":
                    tournament_device = (
                        config.league.tournament_device
                        or config.league.opponent_device
                        or str(self.device)
                    )
                    gauntlet: HistoricalGauntlet | None = None
                    if config.league.gauntlet.enabled:
                        gauntlet = HistoricalGauntlet(
                            store=self.store,
                            role_elo_tracker=self.tiered_pool.role_elo_tracker,
                            config=config.league.gauntlet,
                            device=tournament_device,
                            num_envs=config.league.tournament_num_envs,
                            max_ply=config.training.max_ply,
                            move_count_scale=config.training.move_count_scale,
                        )
                    concurrent_pool = ConcurrentMatchPool(config.league.concurrency)
                    self._tournament = LeagueTournament(
                        store=self.store,
                        scheduler=self.scheduler,
                        device=tournament_device,
                        num_envs=config.league.tournament_num_envs,
                        games_per_match=config.league.tournament_games_per_match,
                        k_factor=config.league.tournament_k_factor,
                        pause_seconds=config.league.tournament_pause_seconds,
                        max_ply=config.training.max_ply,
                        move_count_scale=config.training.move_count_scale,
                        learner_entry_id=self._learner_entry_id,
                        historical_library=self.tiered_pool.historical_library,
                        gauntlet=gauntlet,
                        concurrent_pool=concurrent_pool,
                        role_elo_tracker=self.tiered_pool.role_elo_tracker,
                        dynamic_trainer=self.tiered_pool.dynamic_trainer,
                    )
                elif tournament_mode == "sidecar":
                    self._dispatcher = TournamentDispatcher(
                        store=self.store,
                        scheduler=self.scheduler,
                        games_per_match=config.league.tournament_games_per_match,
                        priority_scorer=self.scheduler.priority_scorer,
                        gauntlet_config=config.league.gauntlet,
                        historical_library=self.tiered_pool.historical_library,
                    )

    @property
    def _base_model(self) -> torch.nn.Module:
        """Unwrap DataParallel/DDP wrapper if present."""
        if hasattr(self.model, "module"):
            return cast(torch.nn.Module, self.model.module)
        return self.model

    def _check_resume(self) -> None:
        # NOTE: When resuming from an SL checkpoint into RL training, the SL
        # optimizer state is intentionally discarded. KataGoTrainingLoop creates
        # a fresh Adam optimizer. The SL optimizer has momentum from supervised
        # gradients that would fight the RL gradient signal. The RL warmup
        # elevated entropy (Plan D Task 3) compensates for the overconfident
        # SL policy by encouraging exploration in early RL epochs.

        # Rank 0 reads the DB to find checkpoint path; non-main ranks get None.
        checkpoint_path_str: str | None = None
        learner_entry_id: int | None = None
        if self.dist_ctx.is_main:
            state = read_training_state(self.db_path, live=False)
            if state is not None and state.get("checkpoint_path"):
                cp = Path(state["checkpoint_path"])
                if cp.exists():
                    checkpoint_path_str = str(cp)
                    learner_entry_id = state.get("learner_entry_id")

        # Broadcast checkpoint path to all ranks so everyone loads the same checkpoint.
        # In non-distributed mode, broadcast_object_list is not called.
        if self.dist_ctx.is_distributed:
            obj_list: list[object] = [checkpoint_path_str]
            dist.broadcast_object_list(obj_list, src=0)
            checkpoint_path_str = obj_list[0]  # type: ignore[assignment]

        # ALL ranks load the checkpoint (critical for DDP weight consistency).
        # DDP does NOT re-broadcast weights after __init__() — if only rank 0
        # loads the checkpoint, other ranks train from random weights and
        # gradient allreduce averages nonsensical gradients.
        if checkpoint_path_str is not None:
            checkpoint_path = Path(checkpoint_path_str)
            skip_opt = self._resume_mode == "sl"
            logger.warning(
                "[rank %d] Resuming from checkpoint: %s (skip_optimizer=%s)",
                self.dist_ctx.rank, checkpoint_path, skip_opt,
            )
            meta = load_checkpoint(
                checkpoint_path,
                self._base_model,
                self.ppo.optimizer,
                expected_architecture=self.config.model.architecture,
                scheduler=self.lr_scheduler,
                grad_scaler=self.ppo.scaler,
                skip_optimizer=skip_opt,
                current_world_size=self.dist_ctx.world_size,
            )
            if skip_opt:
                # SL→RL: start RL from epoch 0 so warmup_epochs and
                # checkpoint numbering are RL-relative.
                self.epoch = 0
                self.global_step = 0
            else:
                self.epoch = meta["epoch"]
                self.global_step = meta["step"]
                training_state = meta.get("training_state", {})
                self._learner_entry_id = training_state.get("learner_entry_id", learner_entry_id)
                if self.scheduler is not None:
                    self.scheduler.restore_challenge_history(training_state.get("challenge_history", {}))
                # The restored epoch indexes the run-wide schedule. Legacy
                # warmup_epochs was a seat-relative deadline, not a duration.
            if self.dist_ctx.is_main:
                # The previous run may have published progress beyond its last
                # checkpoint. Reset the cursor before accepting live heartbeats.
                update_training_progress(
                    self.db_path, self.epoch, self.global_step, phase=self._phase,
                    learner_entry_id=self._learner_entry_id,
                )
            return

        # Fresh start — only rank 0 writes training state to DB
        if self.dist_ctx.is_main:
            write_training_state(
                self.db_path,
                {
                    "config_json": json.dumps(
                        {
                            "training": {
                                "num_games": self.config.training.num_games,
                                "algorithm": self.config.training.algorithm,
                            },
                            "model": {
                                "architecture": self.config.model.architecture,
                                "params": dict(self.config.model.params),
                            },
                        }
                    ),
                    "display_name": self.config.model.display_name,
                    "model_arch": self.config.model.architecture,
                    "algorithm_name": self.config.training.algorithm,
                    "started_at": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "learner_entry_id": self._learner_entry_id,
                },
            )
        else:
            logger.info(
                "[rank %d] Non-main rank: skipping DB write for fresh training state",
                self.dist_ctx.rank,
            )

    def _entries_excluding_learner(
        self, entries_by_role: dict[Role, list[OpponentEntry]],
    ) -> dict[Role, list[OpponentEntry]]:
        """Filter out the learner's own entry to prevent self-play.

        Falls back to the unfiltered pool when filtering would leave every
        bucket empty (e.g. fresh bootstrap where the learner snapshot is the
        only active entry).  Self-play is preferable to crashing.
        """
        if self._learner_entry_id is None:
            return entries_by_role
        filtered = {
            role: [e for e in entries if e.id != self._learner_entry_id]
            for role, entries in entries_by_role.items()
        }
        if any(filtered.values()):
            return filtered
        return entries_by_role

    def _publish_total_epochs(self, num_epochs: int) -> None:
        # Store total planned epochs in DB so the dashboard can show progress.
        # Failure here is non-fatal (the dashboard simply won't show a
        # progress denominator) — log and continue rather than crash the run.
        if self.dist_ctx.is_main:
            from keisei.db import set_total_epochs
            try:
                set_total_epochs(self.db_path, self.epoch + num_epochs)
            except Exception:
                logger.warning(
                    "Failed to record total_epochs in training_state; "
                    "dashboard progress denominator will be unavailable",
                    exc_info=True,
                )

    def run(self, num_epochs: int, steps_per_epoch: int) -> None:
        with ExitStack() as resources:
            if self._dispatcher is not None:
                resources.enter_context(writer_session(self.db_path))
            self._publish_total_epochs(num_epochs)
            if self._tournament is not None:
                self._tournament.start()
                resources.callback(self._tournament.stop)
            if self.dist_ctx.is_main:
                self._telemetry = TelemetryWriter(self.db_path)
                resources.callback(self._telemetry.close)
            try:
                self._run_training_body(num_epochs, steps_per_epoch)
            except BaseException:
                # Capture an interrupted rollout or update even within the timer
                # interval. A completed epoch already has a newer durable cursor.
                self._maybe_update_heartbeat(force=True)
                raise
            finally:
                self._telemetry = None

    def _run_training_body(self, num_epochs: int, steps_per_epoch: int) -> None:
        """Inner training loop — extracted so run() can wrap it in try/finally."""
        reset_result = self.vecenv.reset()
        obs = torch.from_numpy(np.asarray(reset_result.observations)).to(self.device)
        legal_masks = torch.from_numpy(np.asarray(reset_result.legal_masks)).to(
            self.device
        )
        current_players = np.zeros(self.num_envs, dtype=np.uint8)
        outcome_tracker = GameOutcomeTracker(self.num_envs)
        # Epochs (including seat rotations) continue these games without an
        # environment reset. Keep each game's color until its done handler
        # assigns a color for the next game.
        game_learner_sides: np.ndarray | None = None
        game_learner_sides_t: torch.Tensor | None = None
        matchups = _LearnerMatchups(self.num_envs, self.scheduler) if self.scheduler is not None else None

        start_epoch = self.epoch
        for epoch_i in range(start_epoch, start_epoch + num_epochs):
            self.epoch = epoch_i
            epoch_start = time.monotonic()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            # Sample opponent for this epoch (if league enabled)
            if self.scheduler is not None:
                # tiered_pool is co-initialized with scheduler in __init__
                assert self.tiered_pool is not None
                full_by_role = self._entries_excluding_learner(self.tiered_pool.entries_by_role())
                opp_device_cfg = (
                    self.config.league.opponent_device
                    if self.config.league and self.config.league.opponent_device
                    else None
                )
                # Validate the configured opponent device exists; fall back to
                # learner device if it doesn't (e.g. single-GPU machine).
                if opp_device_cfg and opp_device_cfg.startswith("cuda"):
                    try:
                        idx = int(opp_device_cfg.split(":")[-1]) if ":" in opp_device_cfg else 0
                        if idx >= torch.cuda.device_count():
                            if not getattr(self, "_opp_device_warned", False):
                                logger.warning(
                                    "opponent_device=%s not available (%d GPUs), "
                                    "falling back to %s",
                                    opp_device_cfg, torch.cuda.device_count(), self.device,
                                )
                                self._opp_device_warned = True
                            opp_device_cfg = None
                    except ValueError:
                        opp_device_cfg = None
                opp_device = opp_device_cfg or str(self.device)

                assert self.store is not None and self.config.league is not None
                use_per_env_opps = self.config.league.per_env_opponents
                sampled_entries: list[OpponentEntry] = []

                if use_per_env_opps:
                    # Sample K distinct opponents via role-weighted sampling
                    # without replacement. Decouples training's per-step rollout
                    # cost from pool size: regardless of how many entries the
                    # tournament pushes into the pool, training fans out over
                    # only K models per step. Diversity comes from resampling K
                    # across epochs, not from fanning out within a single epoch.
                    k = self.config.league.opponents_per_epoch
                    try:
                        sampled_entries = self.scheduler.sample_k_for_learner(
                            full_by_role, k,
                        )
                    except ValueError:
                        sampled_entries = []

                    if not sampled_entries:
                        logger.warning(
                            "sample_k_for_learner returned empty at epoch %d — "
                            "falling back to single-opponent mode", epoch_i,
                        )
                        use_per_env_opps = False

                if use_per_env_opps:
                    # Delta-load: reuse already-resident models across epochs
                    # when the sampled cohort overlaps with the previous one.
                    # Only the new entries incur disk I/O + GPU transfer.
                    revisions: dict[int, str | None] = {}
                    for entry in sampled_entries:
                        try:
                            revisions[entry.id] = self.store.checkpoint_version(entry)
                        except FileNotFoundError:
                            revisions[entry.id] = None
                    new_fingerprint = frozenset(
                        (e.id, e.checkpoint_path, revisions[e.id]) for e in sampled_entries
                    )
                    pool_changed = new_fingerprint != self._opponent_pool_fingerprint

                    if pool_changed:
                        sampled_ids = {e.id for e in sampled_entries}
                        current: dict[int, torch.nn.Module] = self._opponent_models or {}

                        # Release models no longer in the sampled cohort
                        # (frees VRAM). Safe at epoch start: ppo.update()
                        # backward pass is a CUDA sync point, so all prior
                        # rollout kernels have completed.
                        stale_ids = [eid for eid in current if eid not in sampled_ids]
                        for eid in stale_ids:
                            del current[eid]
                        if stale_ids and torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        # NOTE: Models are loaded at epoch start and NOT
                        # refreshed mid-epoch. Dynamic entries may be trained
                        # on the tournament thread between loads, making these
                        # snapshots up to ~1 epoch stale. The lag is intentional:
                        # mid-epoch reloads would risk inference inconsistency
                        # within a rollout and add CUDA sync overhead. Dynamic
                        # updates are small (§10.2: lr_scale=0.25, 2 epochs).
                        loaded_entries: list[OpponentEntry] = []
                        for e in sampled_entries:
                            if e.id in current and getattr(
                                current[e.id], "_keisei_checkpoint_version", None,
                            ) == revisions[e.id] and revisions[e.id] is not None:
                                loaded_entries.append(e)
                                continue
                            current.pop(e.id, None)
                            try:
                                current[e.id] = self.store.load_opponent(
                                    e, device=opp_device,
                                )
                            except (FileNotFoundError, RuntimeError) as err:
                                logger.warning(
                                    "Skipping opponent id=%d (epoch %d): %s",
                                    e.id, epoch_i, err,
                                )
                                continue
                            loaded_entries.append(e)

                        self._opponent_models = current
                        # Record loaded revisions so a failed load or a save
                        # racing this refresh is retried at the next epoch.
                        self._opponent_pool_fingerprint = frozenset(
                            (e.id, e.checkpoint_path, getattr(
                                current[e.id], "_keisei_checkpoint_version", None,
                            )) for e in loaded_entries
                        )
                        # Set eval mode + pre-compute device map. Hoisted out
                        # of the rollout hot loop (199dc54): eval/device probe
                        # per step × K models × 512 steps adds up fast.
                        for m in self._opponent_models.values():
                            m.eval()
                        self._opponent_device_map = _resolve_opponent_devices(
                            self._opponent_models, self.device,
                        )
                        logger.info(
                            "Opponent cohort changed: %d resident models "
                            "(K=%d sampled from pool=%d)",
                            len(self._opponent_models), k, sum(map(len, full_by_role.values())),
                        )
                        sampled_entries = loaded_entries
                    else:
                        assert self._opponent_models is not None
                        # Same cohort as last epoch — still re-validate against
                        # currently-resident models in case a prior load
                        # dropped any for corruption.
                        sampled_entries = [
                            e for e in sampled_entries if e.id in self._opponent_models
                        ]

                    # C3 guard: if every sampled entry's checkpoint was
                    # corrupt/missing, fall back to single-opponent mode
                    # rather than crash downstream.
                    if not sampled_entries:
                        logger.warning(
                            "All sampled opponent checkpoints failed to load — "
                            "falling back to single-opponent mode for epoch %d",
                            epoch_i,
                        )
                        use_per_env_opps = False

                if use_per_env_opps:
                    assert self._opponent_models is not None
                    # Build the role view over the sampled cohort — this is
                    # what drives per-env assignment and mid-epoch re-sampling
                    # on game done. Training only ever sees these K models.
                    self._loaded_by_role = {
                        role: [] for role in (Role.FRONTIER_STATIC, Role.RECENT_FIXED, Role.DYNAMIC)
                    }
                    for e in sampled_entries:
                        self._loaded_by_role[e.role].append(e)

                    self._env_opponent_ids = np.empty(self.num_envs, dtype=np.int64)
                    self._current_opponent_entry = sampled_entries[0]
                    self._current_opponent = self._opponent_models[sampled_entries[0].id]
                else:
                    self._opponent_models = None
                    self._opponent_pool_fingerprint = frozenset()
                    self._env_opponent_ids = None
                    self._loaded_by_role = {}
                    self._current_opponent_entry = self.scheduler.sample_for_learner(full_by_role)
                    self._current_opponent = self.store.load_opponent(
                        self._current_opponent_entry, device=opp_device,
                    )

                assert matchups is not None
                for env_i in range(self.num_envs):
                    entry = self._current_opponent_entry
                    if self._env_opponent_ids is not None:
                        entry = self.scheduler.sample_for_learner(self._loaded_by_role)
                        self._env_opponent_ids[env_i] = entry.id
                    matchups.assign(env_i, entry, self._learner_entry_id)

            if (self._current_opponent is not None
                    and epoch_i == start_epoch
                    and start_epoch > 0
                    and self.dist_ctx.is_main):
                logger.warning(
                    "Resuming league training with corrected reward collection. "
                    "Elo ratings from epochs before this fix may be inaccurate "
                    "(opponent-turn terminals were previously miscounted). "
                    "Elo will self-correct over subsequent epochs."
                )

            # Per-epoch win/loss/draw counters for Elo tracking
            win_acc = torch.zeros(1, dtype=torch.long, device=self.device)
            loss_acc = torch.zeros(1, dtype=torch.long, device=self.device)
            draw_acc = torch.zeros(1, dtype=torch.long, device=self.device)
            terminated_count_t = torch.zeros(1, dtype=torch.long, device=self.device)
            truncated_count_t = torch.zeros(1, dtype=torch.long, device=self.device)
            # Per-color win counters (black=0, white=1)
            black_wins = torch.zeros(1, dtype=torch.long, device=self.device)
            white_wins = torch.zeros(1, dtype=torch.long, device=self.device)

            # Per-env color randomization (config-gated).
            # Invariant: learner_side[env] always reflects the color for
            # the game CURRENTLY RUNNING in that env. Re-randomization
            # happens exclusively on dones, never mid-game.
            use_color_rand = (
                self.config.league is not None
                and self.config.league.color_randomization
                and self._current_opponent is not None
            )
            learner_side: int | np.ndarray
            if use_color_rand:
                if game_learner_sides is None:
                    game_learner_sides = np.random.randint(
                        0, 2, size=self.num_envs, dtype=np.uint8,
                    )
                    game_learner_sides_t = torch.from_numpy(
                        game_learner_sides.copy(),
                    ).to(self.device)
                learner_side = game_learner_sides
                learner_side_t = game_learner_sides_t
                if epoch_i == start_epoch and self.dist_ctx.is_main:
                    logger.info(
                        "Color randomization enabled: win_rate now reflects "
                        "both colors (was black-only previously)"
                    )
            else:
                learner_side = 0
                learner_side_t = None  # only used when use_color_rand is True
            pending: PendingTransitions | None = None
            _scratch_log_probs = torch.zeros(self.num_envs, device=self.device)
            _scratch_values = torch.zeros(self.num_envs, device=self.device)
            if self._current_opponent is not None:
                obs_channels = obs.shape[1]
                action_space = self.buffer.action_space
                pending = PendingTransitions(
                    self.num_envs, (obs_channels, 9, 9), action_space, self.device,
                )

            self._phase = "rollout"
            self._maybe_update_heartbeat(force=True)
            _t_rollout_start = time.monotonic()
            _acc_inference = 0.0
            _acc_env_step = 0.0
            _acc_bookkeeping = 0.0
            # A final masked step completes outstanding opponent responses
            # under the same behavior policy, without starting new decisions.
            for step_i in range(steps_per_epoch + 1):
                step_active_mask: torch.Tensor | None = None
                step_learner_mask: torch.Tensor | None = None
                if step_i == steps_per_epoch:
                    if pending is None or not bool(pending.valid.any()):
                        break
                    step_active_mask = pending.valid.clone()
                    learner_to_move = torch.from_numpy(
                        np.ascontiguousarray(current_players == learner_side),
                    ).to(self.device)
                    if bool((step_active_mask & learner_to_move).any()):
                        raise RuntimeError("Unresolved learner decisions must be awaiting an opponent response")

                if self._current_opponent is not None:
                    assert pending is not None
                    pre_players = current_players.copy()
                    # GPU copy of pre_players avoids .cpu().numpy() sync for indexing
                    pre_players_t = torch.from_numpy(pre_players).to(self.device)
                    if use_color_rand:
                        assert learner_side_t is not None
                        learner_moved = pre_players_t.eq(learner_side_t)
                    else:
                        learner_moved = pre_players_t == learner_side  # type: ignore[assignment]  # Tensor.__eq__ returns Tensor at runtime
                    if step_active_mask is not None:
                        learner_moved &= step_active_mask
                    step_learner_mask = learner_moved

                    # Split-merge: learner vs opponent
                    _t0 = time.monotonic()
                    if self._opponent_models and self._env_opponent_ids is not None:
                        sm_result = split_merge_step(
                            obs=obs, legal_masks=legal_masks,
                            current_players=current_players,
                            learner_model=self.model,
                            opponent_models=self._opponent_models,
                            env_opponent_ids=self._env_opponent_ids,
                            learner_side=learner_side,
                            value_adapter=self.value_adapter,
                            opponent_devices=self._opponent_device_map,
                            active_mask=step_active_mask,
                        )
                    else:
                        sm_result = split_merge_step(
                            obs=obs, legal_masks=legal_masks,
                            current_players=current_players,
                            learner_model=self.model,
                            opponent_model=self._current_opponent,
                            learner_side=learner_side,
                            value_adapter=self.value_adapter,
                            active_mask=step_active_mask,
                        )
                    _t1 = time.monotonic()
                    _acc_inference += _t1 - _t0
                    actions = sm_result.actions
                    action_list = actions.tolist()
                    if step_active_mask is None:
                        step_result = self.vecenv.step(action_list)
                    else:
                        step_result = self.vecenv.step(
                            action_list, active_mask=step_active_mask.cpu().tolist(),
                        )
                    _t2 = time.monotonic()
                    _acc_env_step += _t2 - _t1

                    current_players = np.asarray(step_result.current_players)
                    current_players_t = torch.from_numpy(current_players).to(self.device)
                    if use_color_rand:
                        assert learner_side_t is not None
                        learner_next = current_players_t.eq(learner_side_t)
                    else:
                        learner_next = current_players_t == learner_side  # type: ignore[assignment]

                    rewards = torch.from_numpy(np.asarray(step_result.rewards)).to(self.device)
                    terminated = torch.from_numpy(np.asarray(step_result.terminated)).to(self.device)
                    truncated = torch.from_numpy(np.asarray(step_result.truncated)).to(self.device)
                    dones = terminated | truncated

                    terminated_count_t += terminated.bool().sum()
                    truncated_count_t += (truncated.bool() & ~terminated.bool()).sum()

                    # Convert rewards to learner perspective
                    learner_rewards = to_learner_perspective(rewards, pre_players, learner_side)

                    # Track wins/losses/draws from learner perspective
                    terminal_mask = terminated.bool()
                    if terminal_mask.any():
                        t_rewards = learner_rewards[terminal_mask]
                        # Engine produces exact integer-valued rewards (±1.0 or 0.0),
                        # so float equality with == 0 is safe for draw detection.
                        win_acc += (t_rewards > 0).sum()
                        loss_acc += (t_rewards < 0).sum()
                        draw_acc += (t_rewards == 0).sum()

                        # Per-color wins: use pre_players_t (last_mover) + raw rewards
                        # (from last_mover POV) to determine winner's color.
                        t_raw_rewards = rewards[terminal_mask]
                        t_players = pre_players_t[terminal_mask]
                        winner_is_black = (
                            ((t_raw_rewards > 0) & (t_players == 0))
                            | ((t_raw_rewards < 0) & (t_players == 1))
                        )
                        winner_is_white = (
                            ((t_raw_rewards > 0) & (t_players == 1))
                            | ((t_raw_rewards < 0) & (t_players == 0))
                        )
                        black_wins += winner_is_black.sum()
                        white_wins += winner_is_white.sum()

                    # GAE bootstrap override for truncated envs. The default
                    # values[t+1] in the per-env padded layout is from the NEXT
                    # game's first learner-move state (auto-reset), not the
                    # truncated game. Compute V(terminal_observations) under
                    # no_grad and convert from terminal-state current-player
                    # perspective to learner perspective before stamping it
                    # onto each truncated env's slot. Both finalize sites
                    # below slice this by env_id.
                    truncated_only = truncated.bool() & ~terminated.bool()
                    override_full: torch.Tensor | None = None
                    if bool(truncated_only.any()):
                        term_obs_np = np.asarray(step_result.terminal_observations)
                        term_obs = torch.from_numpy(term_obs_np).to(self.device)
                        self.ppo.forward_model.eval()
                        with torch.no_grad():
                            term_out = self.ppo.forward_model(term_obs)
                            if self.value_adapter is not None:
                                term_v = self.value_adapter.scalar_value_blended(
                                    term_out.value_logits, term_out.score_lead,
                                )
                            else:
                                term_v = KataGoPPOAlgorithm.scalar_value(
                                    term_out.value_logits,
                                )
                        self.ppo.forward_model.eval()
                        # Shogi alternates side every ply, so the player to move
                        # at terminal_obs is (1 - pre_players). Convert V from
                        # that perspective to learner perspective.
                        term_current_players = 1 - pre_players
                        term_v_learner = sign_correct_bootstrap(
                            term_v, term_current_players, learner_side,
                        )
                        override_full = torch.full_like(term_v_learner, float("nan"))
                        override_full[truncated_only] = term_v_learner[truncated_only]

                    # --- Pending transition protocol ---
                    # Steps 1-2 finalize transitions from PRIOR steps.
                    # Steps 3-4 create and possibly finalize transitions from THIS step.
                    # These populations are disjoint. Do not reorder.

                    # 1. Accumulate rewards into existing pending transitions
                    pending.accumulate_reward(learner_rewards)

                    # 2. Finalize resolved pending transitions:
                    #    - Terminal: game ended (on any player's move)
                    #    - Non-terminal return: opponent moved, turn returns to learner
                    finalize_mask = pending.valid & (dones.bool() | learner_next)
                    finalized = pending.finalize(finalize_mask, dones, terminated)

                    if finalized is not None:
                        f_value_cats = _compute_value_cats(
                            finalized["rewards"], finalized["terminated"].bool(), self.device,
                        )
                        f_override = (
                            override_full[finalized["env_ids"]]
                            if override_full is not None else None
                        )
                        self.buffer.add(
                            finalized["obs"], finalized["actions"],
                            finalized["log_probs"], finalized["values"],
                            finalized["rewards"], finalized["dones"],
                            finalized["terminated"],
                            finalized["legal_masks"], f_value_cats,
                            finalized["score_targets"],
                            env_ids=finalized["env_ids"],
                            next_value_override=f_override,
                        )

                    # 3. Create new pending for envs where learner just moved
                    if learner_moved.any():
                        li = sm_result.learner_indices
                        # Scatter compact learner data to pre-allocated scratch tensors
                        _scratch_log_probs.zero_()
                        _scratch_values.zero_()
                        if li.numel() > 0:
                            _scratch_log_probs[li] = sm_result.learner_log_probs.float()
                            _scratch_values[li] = sm_result.learner_values.float()

                        # Update spectator-facing value estimates so snapshots
                        # reflect current policy predictions (not stale zeros).
                        self.latest_values = _scratch_values.tolist()

                        material = torch.from_numpy(
                            np.asarray(step_result.step_metadata.material_balance, dtype=np.float32),
                        ).to(self.device)
                        full_score_targets = material / self.score_norm

                        pending.create(
                            learner_moved, obs, actions, _scratch_log_probs,
                            _scratch_values, legal_masks, learner_rewards,
                            full_score_targets,
                        )

                        # 4. Immediately finalize if learner's own move was terminal
                        imm_terminal = learner_moved & dones.bool()
                        if imm_terminal.any():
                            imm_finalized = pending.finalize(imm_terminal, dones, terminated)
                            if imm_finalized is not None:
                                imm_value_cats = _compute_value_cats(
                                    imm_finalized["rewards"], imm_finalized["terminated"].bool(),
                                    self.device,
                                )
                                imm_override = (
                                    override_full[imm_finalized["env_ids"]]
                                    if override_full is not None else None
                                )
                                self.buffer.add(
                                    imm_finalized["obs"], imm_finalized["actions"],
                                    imm_finalized["log_probs"], imm_finalized["values"],
                                    imm_finalized["rewards"], imm_finalized["dones"],
                                    imm_finalized["terminated"],
                                    imm_finalized["legal_masks"], imm_value_cats,
                                    imm_finalized["score_targets"],
                                    env_ids=imm_finalized["env_ids"],
                                    next_value_override=imm_override,
                                )

                    # --- Dones processing order (Changes 2+3) ---
                    # 1. Finalize pending transitions (above — existing protocol)
                    # 2. Report learner outcomes to the curriculum, then re-sample
                    # 3. Re-randomize learner color
                    # Steps 2-3 set up state for the NEXT game. Step 1 consumes
                    # state from the COMPLETED game. Do not reorder.

                    terminal_np = np.asarray(step_result.terminated, dtype=bool)
                    done_idx_np = np.flatnonzero(terminal_np | np.asarray(step_result.truncated, dtype=bool))
                    if done_idx_np.size:
                        assert matchups is not None and self.scheduler is not None
                        assert self._current_opponent_entry is not None
                        done_rewards = learner_rewards[dones.bool()].cpu().tolist()
                        for lane, reward in zip(done_idx_np.tolist(), done_rewards, strict=True):
                            matchups.finish(lane, bool(terminal_np[lane]), reward)
                            # The extra masked step only closes pending responses.
                            # A reset on the last regular step cannot play again
                            # until the next cohort has been sampled.
                            if step_i + 1 < steps_per_epoch:
                                entry = self._current_opponent_entry
                                if self._env_opponent_ids is not None:
                                    entry = self.scheduler.sample_for_learner(self._loaded_by_role)
                                    self._env_opponent_ids[lane] = entry.id
                                matchups.assign(lane, entry, self._learner_entry_id)

                    if use_color_rand and done_idx_np.size:
                        assert learner_side_t is not None  # set when use_color_rand
                        assert isinstance(learner_side, np.ndarray)  # ndarray when use_color_rand
                        new_sides = np.random.randint(
                            0, 2, size=done_idx_np.size, dtype=np.uint8,
                        )
                        learner_side[done_idx_np] = new_sides
                        done_indices_t = torch.from_numpy(
                            done_idx_np.astype(np.int64),
                        ).to(self.device)
                        # CRITICAL: new_sides must stay uint8 to match learner_side_t dtype.
                        # done_indices_t is int64 (for indexing), but scattered VALUES
                        # must match destination tensor dtype (uint8).
                        learner_side_t[done_indices_t] = torch.from_numpy(
                            new_sides,  # uint8 — matches learner_side_t dtype
                        ).to(self.device)
                else:
                    # No opponent: all envs are learner (original behavior)
                    _t0 = time.monotonic()
                    actions, log_probs, values = self.ppo.select_actions(
                        obs, legal_masks, value_adapter=self.value_adapter,
                    )
                    _t1 = time.monotonic()
                    _acc_inference += _t1 - _t0
                    self.latest_values = values.tolist()
                    action_list = actions.tolist()
                    pre_players = current_players.copy()
                    step_result = self.vecenv.step(action_list)
                    _t2 = time.monotonic()
                    _acc_env_step += _t2 - _t1

                    current_players = np.asarray(step_result.current_players)

                    rewards = torch.from_numpy(np.asarray(step_result.rewards)).to(self.device)
                    terminated = torch.from_numpy(np.asarray(step_result.terminated)).to(self.device)
                    truncated = torch.from_numpy(np.asarray(step_result.truncated)).to(self.device)
                    dones = terminated | truncated

                    terminated_count_t += terminated.bool().sum()
                    truncated_count_t += (truncated.bool() & ~terminated.bool()).sum()

                    terminal_mask = terminated.bool()
                    if terminal_mask.any():
                        t_rewards = rewards[terminal_mask]
                        # Engine produces exact integer-valued rewards (±1.0 or 0.0),
                        # so float equality with == 0 is safe for draw detection.
                        win_acc += (t_rewards > 0).sum()
                        loss_acc += (t_rewards < 0).sum()
                        draw_acc += (t_rewards == 0).sum()

                        # pre_players_t = who moved this step (last_mover), on GPU.
                        # Reward is from last_mover's perspective.
                        pre_players_t = torch.from_numpy(pre_players).to(self.device)
                        t_players = pre_players_t[terminal_mask]
                        winner_is_black = (
                            ((t_rewards > 0) & (t_players == 0))
                            | ((t_rewards < 0) & (t_players == 1))
                        )
                        winner_is_white = (
                            ((t_rewards > 0) & (t_players == 1))
                            | ((t_rewards < 0) & (t_players == 0))
                        )
                        black_wins += winner_is_black.sum()
                        white_wins += winner_is_white.sum()

                    value_cats = _compute_value_cats(rewards, terminal_mask, self.device)

                    # Per-step material balance from the Rust engine, normalized.
                    # Every position gets a real score target — no NaN masking needed.
                    material = torch.from_numpy(
                        np.asarray(step_result.step_metadata.material_balance, dtype=np.float32),
                    ).to(self.device)
                    score_targets = material / self.score_norm

                    # GAE bootstrap override for truncated envs. The default
                    # values[t+1] would come from the auto-reset state of a
                    # FRESH game, not the truncated game. Compute V(terminal_obs)
                    # under no_grad and negate to convert from terminal-state
                    # current-player perspective back to last-mover perspective
                    # (Shogi alternates side every move).
                    truncated_only = truncated.bool() & ~terminated.bool()
                    next_value_override: torch.Tensor | None = None
                    if bool(truncated_only.any()):
                        term_obs_np = np.asarray(step_result.terminal_observations)
                        term_obs = torch.from_numpy(term_obs_np).to(self.device)
                        # Compute V only for truncated envs to keep cost minimal,
                        # but evaluate the whole batch for shape simplicity (the
                        # forward pass is cheap relative to the rollout step).
                        self.ppo.forward_model.eval()
                        with torch.no_grad():
                            term_out = self.ppo.forward_model(term_obs)
                            term_v = self.value_adapter.scalar_value_blended(
                                term_out.value_logits, term_out.score_lead,
                            )
                        self.ppo.forward_model.eval()
                        # NaN sentinel; only truncated cells get a finite value,
                        # negated because terminal_obs is in opponent-of-mover
                        # perspective and GAE wants mover-of-step-t perspective.
                        next_value_override = torch.full_like(term_v, float("nan"))
                        next_value_override[truncated_only] = -term_v[truncated_only]

                    self.buffer.add(
                        obs, actions, log_probs, values, rewards, dones,
                        terminated, legal_masks, value_cats, score_targets,
                        next_value_override=next_value_override,
                    )

                # Keep completed-game supervision independent of the on-policy
                # actor buffer. Unfinished histories survive rollout cutoffs;
                # auto-reset and truncation are resolved before the next state.
                outcome_tracker.record(obs, pre_players, mask=step_learner_mask)
                outcome_tracker.resolve(rewards, terminated, truncated, pre_players)
                obs = torch.from_numpy(np.asarray(step_result.observations)).to(self.device)
                legal_masks = torch.from_numpy(np.asarray(step_result.legal_masks)).to(self.device)
                # An interruption heartbeat must not count a failed rollout step.
                self.global_step += 1
                self._maybe_write_snapshots()
                self._maybe_update_heartbeat()
                _acc_bookkeeping += time.monotonic() - _t2

            _t_rollout_end = time.monotonic()

            if pending is not None and bool(pending.valid.any()):
                raise RuntimeError("Opponent completion left unresolved learner decisions before PPO update")

            # Bootstrap value for GAE
            self.ppo.forward_model.eval()
            with torch.no_grad():
                output = self.ppo.forward_model(obs)
                next_values = self.value_adapter.scalar_value_blended(
                    output.value_logits, output.score_lead,
                )
            self.ppo.forward_model.eval()

            # Sign-correct bootstrap for split-merge mode: the value network
            # outputs from current-player perspective. When the opponent is to-move
            # at epoch end, the bootstrap value must be negated for learner-centric GAE.
            if self._current_opponent is not None:
                next_values = sign_correct_bootstrap(
                    next_values, current_players, learner_side,
                )
            else:
                # No-league self-play: every Shogi ply alternates side. The
                # final transition's mover was pre_players_for_last_step;
                # next_values is V at the post-step current_players (= opposite),
                # so negate to convert into mover-of-last-step perspective.
                # Fill the (T-1) interior bootstrap overrides with the same
                # alternating-perspective rule (-values[t+1]) for non-terminal
                # continuing transitions.
                next_values = -next_values
                self.buffer.fill_alternating_perspective_overrides()

            # Count labelled decisions when the game ends, even if it spanned
            # rollouts. Dividing by the current actor batch can exceed 100%.
            labelled, discarded = outcome_tracker.resolved_positions
            local_games = int(self.vecenv.episodes_completed)
            ply_sum = round(self.vecenv.mean_episode_length * local_games)
            counts = torch.cat((
                terminated_count_t, truncated_count_t, win_acc, loss_acc, draw_acc,
                black_wins, white_wins, win_acc.new_tensor([labelled, discarded, ply_sum]),
            ))
            if self.dist_ctx.is_distributed:
                dist.all_reduce(counts)
            (terminated_count, truncated_count, win_count, loss_count, draw_count,
             black_win_count, white_win_count, labelled, discarded, ply_sum) = counts.tolist()
            logger.info(
                "Epoch %d: %d terminated, %d truncated (bootstrapped)",
                epoch_i, terminated_count, truncated_count,
            )

            if matchups is not None:
                matchups.log_epoch(epoch_i)

            if self.lr_step is not None:
                after, target = self.lr_step
                rate = target if epoch_i >= after else self.ppo.params.learning_rate
                for group in self.ppo.optimizer.param_groups:
                    group["lr"] = rate

            # Set epoch-dependent entropy coefficient
            self.ppo.current_entropy_coeff = self.ppo.get_entropy_coeff(epoch_i)
            logger.info(
                "Epoch %d: entropy_coeff=%.4f lr=%.8g",
                epoch_i, self.ppo.current_entropy_coeff, self.ppo.optimizer.param_groups[0]["lr"],
            )
            if epoch_i == 0 or epoch_i == self.ppo.warmup_epochs:
                logger.info(
                    "Entropy coefficient: %.4f (warmup=%d, epoch=%d)",
                    self.ppo.current_entropy_coeff, self.ppo.warmup_epochs, epoch_i,
                )

            self._phase = "update"
            self._maybe_update_heartbeat(force=True)
            _t_update_start = time.monotonic()
            losses = self.ppo.update(
                self.buffer, next_values,
                value_adapter=self.value_adapter,
                heartbeat_fn=self._maybe_update_heartbeat,
                critic_batch=outcome_tracker.pop_completed(),
            )
            self.ppo.flush_timings()
            _t_update_end = time.monotonic()
            self._phase = "rollout"

            if not labelled:
                logger.info("Epoch %d: no completed-game W/D/L labels", epoch_i)

            # LR scheduler logic — ALL ranks must participate with the SAME
            # monitor value to keep LR state synchronized across ranks.
            if epoch_i == self.ppo.warmup_epochs and self.lr_scheduler is not None:
                self.lr_scheduler.best = self.lr_scheduler.mode_worse
                self.lr_scheduler.num_bad_epochs = 0
                if self.dist_ctx.is_main:
                    logger.info("LR scheduler fully reset at warmup boundary (epoch %d)", epoch_i)

            if self.lr_scheduler is not None:
                monitor_value = losses.get("policy_loss")
                if monitor_value is None:
                    raise RuntimeError(
                        "LR scheduler expects 'policy_loss' in losses dict but it was absent. "
                        "Check that ppo.update() returns 'policy_loss'."
                    )
                # PPO already aggregates policy loss over the global actor batch.

                old_lr = self.ppo.optimizer.param_groups[0]["lr"]
                self.lr_scheduler.step(monitor_value)
                new_lr = self.ppo.optimizer.param_groups[0]["lr"]
                if new_lr != old_lr and self.dist_ctx.is_main:
                    logger.info("LR reduced: %.6f -> %.6f (monitor=policy_loss, value=%.4f)",
                                old_lr, new_lr, monitor_value)

            # Elo tracking (league mode, rank 0 only)
            # The main trainer is NOT a league participant — it creates
            # snapshots that become league entries, but its live training
            # Elo is managed exclusively by the background tournament thread.
            # The training loop does not update Elo — training matches are not
            # part of the calibration system.

            # Carry forward Elo for entries that didn't play this epoch,
            # so the Elo chart has continuous lines with no gaps.
            # Uses atomic INSERT...SELECT to avoid TOCTOU race with the
            # tournament thread that updates elo_rating concurrently.
            if self.dist_ctx.is_main and self.store is not None:
                try:
                    self.store.carry_forward_elo(epoch=epoch_i)
                except WriterBusy:
                    logger.warning("Skipping Elo chart carry-forward for epoch %d: writer busy", epoch_i)

            learner_snapshot: OpponentEntry | None = None
            if self.dist_ctx.is_main:
                # Seat rotation (takes priority — includes its own snapshot)
                rotating_this_epoch = (
                    self.config.league is not None and self.tiered_pool is not None
                    and (epoch_i + 1) % self.config.league.epochs_per_seat == 0
                )
                if rotating_this_epoch:
                    learner_snapshot = self._rotate_seat(epoch_i)

                # Periodic pool snapshot (skip if rotation already snapshotted)
                if (self.tiered_pool is not None and self.config.league is not None
                        and (epoch_i + 1) % self.config.league.snapshot_interval == 0
                        and not rotating_this_epoch):
                    learner_snapshot = self.tiered_pool.snapshot_learner(
                        self._base_model, self.config.model.architecture,
                        dict(self.config.model.params), epoch=epoch_i + 1,
                    )

                if self.tiered_pool is not None:
                    self.tiered_pool.on_epoch_end(epoch_i + 1)

            if self.dist_ctx.is_main:
                # Metrics and logging
                ended = terminated_count + truncated_count
                learner_games = ended if self._current_opponent is not None else 0
                metrics: dict[str, object] = {
                    **losses,
                    "epoch": epoch_i, "step": self.global_step,
                    "value_loss": losses["value_loss"] if "value_accuracy" in losses else None,
                    "score_loss": losses["score_loss"] if self.value_adapter.lambda_score else None,
                    "value_label_coverage": labelled / (labelled + discarded) if labelled + discarded else None,
                    "entropy_coeff": self.ppo.current_entropy_coeff,
                    "episodes_completed": ended,
                    "avg_episode_length": ply_sum / ended if ended else None,
                    "truncation_rate": truncated_count / ended if ended else None,
                    "draw_rate": draw_count / ended if ended else None,
                    # Self-play has no separate learner: last-mover wins are not wins by a model.
                    "win_rate": win_count / learner_games if learner_games else None,
                    "loss_rate": loss_count / learner_games if learner_games else None,
                    "black_win_rate": black_win_count / ended if ended else None,
                    "white_win_rate": white_win_count / ended if ended else None,
                }
                try:
                    # Metrics index the epoch just trained; progress, like a
                    # checkpoint or seat rotation, counts completed epochs.
                    write_epoch_summary(
                        self.db_path, metrics, epoch_i + 1, self.global_step, phase=self._phase,
                    )
                except Exception:
                    logger.exception("Failed to write epoch summary for epoch %d — continuing", epoch_i)

                logger.info(
                    "Epoch %d | step %d | policy=%.4f WDL=%s score=%s entropy=%.4f labels=%d discarded=%d",
                    epoch_i, self.global_step, losses["policy_loss"],
                    f"{losses['value_loss']:.4f}" if metrics["value_loss"] is not None else "n/a",
                    f"{losses['score_loss']:.4f}" if metrics["score_loss"] is not None else "n/a",
                    losses["entropy"], labelled, discarded,
                )

                # Per-epoch timing breakdown — diagnose which phase is growing.
                _rollout_s = _t_rollout_end - _t_rollout_start
                _update_s = _t_update_end - _t_update_start
                _n_opps = len(self._opponent_models) if self._opponent_models else 0
                logger.info(
                    "Epoch %d timing | rollout=%.1fs (inference=%.1fs env=%.1fs book=%.1fs) "
                    "update=%.1fs | opponents=%d buf=%d",
                    epoch_i, _rollout_s, _acc_inference, _acc_env_step, _acc_bookkeeping,
                    _update_s, _n_opps, self.buffer.size,
                )

            if hasattr(self.vecenv, "reset_stats"):
                self.vecenv.reset_stats()

            # Sidecar dispatcher: enqueue a tournament round if the queue has room.
            if self._dispatcher is not None:
                assert self.config.league is not None
                # Historical comparisons use completed epochs and must not be
                # dropped when the ordinary tournament queue is saturated.
                try:
                    self._dispatcher.enqueue_gauntlet_if_due(
                        epoch=epoch_i + 1, learner_snapshot=learner_snapshot,
                        model=self._base_model, architecture=self.config.model.architecture,
                        model_params=self.config.model.params,
                    )
                except Exception:
                    logger.exception("Historical benchmark dispatch failed for epoch %d", epoch_i + 1)
                try:
                    from keisei.db.tournament_queue import (
                        get_active_queue_depth,
                        get_worker_health,
                    )
                    cap = self.config.league.dispatcher_max_queue_depth
                    depth = get_active_queue_depth(self.db_path)
                    if depth >= cap:
                        # Queue saturated: skipping dispatch silently means
                        # tournament work is being dropped without surfacing
                        # the load problem.  Log it.
                        logger.warning(
                            "Tournament queue saturated (%d/%d) — skipping dispatch "
                            "for epoch %d. Worker is not keeping up with dispatch cadence.",
                            depth, cap, epoch_i,
                        )
                    else:
                        if depth >= int(0.9 * cap):
                            logger.warning(
                                "Tournament queue near capacity (%d/%d) at epoch %d — "
                                "worker may be falling behind",
                                depth, cap, epoch_i,
                            )
                        round_id = self._dispatcher.enqueue_round(epoch=epoch_i)
                        if round_id is not None:
                            logger.info(
                                "Dispatched tournament round %d (queue %d/%d)",
                                round_id, depth, cap,
                            )
                            # Liveness is advisory. A locked dashboard must never cost a round.
                            try:
                                alive = get_worker_health(self.db_path, stale_after_seconds=60)
                            except sqlite3.Error as exc:
                                logger.warning("Worker health unavailable for round %d: %s", round_id, exc)
                            else:
                                if not alive:
                                    logger.warning("No healthy workers reported for tournament round %d", round_id)
                except Exception:
                    logger.exception("Dispatcher failed at epoch %d", epoch_i)

            if (epoch_i + 1) % self.config.training.checkpoint_interval == 0:
                # Barrier ensures all ranks finish PPO update before checkpoint write
                if self.dist_ctx.is_distributed:
                    dist.barrier()

                if self.dist_ctx.is_main:
                    ckpt_path = Path(self.config.training.checkpoint_dir) / f"epoch_{epoch_i:05d}.pt"
                    try:
                        save_checkpoint(
                            ckpt_path, self._base_model, self.ppo.optimizer,
                            epoch_i + 1, self.global_step,
                            architecture=self.config.model.architecture,
                            scheduler=self.lr_scheduler,
                            grad_scaler=self.ppo.scaler,
                            world_size=self.dist_ctx.world_size,
                            training_state={
                                "learner_entry_id": self._learner_entry_id,
                                "challenge_history": self.scheduler.challenge_history() if self.scheduler is not None else {},
                            },
                        )
                        logger.info("Checkpoint saved: %s", ckpt_path)
                    except Exception:
                        logger.exception("Failed to save checkpoint %s — continuing", ckpt_path)
                    else:
                        try:
                            update_training_progress(
                                self.db_path, epoch_i + 1, self.global_step, str(ckpt_path),
                                phase=self._phase,
                            )
                        except Exception:
                            logger.exception("Failed to record checkpoint path in DB — continuing")

                # Barrier after save — all ranks proceed together
                if self.dist_ctx.is_distributed:
                    dist.barrier()

            if self.dist_ctx.is_main and self.device.type == "cuda":
                logger.info(
                    "Epoch %d resources | elapsed=%.3fs peak_allocated_mib=%.1f peak_reserved_mib=%.1f",
                    epoch_i, time.monotonic() - epoch_start,
                    torch.cuda.max_memory_allocated(self.device) / 2**20,
                    torch.cuda.max_memory_reserved(self.device) / 2**20,
                )

    def _rotate_seat(self, epoch: int) -> OpponentEntry:
        """Publish a new league identity without restarting the learner."""
        # NOTE: The chart-continuity carry-forward in the epoch loop (lines
        # 1112-1122) is a SEPARATE mechanism that writes unchanged Elo to
        # elo_history for entries that didn't play, keeping chart lines
        # continuous. That must be preserved. This method only handles
        # rotation — new snapshots enter at the DB default of 1000.0.

        assert self.tiered_pool is not None  # _rotate_seat only called in league mode
        new_entry = self.tiered_pool.snapshot_learner(
            self._base_model, self.config.model.architecture,
            dict(self.config.model.params), epoch=epoch + 1,
        )

        # B5 fix: update learner entry ID so Elo tracks the current snapshot
        self._learner_entry_id = new_entry.id
        # Keep tournament's learner_entry_id in sync for gauntlet.
        # Thread-safe: the property setter acquires _learner_lock.
        if self._tournament is not None:
            self._tournament.learner_entry_id = new_entry.id

        try:
            update_training_progress(
                self.db_path, epoch + 1, self.global_step,
                phase=self._phase, learner_entry_id=new_entry.id,
            )
        except Exception:
            logger.exception("Failed to write learner_entry_id after seat rotation")

        logger.info("Seat rotation after epoch %d: learner_entry=%d", epoch + 1, new_entry.id)
        return new_entry

    def _maybe_update_heartbeat(self, *, force: bool = False) -> None:
        if self._telemetry is None:
            return
        now = time.monotonic()
        if force or now - self._last_heartbeat >= 10.0:
            self._last_heartbeat = now
            self._telemetry.heartbeat(self.epoch, self.global_step, self._phase)

    def _maybe_write_snapshots(self) -> None:
        if self._telemetry is None or self.moves_per_minute <= 0:
            return
        now = time.monotonic()
        interval = 60.0 / self.moves_per_minute
        if now - self._last_snapshot_time < interval:
            return
        self._last_snapshot_time = now

        if not hasattr(self.vecenv, "get_spectator_data"):
            return
        # Only the trainer touches VecEnv. Its PyO3 getter builds an independent
        # tree of Python dictionaries/lists, which the writer owns from here.
        self._telemetry.snapshots(
            self.vecenv.get_spectator_data(), self.latest_values,
            self._current_opponent_entry.id if self._current_opponent_entry is not None else None,
        )


def main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    dist_ctx = get_distributed_context()
    setup_distributed(dist_ctx)

    try:
        parser = argparse.ArgumentParser(description="Keisei training")
        parser.add_argument("config", type=Path, help="Path to TOML config file")
        parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs")
        parser.add_argument("--steps-per-epoch", type=int, default=None,
                            help="Override training.steps_per_epoch (defaults to training.max_ply)")
        parser.add_argument("--seed", type=int, default=42,
                            help="Base random seed (each rank adds its rank index)")
        args = parser.parse_args()

        # Set all RNG seeds: base_seed + rank for different-but-reproducible rollouts.
        # Seeds torch, numpy, and Python stdlib RNG.
        seed_all_ranks(args.seed + dist_ctx.rank)

        config = load_config(args.config)
        if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
            parser.error("--steps-per-epoch must be positive")
        steps = args.steps_per_epoch or config.training.steps_per_epoch or config.training.max_ply
        logger.info(
            "Horizon: max_ply=%d move_count_scale=%d steps_per_epoch=%d",
            config.training.max_ply, config.training.move_count_scale or config.training.max_ply, steps,
        )
        loop = KataGoTrainingLoop(config, dist_ctx=dist_ctx)
        loop.run(num_epochs=args.epochs, steps_per_epoch=steps)
    finally:
        cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
