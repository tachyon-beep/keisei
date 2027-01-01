# keisei/training/katago_ppo.py
"""KataGo-style multi-head PPO: W/D/L value, score lead, spatial policy."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.amp import GradScaler, autocast  # type: ignore[attr-defined]  # stubs lag behind PyTorch 2.x
from torch.nn.parallel import DistributedDataParallel

from keisei.sl.dataset import SCORE_NORMALIZATION
from keisei.training.gae import compute_gae_gpu
from keisei.training.models.katago_base import KataGoBaseModel
from keisei.training.outcomes import GameOutcomeBatch
from keisei.training.policy import masked_categorical
from keisei.training.value_adapter import MultiHeadValueAdapter


def _amp_dtype_and_device(use_amp: bool, device: torch.device) -> tuple[torch.dtype, str]:
    """Return (autocast_dtype, autocast_device_type) for AMP configuration."""
    if not use_amp:
        dtype = torch.float16  # placeholder — ignored by autocast(enabled=False)
    elif device.type == "cpu":
        dtype = torch.bfloat16  # CPU autocast only supports bfloat16
    elif torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    device_type = device.type
    return dtype, device_type


def ppo_clip_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    """PPO clipped surrogate policy loss."""
    ratio = (new_log_probs - old_log_probs).exp()
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages
    return -torch.min(surr1, surr2).mean()


class _ValueMetrics:
    """Accumulate counts and top-class confidence gaps, not minibatch means."""

    def __init__(self, device: torch.device) -> None:
        self.predictions = torch.zeros(3, device=device)
        self.correct = torch.zeros((), device=device)
        self.gaps = torch.zeros(10, device=device)

    @torch.no_grad()
    def add(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        confidence, predicted = logits.float().softmax(dim=-1).max(dim=-1)
        correct = (predicted == targets).float()
        self.predictions.scatter_add_(0, predicted, torch.ones_like(confidence))
        self.correct += correct.sum()
        bins = (confidence * self.gaps.numel()).long().clamp_max_(self.gaps.numel() - 1)
        self.gaps.scatter_add_(0, bins, confidence - correct)

    def result(self, group: dist.ProcessGroup | None = None) -> dict[str, float]:
        totals = torch.cat((self.predictions, self.correct.reshape(1), self.gaps))
        if group is not None:
            dist.all_reduce(totals, group=group)
        wins, draws, losses, correct, *gaps = totals.tolist()
        n = wins + draws + losses
        if not n:
            return {}
        return {
            "value_accuracy": correct / n,
            "value_ece": sum(map(abs, gaps)) / n,
            "frac_predicted_win": wins / n,
            "frac_predicted_draw": draws / n,
            "frac_predicted_loss": losses / n,
        }


def compute_value_metrics(
    value_logits: torch.Tensor, value_targets: torch.Tensor,
) -> dict[str, float]:
    """W/D/L accuracy, class frequencies and ten-bin expected calibration error."""
    metrics = _ValueMetrics(value_logits.device)
    metrics.add(value_logits, value_targets)
    return metrics.result()


@dataclass(frozen=True)
class KataGoPPOParams:
    learning_rate: float = 2e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95        # GAE lambda -- exposed as config, not hardcoded
    clip_epsilon: float = 0.2
    epochs_per_batch: int = 4
    batch_size: int = 256
    lambda_policy: float = 1.0
    lambda_value: float = 1.5
    lambda_score: float = 0.02
    lambda_entropy: float = 0.01
    score_normalization: float = SCORE_NORMALIZATION  # used by KataGoTrainingLoop to normalize targets
    grad_clip: float = 1.0
    use_amp: bool = False
    compile_mode: str | None = None    # None, "default", "reduce-overhead", "max-autotune"
    compile_dynamic: bool = True       # dynamic shapes — True for league/split-merge safety
    entropy_decay_epochs: int = 0    # R5: 0 = instant transition; >0 = linear decay
    score_blend_alpha: float = 0.0   # R2: 0.0 = pure WDL; >0 blends score_lead into GAE value
    use_terminated_for_gae: bool = True   # R1: correctness fix, False only for emergency rollback

    def __post_init__(self) -> None:
        for name in ("learning_rate", "gamma", "gae_lambda", "clip_epsilon",
                     "lambda_policy", "lambda_value", "lambda_score", "lambda_entropy",
                     "score_normalization", "grad_clip", "score_blend_alpha"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for name in ("lambda_policy", "lambda_value", "lambda_score", "lambda_entropy"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.score_normalization <= 0:
            raise ValueError("score_normalization must be > 0")
        if not 0 <= self.score_blend_alpha <= 1:
            raise ValueError("score_blend_alpha must be in [0, 1]")
        if self.entropy_decay_epochs < 0:
            raise ValueError("entropy_decay_epochs must be >= 0")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.epochs_per_batch <= 0:
            raise ValueError(f"epochs_per_batch must be > 0, got {self.epochs_per_batch}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in [0, 1], got {self.gae_lambda}")
        if self.clip_epsilon < 0.0:
            raise ValueError(f"clip_epsilon must be >= 0, got {self.clip_epsilon}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}")


# NOTE: Buffer memory at scale (128 steps x 512 envs):
# - legal_masks: 128 x 512 x 11259 x 1 byte = ~740 MB
# - observations: 128 x 512 x 50 x 9 x 9 x 4 bytes = ~1060 MB
# - other fields (7 x ~33 MB each): ~230 MB
# Total: ~2 GB CPU RAM (stored on CPU; mini-batches transferred to GPU).
# If CPU memory becomes the binding constraint, consider sparse
# legal_mask storage or regenerating masks from game state during update.


class KataGoRolloutBuffer:
    def __init__(self, num_envs: int, obs_shape: tuple[int, ...], action_space: int) -> None:
        self.num_envs = num_envs
        self.obs_shape = obs_shape
        self.action_space = action_space
        # Pre-allocate for up to _alloc_samples entries. Grows if needed.
        self._alloc_samples = 0
        self._write_offset = 0  # sample-level offset (not step count)
        self._step_count = 0
        self._storage: dict[str, torch.Tensor] = {}
        self._has_env_ids = False
        self._has_self_play = False
        self.alternating_perspective = False
        self.match_league_horizon = False
        # next_value_override is a per-transition bootstrap V passed through
        # to GAE. Default-NaN cells fall back to the values[t+1] shift; finite
        # cells inject a caller-supplied bootstrap (e.g. V(terminal_observation)
        # for truncated transitions). Lazy-allocated on first add() that
        # supplies the field.
        self._has_next_value_override = False

    def _ensure_capacity(self, n_samples: int) -> None:
        """Grow storage if needed to fit n_samples more entries."""
        needed = self._write_offset + n_samples
        if needed <= self._alloc_samples:
            return

        # Double capacity (minimum 512 * num_envs to avoid repeated reallocs)
        new_cap = max(needed * 2, 512 * self.num_envs)
        new_storage: dict[str, torch.Tensor] = {
            "observations": torch.empty(new_cap, *self.obs_shape),
            "actions": torch.empty(new_cap, dtype=torch.long),
            "log_probs": torch.empty(new_cap),
            "values": torch.empty(new_cap),
            "rewards": torch.empty(new_cap),
            "dones": torch.empty(new_cap, dtype=torch.bool),
            "terminated": torch.empty(new_cap, dtype=torch.bool),
            "legal_masks": torch.empty(new_cap, self.action_space, dtype=torch.bool),
            "value_categories": torch.empty(new_cap, dtype=torch.long),
            "score_targets": torch.empty(new_cap),
        }
        if self._has_env_ids:
            new_storage["env_ids"] = torch.empty(new_cap, dtype=torch.long)
        if self._has_self_play:
            new_storage["self_play"] = torch.empty(new_cap, dtype=torch.bool)
        if self._has_next_value_override:
            # NaN sentinel — GAE falls back to values[t+1] for any cell
            # the rollout did not explicitly populate.
            new_storage["next_value_override"] = torch.full(
                (new_cap,), float("nan"),
            )

        # Copy existing data
        if self._write_offset > 0:
            off = self._write_offset
            for key in new_storage:
                if key in self._storage:
                    new_storage[key][:off] = self._storage[key][:off]

        self._storage = new_storage
        self._alloc_samples = new_cap

    @property
    def size(self) -> int:
        return self._step_count

    def clear(self) -> None:
        self._write_offset = 0
        self._step_count = 0
        self._has_env_ids = False
        self._has_self_play = False
        self._has_next_value_override = False
        self.alternating_perspective = False
        self.match_league_horizon = False
        # Keep storage allocated for reuse — just reset the write head.
        # This avoids re-allocation every epoch.

    def add(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        terminated: torch.Tensor,
        legal_masks: torch.Tensor,
        value_categories: torch.Tensor,
        score_targets: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        next_value_override: torch.Tensor | None = None,
        self_play: torch.Tensor | None = None,
    ) -> None:
        """Add a timestep to the buffer.

        Args:
            score_targets: Pre-normalized score estimates in [-1, 1]. The caller
                (KataGoTrainingLoop) divides raw material difference by
                KataGoPPOParams.score_normalization before storing here.
                Raw scores can range from -200 to +200; without normalization,
                the MSE loss would dominate all other loss terms.
            next_value_override: optional per-transition bootstrap V used by GAE
                in place of values[t+1]. Use NaN for "no override" (default
                shift behavior); finite values inject the correct bootstrap
                where the default is wrong (e.g. V(terminal_observation) at
                truncation, with auto-reset).
            self_play: Boolean mask for split-merge rows that record every ply,
                rather than one learner turn per two plies. Omitted rows are
                historical. Bootstrap overrides must already be mover-relative.
        """
        if obs.ndim != len(self.obs_shape) + 1 or obs.shape[0] == 0:
            raise ValueError("observations must have a nonempty batch dimension")
        n = obs.shape[0]
        fields = {
            "observations": (obs, (n, *self.obs_shape)),
            "actions": (actions, (n,)), "log_probs": (log_probs, (n,)),
            "values": (values, (n,)), "rewards": (rewards, (n,)),
            "dones": (dones, (n,)), "terminated": (terminated, (n,)),
            "legal_masks": (legal_masks, (n, self.action_space)),
            "value_categories": (value_categories, (n,)), "score_targets": (score_targets, (n,)),
        }
        if env_ids is not None:
            fields["env_ids"] = (env_ids, (n,))
        if next_value_override is not None:
            fields["next_value_override"] = (next_value_override, (n,))
        if self_play is not None:
            if env_ids is None or self_play.dtype != torch.bool:
                raise ValueError("self_play requires env_ids and a boolean mask")
            fields["self_play"] = (self_play, (n,))
        for name, (tensor, expected_shape) in fields.items():
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {expected_shape}")
        if self._step_count and (env_ids is not None) != self._has_env_ids:
            raise ValueError("env_ids must be supplied consistently within a rollout")
        if env_ids is None and n != self.num_envs:
            raise ValueError("Partial environment batches require explicit env_ids")
        if env_ids is not None and ((env_ids < 0) | (env_ids >= self.num_envs)).any():
            raise ValueError("env_ids must index an existing environment")
        # Detach and move to CPU first — all validation below runs on CPU
        # tensors, avoiding implicit CUDA synchronization on the hot path.
        obs_cpu = obs.detach().cpu()
        actions_cpu = actions.detach().cpu()
        log_probs_cpu = log_probs.detach().cpu()
        values_cpu = values.detach().cpu()
        rewards_cpu = rewards.detach().cpu()
        dones_cpu = dones.detach().cpu()
        terminated_cpu = terminated.detach().cpu()

        # Guard: terminated must be a subset of dones
        if (terminated_cpu.bool() & ~dones_cpu.bool()).any():
            raise AssertionError(
                "terminated must be a subset of dones: every terminated position must also be done. "
                "Got terminated=True where dones=False — likely a call site passing the merged signal."
            )
        legal_masks_cpu = legal_masks.detach().cpu()
        value_cats_cpu = value_categories.detach().cpu()
        score_cpu = score_targets.detach().cpu()

        # Guard against invalid value categories
        valid_cats = {-1, 0, 1, 2}
        unique_cats = set(value_cats_cpu.unique().tolist())
        invalid = unique_cats - valid_cats
        if invalid:
            raise ValueError(
                f"value_categories contains invalid values {invalid}. "
                f"Expected only {{-1=ignore, 0=W, 1=D, 2=L}}."
            )

        # Guard: NaN score targets are no longer valid
        if score_cpu.isnan().any():
            raise ValueError(
                "score_targets contains NaN. With per-step material balance, "
                "all targets should be real-valued."
            )

        # Guard against unnormalized score targets
        abs_max = score_cpu.abs().max()
        if abs_max > 3.5:
            raise ValueError(
                f"score_targets appear unnormalized: max abs value = "
                f"{abs_max.item():.1f}. "
                f"Expected in [-1.7, +1.7] typical, theoretical max 2.58 (guard 3.5)."
            )

        n = obs_cpu.shape[0]

        # Track env_ids presence on first add
        if self._step_count == 0 and env_ids is not None:
            self._has_env_ids = True

        # Track next_value_override presence on first add that supplies it
        if next_value_override is not None:
            self._has_next_value_override = True

        self._ensure_capacity(n)
        off = self._write_offset

        self._storage["observations"][off:off + n] = obs_cpu
        self._storage["actions"][off:off + n] = actions_cpu
        self._storage["log_probs"][off:off + n] = log_probs_cpu
        self._storage["values"][off:off + n] = values_cpu
        self._storage["rewards"][off:off + n] = rewards_cpu
        self._storage["dones"][off:off + n] = dones_cpu
        self._storage["terminated"][off:off + n] = terminated_cpu
        self._storage["legal_masks"][off:off + n] = legal_masks_cpu
        self._storage["value_categories"][off:off + n] = value_cats_cpu
        self._storage["score_targets"][off:off + n] = score_cpu
        if env_ids is not None:
            if "env_ids" not in self._storage:
                # Late init — first add didn't have env_ids but a later one does
                self._storage["env_ids"] = torch.empty(self._alloc_samples, dtype=torch.long)
            self._storage["env_ids"][off:off + n] = env_ids.detach().cpu()

        if self_play is not None:
            if not self._has_self_play:
                if "self_play" not in self._storage:
                    self._storage["self_play"] = torch.empty(self._alloc_samples, dtype=torch.bool)
                # The first direct game may start partway through a reused buffer.
                self._storage["self_play"][:off] = False
                self._has_self_play = True
            self._storage["self_play"][off:off + n] = self_play.detach().cpu()
        elif self._has_self_play:
            self._storage["self_play"][off:off + n] = False

        if next_value_override is not None:
            if "next_value_override" not in self._storage:
                # Late init — first add didn't supply override but this one does.
                # NaN sentinel for any cells the caller has not (yet) populated.
                self._storage["next_value_override"] = torch.full(
                    (self._alloc_samples,), float("nan"),
                )
                self._has_next_value_override = True
            self._storage["next_value_override"][off:off + n] = (
                next_value_override.detach().cpu().to(torch.float32)
            )
        elif "next_value_override" in self._storage:
            # Override schema is active but this call does not supply one.
            # Stamp NaN so downstream GAE falls back to values[t+1] for these
            # rows. Without this, stale cells from a prior epoch (after clear)
            # could leak into the current epoch's GAE bootstrap.
            self._storage["next_value_override"][off:off + n] = float("nan")

        self._write_offset = off + n
        self._step_count += 1

    def fill_alternating_perspective_overrides(self, *, match_league_horizon: bool = False) -> None:
        """Full-grid self-play: every Shogi ply alternates side, so
        ``values[t+1]`` (the default GAE bootstrap) is in the opponent's
        frame, not the mover-of-step-t frame. For each non-terminal continuing
        transition where the caller has not already supplied an override
        (e.g. a truncation override from the rollout), set
        ``next_value_override[t, n] = -values[t+1, n]``.

        With match_league_horizon, two plies share one league turn's gamma
        and lambda. Otherwise keep the original per-ply discounts. Split-merge
        rollouts use their per-transition self_play mask instead.

        Must be called after the rollout loop completes and before
        ``KataGoPPOAlgorithm.update``.
        """
        if self._has_env_ids:
            return
        self.alternating_perspective = True
        self.match_league_horizon = match_league_horizon
        T = self._step_count
        if T <= 1:
            return  # no t+1 to read from
        N = self.num_envs
        if self._write_offset != T * N:
            return  # buffer is not in (T, N) flat layout
        self._has_next_value_override = True
        if "next_value_override" not in self._storage:
            self._storage["next_value_override"] = torch.full(
                (self._alloc_samples,), float("nan"),
            )
            self._has_next_value_override = True

        sl = slice(0, T * N)
        override = self._storage["next_value_override"][sl].view(T, N)
        values = self._storage["values"][sl].view(T, N)
        terminated = self._storage["terminated"][sl].view(T, N).bool()

        # Only fill cells the caller has not already populated. Iterate t in
        # range(T-1): the last step's bootstrap comes from the next_value
        # parameter passed into update() — handled by the caller.
        for t in range(T - 1):
            unfilled = torch.isnan(override[t])
            non_terminal = ~terminated[t]
            target = unfilled & non_terminal
            if target.any():
                override[t, target] = -values[t + 1, target]

    def flatten(self) -> dict[str, torch.Tensor]:
        if self._step_count == 0:
            raise ValueError(
                "Cannot flatten an empty buffer. Call add() at least once before flatten()."
            )
        off = self._write_offset
        result = {
            "observations": self._storage["observations"][:off].reshape(-1, *self.obs_shape),
            "actions": self._storage["actions"][:off].reshape(-1),
            "log_probs": self._storage["log_probs"][:off].reshape(-1),
            "values": self._storage["values"][:off].reshape(-1),
            "rewards": self._storage["rewards"][:off].reshape(-1),
            "dones": self._storage["dones"][:off].reshape(-1),
            "terminated": self._storage["terminated"][:off].reshape(-1),
            "legal_masks": self._storage["legal_masks"][:off].reshape(-1, self.action_space),
            "value_categories": self._storage["value_categories"][:off].reshape(-1),
            "score_targets": self._storage["score_targets"][:off].reshape(-1),
        }
        if self._has_env_ids and "env_ids" in self._storage:
            result["env_ids"] = self._storage["env_ids"][:off].reshape(-1)
        if self._has_self_play:
            result["self_play"] = self._storage["self_play"][:off]
        if self._has_next_value_override and "next_value_override" in self._storage:
            result["next_value_override"] = (
                self._storage["next_value_override"][:off].reshape(-1)
            )
        return result


class KataGoPPOAlgorithm:
    def __init__(
        self,
        params: KataGoPPOParams,
        model: KataGoBaseModel,
        forward_model: torch.nn.Module | None = None,
        warmup_epochs: int = 0,
        warmup_entropy: float = 0.05,
    ) -> None:
        """Create a KataGo PPO algorithm.

        Args:
            params: Frozen hyperparameters.
            model: The unwrapped base model (used for optimizer and grad clipping).
            forward_model: The model used for forward passes. Pass the DataParallel
                wrapper here if using multi-GPU. If None, defaults to `model`.
                Convention: ``base_model = model.module if hasattr(...) else model``,
                then ``KataGoPPOAlgorithm(params, base_model, forward_model=model)``.
            warmup_epochs: Number of RL epochs with elevated entropy after SL.
            warmup_entropy: Entropy coefficient during warmup period.
        """
        self.params = params
        self.model = model
        self.forward_model = forward_model or model

        # Compile + grad clipping requires forward_model and model to share parameters.
        # Unwrap DataParallel/DDP if present to compare underlying modules.
        # Note: callers must NOT pass pre-compiled models here — torch.compile
        # wrapping happens below.  OptimizedModule uses _orig_mod, not .module,
        # so it would not be unwrapped by this check.
        fm_base = self.forward_model.module if hasattr(self.forward_model, "module") else self.forward_model
        m_base = self.model.module if hasattr(self.model, "module") else self.model
        assert fm_base is m_base, (
            "forward_model and model must share parameters — "
            "compile + grad clipping requires this"
        )

        # A policy must have identical normalization in collection and updates.
        # Eval mode freezes BatchNorm statistics; autograd remains enabled for
        # gradient updates, including BN affine parameters.
        _log = logging.getLogger(__name__)
        self.forward_model.eval()
        self._batch_norms = [
            layer for layer in self.model.modules()
            if isinstance(layer, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)) and layer.track_running_stats
        ]
        self.compiled_model: Callable[..., Any] | None = None
        if self.params.compile_mode is not None:
            if self.params.compile_mode == "reduce-overhead" and self.params.compile_dynamic:
                _log.warning(
                    "compile_mode='reduce-overhead' with compile_dynamic=True disables "
                    "CUDA graph capture; use compile_dynamic=False for fixed batches."
                )
            self.compiled_model = torch.compile(
                self.forward_model, mode=self.params.compile_mode,
                dynamic=self.params.compile_dynamic,
            )
            _log.info("torch.compile active: mode=%s", self.params.compile_mode)

        # CUDA event timing — records event pairs during forward passes and GAE.
        # Events are accumulated without synchronization during the hot loop.
        # Call flush_timings() to read elapsed times (triggers one sync).
        # Lifecycle: select_actions_forward_ms accumulates during rollout,
        # update_forward_backward_ms and gae_ms accumulate during update().
        # All lists are cleared at the start of each update() call.
        self._timing_events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
            "select_actions_forward_ms": [],
            "update_forward_backward_ms": [],
            "gae_ms": [],
        }
        self.timings: dict[str, list[float]] = {
            "select_actions_forward_ms": [],
            "update_forward_backward_ms": [],
            "gae_ms": [],
        }

        # Configure AMP inside the model's forward() so inductor can fuse
        # dtype casts with the first conv/BN ops.
        device = next(model.parameters()).device
        if hasattr(model, "configure_amp"):
            amp_dtype, amp_device_type = _amp_dtype_and_device(params.use_amp, device)
            model.configure_amp(
                enabled=params.use_amp, dtype=amp_dtype, device_type=amp_device_type,
            )
            # Freeze AMP config after compile + configure — changing _amp_*
            # attributes after torch.compile triggers silent recompilation.
            if self.compiled_model is not None:
                model._amp_frozen = True

        self.optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
        self.scaler = GradScaler(enabled=params.use_amp and device.type == "cuda")
        self.warmup_epochs = warmup_epochs
        self.warmup_entropy = warmup_entropy
        self.current_entropy_coeff = params.lambda_entropy

    @torch.no_grad()
    def _refresh_normalization(self, actor_obs: torch.Tensor) -> None:
        """Update running statistics once between policies, never inside a PPO ratio."""
        # Use a shuffled actor minibatch, not delayed critic observations. Leave
        # dropout and other layers in inference mode and avoid compiling a second graph.
        for layer in self._batch_norms:
            layer.train()
        try:
            self.model(actor_obs)
        finally:
            for layer in self._batch_norms:
                layer.eval()

    def get_entropy_coeff(self, epoch: int) -> float:
        """Return the entropy coefficient for the current epoch.

        During warmup: elevated entropy to soften overconfident SL policy.
        After warmup: linear decay from warmup_entropy to lambda_entropy
        over entropy_decay_epochs (0 = instant transition).
        """
        if epoch < self.warmup_epochs:
            return self.warmup_entropy
        decay_epochs = self.params.entropy_decay_epochs
        if decay_epochs <= 0:
            return self.params.lambda_entropy
        elapsed = epoch - self.warmup_epochs
        if elapsed >= decay_epochs:
            return self.params.lambda_entropy
        t = elapsed / decay_epochs
        return self.warmup_entropy + t * (self.params.lambda_entropy - self.warmup_entropy)

    def _all_ranks_true(self, condition: torch.Tensor) -> bool:
        valid = condition.to(dtype=torch.int32)
        if isinstance(self.forward_model, DistributedDataParallel):
            dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=self.forward_model.process_group)
        return bool(valid)

    def _require_update_condition(self, condition: torch.Tensor, message: str) -> None:
        """Fail all DDP ranks before backward if any rank has invalid data."""
        if not self._all_ranks_true(condition):
            raise RuntimeError(message)

    def _require_finite(self, tensor: torch.Tensor, name: str) -> None:
        self._require_update_condition(
            torch.isfinite(tensor).all(), f"Non-finite {name}; optimizer step aborted",
        )

    def flush_timings(self) -> None:
        """Convert accumulated CUDA event pairs to elapsed-time floats.

        Calls elapsed_time() on each event pair, which implicitly waits for
        both events to complete. This is the ONLY synchronization point —
        no torch.cuda.synchronize() is called during recording.

        Call this after update() returns to populate self.timings with ms values.
        """
        for key, event_pairs in self._timing_events.items():
            self.timings[key] = [
                start.elapsed_time(end) for start, end in event_pairs
            ]
            event_pairs.clear()

    @staticmethod
    def scalar_value(value_logits: torch.Tensor) -> torch.Tensor:
        """Project W/D/L logits to scalar value: P(W) - P(L).

        Used by both select_actions (rollout) and bootstrap (GAE).
        Centralised here so the formula can't diverge between the two call sites.
        """
        value_probs = F.softmax(value_logits, dim=-1)
        return value_probs[:, 0] - value_probs[:, 2]

    @torch.no_grad()
    def select_actions(
        self, obs: torch.Tensor, legal_masks: torch.Tensor,
        value_adapter: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collect actions using the same eval-mode policy used for gradients."""
        device = next(self.model.parameters()).device
        self.forward_model.eval()
        model = self.compiled_model if self.compiled_model is not None else self.forward_model
        try:
            # Record CUDA events around forward pass only (not the legal mask guard,
            # which includes a CPU-syncing .nonzero() call — see spec hazard H8).
            # Pin both events to the same stream explicitly so DDP/NCCL stream
            # switches between start and end don't silently mis-pair them.
            if device.type == "cuda":
                _sa_stream = torch.cuda.current_stream(device)
                _sa_start = torch.cuda.Event(enable_timing=True)
                _sa_end = torch.cuda.Event(enable_timing=True)
                _sa_start.record(_sa_stream)

            output = model(obs)

            if device.type == "cuda":
                _sa_end.record(_sa_stream)
                # Do NOT synchronize here — events are read lazily in flush_timings()
                self._timing_events["select_actions_forward_ms"].append((_sa_start, _sa_end))

            # Guard: no env should have zero legal actions
            legal_counts = legal_masks.sum(dim=-1)
            if (legal_counts == 0).any():
                zero_envs = (legal_counts == 0).nonzero(as_tuple=True)[0].tolist()
                raise RuntimeError(
                    f"Environments {zero_envs} have zero legal actions — "
                    f"all-False legal mask would produce NaN"
                )

            # Flatten spatial policy to (B, 11259), apply mask
            flat_logits = output.policy_logits.reshape(obs.shape[0], -1)
            dist = masked_categorical(flat_logits, legal_masks)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)

            # Scalar value for GAE — uses blended projection when adapter provided
            if value_adapter is not None:
                scalar_values = value_adapter.scalar_value_blended(
                    output.value_logits, output.score_lead,
                )
            else:
                scalar_values = self.scalar_value(output.value_logits)

            return actions, log_probs, scalar_values
        finally:
            self.forward_model.eval()

    def update(
        self,
        buffer: KataGoRolloutBuffer,
        next_values: torch.Tensor,
        value_adapter: MultiHeadValueAdapter | None = None,
        heartbeat_fn: Any | None = None,
        critic_batch: GameOutcomeBatch | None = None,
    ) -> dict[str, float]:
        """Update the actor rollout and optional completed-game value targets.

        Historical critic observations enter only W/D/L cross-entropy. Actor
        actions, likelihoods, advantages and score targets always come from
        the current rollout. A supplied critic batch replaces rollout W/D/L
        labels, including when that batch is explicitly empty.
        """
        from keisei.training.gae import compute_gae  # noqa: PLC0415 — local import for circular-import safety

        self.forward_model.eval()

        # Clear update-phase timing events from previous cycle.
        # Do NOT clear select_actions_forward_ms — those accumulate during rollout
        # and must survive until flush_timings() is called after update() returns.
        self._timing_events["update_forward_backward_ms"].clear()
        self._timing_events["gae_ms"].clear()

        device = next(self.model.parameters()).device
        group = self.forward_model.process_group if isinstance(self.forward_model, DistributedDataParallel) else None
        world_size = dist.get_world_size(group) if group is not None else 1
        if group is not None:
            # Every rank must enter the same number of forwards, backwards and
            # validation collectives. Coordinate before flatten can reject an
            # empty rank independently, and before any minibatch enters DDP.
            schedule = torch.tensor(
                [buffer._write_offset, self.params.batch_size, self.params.epochs_per_batch,
                 int(self.scaler.is_enabled())], device=device, dtype=torch.int64,
            )
            schedules = [torch.empty_like(schedule) for _ in range(world_size)]
            dist.all_gather(schedules, schedule, group=group)
            if any(int(other[0]) == 0 for other in schedules):
                raise ValueError("DDP requires nonempty rollouts on every rank")
            if any(not torch.equal(other, schedule) for other in schedules):
                raise ValueError("DDP requires equal rollout sample counts and update schedules across ranks")

        data = buffer.flatten()
        # Every DDP rank performs the same validation collectives, even when
        # its completed-game batch is empty or absent. Validate before any
        # forward so one malformed local batch cannot strand other ranks.
        critic_shape_valid = critic_batch is None or (
            critic_batch.observations.ndim == len(buffer.obs_shape) + 1
            and tuple(critic_batch.observations.shape[1:]) == buffer.obs_shape
            and torch.is_floating_point(critic_batch.observations)
            and critic_batch.value_categories.shape == (critic_batch.observations.shape[0],)
            and critic_batch.value_categories.dtype == torch.long
        )
        self._require_update_condition(
            torch.tensor(critic_shape_valid, device=device),
            "Invalid completed-game critic batch shapes or dtypes",
        )
        critic_observations = None
        critic_categories = None
        critic_count = 0
        critic_finite = torch.tensor(True, device=device)
        critic_labels_valid = torch.tensor(True, device=device)
        if critic_batch is not None:
            critic_observations = critic_batch.observations.detach().cpu()
            critic_categories = critic_batch.value_categories.detach().cpu()
            critic_count = critic_observations.shape[0]
            critic_finite = torch.isfinite(critic_observations).all().to(device)
            critic_labels_valid = ((critic_categories >= 0) & (critic_categories <= 2)).all().to(device)
        self._require_update_condition(critic_finite, "Non-finite completed-game critic observations")
        self._require_update_condition(critic_labels_valid, "Invalid completed-game critic value categories")

        T = buffer.size
        N = buffer.num_envs
        total_samples = data["rewards"].numel()

        gae_dones_key = "terminated" if self.params.use_terminated_for_gae else "dones"

        # GAE computation — runs on CPU (buffer stores data on CPU).
        # Force float32 for GAE inputs: under AMP, value estimates may be
        # fp16/bf16, but the recursive temporal accumulation in GAE loses
        # significant precision in reduced formats over T≈128 steps.
        next_values_cpu = next_values.detach().float().cpu()

        if "env_ids" not in data and total_samples == T * N:
            # Vectorized path: batched GAE over (T, N) grid
            trace_sign = -1.0 if buffer.alternating_perspective else 1.0
            gamma, lam = self.params.gamma, self.params.gae_lambda
            if buffer.match_league_horizon:
                gamma, lam = math.sqrt(gamma), math.sqrt(lam)
            rewards_2d = data["rewards"].reshape(T, N).float()
            values_2d = data["values"].reshape(T, N).float()
            terminated_2d = data[gae_dones_key].reshape(T, N)
            # Per-cell bootstrap override (e.g. V(terminal_observation) for
            # truncations with auto-reset). Caller-supplied via buffer.add();
            # NaN cells fall back to the values[t+1] shift.
            override_2d: torch.Tensor | None = None
            if "next_value_override" in data:
                override_2d = data["next_value_override"].reshape(T, N).float()

            if device.type == "cuda":
                _gae_stream = torch.cuda.current_stream(device)
                _gae_start = torch.cuda.Event(enable_timing=True)
                _gae_end = torch.cuda.Event(enable_timing=True)
                _gae_start.record(_gae_stream)

            if device.type == "cuda":
                # GPU path: move buffer tensors to GPU, compute GAE there, return to CPU.
                # next_values is already on GPU (from bootstrap forward pass).
                # .detach() ensures no gradient graph leaks through GAE.
                # Memory: ~3 MB for T=128, N=512 (negligible on 4060/H200).
                advantages = compute_gae_gpu(
                    rewards_2d.to(device), values_2d.to(device),
                    terminated_2d.to(device), next_values.detach().float(),
                    gamma=gamma, lam=lam,
                    trace_dones=data["dones"].reshape(T, N).to(device), trace_sign=trace_sign,
                    next_value_override=(
                        override_2d.to(device) if override_2d is not None else None
                    ),
                ).reshape(-1).cpu()
            else:
                advantages = compute_gae(
                    rewards_2d, values_2d, terminated_2d,
                    next_values_cpu, gamma=gamma, lam=lam,
                    trace_dones=data["dones"].reshape(T, N), trace_sign=trace_sign,
                    next_value_override=override_2d,
                ).reshape(-1)

            if device.type == "cuda":
                _gae_end.record(_gae_stream)
                self._timing_events["gae_ms"].append((_gae_start, _gae_end))
        elif "env_ids" in data:
            # Per-env GAE for split-merge mode: partition by env via argsort
            # (O(N log N)) instead of per-env boolean indexing (O(envs × N)).
            from keisei.training.gae import compute_gae_padded

            env_ids = data["env_ids"]

            # Single sort partitions all envs; stable=True preserves temporal order.
            sort_idx = torch.argsort(env_ids, stable=True)
            sorted_ids = env_ids[sort_idx]
            unique_envs, counts = sorted_ids.unique_consecutive(return_counts=True)
            env_lengths = counts.tolist()
            splits = torch.split(sort_idx, env_lengths)

            N_env = len(unique_envs)
            max_T = max(env_lengths)

            rewards_pad = torch.zeros(max_T, N_env)
            values_pad = torch.zeros(max_T, N_env)
            trace_dones_pad = torch.ones(max_T, N_env, dtype=torch.bool)
            terminated_pad = torch.ones(max_T, N_env)  # padding = done to zero GAE
            self_play_pad = torch.zeros_like(trace_dones_pad) if "self_play" in data else None

            # Per-cell bootstrap override (e.g. V(terminal_observation) for
            # truncated finalized transitions). Padded layout — NaN sentinel
            # in unfilled cells (including padding) so GAE falls back to the
            # default next_vals there.
            override_pad: torch.Tensor | None = None
            if "next_value_override" in data:
                override_pad = torch.full((max_T, N_env), float("nan"))

            if unique_envs.max() >= next_values_cpu.shape[0]:
                raise IndexError(
                    f"env_id {unique_envs.max().item()} >= next_values size "
                    f"{next_values_cpu.shape[0]}"
                )
            nv = next_values_cpu[unique_envs]
            for i, idx in enumerate(splits):
                L = env_lengths[i]
                rewards_pad[:L, i] = data["rewards"][idx]
                values_pad[:L, i] = data["values"][idx]
                terminated_pad[:L, i] = data[gae_dones_key][idx]
                trace_dones_pad[:L, i] = data["dones"][idx]
                if self_play_pad is not None:
                    self_play_pad[:L, i] = data["self_play"][idx]
                if override_pad is not None:
                    override_pad[:L, i] = data["next_value_override"][idx].float()

            if device.type == "cuda":
                from keisei.training.gae import compute_gae_padded_gpu
                padded_adv = compute_gae_padded_gpu(
                    rewards_pad.to(device), values_pad.to(device),
                    terminated_pad.to(device), nv.to(device),
                    counts, gamma=self.params.gamma, lam=self.params.gae_lambda,
                    trace_dones=trace_dones_pad.to(device),
                    self_play=self_play_pad.to(device) if self_play_pad is not None else None,
                    next_value_override=(
                        override_pad.to(device) if override_pad is not None else None
                    ),
                ).cpu()
            else:
                padded_adv = compute_gae_padded(
                    rewards_pad, values_pad, terminated_pad, nv, counts,
                    gamma=self.params.gamma, lam=self.params.gae_lambda,
                    trace_dones=trace_dones_pad, self_play=self_play_pad,
                    next_value_override=override_pad,
                )

            advantages = torch.zeros(total_samples)
            for i, idx in enumerate(splits):
                L = env_lengths[i]
                advantages[idx] = padded_adv[:L, i]
        else:
            raise ValueError("Partial rollouts require env_ids for per-environment GAE")

        batch_size = min(self.params.batch_size, total_samples)

        amp_dtype, autocast_device = _amp_dtype_and_device(self.params.use_amp, device)

        # Keep rollout allocations on the consumer stream. CUDA caches blocks
        # per stream, so rotating through a new stream each epoch can strand
        # hundreds of MB per update. Avoid a second full pinned host copy too.
        gpu_obs = data["observations"].to(device, non_blocking=True)
        gpu_legal_masks = data["legal_masks"].to(device, non_blocking=True)

        # V + unnormalized GAE is the lambda-return. Preserve sufficient
        # statistics so distributed explained variance uses the global mean.
        residuals = advantages.double()
        returns = data["values"] + residuals
        moments = torch.stack((
            returns.sum(), torch.dot(returns, returns),
            residuals.sum(), torch.dot(residuals, residuals),
        )).to(device)
        del residuals, returns

        # Normalize on CPU before transferring the advantages.
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Small tensors — transfer on default stream (fast, not worth a separate stream)
        gpu_actions = data["actions"].to(device, non_blocking=True)
        gpu_old_log_probs = data["log_probs"].to(device, non_blocking=True)
        gpu_advantages = advantages.to(device, non_blocking=True)
        gpu_value_cats = data["value_categories"].to(device, non_blocking=True)
        gpu_score_targets = data["score_targets"].to(device, non_blocking=True)

        # --- Optimization: accumulate losses as GPU tensors ---
        # Previously 5x .item() per mini-batch = 2560 CPU-GPU syncs per update.
        # Now we accumulate on GPU and read once at the end.
        acc_policy_loss = torch.tensor(0.0, device=device)
        acc_value_loss = torch.tensor(0.0, device=device)
        acc_score_loss = torch.tensor(0.0, device=device)
        acc_entropy = torch.tensor(0.0, device=device)
        acc_grad_norm = torch.tensor(0.0, device=device)
        num_updates = 0
        acc_kl = torch.zeros((), device=device)
        acc_clipped = torch.zeros((), device=device)
        actor_rows = 0
        labelled_rows = torch.zeros((), device=device)
        value_metrics = _ValueMetrics(device)
        adapter = value_adapter or MultiHeadValueAdapter(self.params.lambda_value, self.params.lambda_score)

        actor_batches = (total_samples + batch_size - 1) // batch_size
        for _ in range(self.params.epochs_per_batch):
            indices = torch.randperm(total_samples, device=device)
            # Balance all completed observations over the existing actor
            # schedule. Different ranks may have different critic counts,
            # but never perform extra DDP forwards or backwards for them.
            critic_splits = torch.tensor_split(torch.randperm(critic_count), actor_batches)
            for batch_index, start in enumerate(range(0, total_samples, batch_size)):
                end = min(start + batch_size, total_samples)
                idx = indices[start:end]

                # GPU-to-GPU gather — no PCIe transfer
                batch_obs = gpu_obs[idx]
                batch_actions = gpu_actions[idx]
                batch_old_log_probs = gpu_old_log_probs[idx]
                batch_advantages = gpu_advantages[idx]
                batch_legal_masks = gpu_legal_masks[idx]
                batch_value_cats = gpu_value_cats[idx]
                batch_score_targets = gpu_score_targets[idx]
                forward_obs = batch_obs
                if critic_observations is not None and critic_categories is not None:
                    critic_idx = critic_splits[batch_index]
                    batch_value_cats = critic_categories[critic_idx].to(device)
                    if critic_idx.numel():
                        critic_obs = critic_observations[critic_idx].to(device=device, dtype=batch_obs.dtype)
                        forward_obs = torch.cat([batch_obs, critic_obs], dim=0)

                if device.type == "cuda":
                    _fb_stream = torch.cuda.current_stream(device)
                    _fb_start = torch.cuda.Event(enable_timing=True)
                    _fb_end = torch.cuda.Event(enable_timing=True)
                    _fb_start.record(_fb_stream)

                with autocast(device_type=autocast_device, dtype=amp_dtype, enabled=self.params.use_amp):
                    # Freeze normalization while retaining the gradient graph.
                    if self.compiled_model is not None:
                        output = self.compiled_model(forward_obs)
                    else:
                        output = self.forward_model(forward_obs)

                    actor_count = batch_obs.shape[0]
                    value_logits = (
                        output.value_logits[actor_count:]
                        if critic_batch is not None else output.value_logits
                    )
                    score_predictions = output.score_lead[:actor_count]

                    # Policy loss (clipped surrogate)
                    flat_logits = output.policy_logits[:actor_count].reshape(actor_count, -1)

                    # Coordinate failures before any rank enters backward.
                    self._require_finite(flat_logits, "raw policy logits")

                    # Guard: no sample in the batch should have an all-False legal mask.
                    # This mirrors the guard in select_actions — an all-illegal mask
                    # would produce all-NaN from log_softmax(-inf) and silently corrupt the loss.
                    self._require_update_condition(
                        batch_legal_masks.any(dim=-1).all(),
                        "Batch contains samples with zero legal actions in update(). "
                        "Check that terminal-state masks are not stored in the buffer.",
                    )

                    distribution = masked_categorical(flat_logits, batch_legal_masks)
                    new_log_probs = distribution.log_prob(batch_actions)
                    policy_loss = ppo_clip_loss(
                        new_log_probs, batch_old_log_probs,
                        batch_advantages, self.params.clip_epsilon,
                    )
                    # Categorical.entropy clamps illegal -inf logits to the
                    # float32 minimum. Loss scaling can overflow its backward
                    # multiplier, yielding 0 * inf through softmax. Zero those
                    # entries before multiplying so illegal actions have zero
                    # contribution in both forward and scaled backward.
                    entropy_logits = distribution.logits.masked_fill(~batch_legal_masks, 0.0)
                    entropy = -(distribution.probs * entropy_logits).sum(dim=-1).mean()

                    value_loss, score_loss = adapter.loss_components(
                        value_logits, batch_value_cats, score_predictions, batch_score_targets,
                    )
                    value_score_loss = adapter.lambda_value * value_loss + adapter.lambda_score * score_loss

                    # Combined loss
                    loss = (
                        self.params.lambda_policy * policy_loss
                        + value_score_loss
                        - self.current_entropy_coeff * entropy
                    )

                self._require_finite(loss, "PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.params.grad_clip, error_if_nonfinite=False,
                )
                if not self._all_ranks_true(torch.isfinite(grad_norm)):
                    if not self.scaler.is_enabled():
                        raise RuntimeError("Non-finite PPO gradients; optimizer step aborted")
                    # A finite forward loss can overflow scaled FP16 backward.
                    # Skip on every rank and lower the scale together; do not
                    # let a rank with finite local gradients step independently.
                    self.optimizer.zero_grad(set_to_none=True)
                    scaler_state = self.scaler.state_dict()
                    scaler_state["_growth_tracker"] = 0
                    self.scaler.load_state_dict(scaler_state)
                    self.scaler.update(
                        new_scale=self.scaler.get_scale() * self.scaler.get_backoff_factor(),
                    )
                    continue
                self.scaler.step(self.optimizer)
                self.scaler.update()

                if device.type == "cuda":
                    # Note: under DDP, NCCL allreduce runs on a separate stream
                    # overlapped with compute. This timer captures compute-stream
                    # time only, not communication. To include NCCL time, a
                    # torch.cuda.synchronize() would be needed here, but that
                    # would defeat the zero-sync timing design.
                    _fb_end.record(_fb_stream)
                    self._timing_events["update_forward_backward_ms"].append((_fb_start, _fb_end))

                # Accumulate on GPU — no .item() sync per mini-batch
                actor_rows += actor_count
                acc_policy_loss += policy_loss.detach() * actor_count
                acc_score_loss += score_loss.detach() * actor_count
                acc_entropy += entropy.detach() * actor_count
                log_ratio = new_log_probs.detach() - batch_old_log_probs
                ratio_delta = log_ratio.expm1()
                acc_kl += (ratio_delta - log_ratio).sum()
                acc_clipped += (ratio_delta.abs() > self.params.clip_epsilon).sum()
                if adapter.lambda_value:
                    labelled = batch_value_cats >= 0
                    count = labelled.sum()
                    labelled_rows += count
                    acc_value_loss += value_loss.detach() * count
                    value_metrics.add(value_logits.detach()[labelled], batch_value_cats[labelled])
                acc_grad_norm += (
                    grad_norm.detach()
                    if isinstance(grad_norm, torch.Tensor)
                    else torch.tensor(float(grad_norm), device=device)
                )
                num_updates += 1

                if heartbeat_fn is not None:
                    heartbeat_fn()

        if num_updates and self._batch_norms:
            self._refresh_normalization(gpu_obs[indices[:batch_size]])

        # Free GPU copies of the dataset now that the epoch loop is done
        del gpu_obs, gpu_actions, gpu_old_log_probs, gpu_advantages
        del gpu_legal_masks, gpu_value_cats, gpu_score_targets

        buffer.clear()

        sums = torch.stack((
            acc_policy_loss, acc_value_loss, acc_score_loss, acc_entropy, acc_grad_norm,
            acc_kl, acc_clipped, labelled_rows,
        ))
        if group is not None:
            dist.all_reduce(sums, group=group)
            dist.all_reduce(moments, group=group)
            # Actor schedule and rejected optimizer steps are synchronized across ranks.
            actor_rows *= world_size
            total_samples *= world_size
            num_updates *= world_size
        policy, value, score, entropy_sum, grad, kl, clipped, labels = sums.tolist()
        denom = max(actor_rows, 1)
        metrics = {
            "policy_loss": policy / denom,
            "value_loss": value / max(labels, 1),
            "score_loss": score / denom,
            "entropy": entropy_sum / denom,
            "gradient_norm": grad / max(num_updates, 1),
            "approx_kl": kl / denom,
            "clip_fraction": clipped / denom,
        }
        ret, ret_sq, adv, adv_sq = moments.tolist()
        total_variation = ret_sq - ret * ret / total_samples
        if total_variation > 0:
            metrics["explained_variance"] = 1 - max(0.0, adv_sq - adv * adv / total_samples) / total_variation
        metrics.update(value_metrics.result(group))

        self.forward_model.eval()
        return metrics
