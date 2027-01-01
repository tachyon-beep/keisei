"""Generalized Advantage Estimation — shared utility for PPO variants."""

from __future__ import annotations

import math

import torch


def _validate_shapes(
    rewards: torch.Tensor, values: torch.Tensor, terminated: torch.Tensor,
    next_value: torch.Tensor, override: torch.Tensor | None, trace_dones: torch.Tensor,
) -> None:
    if rewards.ndim not in (1, 2):
        raise ValueError("GAE expects (T,) or (T, N) rewards")
    for name, tensor in (("values", values), ("terminated", terminated),
                         ("next_value_override", override), ("trace_dones", trace_dones)):
        if tensor is not None and tensor.shape != rewards.shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} must match rewards {tuple(rewards.shape)}")
    expected = rewards.shape[1:]
    if next_value.shape != expected:
        raise ValueError(f"next_value shape {tuple(next_value.shape)} must be {tuple(expected)}")


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    lam: float,
    next_value_override: torch.Tensor | None = None,
    trace_dones: torch.Tensor | None = None,
    trace_sign: float = 1.0,
) -> torch.Tensor:
    """Compute GAE advantages for one or many environments.

    Supports both 1D (single env) and 2D (batched) inputs:
      - 1D: rewards (T,), values (T,), terminated (T,), next_value scalar
      - 2D: rewards (T, N), values (T, N), terminated (T, N), next_value (N,)

    Args:
        rewards: per-step rewards
        values: value estimates at each step
        terminated: True only for genuinely terminal episodes (not truncated).
            Truncated episodes bootstrap from V(s_next) instead of zeroing it.
        next_value: value estimate(s) for the state after the last step
        gamma: discount factor
        lam: GAE lambda (bias-variance tradeoff)
        trace_dones: Episode boundaries, including truncation. Stops recursive
            advantages across resets without suppressing terminal-state bootstrap.
            Defaults to terminated for trajectories without truncation.
        trace_sign: -1 for alternating-player trajectories, +1 for one perspective.
            Bootstrap overrides must already use the current transition's perspective.
        next_value_override: optional per-step bootstrap override, same shape
            as ``rewards``. Finite cells replace the default bootstrap (which
            is ``values[t+1]`` for ``t < T-1`` and ``next_value`` at ``t = T-1``).
            NaN cells fall back to the default. Used to inject the correct
            bootstrap when the default ``values[t+1]`` is wrong (e.g. truncation
            with auto-reset, two-player perspective alternation).

    Returns:
        Advantage estimates, same shape as rewards. Always non-differentiable —
        GAE produces training targets, never gradient sources.
    """
    # A bootstrap can continue at a time limit while the trace must stop at
    # the reset. Consecutive alternating-player advantages also change sign.
    if trace_dones is None:
        trace_dones = terminated
    _validate_shapes(rewards, values, terminated, next_value, next_value_override, trace_dones)
    # GAE outputs are training targets, never gradient sources. Wrap the entire
    # body so a caller passing model outputs (e.g. critic activations) cannot
    # leak the critic graph into the policy loss path.
    with torch.no_grad():
        T = rewards.shape[0]
        compute_dtype = values.dtype  # always float — safe for GAE math
        rewards = rewards.to(dtype=compute_dtype)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros_like(next_value)

        if next_value_override is not None:
            override = next_value_override.to(dtype=compute_dtype)
            override_mask = ~torch.isnan(override)
        else:
            override = None
            override_mask = None

        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]

            if override is not None and override_mask is not None:
                next_val = torch.where(override_mask[t], override[t], next_val)

            not_done = 1.0 - terminated[t].float()
            delta = rewards[t] + gamma * next_val * not_done - values[t]
            last_gae = delta + gamma * lam * trace_sign * (1.0 - trace_dones[t].float()) * last_gae
            advantages[t] = last_gae

        return advantages


def _padded_bootstrap_and_decay(
    values: torch.Tensor, next_values: torch.Tensor, lengths: torch.Tensor,
    gamma: float, lam: float, next_value_override: torch.Tensor | None,
    trace_dones: torch.Tensor, trace_sign: float, self_play: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build discounted, mover-relative bootstraps and signed trace factors."""
    bootstrap = torch.empty_like(values)
    if self_play is None:
        bootstrap[:-1] = values[1:]
    else:
        if self_play.shape != values.shape or self_play.dtype != torch.bool:
            raise ValueError("self_play must be a boolean mask matching the padded values")
        # Only the shifted values are in the next mover's frame. Last-step
        # bootstraps and explicit overrides below are already signed.
        torch.neg(values[1:], out=bootstrap[:-1])
        torch.where(self_play[:-1], bootstrap[:-1], values[1:], out=bootstrap[:-1])

    bootstrap[-1].zero_()
    last = (lengths.to(device=values.device, dtype=torch.long) - 1).clamp_min_(0).unsqueeze(0)
    bootstrap.scatter_(0, last, next_values.to(values).unsqueeze(0))
    if next_value_override is not None:
        override = next_value_override.to(values)
        torch.where(override.isnan(), bootstrap, override, out=bootstrap)

    decay = torch.empty_like(values)
    if self_play is None:
        bootstrap.mul_(gamma)
        decay.fill_(gamma * lam * trace_sign)
    else:
        # One historical learner turn spans two alternating self-play plies.
        # Reuse the decay workspace for the per-transition discount.
        ply_gamma = math.sqrt(gamma)
        decay.fill_(gamma).masked_fill_(self_play, ply_gamma)
        bootstrap.mul_(decay)
        decay.fill_(gamma * lam * trace_sign).masked_fill_(self_play, -ply_gamma * math.sqrt(lam))
    decay.masked_fill_(trace_dones.bool(), 0.0)
    decay.scatter_(0, last, 0.0)  # A shorter sequence must not trace into padding.
    return bootstrap, decay


def compute_gae_padded(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    next_values: torch.Tensor,
    lengths: torch.Tensor,
    gamma: float,
    lam: float,
    next_value_override: torch.Tensor | None = None,
    trace_dones: torch.Tensor | None = None,
    trace_sign: float = 1.0,
    self_play: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute GAE for multiple envs with variable-length episodes via padding.

    All inputs are padded to (T_max, N). Positions beyond each env's length
    must have terminated=1 so that GAE propagation is zeroed out for padding.

    Args:
        rewards: (T_max, N) padded rewards
        values: (T_max, N) padded value estimates
        terminated: (T_max, N) termination flags — padding positions MUST be 1.0.
            True only for genuinely terminal episodes (not truncated).
            Truncated episodes bootstrap from V(s_next) instead of zeroing it.
        next_values: (N,) bootstrap values per env
        lengths: (N,) actual sequence length per env
        gamma: discount factor
        lam: GAE lambda
        trace_dones: Episode boundaries, including truncation. Stops recursive
            advantages across resets without suppressing terminal-state bootstrap.
            Defaults to terminated for trajectories without truncation.
        trace_sign: -1 for alternating-player trajectories, +1 for one perspective.
            Bootstrap overrides must already use the current transition's perspective.
        self_play: Boolean mask for alternating single plies in a league
            rollout. These use sqrt(gamma), sqrt(lam), and a negative trace.
            Only interior shifted values are negated, not overrides or next_values.
        next_value_override: optional (T_max, N) per-cell bootstrap override.
            Finite cells replace ``next_vals[t, i]`` for that cell — including
            the env's last valid step (overriding ``next_values[i]``). NaN cells
            fall back to the default. Used to inject the correct bootstrap when
            the default is wrong (e.g. truncation with auto-reset, where the
            shifted ``values[t+1]`` is the fresh game's V).

    Returns:
        (T_max, N) advantages — only [:lengths[i], i] are meaningful per env.
        Always non-differentiable.
    """
    if trace_dones is None:
        trace_dones = terminated
    _validate_shapes(rewards, values, terminated, next_values, next_value_override, trace_dones)

    with torch.no_grad():
        T_max, N = rewards.shape
        compute_dtype = values.dtype
        rewards = rewards.to(dtype=compute_dtype)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros_like(next_values)

        bootstrap, decay = _padded_bootstrap_and_decay(
            values, next_values, lengths, gamma, lam, next_value_override, trace_dones, trace_sign, self_play,
        )
        for t in reversed(range(T_max)):
            not_done = 1.0 - terminated[t].float()
            delta = rewards[t] + bootstrap[t] * not_done - values[t]
            last_gae = delta + decay[t] * last_gae
            advantages[t] = last_gae

        return advantages


def compute_gae_gpu(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    lam: float,
    next_value_override: torch.Tensor | None = None,
    trace_dones: torch.Tensor | None = None,
    trace_sign: float = 1.0,
) -> torch.Tensor:
    """GPU GAE for structured (T, N) rollouts.

    Same recurrence as compute_gae(), but keeps all computation on the input
    device (typically CUDA). Only supports 2D (T, N) input where each column
    is a single environment's unbroken trajectory.

    The 1D flat case is NOT supported — the vectorized values[1:] trick would
    conflate transitions across environment boundaries after flattening. Use
    the original compute_gae() for 1D inputs. See spec hazard H3.

    Args:
        rewards: (T, N) per-step rewards
        values: (T, N) value estimates at each step
        terminated: (T, N) episode termination flags (1.0 = terminated). True only
            for genuinely terminal episodes (not truncated). Truncated episodes
            bootstrap from V(s_next) instead of zeroing it.
        next_value: (N,) bootstrap value for the state after the last step
        gamma: discount factor
        lam: GAE lambda (bias-variance tradeoff)
        trace_dones: Episode boundaries, including truncation. Stops recursive
            advantages across resets without suppressing terminal-state bootstrap.
            Defaults to terminated for trajectories without truncation.
        trace_sign: -1 for alternating-player trajectories, +1 for one perspective.
            Bootstrap overrides must already use the current transition's perspective.
        next_value_override: optional (T, N) per-cell bootstrap override.
            Finite cells replace the default bootstrap; NaN cells fall back
            to ``values[t+1]`` for ``t < T-1`` and ``next_value`` at ``t = T-1``.

    Returns:
        (T, N) advantage estimates on the same device as inputs.
        Always non-differentiable.
    """
    if rewards.ndim != 2:
        raise ValueError(
            f"compute_gae_gpu only supports 2D (T, N) input, got shape {rewards.shape}"
        )

    if trace_dones is None:
        trace_dones = terminated
    _validate_shapes(rewards, values, terminated, next_value, next_value_override, trace_dones)

    with torch.no_grad():
        T, N = rewards.shape
        compute_dtype = values.dtype
        rewards = rewards.to(dtype=compute_dtype)

        # Step 1: vectorized delta and decay (no Python loop)
        # next_values[t] = values[t+1] for t < T-1, next_value for t == T-1
        next_values = torch.cat([values[1:], next_value.unsqueeze(0)], dim=0)
        if next_value_override is not None:
            override = next_value_override.to(dtype=compute_dtype, device=rewards.device)
            override_mask = ~torch.isnan(override)
            next_values = torch.where(override_mask, override, next_values)
        not_done = 1.0 - terminated.float()
        delta = rewards + gamma * next_values * not_done - values
        decay = gamma * lam * trace_sign * (1.0 - trace_dones.float())

        # Step 2: sequential backward scan — each step is a fused GPU kernel over N envs.
        # The Python loop has T iterations (~128), each launching ~2 CUDA kernels.
        # This is faster than CPU GAE because each step operates on N envs in parallel
        # without Python-level tensor ops or CPU-GPU round-trips.
        advantages = torch.empty_like(rewards)
        last_gae = torch.zeros(N, device=rewards.device, dtype=compute_dtype)
        for t in reversed(range(T)):
            last_gae = delta[t] + decay[t] * last_gae
            advantages[t] = last_gae

        return advantages


def compute_gae_padded_gpu(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    next_values: torch.Tensor,
    lengths: torch.Tensor,
    gamma: float,
    lam: float,
    next_value_override: torch.Tensor | None = None,
    trace_dones: torch.Tensor | None = None,
    trace_sign: float = 1.0,
    self_play: torch.Tensor | None = None,
) -> torch.Tensor:
    """GPU GAE for variable-length per-env sequences via padding.

    Same interface as compute_gae_padded() but runs the backward scan on the
    input device (typically CUDA). Padding positions must have terminated=1.0
    so that not_done=0 zeroes out GAE propagation through padding.

    Lengths may be supplied on CPU; last-step values are scattered on device.

    Args:
        rewards: (T_max, N) padded rewards, on target device
        values: (T_max, N) padded value estimates, on target device
        terminated: (T_max, N) termination flags (padding=1.0), on target device
        next_values: (N,) bootstrap values per env, on target device
        lengths: (N,) actual sequence length per env (CPU tensor is fine)
        gamma: discount factor
        lam: GAE lambda
        trace_dones: Episode boundaries, including truncation. Stops recursive
            advantages across resets without suppressing terminal-state bootstrap.
            Defaults to terminated for trajectories without truncation.
        trace_sign: -1 for alternating-player trajectories, +1 for one perspective.
            Bootstrap overrides must already use the current transition's perspective.
        self_play: Boolean mask of alternating single plies as in compute_gae_padded.
        next_value_override: optional (T_max, N) per-cell bootstrap override.
            Finite cells replace ``next_vals[t, i]`` for that cell — including
            the env's last valid step. NaN cells fall back to the default.

    Returns:
        (T_max, N) advantages on the same device as inputs.
        Always non-differentiable.
    """
    if rewards.ndim != 2:
        raise ValueError(
            f"compute_gae_padded_gpu only supports 2D (T_max, N) input, got shape {rewards.shape}"
        )

    if trace_dones is None:
        trace_dones = terminated
    _validate_shapes(rewards, values, terminated, next_values, next_value_override, trace_dones)

    with torch.no_grad():
        T_max, N = rewards.shape
        compute_dtype = values.dtype
        rewards = rewards.to(dtype=compute_dtype)
        device = rewards.device

        bootstrap, decay = _padded_bootstrap_and_decay(
            values, next_values, lengths, gamma, lam, next_value_override, trace_dones, trace_sign, self_play,
        )
        not_done = 1.0 - terminated.float()
        delta = rewards + bootstrap * not_done - values

        # Sequential backward scan — each step is a fused GPU kernel over N envs.
        advantages = torch.empty_like(rewards)
        last_gae = torch.zeros(N, device=device, dtype=compute_dtype)
        for t in reversed(range(T_max)):
            last_gae = delta[t] + decay[t] * last_gae
            advantages[t] = last_gae

        return advantages
