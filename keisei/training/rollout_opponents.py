"""Choose training opponents independently of tournament matchmaking."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch
from numpy.typing import NDArray

from keisei.config import LeagueConfig
from keisei.training.match_scheduler import MatchScheduler
from keisei.training.opponent_store import OpponentEntry, OpponentStore, Role

logger = logging.getLogger(__name__)

_UNASSIGNED = -1
_SELF_PLAY = 0


class _LearnerMatchups:
    """Attribute completed games to tiers, not to the last model in a rollout."""

    def __init__(self, num_envs: int, scheduler: MatchScheduler) -> None:
        self.scheduler = scheduler
        self.roles: list[Role | None] = [None] * num_envs
        self.counts: dict[Role, list[int]] = {}

    def assign(self, lane: int, entry: OpponentEntry, learner_id: int | None) -> None:
        # The league control may change tiers within a game. Never credit a
        # mixed-tier game or a bootstrap snapshot to a single tier.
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
        counts = self.counts[role]
        if not terminal:
            counts[3] += 1
            return
        counts[0 if reward > 0 else 1 if reward < 0 else 2] += 1
        if role != Role.UNASSIGNED:
            self.scheduler.record_learner_result(role, won=reward > 0)

    def log_epoch(self, epoch: int) -> int:
        games = 0
        for role, counts in self.counts.items():
            games += sum(counts)
            logger.info(
                "Epoch %d learner vs %s: W/L/D/cap=%d/%d/%d/%d rolling_win_rate=%s",
                epoch, role.value if role != Role.UNASSIGNED else "mixed/self", *counts,
                self.scheduler.tier_win_rate(role),
            )
        self.counts.clear()
        return games


class RolloutOpponents:
    """A cohort for new games plus the exact weights still playing older games.

    Slots identify resident model objects, not database IDs: two versions of a
    Dynamic entry can coexist after publication. A live game's strong reference
    survives LRU eviction, retirement, and seat rotation. Direct games have no
    frozen opponent; their two sides both use the current rollout policy.
    """

    def __init__(
        self, config: LeagueConfig, scheduler: MatchScheduler, store: OpponentStore,
        num_envs: int, learner_device: torch.device,
    ) -> None:
        self.config = config
        self.scheduler = scheduler
        self.store = store
        self.hybrid = config.opponent_policy == "hybrid"
        device = config.opponent_device
        if device and device.startswith("cuda") and (torch.device(device).index or 0) >= torch.cuda.device_count():
            logger.warning("opponent_device=%s not available, falling back to %s", device, learner_device)
            device = None
        self.device = device or str(learner_device)
        self.slots = np.full(num_envs, _UNASSIGNED, dtype=np.int64)
        self.models: dict[int, torch.nn.Module] = {}
        self.opponent_ids: list[int | None] = [None] * num_envs
        self._matchups = _LearnerMatchups(num_envs, scheduler)
        self._cohort: dict[int, int] = {}
        self._by_role: dict[Role, list[OpponentEntry]] = {}
        self._learner_id: int | None = None
        self._direct_games = 0

    @property
    def direct(self) -> NDArray[np.bool_]:
        mask: NDArray[np.bool_] = self.slots == _SELF_PLAY
        return mask

    def _candidates(self, pool: dict[Role, list[OpponentEntry]]) -> list[OpponentEntry]:
        if not self.config.per_env_opponents:
            return [self.scheduler.sample_for_learner(pool)]
        k = self.config.opponents_per_epoch
        if not self.hybrid:
            return self.scheduler.sample_k_for_learner(pool, k)
        # Reserve one place for the strongest frozen Frontier player. A
        # missing tier's share stays with live self-play during bootstrap.
        frontier = pool[Role.FRONTIER_STATIC]
        strongest = [max(frontier, key=lambda e: (e.elo_rating, e.id))] if frontier else []
        recent = sorted(pool[Role.RECENT_FIXED], key=lambda e: (e.created_epoch, e.id), reverse=True)
        return strongest + recent[:k - len(strongest)]

    def start_epoch(self, pool: dict[Role, list[OpponentEntry]], learner_id: int | None) -> None:
        self._learner_id = learner_id
        eligible = {role: [e for e in entries if e.id != learner_id] for role, entries in pool.items()}
        if not self.hybrid and not any(eligible.values()):
            eligible = pool  # Legacy bootstrap: the learner's first frozen snapshot.
        if self.config.opponent_policy == "league":
            self.slots.fill(_UNASSIGNED)

        # Retain references only for unfinished games. The store's bounded
        # revision-aware cache handles overlap between successive cohorts.
        pinned = set(self.slots.tolist())
        self.models = {key: model for key, model in self.models.items() if key in pinned}
        self._cohort.clear()
        self._by_role = {role: [] for role in eligible}
        candidates = self._candidates(eligible)
        for entry in candidates:
            try:
                self._load(entry)
            except (FileNotFoundError, RuntimeError) as err:
                if self.hybrid or not self.config.per_env_opponents:
                    raise
                logger.warning("Skipping opponent id=%d (epoch %d): %s", entry.id, entry.created_epoch, err)
        if not self._cohort and not self.hybrid:
            self._load(self.scheduler.sample_for_learner(eligible))

        for lane in np.flatnonzero(self.slots == _UNASSIGNED).tolist():
            self._assign(lane)
        logger.info(
            "Training opponents: policy=%s, %d resident models, %d candidates, pool=%d",
            self.config.opponent_policy, len(self.models), len(self._cohort), sum(map(len, eligible.values())),
        )

    def _load(self, entry: OpponentEntry) -> None:
        model = self.store.load_opponent_cached(
            entry, device=self.device, max_cached=self.config.opponents_per_epoch if self.config.per_env_opponents else 1,
        )
        slot = id(model)
        self.models[slot] = model
        self._cohort[entry.id] = slot
        self._by_role[entry.role].append(entry)

    def _choose(self) -> OpponentEntry | None:
        if self.hybrid:
            # Sample once per new game, not per ply, epoch, or PPO row.
            draw = random.randrange(10)
            if draw < 7:
                return None
            bucket = self._by_role[Role.RECENT_FIXED if draw < 9 else Role.FRONTIER_STATIC]
            return random.choice(bucket) if bucket else None
        if not self.config.per_env_opponents:
            return next(entries[0] for entries in self._by_role.values() if entries)
        return self.scheduler.sample_for_learner(self._by_role)

    def _assign(self, lane: int) -> None:
        entry = self._choose()
        if entry is None:
            self.slots[lane] = _SELF_PLAY
        else:
            self.slots[lane] = self._cohort[entry.id]
            self.opponent_ids[lane] = entry.id
            self._matchups.assign(lane, entry, self._learner_id)

    def finish(self, lane: int, terminal: bool, reward: float, *, play_again: bool) -> None:
        if self.slots[lane] == _SELF_PLAY:
            self._direct_games += 1
        else:
            self._matchups.finish(lane, terminal, reward)
        self.slots[lane] = _UNASSIGNED
        self.opponent_ids[lane] = None
        if play_again:
            self._assign(lane)

    def log_epoch(self, epoch: int) -> int:
        historical_games = self._matchups.log_epoch(epoch)
        if self.hybrid:
            logger.info("Epoch %d completed games: direct=%d historical=%d", epoch, self._direct_games, historical_games)
            self._direct_games = 0
        return historical_games
