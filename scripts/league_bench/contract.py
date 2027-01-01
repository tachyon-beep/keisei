"""A narrow workload interface, not a production backend selection mechanism."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from keisei.db.tournament_queue import ClaimedPairing

Pair = tuple[int, int, int]  # A, B, target games


@dataclass(frozen=True)
class Played:
    claim: ClaimedPairing
    wins_a: int
    wins_b: int
    draws: int
    features: list[dict[str, Any]]


@dataclass(frozen=True)
class Snapshot:
    # Only measured matches, not fixture history (epoch 0).
    matches: int
    games: int
    features: int
    pending: int
    playing: int
    done: int
    # (id, composite Elo, games played), ordered by id
    standings: list[tuple[int, float, int]]


class Client(Protocol):
    """One independent connection/session per workload thread."""

    def enqueue(self, epoch: int, pairs: list[Pair]) -> None: ...
    def claim(self, worker: str, epoch: int, limit: int) -> list[ClaimedPairing]: ...
    def settle(self, results: list[Played], *, in_process: bool) -> int: ...
    def publish(self, epoch: int) -> None: ...
    def profile(self) -> int: ...
    def dashboard(self) -> None: ...
    def dynamic_update(self, entry: int, version: int) -> None: ...
    def snapshot(self) -> Snapshot: ...


class Fixture(Protocol):
    def client(self) -> AbstractContextManager[Client]: ...
