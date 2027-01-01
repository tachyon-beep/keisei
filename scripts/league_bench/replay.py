"""Open-loop trainer arrivals, independent consumers, and concurrent dashboard reads."""

from __future__ import annotations

import math
import os
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import Literal

from keisei.db.tournament_queue import ClaimedPairing
from scripts.league_bench.contract import Client, Fixture, Snapshot
from scripts.league_bench.workload import local_claim, pairings, play

Mode = Literal["cpu1", "cpu6", "cpu10", "gpu1", "in_process"]
Engine = Literal["sqlite", "postgres_single", "postgres_batch"]


@dataclass(frozen=True)
class Workload:
    mode: Mode
    epochs: int
    rate: int
    history: int
    clients: int
    epoch_seconds: float
    wave_seconds: float
    checkpoint_bytes: int
    scaled: bool

    @property
    def workers(self) -> int:
        return {"cpu1": 1, "cpu6": 6, "cpu10": 10, "gpu1": 1, "in_process": 0}[self.mode]

    @property
    def wave_size(self) -> int:
        return 64 if self.mode == "gpu1" else 2


@dataclass(frozen=True)
class Result:
    workload: Workload
    engine: Engine
    games: int
    seconds: float
    games_per_second: float
    peak_backlog: int
    last_backlog: int
    latency_ms: dict[str, dict[str, float]]


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {f"p{p}": ordered[math.ceil(len(samples) * p / 100) - 1] * 1000 for p in (50, 95, 99)}


def _persist(path: Path, block: bytes, size: int) -> None:
    """Measure durable artifact I/O, not model serialization. Never open a real checkpoint."""
    staged = path.with_suffix(".tmp")
    with staged.open("xb") as stream:
        for _ in range(size // len(block)):
            stream.write(block)
        if size % len(block):
            stream.write(memoryview(block)[:size % len(block)])
        stream.flush()
        os.fsync(stream.fileno())
    staged.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _reconcile(snapshot: Snapshot, expected: int, sidecar: bool) -> None:
    counts = (snapshot.matches, snapshot.games, snapshot.features, snapshot.pending, snapshot.playing, snapshot.done)
    if counts != (expected, expected * 4, expected * 8, 0, 0, expected if sidecar else 0):
        raise RuntimeError(f"Expected {expected} fully settled pairings; got {snapshot}")
    if (len(snapshot.standings) != 20 or sum(row[2] for row in snapshot.standings) != 8 * expected
            or not math.isclose(sum(row[1] for row in snapshot.standings), 20_000.0)):
        raise RuntimeError(f"Inconsistent ratings or per-player game counts: {snapshot.standings}")


def replay(fixture: Fixture, workload: Workload, engine: Engine, directory: Path) -> Result:
    """Run a matched trace. Fail the comparison on any missing acknowledgement or result."""
    pairs = pairings(full_round=workload.mode == "gpu1")
    period = workload.epoch_seconds / workload.rate
    wave = workload.wave_seconds / workload.rate
    block = os.urandom(min(1024 * 1024, workload.checkpoint_bytes))
    ready = threading.Barrier(workload.workers + workload.clients + 1, timeout=30)
    stop = threading.Event()
    changed = threading.Condition()
    published = 0
    completed = 0
    samples: dict[str, list[float]] = defaultdict(list)
    backlog: list[int] = []
    arrived: dict[int, float] = {}
    # A single GPU-sidecar replay owns Dynamic publications. No CUDA context is created.
    matches: Counter[int] = Counter()
    versions: Counter[int] = Counter()

    def settle(client: Client, claims: list[ClaimedPairing]) -> None:
        nonlocal completed
        # Production overclaims two waves and submits one result batch after both.
        before = perf_counter()
        if stop.wait(wave * math.ceil(len(claims) / workload.wave_size)):
            return
        results = [play(job) for job in claims]
        simulation = perf_counter() - before
        before = perf_counter()
        batch = 1 if engine == "postgres_single" else workload.wave_size * 2
        for chunk in batched(results, batch):
            if client.settle(list(chunk), in_process=not workload.workers) != len(chunk):
                raise RuntimeError("Lost a claimed pairing during settlement")
        end = perf_counter()
        with changed:
            completed += len(claims)
            samples["simulation_batch"].append(simulation)
            samples["settle_batch"].append(end - before)
            samples["arrival_to_commit"].extend(end - arrived[job.enqueued_epoch] for job in claims)
        if workload.mode == "gpu1":
            for job in claims:
                for entry in (job.entry_a_id, job.entry_b_id):
                    if entry <= 10:
                        continue
                    matches[entry] += 1
                    if matches[entry] % 4 == 0:
                        before = perf_counter()
                        versions[entry] += 1
                        _persist(directory / f"dynamic-{entry}", block, workload.checkpoint_bytes)
                        client.dynamic_update(entry, versions[entry])
                        samples["dynamic_publication"].append(perf_counter() - before)

    def worker(client: Client, index: int) -> None:
        seen = 0
        while not stop.is_set():
            with changed:
                changed.wait_for(lambda: published > seen or stop.is_set())
                if stop.is_set():
                    return
                epoch = published
            before = perf_counter()
            claims = client.claim(f"worker-{index}", epoch, workload.wave_size * 2)
            elapsed = perf_counter() - before
            if claims:
                with changed:
                    samples["claim"].append(elapsed)
                settle(client, claims)
            elif epoch == workload.epochs:
                return
            else:
                seen = epoch

    def background(index: int) -> None:
        try:
            with fixture.client() as client:
                ready.wait()
                if index < workload.workers:
                    worker(client, index)
                else:
                    while True:
                        before = perf_counter()
                        client.dashboard()
                        with changed:
                            samples["dashboard"].append(perf_counter() - before)
                        if stop.wait(0.05 if workload.scaled else 5.0):
                            return
        except BaseException:
            ready.abort()
            stop.set()
            with changed:
                changed.notify_all()
            raise

    n = workload.workers + workload.clients
    with fixture.client() as trainer, ThreadPoolExecutor(max_workers=n) as pool:
        jobs = [pool.submit(background, i) for i in range(n)]
        try:
            ready.wait()
            start = perf_counter()
            for epoch in range(1, workload.epochs + 1):
                if stop.wait(max(0.0, start + (epoch - 1) * period - perf_counter())):
                    break
                with changed:
                    backlog.append((epoch - 1) * len(pairs) - completed)
                before = perf_counter()
                archive_interval = 100 if workload.mode == "gpu1" else 50
                if engine != "sqlite" or epoch % archive_interval == 0:
                    _persist(directory / "recovery", block, workload.checkpoint_bytes)
                    samples["checkpoint"].append(perf_counter() - before)
                db_start = perf_counter()
                trainer.publish(epoch)
                arrived[epoch] = perf_counter()
                if workload.workers:
                    trainer.enqueue(epoch, pairs)
                    with changed:
                        published = epoch
                        changed.notify_all()
                samples["trainer_db"].append(perf_counter() - db_start)
                if not workload.workers:
                    settle(trainer, [local_claim(epoch, i, p) for i, p in enumerate(pairs, 1)])
                profile_due = epoch % 5 == 0 or (workload.scaled and epoch == workload.epochs)
                if profile_due:
                    profile_start = perf_counter()
                    trainer.profile()
                    samples["profile"].append(perf_counter() - profile_start)
                boundary = perf_counter() - before
                samples["profile_epoch" if profile_due else "ordinary_epoch"].append(boundary)
                samples["epoch"].append(period + boundary)
            for job in jobs[:workload.workers]:
                job.result()
            duration = perf_counter() - start
        finally:
            stop.set()
            with changed:
                changed.notify_all()
        for job in jobs:
            job.result()
        snapshot = trainer.snapshot()
    _reconcile(snapshot, len(pairs) * workload.epochs, bool(workload.workers))
    return Result(workload, engine, snapshot.games, duration, snapshot.games / duration, max(backlog), backlog[-1],
                  {name: _percentiles(values) for name, values in samples.items()})
