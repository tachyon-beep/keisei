"""The benchmark must preserve awards under contention and fail closed on weak evidence."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from keisei.training.opponent_store import compute_elo_update
from scripts.league_bench.__main__ import CURRENT, ENGINES, decision
from scripts.league_bench.contract import Fixture
from scripts.league_bench.replay import Engine, Result, Workload, replay
from scripts.league_bench.sqlite import sqlite_fixture
from scripts.league_bench.workload import local_claim, play


@pytest.fixture(params=["sqlite", "postgres_batch"])
def engine(request: pytest.FixtureRequest) -> Engine:
    return request.param


@pytest.fixture
def league(engine: Engine, tmp_path: Path) -> Iterator[Fixture]:
    if engine == "sqlite":
        with sqlite_fixture(tmp_path / "fixture", 23) as db:
            yield db
    else:
        dsn = os.environ.get("KEISEI_BENCH_DSN")
        if not dsn:
            pytest.skip("requires a disposable PostgreSQL maintenance connection")
        from scripts.league_bench.postgres import postgres_fixture

        with postgres_fixture(dsn, 23) as db:
            yield db


@pytest.mark.integration
def test_claim_once_rate_in_serial_order_and_reject_stale_owner(league: Fixture) -> None:
    # All consumers rate the SAME opponents after reading the same initial standings.
    workers = 10
    claimed = Barrier(workers, timeout=15)
    with league.client() as trainer:
        trainer.enqueue(1, [(11, 7, 4)] * workers)

        def rate(index: int) -> int:
            with league.client() as client:
                job, = client.claim(f"w{index}", 1, 1)
                claimed.wait()
                if index == 0:
                    wrong = replace(job, worker_id="retired")
                    assert client.settle([play(wrong)], in_process=False) == 0
                assert client.settle([play(job)], in_process=False) == 1
                if index == 1:
                    assert client.settle([play(job)], in_process=False) == 0
                return job.id

        with ThreadPoolExecutor(max_workers=workers) as pool:
            assert len(set(pool.map(rate, range(workers)))) == workers
        trainer.publish(1)
        snapshot = trainer.snapshot()
        assert (snapshot.done, snapshot.playing, snapshot.pending) == (workers, 0, 0)
        assert (snapshot.matches, snapshot.games, snapshot.features) == (workers, workers * 4, workers * 8)
        elo_a = elo_b = 1000.0
        for _ in range(workers):
            elo_a, elo_b = compute_elo_update(elo_a, elo_b, result=0.0, k=16.0)
        assert snapshot.standings[10] == (11, pytest.approx(elo_a), 40)
        assert snapshot.standings[6] == (7, pytest.approx(elo_b), 40)
        assert trainer.profile() == 20


@pytest.mark.integration
def test_in_process_skips_queue_and_uses_contextual_elo(league: Fixture) -> None:
    with league.client() as client:
        result = play(local_claim(1, 1, (11, 7, 4)))
        assert client.settle([result], in_process=True) == 1
        snapshot = client.snapshot()
        assert snapshot.standings[10] == (11, 988.0, 4)
        assert snapshot.standings[6] == (7, 1012.0, 4)
        assert snapshot.features == 8 and snapshot.done == 0


@pytest.mark.integration
def test_back_to_back_epochs_do_not_lose_work(league: Fixture, tmp_path: Path, engine: Engine) -> None:
    trace = Workload("cpu6", 2, 4, 23, 2, 0.004, 0.005, 4096, True)
    result = replay(league, trace, engine, tmp_path)
    assert result.games == 160
    assert decision([result]) == "insufficient_evidence"


def test_sqlite_refuses_populated_workspace(tmp_path: Path) -> None:
    existing = tmp_path / "league.db"
    existing.write_bytes(b"do not replace")
    with pytest.raises(FileExistsError), sqlite_fixture(tmp_path, 0):
        pytest.fail("opened an existing workspace")
    assert existing.read_bytes() == b"do not replace"


def test_benefit_requires_same_engine_to_sustain_load_at_both_history_sizes() -> None:
    results = []
    for count in (CURRENT, CURRENT * 10):
        for rate in (1, 2, 4):
            case = Workload("cpu6", 100, rate, count, 2, 80, 30, 96 * 2**20, False)
            for engine in ENGINES:
                # SQLite sustains 1x; just one PostgreSQL variant wins at each size.
                winner = "postgres_single" if count == CURRENT else "postgres_batch"
                pending = 20 if rate > 1 and engine != winner else 0
                latency = {"trainer_db": {"p99": 10.0}, "epoch": {"p95": 80500.0}}
                results.append(Result(case, engine, 8000, 8000 / rate, float(rate), pending, pending, latency))
    assert decision(results) == "keep_sqlite"
    winning = [replace(r, last_backlog=0, peak_backlog=0) if r.engine == "postgres_batch" else r for r in results]
    assert decision(winning) == "benefit_demonstrated"
    assert decision(winning[:-1]) == "insufficient_evidence"
    assert decision([replace(r, workload=replace(r.workload, scaled=True)) for r in winning]) == "insufficient_evidence"


@pytest.mark.parametrize(
    ("sqlite_max_pass", "postgres_max_pass", "expected"),
    [
        (1, 2, "keep_sqlite"),  # SQLite could sustain 1.99x.
        (2, 4, "keep_sqlite"),
        (4, 4, "keep_sqlite"),  # No upper bound on SQLite.
        (1, 4, "benefit_demonstrated"),
        (0, 1, "benefit_demonstrated"),  # Resolves a production-rate failure.
    ],
)
def test_capacity_requires_proven_headroom(sqlite_max_pass: int, postgres_max_pass: int, expected: str) -> None:
    results = []
    for count in (CURRENT, CURRENT * 10):
        for rate in (1, 2, 4):
            case = Workload("cpu6", 100, rate, count, 2, 80, 30, 96 * 2**20, False)
            for engine in ENGINES:
                limit = sqlite_max_pass if engine == "sqlite" else postgres_max_pass
                latency = {"trainer_db": {"p99": 10.0 if rate <= limit else 500.0}, "epoch": {"p95": 80500.0}}
                results.append(Result(case, engine, 8000, 8000 / rate, float(rate), 0, 0, latency))
    assert decision(results) == expected
