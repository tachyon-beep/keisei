"""Compare a real v12 writer with disposable PostgreSQL databases; emit JSON Lines."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.league_bench.replay import Engine, Mode, Result, Workload, replay
from scripts.league_bench.sqlite import sqlite_fixture

MODES: tuple[Mode, ...] = ("cpu1", "cpu6", "cpu10", "gpu1", "in_process")
ENGINES: tuple[Engine, ...] = ("sqlite", "postgres_single", "postgres_batch")
RATES = (1, 2, 4)
CURRENT = 14_352


def _sustainable(result: Result) -> bool:
    period_ms = result.workload.epoch_seconds * 1000 / result.workload.rate
    return result.peak_backlog < 400 and result.last_backlog == 0 and result.latency_ms["trainer_db"]["p99"] < period_ms * 0.005


def decision(results: list[Result]) -> str:
    """Screen the production workload, not the fastest microbenchmark or GPU simulation."""
    production = [r for r in results if r.workload.mode == "cpu6"]
    if not production or any(r.workload.scaled or r.workload.epochs < 100 for r in production):
        return "insufficient_evidence"
    histories = {r.workload.history for r in production}
    if CURRENT not in histories or max(histories) <= CURRENT:
        return "insufficient_evidence"
    viable = set(ENGINES[1:])
    for history_count in histories:
        matrix = {(r.engine, r.workload.rate): r for r in production if r.workload.history == history_count}
        if any(k not in matrix for k in product(ENGINES, RATES)):
            return "insufficient_evidence"
        for rate in RATES:
            if len({matrix[e, rate].workload for e in ENGINES}) != 1:
                return "insufficient_evidence"
        # A passing probe is a lower bound, not the maximum sustainable rate.
        # SQLite could sustain just below its first failed probe. With no failure
        # there is no measured upper bound to beat.
        ceiling = next((r for r in RATES if not _sustainable(matrix["sqlite", r])), float("inf"))
        baseline = matrix["sqlite", 1]
        for engine in ENGINES[1:]:
            candidate = matrix[engine, 1]
            floor = 0
            for rate in RATES:
                if not _sustainable(matrix[engine, rate]):
                    break
                floor = rate
            if (floor == 0 or candidate.games_per_second < 0.95 * baseline.games_per_second
                    or candidate.latency_ms["epoch"]["p95"] > 1.05 * baseline.latency_ms["epoch"]["p95"]
                    or (ceiling > 1 and floor < 1.25 * ceiling)):
                viable.discard(engine)
    return "benefit_demonstrated" if viable else "keep_sqlite"


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _traces(args: argparse.Namespace) -> Iterator[Workload]:
    modes = args.modes or (MODES if args.paced else ("cpu6",))
    histories = args.history or ((CURRENT, CURRENT * 10) if args.paced else (32,))
    rates = args.rates or (RATES if args.paced else (1,))
    for mode, history_count, rate in product(modes, histories, rates):
        # Offline 62-round sample: 81.4s between trainer arrivals, 60.77s per two-wave claim.
        wave = args.gpu_wave_seconds if mode == "gpu1" else 30.385
        yield Workload(mode, args.epochs or (100 if args.paced else 2), rate, history_count, args.clients,
                       81.4 if args.paced else 0.08, wave if args.paced else 0.004,
                       args.checkpoint_mib * 2**20 if args.paced else 65536, not args.paced)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paced", action="store_true", help="Full-size, wall-clock workload; default is a scaled smoke test")
    parser.add_argument("--modes", choices=MODES, nargs="+")
    parser.add_argument("--history", type=_positive, nargs="+", help="Pre-existing pairings per fixture")
    parser.add_argument("--rates", type=int, choices=RATES, nargs="+")
    parser.add_argument("--epochs", type=_positive)
    parser.add_argument("--clients", type=_positive, default=2)
    parser.add_argument("--checkpoint-mib", type=_positive, default=96, help="Durable artifact size for paced trials")
    parser.add_argument("--gpu-wave-seconds", type=float, help="Observed time for a 64-match wave, not GPU execution")
    parser.add_argument("--scratch-parent", type=Path, help="Parent for fresh SQLite and artifact directories")
    args = parser.parse_args()
    dsn = os.environ.get("KEISEI_BENCH_DSN")
    if not dsn:
        parser.error("Set KEISEI_BENCH_DSN to a disposable PostgreSQL 16+ maintenance connection with CREATEDB")
    if args.paced and "gpu1" in (args.modes or MODES) and not (0 < (args.gpu_wave_seconds or 0) < float("inf")):
        parser.error("Paced GPU-sidecar replay needs --gpu-wave-seconds from a representative trace")
    from scripts.league_bench.postgres import postgres_fixture

    results = []
    for i, trace in enumerate(_traces(args)):
        # Rotate engine order rather than always giving one engine a hot filesystem cache.
        offset = i % len(ENGINES)
        for engine in ENGINES[offset:] + ENGINES[:offset]:
            with TemporaryDirectory(prefix="league-bench-", dir=args.scratch_parent) as scratch:
                directory = Path(scratch)
                context = (sqlite_fixture(directory, trace.history, in_process=not trace.workers)
                           if engine == "sqlite" else postgres_fixture(dsn, trace.history))
                with context as fixture:
                    result = replay(fixture, trace, engine, directory)
                print(json.dumps(asdict(result), allow_nan=False), flush=True)
                results.append(result)
    print(json.dumps({"benefit_gate": decision(results)}))


if __name__ == "__main__":
    main()
