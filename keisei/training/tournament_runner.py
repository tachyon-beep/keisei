"""Tournament worker sidecar: claims batches of pairings and runs them
concurrently via ConcurrentMatchPool.

Usage:
    python -m keisei.training.tournament_runner \\
        --config keisei-league.toml \\
        --db-path data/keisei-league.db \\
        --league-dir checkpoints/league/league \\
        --worker-id worker-0 \\
        --device cuda:1

The runner is a thin CLI wrapper around TournamentWorker, which is
unit-testable via injected ``pool`` and ``vecenv_factory`` arguments.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch

from keisei.config import ConcurrencyConfig, DynamicConfig, GauntletConfig, RoleEloConfig, load_config
from keisei.db._connection import WriterBusy
from keisei.db.tournament import write_tournament_stats
from keisei.db.tournament_queue import (
    ClaimedGauntlet,
    ClaimedPairing,
    claim_next_gauntlet,
    claim_next_pairings_batch,
    finish_gauntlet,
    register_worker,
    release_pairings,
    write_worker_heartbeat,
)
from keisei.db.writer import AcknowledgementError
from keisei.training.concurrent_matches import (
    ConcurrentMatchPool,
    MatchResult,
    RoundStats,
)
from keisei.training.distributed import seed_all_ranks
from keisei.training.dynamic_trainer import DynamicTrainer
from keisei.training.historical_gauntlet import HistoricalGauntlet
from keisei.training.historical_library import HistoricalSlot
from keisei.training.league_results import record_pairing_batch
from keisei.training.match_scheduler import is_training_match
from keisei.training.match_utils import release_models
from keisei.training.opponent_store import EntryStatus, OpponentEntry, OpponentStore, Role
from keisei.training.role_elo import RoleEloTracker

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 2.0
HEARTBEAT_INTERVAL_SECONDS = 10.0
# Multiplier on parallel_matches for per-iteration claim size.  Gives the
# pool's slot back-fill logic a pool of spare pairings to draw from when
# early-finishing slots would otherwise idle.
BATCH_OVERCLAIM_FACTOR = 2


class TournamentWorker:
    """Main loop for a single tournament worker process.

    Claims up to ``BATCH_OVERCLAIM_FACTOR × concurrency.parallel_matches``
    pending pairings per iteration, plays them concurrently via
    ``ConcurrentMatchPool.run_round``, then records results and updates Elo.
    """

    def __init__(
        self, *,
        db_path: str,
        league_dir: str,
        worker_id: str,
        device: str,
        concurrency: ConcurrencyConfig,
        games_per_match: int = 3,
        max_ply: int = 512,
        move_count_scale: int | None = None,
        max_staleness_epochs: int = 50,
        k_factor: float = 16.0,
        stop_event: threading.Event | None = None,
        pool: ConcurrentMatchPool | None = None,
        vecenv_factory: Callable[[], Any] | None = None,
        dynamic_config: DynamicConfig | None = None,
        learner_lr: float = 2e-4,
        role_elo_config: RoleEloConfig | None = None,
    ) -> None:
        self.db_path = db_path
        self.worker_id = worker_id
        self.device = torch.device(device)
        self.concurrency = concurrency
        self.games_per_match = games_per_match
        self.max_ply = max_ply
        self.move_count_scale = move_count_scale
        self.max_staleness_epochs = max_staleness_epochs
        self.k_factor = k_factor
        self._stop_event = stop_event or threading.Event()
        self._vecenv_factory = vecenv_factory
        self._pairings_done = 0
        self._pool = pool if pool is not None else ConcurrentMatchPool(concurrency)

        self.store = OpponentStore(db_path=db_path, league_dir=league_dir)
        self.role_elo_tracker = RoleEloTracker(self.store, role_elo_config or RoleEloConfig())
        self.dynamic_trainer = (
            DynamicTrainer(self.store, dynamic_config, learner_lr)
            if dynamic_config is not None and dynamic_config.training_enabled else None
        )

    def _heartbeat(self) -> None:
        try:
            write_worker_heartbeat(
                self.db_path, worker_id=self.worker_id,
                pid=os.getpid(), device=str(self.device),
                pairings_done=self._pairings_done,
            )
        except WriterBusy:
            return  # Already logged; the next heartbeat supersedes this one.
        except sqlite3.Error:
            logger.exception("Failed to publish tournament heartbeat")

    def _heartbeat_loop(self) -> None:
        # CPU batches and historical gauntlets can outlast the stale-worker
        # threshold. Each heartbeat uses its own connection, never the store.
        while not self._stop_event.wait(HEARTBEAT_INTERVAL_SECONDS):
            self._heartbeat()

    def _startup_sweep(self) -> None:
        n = register_worker(
            self.db_path, worker_id=self.worker_id, pid=os.getpid(), device=str(self.device),
        )
        if n > 0:
            logger.info("Startup sweep: reset %d interrupted tournament jobs", n)

    def run(self) -> None:
        """Claim, play and record batches while publishing worker liveness."""
        logger.info(
            "Tournament worker %s starting on %s (parallel=%d, total_envs=%d)",
            self.worker_id, self.device,
            self.concurrency.parallel_matches, self.concurrency.total_envs,
        )
        if self._vecenv_factory is None:
            from shogi_gym import VecEnv

            def _default_factory() -> Any:
                return VecEnv(
                    num_envs=self.concurrency.total_envs,
                    max_ply=self.max_ply,
                    move_count_scale=self.move_count_scale,
                    observation_mode="katago", action_mode="spatial",
                )

            self._vecenv_factory = _default_factory
        vecenv = self._vecenv_factory()

        batch_size = BATCH_OVERCLAIM_FACTOR * self.concurrency.parallel_matches
        self._startup_sweep()
        self._heartbeat()
        heartbeat = threading.Thread(target=self._heartbeat_loop, name="tournament-heartbeat", daemon=True)
        heartbeat.start()
        try:
            while not self._stop_event.is_set():
                benchmark = claim_next_gauntlet(self.db_path, worker_id=self.worker_id)
                if benchmark is not None:
                    self._play_gauntlet(vecenv, benchmark)
                    continue
                batch = claim_next_pairings_batch(
                    self.db_path,
                    worker_id=self.worker_id,
                    limit=batch_size,
                    current_epoch=self.store.get_current_epoch(),
                    max_staleness_epochs=self.max_staleness_epochs,
                )
                if not batch:
                    self._stop_event.wait(POLL_INTERVAL_SECONDS)
                    continue
                self._play_batch(vecenv, batch)
        finally:
            self._stop_event.set()
            heartbeat.join()
            logger.info(
                "Tournament worker %s stopping (%d pairings completed)",
                self.worker_id, self._pairings_done,
            )

    def _finish_job(self, finish: Callable[[], None]) -> None:
        """Don't claim more work while an owned queue transition is outstanding."""
        while True:
            try:
                finish()
                return
            except WriterBusy:
                # Only poll an ownership-guarded status change, never a rating.
                # On shutdown the startup sweep recovers any remaining claims.
                if self._stop_event.wait(POLL_INTERVAL_SECONDS):
                    logger.warning("Stopping with a busy tournament queue; leaving claims for recovery")
                    return

    def _play_gauntlet(self, vecenv: Any, claim: ClaimedGauntlet) -> None:
        """Run the dispatched checkpoint and slots, not the current live pool."""
        if not claim.slots:  # Restart after the final result committed.
            self._finish_job(lambda: finish_gauntlet(
                self.db_path, epoch=claim.epoch, worker_id=self.worker_id, status="done",
            ))
            return
        status: Literal["pending", "done", "failed"] = "failed"
        try:
            learner = self.store.get_entry(claim.learner_entry_id)
            if learner is None or learner.created_epoch != claim.epoch:
                raise RuntimeError(f"Missing learner checkpoint for gauntlet at epoch {claim.epoch}")
            # The synchronous gauntlet owns two models outside the round-robin LRU.
            if self.store.cache_size() + 2 > self.concurrency.max_resident_models:
                self.store.clear_model_cache()
            gauntlet = HistoricalGauntlet(
                self.store, self.role_elo_tracker,
                GauntletConfig(games_per_matchup=claim.games_per_matchup),
                stop_event=self._stop_event, device=str(self.device),
                num_envs=self.concurrency.total_envs, max_ply=self.max_ply,
                move_count_scale=self.move_count_scale,
            )
            played = gauntlet.run_gauntlet(
                claim.epoch, learner, [HistoricalSlot(**row) for row in claim.slots],
                vecenv=vecenv, worker_id=self.worker_id,
            )
            if played == len(claim.slots):
                status = "done"
            elif self._stop_event.is_set():
                status = "pending"
            else:
                logger.error(
                    "Gauntlet at epoch %d recorded only %d/%d slots",
                    claim.epoch, played, len(claim.slots),
                )
        except AcknowledgementError:
            # Leave the claim for recovery after the writer resolves the job.
            # A terminal failure here could strand its remaining unrated slots.
            raise
        except WriterBusy:
            # On reclaim, only the slots without committed history will run.
            status = "pending"
            logger.warning("Returning unfinished benchmark at epoch %d to the queue", claim.epoch)
        except Exception:
            logger.exception("Gauntlet failed at epoch %d", claim.epoch)
        self._finish_job(lambda: finish_gauntlet(
            self.db_path, epoch=claim.epoch, worker_id=self.worker_id, status=status,
        ))

    def _play_batch(
        self, vecenv: Any, batch: list[ClaimedPairing],
    ) -> None:
        """Run one batch of claims through the pool, record results, mark queue."""
        current_epoch = self.store.get_current_epoch()
        # Keep claims + pairings in index-parallel lists.  Several claims in
        # one batch may share the same (entry_a_id, entry_b_id) when the
        # dispatcher enqueues duplicate pairs, so we can't key by IDs — we
        # match results back by OpponentEntry object identity below.
        claims_in_order: list[ClaimedPairing] = []
        missing: list[ClaimedPairing] = []
        pairings: list[tuple[OpponentEntry, OpponentEntry]] = []
        for claim in batch:
            if claim.worker_id != self.worker_id:
                logger.warning("Ignoring pairing %d claimed by %s", claim.id, claim.worker_id)
                continue
            entry_a = self.store.get_entry(claim.entry_a_id)
            entry_b = self.store.get_entry(claim.entry_b_id)
            if entry_a is None or entry_b is None:
                logger.warning(
                    "Entry disappeared for claim %d (a=%s b=%s) — marking failed",
                    claim.id, claim.entry_a_id, claim.entry_b_id,
                )
                missing.append(claim)
                continue
            pairings.append((entry_a, entry_b))
            claims_in_order.append(claim)

        if missing:
            self._finish_job(lambda: release_pairings(self.db_path, missing, status="failed"))
        if not pairings:
            return

        max_cached = self.concurrency.max_resident_models

        def _load_fn(entry: OpponentEntry) -> torch.nn.Module:
            return self.store.load_opponent_cached(
                entry, device=str(self.device), max_cached=max_cached,
            )

        def _release_fn(model_a: Any, model_b: Any) -> None:
            # With an LRU cache, the same model object is shared across slots
            # (entry 1 appears in pairings (1,2) and (1,3)).  release_models()
            # moves the shared object off GPU and would crash other slots
            # still using it.  Flush the CUDA allocator for freed blocks
            # instead; the cache manages model lifecycle and VRAM.
            if max_cached > 0:
                if self.device.type == "cuda":
                    with torch.cuda.device(self.device):
                        torch.cuda.empty_cache()
            else:
                release_models(model_a, model_b, device_type=self.device.type)

        try:
            results, stats = self._pool.run_round(
                vecenv,
                pairings,
                load_fn=_load_fn,
                release_fn=_release_fn,
                device=self.device,
                games_per_match=self.games_per_match,
                max_ply=self.max_ply,
                stop_event=self._stop_event,
                epoch=current_epoch,
                trainable_fn=self._is_trainable_match if self.dynamic_trainer is not None else None,
            )
        except Exception:
            logger.exception(
                "run_round raised — marking all %d claimed pairings failed",
                len(claims_in_order),
            )
            self._finish_job(lambda: release_pairings(self.db_path, claims_in_order, status="failed"))
            return

        self._record_results(
            results, pairings, claims_in_order, stats,
        )

    def _record_results(
        self,
        results: list[MatchResult],
        pairings: list[tuple[OpponentEntry, OpponentEntry]],
        claims_in_order: list[ClaimedPairing],
        stats: RoundStats,
    ) -> None:
        """Write Elo + result rows for each MatchResult; mark queue status.

        Matches each MatchResult back to its claim via OpponentEntry object
        identity so duplicate (entry_a_id, entry_b_id) pairs in a single
        batch are handled correctly.  Claimed pairings that have no
        corresponding result (e.g. pool-side load failure, early stop) are
        marked 'failed' so the queue row has a terminal status.

        Each result row is tagged with the claim's ``enqueued_epoch`` rather
        than the worker's current_epoch — a single batch may straddle
        multiple rounds, and the trainer epoch may have advanced since the
        pairing was queued.  Using ``enqueued_epoch`` keeps
        ``league_results`` / ``head_to_head`` / ``elo_history`` aligned with
        ``tournament_pairing_queue`` per round.
        """
        # Each get_entry creates a distinct object, even for repeated IDs.
        unmatched = {
            (id(a), id(b)): claim for (a, b), claim in zip(pairings, claims_in_order, strict=True)
        }
        matched: list[tuple[MatchResult, ClaimedPairing]] = []
        for result in results:
            if not (result.a_wins or result.b_wins or result.draws):
                continue
            claim = unmatched.pop((id(result.entry_a), id(result.entry_b)), None)
            if claim is None:
                logger.warning("No claim for result (%d,%d)", result.entry_a.id, result.entry_b.id)
                continue
            matched.append((result, claim))

        for claim in unmatched.values():
            logger.warning("Pairing %d had no result from run_round", claim.id)
        try:
            recorded = record_pairing_batch(
                self.role_elo_tracker, worker_id=self.worker_id, k_factor=self.k_factor,
                matched=matched, missing=unmatched.values(),
            )
        except WriterBusy:
            # BEGIN timed out before any result was applied. Never turn a
            # transient conflict into a permanently failed tournament round.
            logger.warning("Returning %d unrated pairings to the queue", len(claims_in_order))
            self._finish_job(lambda: release_pairings(self.db_path, claims_in_order, status="pending"))
            return
        except sqlite3.Error:
            # An ambiguous commit must not be replayed. Only still-playing
            # claims can be failed; already committed results remain untouched.
            logger.exception("Failed to commit tournament batch")
            self._finish_job(lambda: release_pairings(self.db_path, claims_in_order, status="failed"))
            return

        self._pairings_done += len(recorded)
        stats.pairings_completed = len(recorded)
        stats.total_games = sum(r.a_wins + r.b_wins + r.draws for r in recorded)
        logger.info(
            "Batch recorded: %d/%d pairings, %d games (simulation %.1fs)",
            stats.pairings_completed, stats.pairings_requested, stats.total_games, stats.round_duration_s,
        )
        try:
            write_tournament_stats(self.db_path, stats, mode="sidecar")
        except sqlite3.Error:
            logger.exception("Failed to publish tournament batch statistics")
        for result in recorded:
            self._train_dynamic_entries(result)

    @staticmethod
    def _is_trainable_match(a: OpponentEntry, b: OpponentEntry) -> bool:
        return is_training_match(a, b) and any(
            entry.role == Role.DYNAMIC and entry.training_enabled
            and entry.status == EntryStatus.ACTIVE for entry in (a, b)
        )

    def _train_dynamic_entries(self, result: MatchResult) -> None:
        trainer = self.dynamic_trainer
        if trainer is None or result.rollout is None:
            return
        current_a = self.store.get_entry(result.entry_a.id)
        current_b = self.store.get_entry(result.entry_b.id)
        if current_a is None or current_b is None or not is_training_match(current_a, current_b):
            return
        for side, entry in enumerate((current_a, current_b)):
            if (entry.role != Role.DYNAMIC or not entry.training_enabled
                    or entry.status != EntryStatus.ACTIVE):
                continue
            trainer.record_match(entry.id, result.rollout, side)
            if (trainer.should_update(entry.id) and not trainer.is_rate_limited()
                    and not trainer.is_gpu_backpressured(str(self.device))):
                try:
                    trainer.update(entry, str(self.device))
                except Exception:
                    logger.exception("Dynamic sidecar update failed for entry %d", entry.id)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tournament worker sidecar")
    p.add_argument("--config", required=True, help="Path to league TOML config")
    p.add_argument("--db-path", required=True)
    p.add_argument("--league-dir", required=True)
    p.add_argument("--worker-id", required=True)
    p.add_argument("--seed", type=int, help="Seed this worker's policy sampling stream")
    p.add_argument("--device", default=None,
                   help="Override config.league.tournament_device")
    return p


def main(argv: list[str] | None = None) -> int:
    from keisei.db import init_db
    from keisei.db.writer import writer_session

    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        logger.info("Received signal %d, stopping gracefully", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    cfg = load_config(Path(args.config))
    if cfg.league is None:
        raise SystemExit("Config has no [league] section — nothing to do")

    device = args.device or cfg.league.tournament_device or "cuda:1"
    if args.seed is not None:
        seed_all_ranks(args.seed)

    init_db(args.db_path)
    worker = TournamentWorker(
        db_path=args.db_path,
        league_dir=args.league_dir,
        worker_id=args.worker_id,
        device=device,
        concurrency=cfg.league.concurrency,
        games_per_match=cfg.league.tournament_games_per_match,
        max_ply=cfg.training.max_ply,
        move_count_scale=cfg.training.move_count_scale,
        max_staleness_epochs=cfg.league.max_staleness_epochs,
        k_factor=cfg.league.tournament_k_factor,
        stop_event=stop_event,
        dynamic_config=cfg.league.dynamic,
        learner_lr=float(cfg.training.algorithm_params.get("learning_rate", 2e-4)),
        role_elo_config=cfg.league.elo,
    )
    with worker.store, writer_session(args.db_path):
        worker.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
