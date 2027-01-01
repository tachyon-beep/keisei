"""Disposable v12 league driven through the production SQLite writer and stores."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from itertools import batched
from pathlib import Path

from keisei import db
from keisei.config import MatchSchedulerConfig, RoleEloConfig
from keisei.db.game_features import insert_game_features
from keisei.db.tournament import start_tournament_run
from keisei.db.tournament_queue import ClaimedPairing, claim_next_pairings_batch, enqueue_gauntlet, enqueue_pairings
from keisei.db.training_state import sample_time
from keisei.db.writer import writer_session
from keisei.training.concurrent_matches import MatchResult
from keisei.training.game_feature_tracker import GameFeatureRow, GameFeatureTracker
from keisei.training.league_results import record_pairing_batch
from keisei.training.match_scheduler import MatchScheduler, is_training_match
from keisei.training.opponent_store import OpponentStore
from keisei.training.role_elo import RoleEloTracker
from keisei.training.style_profiler import StyleProfiler
from keisei.training.tournament import LeagueTournament
from scripts.league_bench.contract import Client, Fixture, Pair, Played, Snapshot
from scripts.league_bench.workload import entries, history


def _seed(store: OpponentStore, history_count: int, in_process: bool) -> None:
    conn = store._conn
    with store.transaction():
        conn.executemany(
            """INSERT INTO league_entries
               (id, display_name, architecture, model_params, checkpoint_path, created_epoch, role, training_enabled)
               VALUES (?, ?, 'mlp', '{}', ?, ?, ?, ?)""",
            (
                (entry, f"Player {entry}", str(store.league_dir / f"{entry}.pt"), int(entry == 6), role, role == "dynamic")
                for entry, role in entries()
            ),
        )
        store.upsert_historical_slot(slot_index=0, target_epoch=0, entry_id=1, actual_epoch=0, selection_mode="fallback")
        enqueue_gauntlet(conn, epoch=1, learner_entry_id=6, games_per_matchup=4, num_slots=1)

    # Retired traffic contributes to history scans but not to the starting ratings,
    # participant counters or five-minute rate. Bound both the input and seed WAL.
    roster = {entry.id: entry for entry in store.list_entries()}

    def result_values(played: Played) -> tuple[int | str, ...]:
        a, b = roster[played.claim.entry_a_id], roster[played.claim.entry_b_id]
        return (
            a.id, b.id, "train" if is_training_match(a, b) else "calibration", a.role, b.role,
            played.wins_a + played.wins_b + played.draws, played.wins_a, played.wins_b, played.draws,
        )

    for batch in batched(history(history_count), 512):
        with store.transaction():
            conn.executemany(
                """INSERT INTO tournament_pairing_queue
                   (round_id, entry_a_id, entry_b_id, games_target, status, worker_id, claimed_at, completed_at, enqueued_epoch)
                   VALUES (?, ?, ?, ?, 'done', ?, '2000-01-01T00:00:00Z', '2000-01-01T00:00:00Z', 0)""",
                ((p.claim.round_id, p.claim.entry_a_id, p.claim.entry_b_id, p.claim.games_target, p.claim.worker_id) for p in batch),
            )
            conn.executemany(
                """INSERT INTO league_results
                   (epoch, entry_a_id, entry_b_id, match_type, role_a, role_b, num_games, wins_a, wins_b, draws, recorded_at)
                   VALUES (0, ?, ?, ?, ?, ?, ?, ?, ?, ?, '2000-01-01T00:00:00Z')""",
                map(result_values, batch),
            )
            insert_game_features(conn, [row for p in batch for row in p.features])

    db.write_training_state(store.db_path, {
        "config_json": "{}", "display_name": "SQLite benchmark", "model_arch": "mlp",
        "algorithm_name": "ppo", "started_at": sample_time(), "learner_entry_id": 6,
    })
    start_tournament_run(store.db_path, mode="in_process" if in_process else "sidecar")


class _Client:
    def __init__(self, store: OpponentStore) -> None:
        self.store = store
        self.tracker = RoleEloTracker(store, RoleEloConfig())

    @cached_property
    def _tournament(self) -> LeagueTournament:
        return LeagueTournament(self.store, MatchScheduler(MatchSchedulerConfig()), device="cpu", role_elo_tracker=self.tracker)

    def enqueue(self, epoch: int, pairs: list[Pair]) -> None:
        enqueue_pairings(self.store.db_path, round_id=epoch, epoch=epoch, pairings=pairs)

    def claim(self, worker: str, epoch: int, limit: int) -> list[ClaimedPairing]:
        # Never expire an accumulating backlog, even when paced epochs overlap.
        return claim_next_pairings_batch(
            self.store.db_path, worker_id=worker, limit=limit, current_epoch=epoch, max_staleness_epochs=2**31 - 1,
        )

    def _match(self, played: Played) -> MatchResult:
        claim = played.claim
        a = self.store.get_entry(claim.entry_a_id)
        b = self.store.get_entry(claim.entry_b_id)
        if a is None or b is None:
            raise LookupError(f"Missing opponent for pairing {claim.id}")
        # The games are already played. Supply completed rows, not live envs, so
        # record_pairing_batch still encodes the full production writer payload.
        features = GameFeatureTracker(0, a.id, b.id, claim.enqueued_epoch)
        features.completed_rows.extend(
            GameFeatureRow(
                **row, opening_seq_6=None, rook_moved_ply=None, king_displacement_20=0,
                first_capture_ply=None, first_drop_ply=None, num_captures=0, num_drops=0,
                num_promotions=0, num_early_drops=0, rook_moves_in_20=0, king_moves_in_30=0,
                num_repetitions=0, termination_reason=0,
            )
            for row in played.features
        )
        return MatchResult(a, b, played.wins_a, played.wins_b, played.draws, rollout=None, feature_tracker=features)

    def settle(self, results: list[Played], *, in_process: bool) -> int:
        if not results:
            return 0
        if not in_process:
            accepted = record_pairing_batch(
                self.tracker, worker_id=results[0].claim.worker_id, k_factor=16.0,
                matched=[(self._match(p), p.claim) for p in results], missing=(),
            )
            return len(accepted)

        # The in-process tournament commits each contextual-K rating locally,
        # then appends features for the committed matches in a separate batch.
        rows = []
        count = 0
        for played in results:
            claim = played.claim
            if self._tournament._record_match_result(
                epoch=claim.enqueued_epoch, entry_a_id=claim.entry_a_id, entry_b_id=claim.entry_b_id,
                a_wins=played.wins_a, b_wins=played.wins_b, draws=played.draws, rollout=None,
            ):
                count += 1
                rows.extend(played.features)
        db.write_game_features(self.store.db_path, rows)
        return count

    def publish(self, epoch: int) -> None:
        step = epoch * 512
        metrics = {"epoch": epoch, "step": step, "policy_loss": 0.1}
        db.write_epoch_summary(self.store.db_path, metrics, epoch, step, phase="update")
        self.store.carry_forward_elo(epoch)

    def profile(self) -> int:
        return StyleProfiler(self.store.db_path).recompute_all()

    def dashboard(self) -> None:
        db.read_league_data(self.store.db_path, max_results=500)
        db.read_tournament_stats(self.store.db_path)
        self.store._conn.execute(
            "SELECT epoch, learner_entry_id, games_per_matchup FROM tournament_gauntlet_queue WHERE status = 'pending' ORDER BY epoch"
        ).fetchall()

    def dynamic_update(self, entry: int, version: int) -> None:
        with self.store.transaction(immediate=True, operation="Dynamic publication"):
            changed = self.store._conn.execute(
                """UPDATE league_entries SET update_count = ?, last_train_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                   WHERE id = ? AND role = 'dynamic' AND status = 'active' AND training_enabled = 1 AND update_count = ?""",
                (version, entry, version - 1),
            ).rowcount
            if changed != 1:
                raise RuntimeError(f"Cannot publish Dynamic entry {entry} at version {version}")

    def snapshot(self) -> Snapshot:
        with self.store._conn as conn:
            conn.execute("BEGIN")
            matches, games = conn.execute("SELECT COUNT(*), COALESCE(SUM(num_games), 0) FROM league_results WHERE epoch > 0").fetchone()
            features = conn.execute("SELECT COUNT(*) FROM game_features WHERE epoch > 0").fetchone()[0]
            pending, playing, done = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE status = 'pending'), COUNT(*) FILTER (WHERE status = 'playing'),
                          COUNT(*) FILTER (WHERE status = 'done') FROM tournament_pairing_queue WHERE enqueued_epoch > 0"""
            ).fetchone()
            standings = [(r[0], r[1], r[2]) for r in conn.execute("SELECT id, elo_rating, games_played FROM league_entries ORDER BY id")]
        return Snapshot(matches, games, features, pending, playing, done, standings)


@dataclass(frozen=True)
class _Fixture:
    db_path: str
    directory: str

    @contextmanager
    def client(self) -> Iterator[Client]:
        with OpponentStore(self.db_path, self.directory) as store:
            yield _Client(store)


@contextmanager
def sqlite_fixture(directory: Path, history_count: int, *, in_process: bool = False) -> Iterator[Fixture]:
    """Create only in a fresh workspace; leave removal to the workspace owner."""
    if db.SCHEMA_VERSION != 12:
        raise RuntimeError("The SQLite benchmark requires the production v12 schema")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or any(directory.iterdir()):
        raise FileExistsError(f"SQLite benchmark needs a new empty directory: {directory}")
    path = directory.resolve() / "league.db"
    path.touch(mode=0o600, exist_ok=False)
    db_path = str(path)
    db.init_db(db_path)
    with OpponentStore(db_path, str(path.parent)) as store:
        _seed(store, history_count, in_process)
    fixture = _Fixture(db_path, str(path.parent))
    if in_process:
        # A fresh in-process league has no inbox and commits on the trainer thread.
        yield fixture
        return
    try:
        with writer_session(db_path):
            with OpponentStore(db_path, str(path.parent)) as store:
                # Force the child to load the lazy result handler before timing.
                record_pairing_batch(RoleEloTracker(store, RoleEloConfig()), worker_id="warmup", k_factor=16.0, matched=[], missing=())
            yield fixture
    finally:
        # The last client leaving signals idle exit. The elected writer releases
        # this lock only after it has drained the inbox and closed both databases.
        with open(db_path + ".writer.lock", "ab") as election:
            fcntl.flock(election, fcntl.LOCK_EX)
