"""Logged PostgreSQL 16+ benchmark slice. Never initialize a caller-supplied database."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from keisei.config import RoleEloConfig
from keisei.db.tournament_queue import ClaimedPairing
from keisei.training.match_scheduler import is_training_match
from keisei.training.opponent_store import OpponentEntry, Role, compute_elo_update
from keisei.training.role_elo import RoleEloRules
from keisei.training.style_profiler import StyleProfiler
from keisei.training.tournament import majority_wins_result
from scripts.league_bench.contract import Client, Fixture, Pair, Played, Snapshot
from scripts.league_bench.workload import entries, history

if TYPE_CHECKING:
    from psycopg import Connection, Cursor

    _Connection = Connection[dict[str, Any]]
    _Cursor = Cursor[dict[str, Any]]

_RULES = RoleEloRules(RoleEloConfig())


@contextmanager
def _connect(dsn: str, database: str | None = None) -> Iterator[_Connection]:
    import psycopg
    from psycopg.rows import dict_row

    try:
        conn = psycopg.connect(
            dsn, dbname=database, autocommit=True, row_factory=dict_row, connect_timeout=10, application_name="keisei-league-bench",
        )
    except (psycopg.Error, ValueError) as exc:
        # Even a libpq parsing error can quote password-bearing input.
        raise RuntimeError(f"PostgreSQL benchmark connection failed ({type(exc).__name__})") from None
    with conn:
        if conn.info.server_version < 160000:
            raise RuntimeError("The league benchmark requires PostgreSQL 16 or newer")
        settings = conn.execute(
            """SELECT current_database() AS db, current_setting('fsync') AS fsync,
                      current_setting('full_page_writes') AS full_page_writes,
                      current_setting('synchronous_commit') AS synchronous_commit"""
        ).fetchone()
        assert settings is not None
        if database is not None and settings["db"] != database:
            raise RuntimeError("PostgreSQL did not connect to the new benchmark database")
        for key in ("fsync", "full_page_writes", "synchronous_commit"):
            if settings[key] != "on":
                raise RuntimeError(f"The PostgreSQL benchmark requires {key}=on")
        if database is not None:
            conn.execute(
                "SET search_path TO public; SET lock_timeout TO '10s'; SET statement_timeout TO '5min'; "
                "SET idle_in_transaction_session_timeout TO '60s'"
            )
        yield conn


@dataclass(frozen=True)
class _PostgresFixture:
    dsn: str = field(repr=False)
    database: str

    @contextmanager
    def client(self) -> Iterator[Client]:
        with _connect(self.dsn, self.database) as conn:
            yield _PostgresClient(conn)


@contextmanager
def postgres_fixture(dsn: str, history_count: int) -> Iterator[Fixture]:
    """Use the DSN for maintenance only; a failed CREATE must never cause a DROP."""
    from psycopg import sql

    if not dsn.strip() or history_count < 0:
        raise ValueError("A maintenance DSN and nonnegative history count are required")
    database = f"keisei_bench_{uuid4().hex}"
    name = sql.Identifier(database)
    with _connect(dsn) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(name))
        try:
            with _connect(dsn, database) as conn:
                _seed(conn, history_count)
            yield _PostgresFixture(dsn, database)
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(name))


def _lock_entries(cur: _Cursor, ids: list[int]) -> dict[int, OpponentEntry]:
    cur.execute(
        """SELECT id, role, display_name, architecture, model_params, checkpoint_path, created_epoch,
                  created_at::text AS created_at, flavour_facts, elo_rating, elo_frontier, elo_dynamic, elo_recent,
                  elo_historical, games_played, update_count
           FROM league_entries WHERE id = ANY(%s) ORDER BY id FOR NO KEY UPDATE""",
        (ids,),
    )
    players = {}
    for row in cur:
        row["role"] = Role(row["role"])
        players[row["id"]] = OpponentEntry(**row)
    return players


def _copy_features(cur: _Cursor, matches: Sequence[Played]) -> None:
    with cur.copy(
        """COPY game_features (checkpoint_id, opponent_id, epoch, side, result, total_plies, first_action, opening_seq_3)
           FROM STDIN"""
    ) as stream:
        for match in matches:
            for row in match.features:
                stream.write_row((
                    row["checkpoint_id"], row["opponent_id"], row["epoch"], row["side"], row["result"],
                    row["total_plies"], row["first_action"], row["opening_seq_3"],
                ))


def _seed(conn: _Connection, history_count: int) -> None:
    roster = entries()
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(Path(__file__).with_suffix(".sql").read_text(encoding="utf-8"))
        cur.executemany(
            "INSERT INTO league_entries (id, role, display_name, checkpoint_path) VALUES (%s, %s, %s, %s)",
            ((i, role, f"Entry {i}", f"entry/{i}") for i, role in roster),
        )
        cur.execute("INSERT INTO training_state (id, learner_entry_id, epoch, step) VALUES (1, 6, 0, 0)")
        cur.execute(
            "INSERT INTO tournament_gauntlet_queue (epoch, learner_entry_id, historical_entry_id, games_per_matchup) VALUES (1, 6, 1, 4)"
        )
        if history_count:
            players = _lock_entries(cur, [entry_id for entry_id, _ in roster])

    # Prehistory loads the same scans as a long-lived league, not the measured standings.
    for batch in batched(history(history_count), 1024):
        with conn.transaction(), conn.cursor() as cur:
            with cur.copy(
                """COPY tournament_pairing_queue (round_id, entry_a_id, entry_b_id, games_target, status, worker_id, enqueued_epoch)
                   FROM STDIN"""
            ) as jobs:
                for match in batch:
                    c = match.claim
                    jobs.write_row((c.round_id, c.entry_a_id, c.entry_b_id, c.games_target, "done", c.worker_id, c.enqueued_epoch))
            with cur.copy(
                """COPY league_results (epoch, entry_a_id, entry_b_id, match_type, role_a, role_b, num_games, wins_a, wins_b, draws)
                   FROM STDIN"""
            ) as results:
                for match in batch:
                    a, b = players[match.claim.entry_a_id], players[match.claim.entry_b_id]
                    results.write_row((
                        match.claim.enqueued_epoch, a.id, b.id, "train" if is_training_match(a, b) else "calibration",
                        a.role.value, b.role.value, match.wins_a + match.wins_b + match.draws, match.wins_a, match.wins_b, match.draws,
                    ))
            _copy_features(cur, batch)
    conn.execute("ANALYZE league_entries, tournament_pairing_queue, league_results, game_features")


def _lock_owned(cur: _Cursor, results: list[Played]) -> list[Played]:
    cur.execute(
        """SELECT id, round_id, entry_a_id, entry_b_id, games_target, worker_id, status, enqueued_epoch
           FROM tournament_pairing_queue WHERE status = 'playing' AND id = ANY(%s)
           ORDER BY id FOR NO KEY UPDATE""",
        ([r.claim.id for r in results],),
    )
    # Compare the entire claim under its job lock. Consume it once even within a batch.
    owned = {ClaimedPairing(**row) for row in cur}
    accepted = []
    for result in results:
        if result.claim in owned:
            owned.remove(result.claim)
            accepted.append(result)
    return accepted


def _rate(
    cur: _Cursor, players: dict[int, OpponentEntry], result: Played, in_process: bool, ratings: list[tuple[Any, ...]],
) -> bool:
    c = result.claim
    a, b = players[c.entry_a_id], players[c.entry_b_id]
    games = result.wins_a + result.wins_b + result.draws
    if len(result.features) != 2 * games:
        raise ValueError("Expected two benchmark feature rows per game")
    score = majority_wins_result(result.wins_a, result.wins_b, result.draws)
    context = _RULES.determine_match_context(a, b)
    col_a, col_b, role_k = _RULES.resolve_context(a, b, context)
    assert col_b is not None  # Only historical benchmarks have a frozen anchor.
    before_a, before_b = getattr(a, col_a.value), getattr(b, col_b.value)
    after_a, after_b = compute_elo_update(before_a, before_b, score, role_k)
    composite_k = _RULES.k_for_context(context) if in_process else 16.0
    new_a, new_b = compute_elo_update(a.elo_rating, b.elo_rating, score, composite_k)
    cur.execute(
        """INSERT INTO league_results
               (epoch, pairing_id, local_id, entry_a_id, entry_b_id, match_type, role_a, role_b,
                num_games, wins_a, wins_b, draws, elo_before_a, elo_after_a, elo_before_b, elo_after_b,
                training_updates_a, training_updates_b)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (epoch, local_id) DO NOTHING""",
        (
            c.enqueued_epoch, None if in_process else c.id, c.id if in_process else None, a.id, b.id,
            "train" if is_training_match(a, b) else "calibration", a.role.value, b.role.value, games,
            result.wins_a, result.wins_b, result.draws, before_a, after_a if a.id != b.id else after_b,
            before_b, after_b, a.update_count, b.update_count,
        ),
    )
    if cur.rowcount == 0:
        return False

    # Compose overlapping pairings in settlement order, then pipeline the SQL writes.
    # As in OpponentStore, self-play counts both sides but spends protection only once.
    for player, opponent, column, role_rating, rating, decrement in (
        (a, b, col_a, after_a, new_a, 1), (b, a, col_b, after_b, new_b, int(a.id != b.id)),
    ):
        changes: dict[str, Any] = {column.value: role_rating}
        updated = replace(player, elo_rating=rating, **changes)
        players[player.id] = updated
        ratings.append((
            rating, updated.elo_frontier, updated.elo_dynamic, updated.elo_recent, games,
            games if opponent.role == Role.FRONTIER_STATIC else 0, games if opponent.role == Role.DYNAMIC else 0,
            games if opponent.role == Role.RECENT_FIXED else 0, decrement, player.id, c.enqueued_epoch,
        ))
    return True


def _matchups(results: list[Played]) -> Iterator[tuple[int, ...]]:
    for result in results:
        a, b = result.claim.entry_a_id, result.claim.entry_b_id
        if a == b:
            continue
        wins_a, wins_b = result.wins_a, result.wins_b
        if a > b:
            a, b, wins_a, wins_b = b, a, wins_b, wins_a
        yield a, b, wins_a, wins_b, result.draws, wins_a + wins_b + result.draws, result.claim.enqueued_epoch


class _PostgresClient:
    def __init__(self, conn: _Connection) -> None:
        self.conn = conn

    def enqueue(self, epoch: int, pairs: list[Pair]) -> None:
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO tournament_pairing_queue (round_id, entry_a_id, entry_b_id, games_target, enqueued_epoch)
                   VALUES (%s, %s, %s, %s, %s)""",
                ((epoch, a, b, games, epoch) for a, b, games in pairs),
            )

    def claim(self, worker: str, epoch: int, limit: int) -> list[ClaimedPairing]:
        if limit < 0:
            raise ValueError("Claim limit must be nonnegative")
        # No age cutoff: a backlog must be measured, not expired. Autocommit releases
        # the locks before the caller starts simulation, even for multi-wave claims.
        rows = self.conn.execute(
            """WITH picked AS (
                   SELECT id FROM tournament_pairing_queue WHERE status = 'pending'
                   ORDER BY priority DESC, id LIMIT %s FOR NO KEY UPDATE SKIP LOCKED
               ), claimed AS (
                   UPDATE tournament_pairing_queue AS q
                   SET status = 'playing', worker_id = %s, claimed_at = clock_timestamp()
                   FROM picked WHERE picked.id = q.id RETURNING q.*
               )
               SELECT id, round_id, entry_a_id, entry_b_id, games_target, worker_id, status, enqueued_epoch
               FROM claimed ORDER BY priority DESC, id""",
            (limit, worker),
        )
        return [ClaimedPairing(**row) for row in rows]

    def settle(self, results: list[Played], *, in_process: bool) -> int:
        if not results:
            return 0
        with self.conn.transaction(), self.conn.cursor() as cur:
            if not in_process:
                results = _lock_owned(cur, results)
                if not results:
                    return 0
            ids = {i for r in results for i in (r.claim.entry_a_id, r.claim.entry_b_id)}
            players = _lock_entries(cur, list(ids))
            ratings: list[tuple[Any, ...]] = []
            accepted = []
            for result in results:
                if _rate(cur, players, result, in_process, ratings):
                    accepted.append(result)
            if not accepted:
                return 0
            cur.executemany(
                """WITH rated AS (
                       UPDATE league_entries SET elo_rating = %s, elo_frontier = %s, elo_dynamic = %s, elo_recent = %s,
                           games_played = games_played + %s, games_vs_frontier = games_vs_frontier + %s,
                           games_vs_dynamic = games_vs_dynamic + %s, games_vs_recent = games_vs_recent + %s,
                           protection_remaining = greatest(0, protection_remaining - %s), last_match_at = clock_timestamp()
                       WHERE id = %s RETURNING id, elo_rating
                   ) INSERT INTO elo_history (entry_id, epoch, elo_rating) SELECT id, %s, elo_rating FROM rated""",
                ratings,
            )
            cur.executemany(
                """INSERT INTO head_to_head AS h (entry_a_id, entry_b_id, wins_a, wins_b, draws, games, last_epoch)
                   VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (entry_a_id, entry_b_id) DO UPDATE SET
                       wins_a = h.wins_a + excluded.wins_a, wins_b = h.wins_b + excluded.wins_b,
                       draws = h.draws + excluded.draws, games = h.games + excluded.games,
                       last_epoch = greatest(h.last_epoch, excluded.last_epoch), updated_at = clock_timestamp()""",
                _matchups(accepted),
            )
            _copy_features(cur, accepted)
            if not in_process:
                cur.execute(
                    "UPDATE tournament_pairing_queue SET status = 'done', completed_at = clock_timestamp() WHERE id = ANY(%s)",
                    ([r.claim.id for r in accepted],),
                )
            return len(accepted)

    def publish(self, epoch: int) -> None:
        step = epoch * 512
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("UPDATE training_state SET epoch = %s, step = %s WHERE id = 1", (epoch, step))
            cur.execute(
                """INSERT INTO metrics (epoch, step, policy_loss) VALUES (%s, %s, 0.1)
                   ON CONFLICT (epoch) DO UPDATE SET step = excluded.step, policy_loss = excluded.policy_loss""",
                (epoch, step),
            )
            cur.execute(
                """INSERT INTO elo_history (entry_id, epoch, elo_rating)
                   SELECT id, %s, elo_rating FROM league_entries ORDER BY id FOR NO KEY UPDATE""",
                (epoch,),
            )

    def dynamic_update(self, entry: int, version: int) -> None:
        updated = self.conn.execute(
            """UPDATE league_entries SET update_count = %s, last_train_at = clock_timestamp()
               WHERE id = %s AND role = 'dynamic' AND update_count = %s""",
            (version, entry, version - 1),
        )
        if updated.rowcount != 1:
            raise RuntimeError(f"Rejected Dynamic update for entry {entry} at version {version}")

    def profile(self) -> int:
        from psycopg.types.json import Jsonb

        # Finish the scan before computing profiles. Don't hold a transaction over CPU work.
        profiles = StyleProfiler.compute_profiles(self.conn.execute("SELECT * FROM game_features ORDER BY id").fetchall())
        if profiles:
            with self.conn.transaction(), self.conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO style_profiles (checkpoint_id, profile) VALUES (%s, %s)
                       ON CONFLICT (checkpoint_id) DO UPDATE SET profile = excluded.profile, updated_at = now()""",
                    ((p["checkpoint_id"], Jsonb(p)) for p in profiles),
                )
        return len(profiles)

    @contextmanager
    def _read_snapshot(self) -> Iterator[_Cursor]:
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            yield cur

    def dashboard(self) -> None:
        with self._read_snapshot() as cur:
            cur.execute("SELECT * FROM league_entries ORDER BY elo_rating DESC, id").fetchall()
            cur.execute("SELECT * FROM league_results ORDER BY id DESC LIMIT 500").fetchall()
            cur.execute(
                "SELECT count(*) AS matches, count(DISTINCT epoch) AS rounds, coalesce(sum(num_games), 0) AS games FROM league_results"
            ).fetchone()
            cur.execute(
                """SELECT entry_id, sum(w) AS wins, sum(l) AS losses, sum(draws) AS draws, sum(num_games) AS games FROM (
                       SELECT entry_a_id AS entry_id, wins_a AS w, wins_b AS l, draws, num_games FROM league_results UNION ALL
                       SELECT entry_b_id, wins_b, wins_a, draws, num_games FROM league_results
                   ) AS sides GROUP BY entry_id ORDER BY entry_id"""
            ).fetchall()
            cur.execute(
                """SELECT count(*) FILTER (WHERE status = 'pending') AS pending, count(*) FILTER (WHERE status = 'playing') AS claimed,
                          coalesce(min(round_id) FILTER (WHERE status = 'playing'), min(round_id)) AS active_round
                   FROM tournament_pairing_queue WHERE status IN ('pending', 'playing')"""
            ).fetchone()
            cur.execute("SELECT * FROM tournament_gauntlet_queue WHERE status = 'pending' ORDER BY epoch").fetchall()

    def snapshot(self) -> Snapshot:
        with self._read_snapshot() as cur:
            totals = cur.execute(
                """SELECT queue.*, results.*, (SELECT count(*) FROM game_features WHERE epoch > 0) AS features
                   FROM (
                       SELECT count(*) FILTER (WHERE status = 'pending') AS pending,
                              count(*) FILTER (WHERE status = 'playing') AS playing,
                              count(*) FILTER (WHERE status = 'done') AS done
                       FROM tournament_pairing_queue WHERE enqueued_epoch > 0
                   ) AS queue CROSS JOIN (
                       SELECT count(*) AS matches, coalesce(sum(num_games), 0) AS games FROM league_results WHERE epoch > 0
                   ) AS results"""
            ).fetchone()
            assert totals is not None
            standings = [
                (row["id"], row["elo_rating"], row["games_played"])
                for row in cur.execute("SELECT id, elo_rating, games_played FROM league_entries ORDER BY id")
            ]
            return Snapshot(standings=standings, **totals)
