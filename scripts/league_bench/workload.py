"""Matched, schedule-independent outcomes for the two storage engines."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations

from keisei.db.tournament_queue import ClaimedPairing
from scripts.league_bench.contract import Pair, Played


def entries() -> list[tuple[int, str]]:
    roles = ["frontier_static"] * 5 + ["recent_fixed"] * 5 + ["dynamic"] * 10
    return list(enumerate(roles, 1))


def pairings(full_round: bool) -> list[Pair]:
    if full_round:
        return [(a, b, 4) for a, b in combinations(range(1, 21), 2)]
    # The first ten jobs share no rows; the next ten compete for one player.
    return [(a, a + 10, 4) for a in range(1, 11)] + [(11, b, 4) for b in (*range(2, 11), 12)]


def local_claim(epoch: int, index: int, pair: Pair) -> ClaimedPairing:
    return ClaimedPairing(index, epoch, *pair, "trainer", "playing", epoch)


def play(claim: ClaimedPairing) -> Played:
    """Generate one feature per player per game, without loading models or touching CUDA."""
    a, b, epoch = claim.entry_a_id, claim.entry_b_id, claim.enqueued_epoch
    if claim.games_target != 4:
        raise ValueError("The paired workload requires four games per pairing")
    seed = 17 * a + 31 * b + epoch
    outcomes = ((3, 0, 1), (1, 3, 0), (1, 1, 2), (2, 1, 1))
    wins_a, wins_b, draws = outcomes[seed % len(outcomes)]
    features = []
    for game in range(claim.games_target):
        winner = a if game < wins_a else b if game < wins_a + wins_b else None
        for side, (player, opponent) in enumerate(((a, b), (b, a))):
            features.append({
                "checkpoint_id": player, "opponent_id": opponent, "epoch": epoch,
                "side": "black" if side == game % 2 else "white",
                "result": "draw" if winner is None else "win" if winner == player else "loss",
                "total_plies": 80 + (seed + game) % 300, "first_action": (seed + side) % 81,
                "opening_seq_3": f"{seed % 81},12,35",
            })
    return Played(claim, wins_a, wins_b, draws, features)


def history(count: int) -> Iterator[Played]:
    pairs = pairings(full_round=True)
    for index in range(count):
        yield play(local_claim(0, index + 1, pairs[index % len(pairs)]))
