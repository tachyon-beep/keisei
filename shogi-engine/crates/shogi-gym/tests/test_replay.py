"""Public native replay contract: complete records, real endings, no auto-reset."""

import numpy as np
import pytest
from shogi_gym import SpectatorEnv, replay_game

CYCLE = ["5i6h", "5a6b", "6h5i", "6b5a"]


@pytest.mark.parametrize(
    "start,moves,outcome,error",
    [
        ("startpos", [], "draw", "no moves"),
        ("startpos", ["7g7f"], "unknown", "outcome"),
        ("9/9/9/9/9/9/9/9/9 w - 1", ["5a5b"], "draw", "invalid SFEN"),
        ("Kr7/1g7/9/9/9/9/9/9/8k b - 1", ["9a9b"], "win_white", "game ended"),
        ("startpos", ["7g7f", "3c3d", "7f7d"], "draw", "ply 3: illegal move 7f7d"),
        ("startpos", ["7g7f+"], "draw", "illegal move"),
        ("startpos", ["P*5e"], "draw", "illegal move"),
        ("startpos", ["0g0f"], "draw", "illegal move"),
        ("startpos", ["7g7f?"], "draw", "illegal move"),
        ("startpos", CYCLE * 3, "win_black", "contradicts Repetition"),
        ("startpos", CYCLE * 3 + ["7g7f"], "draw", "ply 13: .*game ended"),
        ("5k3/9/4R4/9/9/9/9/9/4K4 b - 1", ["5c4c", "4a5a", "4c5c", "5a4a"] * 3, "draw", "PerpetualCheck"),
    ],
)
def test_bad_record_raises_value_error(start, moves, outcome, error):
    with pytest.raises(ValueError, match=error):
        replay_game(start, moves, outcome)


def test_partial_sfen_matches_startpos_observations_from_first_replayed_move():
    after_7g7f = "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2"
    moves = ["3c3d", "2g2f", "8c8d"]
    full = replay_game("startpos", ["7g7f", *moves], "draw", max_ply=500)
    partial = replay_game(after_7g7f, moves, "draw", max_ply=500)

    np.testing.assert_array_equal(partial.observations, full.observations[1:])
    np.testing.assert_allclose(partial.observations[:, 43, 0, 0], [0.002, 0.004, 0.006])


def test_max_sfen_move_number_clamps_without_wrapping_or_inventing_history():
    sfen = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 4294967295"
    game = replay_game(sfen, CYCLE * 2, "draw", max_ply=500)
    np.testing.assert_array_equal(game.observations[:, 43], 1.0)
    np.testing.assert_array_equal(game.observations[::4, 44:46, 0, 0], [[0, 0], [1, 0]])


def test_repetition_features_survive_training_ply_cutoff_until_real_ending():
    game = replay_game("startpos", CYCLE * 3, "draw", max_ply=2)
    assert game.observations.shape == (12, 50, 9, 9)
    assert game.observations.dtype == np.float32
    assert game.policy_targets.dtype == game.value_targets.dtype == np.int64
    assert game.material_balance.dtype == np.int32
    np.testing.assert_array_equal(game.observations[:4, 43, 0, 0], [0, 0.5, 1, 1])
    np.testing.assert_array_equal(game.observations[::4, 44:46, 0, 0], [[0, 0], [1, 0], [0, 1]])
    np.testing.assert_array_equal(game.value_targets, np.ones(12))
    np.testing.assert_array_equal(game.material_balance, np.zeros(12))


def test_forced_move_from_check_uses_white_perspective_and_captured_rook():
    sfen = "4k4/4R4/9/9/9/9/9/9/4K4 w - 1"
    game = replay_game(sfen, ["5a5b"], "win_white")
    spectator = SpectatorEnv.from_sfen(sfen, action_mode="spatial")
    np.testing.assert_array_equal(game.observations[0], spectator.get_observation("katago"))
    assert (game.policy_targets[0], "5a5b") in spectator.legal_moves_with_usi()
    assert game.value_targets[0] == 0
    assert game.material_balance[0] == 10
