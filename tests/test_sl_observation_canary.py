"""SL records must match the live native policy, observation and score contracts."""

import numpy as np
import pytest
from shogi_gym import SpectatorEnv, VecEnv

from keisei.sl.dataset import SCORE_NORMALIZATION, SLDataset
from keisei.sl.prepare import prepare_sl_data


@pytest.mark.parametrize(
    "filename,content",
    [
        ("game.sfen", "result:win_black\nstartpos\n7g7f\n3c3d\n8h2b+\n3a2b\nB*5e\n"),
        ("game.csa", "V2.2\nPI,+\n+7776FU,T2,-3334FU,T3\n+8822UM\n-3122GI\n+0055KA\n-%TORYO\n"),
    ],
)
def test_positions_match_live_rollout_through_capture_promotion_and_drop(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_text(content)
    output = tmp_path / "processed"
    prepare_sl_data([str(path)], str(output), min_ply=1, shard_size=2, max_ply=512)
    dataset = SLDataset(output)
    assert [count for _, count in dataset.shards] == [2, 2, 1]

    spectator = SpectatorEnv(max_ply=512, action_mode="spatial")
    vector = VecEnv(1, max_ply=512, observation_mode="katago", action_mode="spatial")
    state = vector.reset()
    for index, usi in enumerate(["7g7f", "3c3d", "8h2b+", "3a2b", "B*5e"]):
        item = dataset[index]
        np.testing.assert_array_equal(item["observation"].numpy(), state.observations[0])
        action = item["policy_target"].item()
        assert state.legal_masks[0, action]
        assert (action, usi) in spectator.legal_moves_with_usi()
        assert item["value_target"].item() == (0 if spectator.current_player == "black" else 2)
        spectator.step(action)
        state = vector.step([action])
        expected = state.step_metadata.material_balance[0] / SCORE_NORMALIZATION
        assert item["score_target"].item() == pytest.approx(expected)


@pytest.mark.parametrize(
    "filename,content",
    [
        ("game.sfen", "result:win_black\n4k4/9/9/9/9/9/9/9/4K4 w R2p 1\nP*5h\n5i5h\n"),
        ("game.SfEn", "result:win_black\nsfen 4k4/9/9/9/9/9/9/9/4K4 w R2p 1\nP*5h\n5i5h\n"),
        ("game.CSA", "P+59OU00HI\nP-51OU00FU00FU\n-\n-0058FU\n+5958OU\n%TORYO\n"),
    ],
)
def test_white_start_hand_check_and_capture(tmp_path, filename, content):
    (tmp_path / filename).write_text(content)
    output = tmp_path / "processed"
    prepare_sl_data([str(tmp_path)], str(output), min_ply=1)
    dataset = SLDataset(output)
    assert len(dataset) == 2
    env = SpectatorEnv.from_sfen("4k4/9/9/9/9/9/9/9/4K4 w R2p 1", action_mode="spatial")
    for i, (usi, value, raw_score) in enumerate([("P*5h", 2, -8), ("5i5h", 0, 10)]):
        item = dataset[i]
        np.testing.assert_array_equal(item["observation"].numpy(), env.get_observation("katago"))
        assert item["observation"][48, 0, 0].item() == i
        assert item["value_target"].item() == value
        assert item["score_target"].item() == pytest.approx(raw_score / SCORE_NORMALIZATION)
        action = item["policy_target"].item()
        assert (action, usi) in env.legal_moves_with_usi()
        env.step(action)


def test_handicap_preserves_removed_pieces_and_side_to_move(tmp_path):
    path = tmp_path / "handicap.csa"
    path.write_text("PI82HI22KA\n-\n-3334FU\n+7776FU\n%KACHI\n")
    output = tmp_path / "processed"
    prepare_sl_data([str(path)], str(output), min_ply=1)
    dataset = SLDataset(output)
    env = SpectatorEnv.from_sfen("lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1", action_mode="spatial")
    np.testing.assert_array_equal(dataset[0]["observation"].numpy(), env.get_observation("katago"))
    assert [dataset[i]["value_target"].item() for i in range(2)] == [0, 2]
    scores = [dataset[i]["score_target"].item() for i in range(2)]
    assert scores == pytest.approx([-18 / SCORE_NORMALIZATION, 18 / SCORE_NORMALIZATION])


def test_csa_promoted_piece_and_remaining_material_in_hand(tmp_path):
    path = tmp_path / "setup.csa"
    path.write_text("P+59OU55UM\nP-51OU00AL\n+\n+5566UM\n%TORYO\n")
    output = tmp_path / "processed"
    prepare_sl_data([str(path)], str(output), min_ply=1)
    item = SLDataset(output)[0]
    env = SpectatorEnv.from_sfen("4k4/9/9/9/4+B4/9/9/9/4K4 b 2rb4g4s4n4l18p 1", action_mode="spatial")
    np.testing.assert_array_equal(item["observation"].numpy(), env.get_observation("katago"))
    assert (item["policy_target"].item(), "5e6f") in env.legal_moves_with_usi()
    assert item["score_target"].item() == pytest.approx((10 - 118) / SCORE_NORMALIZATION)
