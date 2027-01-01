"""Matched opening, horizon, colour and uncertainty contracts."""

import json
import sys

import numpy as np
import pytest
import torch

from keisei.training.model_registry import build_model
from keisei.training.paired_evaluation import _conversion, _estimate, _Game, _openings, _play, _scores, main, run_benchmark


@pytest.fixture
def policy():
    pytest.importorskip("shogi_gym", reason="Requires the compiled Rust engine")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            model = build_model("mlp", {"hidden_sizes": [4]}).eval()
            with torch.no_grad():
                model.policy_fc.weight.zero_()
                model.policy_fc.bias.zero_()
            yield model
    finally:
        torch.set_num_threads(threads)


def test_paired_uncertainty_uses_openings_not_games_or_references():
    def scores(outcomes):
        games = [_Game(i, ref, color, 20, outcome, None) for ref in (0, 1) for color in ("black", "white")
                 for i, outcome in enumerate(outcomes)]
        return _scores(games, len(outcomes))

    a = scores(["win", "loss", "draw", "truncation"])
    b = scores(["win", "loss", "loss", "win"])
    np.testing.assert_array_equal(a, [1, 0, 0.5, 0.5])
    delta = _estimate(b - a, delta=True)
    assert delta["openings"] == 4 and delta["mean"] == 0
    assert delta["se"] == pytest.approx((1 / 24) ** 0.5)
    assert delta["ci95"] == pytest.approx([-1.96 * delta["se"], 1.96 * delta["se"]])
    assert _estimate(a - a, delta=True)["ci95"] is None
    assert _estimate(a[:1])["se"] is None


def test_live_material_leads_count_unconverted_and_reversed_games():
    games = [_Game(i, 0, "black", 768, outcome, balance) for i, (outcome, balance) in enumerate([
        ("loss", None), ("win", 7), ("loss", 1), ("truncation", 1), ("loss", -3), ("draw", -6), ("draw", 0),
    ])]
    live = _conversion(games)
    assert (live["games"], live["decisive"], live["draws"], live["truncations"]) == (6, 3, 2, 1)
    assert live["candidate_ahead"]["conversion_rate"] == pytest.approx(1 / 3)
    assert live["reference_ahead"]["conversion_rate"] == 0.5
    assert live["equal_material"]["draws"] == 1
    assert _conversion(games[:1])["candidate_ahead"]["conversion_rate"] is None


@pytest.mark.parametrize("color", [0, 1])
def test_boundary_repetition_is_not_live_and_does_not_restart_a_finished_lane(policy, color):
    from shogi_gym import SpatialActionMapper

    encode = SpatialActionMapper().encode_board_move
    # The two kings step out and back, repeating startpos a fourth time at ply 12.
    cycle = [encode(76, 67, False, False), encode(4, 13, False, True),
             encode(67, 76, False, False), encode(13, 4, False, True)]
    # In lane two White first captures the central pawn; the same king moves
    # now leave White ahead, but not yet at the repetition limit.
    capture = [encode(58, 49, False, False), encode(22, 31, False, True),
               encode(49, 40, False, False), encode(31, 40, False, True)]
    prefixes = [(cycle * 3)[:-1], capture + (cycle * 2)[:-1]]
    with torch.no_grad():
        policy.policy_fc.bias[cycle[-1]] = 1000
    games = _play(policy, policy, prefixes, offset=0, ref=0, color=color, cap=13, short_ply=12, seed=8)
    assert [(g.plies, g.outcome) for g in games] == [(12, "draw"), (13, "truncation")]
    assert games[0].material_at_short is None
    assert games[0].termination_reason == 2
    assert (games[1].material_at_short > 0) == (color == 1)
    assert _conversion(games)["games"] == 1


def test_true_caps_match_policy_draws_but_not_move_count_inputs(policy):
    prefixes = _openings(2, length=1, cap=5, seed=4)
    trace = []
    handle = policy.register_forward_pre_hook(lambda _, args: trace.append(args[0].clone()))

    def play(cap, offset=0, color=0, scale=None):
        trace.clear()
        _play(policy, policy, prefixes[offset:], offset=offset, ref=0, color=color, cap=cap,
              short_ply=5, seed=7, move_count_scale=scale)
        return torch.stack(trace)

    try:
        short, long = play(5), play(7)
        assert short[0, 0, 43, 0, 0].item() == pytest.approx(1 / 5)
        assert long[0, 0, 43, 0, 0].item() == pytest.approx(1 / 7)
        # Uniform policies ignore that input: matched streams reproduce their moves.
        assert torch.equal(short[:, :, :43], long[:4, :, :43])
        assert torch.equal(long[:, 1:], play(7, offset=1))
        assert not torch.equal(long, play(7, color=1))
        fixed = play(7, scale=5)
        assert torch.equal(short, fixed[:4])
        assert (fixed[4:, :, 43] == 1).all()
    finally:
        handle.remove()


def test_cli_reports_matched_replay_with_fixed_legacy_toml(policy, tmp_path, monkeypatch, capsys):
    paths = [tmp_path / f"{name}.pt" for name in ("old", "new", "ref1", "ref2")]
    for path in paths:
        torch.save(policy.state_dict(), path)
    config = tmp_path / "train.toml"
    config.write_text('[model]\narchitecture="mlp"\n[model.params]\nhidden_sizes=[4]\n')
    monkeypatch.setattr(sys, "argv", [
        "paired_evaluation", "--candidate", str(paths[0]), "--candidate", str(paths[1]),
        "--reference", str(paths[2]), "--reference", str(paths[3]), "--config", str(config),
        "--openings", "2", "--opening-plies", "1", "--short-ply", "2", "--long-ply", "3", "--seed", "41",
        "--include-fixed-scale",
    ])
    before = torch.get_rng_state()
    main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(before, torch.get_rng_state())
    assert report["prefixes"] == _openings(2, length=1, cap=2, seed=41)
    first, second = report["results"]
    for name, plies in (("short", 2), ("long", 3), ("long_fixed", 3)):
        arm = second[name]
        assert arm["records"] == first[name]["records"]
        assert arm["truncations"] == 8 and arm["draws"] == 0
        assert arm["score"]["mean"] == 0.5 and arm["score_minus_first"]["mean"] == 0
        assert {(g["opening"], g["reference"], g["candidate_color"], g["plies"]) for g in arm["records"]} == {
            (i, j, color, plies) for i in (0, 1) for j in (0, 1) for color in ("black", "white")
        }
    assert second["long"]["live_at_short"]["truncations"] == 8


def test_single_condition_keeps_initial_separate_from_first_candidate(policy, tmp_path, monkeypatch, capsys):
    initial = tmp_path / "initial.pt"
    paths = [tmp_path / arm / "epoch_01099.pt" for arm in ("control", "stable")]
    for path in [initial, *paths]:
        path.parent.mkdir(exist_ok=True)
        torch.save(policy.state_dict(), path)
    config = tmp_path / "train.toml"
    config.write_text('[model]\narchitecture="mlp"\n[model.params]\nhidden_sizes=[4]\n')
    monkeypatch.setattr(sys, "argv", [
        "paired_evaluation", "--initial", str(initial), "--candidate", str(paths[0]), "--candidate", str(paths[1]),
        "--reference", str(initial), "--config", str(config), "--openings", "2", "--opening-plies", "1", "--short-ply", "2",
        "--short-only",
    ])
    main()
    report = json.loads(capsys.readouterr().out)
    control, stable = report["results"]
    assert [control["candidate"], stable["candidate"]] == list(map(str, paths))
    assert report["initial"]["candidate"] == str(initial) and report["long_ply"] is None
    assert "long" not in control and "score_minus_first" not in control["short"]
    assert control["short"]["score_minus_initial"]["openings"] == stable["short"]["score_minus_first"]["openings"] == 2
    assert stable["short"]["records"] == control["short"]["records"] == report["initial"]["short"]["records"]
    assert stable["short"]["truncations"] == 4 and stable["short"]["move_count_scale"] == 2


@pytest.mark.parametrize("invalid", [{"openings": 0}, {"short_ply": 8}, {"long_ply": 512}, {"long_ply": 65536}, {"seed": -1}])
def test_invalid_design_rejected_before_loading(tmp_path, invalid):
    with pytest.raises(ValueError, match="openings|opening_plies"):
        run_benchmark([tmp_path / "a.pt"], [tmp_path / "b.pt"], **invalid)
