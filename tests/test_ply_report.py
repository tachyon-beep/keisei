"""Ply-limit experiment reporting on tiny, isolated league clones."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from keisei.db import _DDL
from keisei.training.paired_evaluation import _conversion, _counts, _estimate, _Game, _scores
from scripts.ply_report import main
from scripts.ply_trial import OPPONENT_POLICIES, _evaluation


def _clone(path: Path, rows: list[tuple[int, int, float | None]]) -> Path:
    league = path / "data" / "keisei-league.db"
    league.parent.mkdir(parents=True)
    with closing(sqlite3.connect(league)) as db, db:
        db.executescript(_DDL)
        db.executemany("INSERT INTO metrics(epoch, step, episodes_completed, truncation_rate) VALUES (?, 0, ?, ?)", rows)
    return league


def _log(epoch: int, labels: int, discarded: int, seconds: float, *, allocated: int = 8, reserved: int = 10) -> str:
    return (
        f"INFO Epoch {epoch} | step 312 | policy=0.01 WDL=n/a score=n/a entropy=1.5 labels={labels} discarded={discarded}\n"
        f"INFO Epoch {epoch} timing | rollout=0.1s (inference=0.1s env=0.0s book=0.0s) update=0.1s | opponents=4 buf=10\n"
        f"INFO Epoch {epoch} resources | elapsed={seconds:.3f}s peak_allocated_mib={allocated:.1f} peak_reserved_mib={reserved:.1f}\n"
    )


def test_live_report_pools_counts_uses_end_to_end_time_and_excludes_cloned_history(tmp_path, capsys):
    root = tmp_path / "trial ?#1"
    arm = root / "control"
    db_path = _clone(arm, [(999, 200, 1), (1000, 1, 1), (1000, 10, 0.2), (1001, 90, 0.4), (1002, 0, None), (1100, 400, 0)])
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executemany(
            "INSERT INTO league_entries(id, architecture, model_params, checkpoint_path, created_epoch) VALUES (?, 'net', '{}', '', 1)",
            [(1,), (2,)],
        )
        db.executemany(
            """INSERT INTO tournament_pairing_queue(round_id, entry_a_id, entry_b_id, games_target, status, enqueued_epoch, claimed_at)
               VALUES (1, 1, 2, 8, ?, ?, ?)""",
            [("expired", 999, None), ("done", 1000, "2027-01-01T00:00:00+00:00"), ("pending", 1000, None),
             ("playing", 1001, "2027-01-01T00:00:24+00:00"), ("expired", 1001, None), ("failed", 1001, None), ("pending", 1100, None)],
        )
        db.executemany(
            """INSERT INTO league_results(epoch, entry_a_id, entry_b_id, match_type, num_games, wins_a, wins_b, draws, recorded_at)
               VALUES (?, 1, 2, 'train', 6, 2, 3, 1, ?)""",
            [(999, "2027-01-01T00:00:12Z"), (1000, "2027-01-01T00:00:30Z"), (1100, "2027-01-01T00:04:00Z")],
        )
    (arm / "train.log").write_text(
        _log(999, 999, 10, 1, reserved=5000) + _log(1000, 2, 8, 2, allocated=9) + _log(1001, 68, 22, 8, reserved=15)
        + _log(1100, 1, 999, 30, allocated=1000)
        + "WARNING Tournament queue saturated (30/30) — skipping dispatch for epoch 1001. Worker is not keeping up.\n"
        + "INFO Epoch 1002 | step 314 | policy=0.01 labels=40 discarded=0\n"
    )
    _clone(root / "extended", [(999, 1000, 1)])
    main([str(root)])
    report = json.loads(capsys.readouterr().out)
    trial = report["arms"]["control"]
    assert trial["status"] == "partial" and "coverage_above_55pct" not in trial
    assert trial["epochs"] == {"metrics": 3, "labels": 3, "timed": 2}
    assert trial["truncation_rate"] == 0.38 and trial["label_coverage"] == pytest.approx(110 / 140)
    assert trial["labels_per_second"] == 7  # The pending resource line must not inflate throughput.
    assert (trial["peak_allocated_mib"], trial["peak_reserved_mib"]) == (9, 15)
    tournament = trial["tournament"]
    assert tournament["games"] == 6 and tournament["games_per_minute"] == 12
    assert tournament["backlog"] == 2 and tournament["expiry_rate"] == 0.2 and tournament["failed"] == 1
    assert tournament["saturated_epochs"] == 1
    assert report["arms"]["extended"]["status"] == report["arms"]["fixed"]["status"] == report["paired"]["status"] == "pending"
    assert not (root / "fixed").exists()


def test_full_budget_uses_strict_thresholds_and_speed_vs_control(tmp_path, capsys):
    for name, rate, labels, seconds in [("control", 0.4, 11, 2), ("extended", 0.3, 11, 2), ("fixed", 0.2, 12, 2)]:
        path = tmp_path / name
        _clone(path, [(e, 10, rate) for e in range(1000, 1100)])
        (path / "train.log").write_text("".join(_log(e, labels, 20 - labels, seconds) for e in range(1000, 1100)))
    main([str(tmp_path)])
    arms = json.loads(capsys.readouterr().out)["arms"]
    for metric in ("truncation_below_30pct", "coverage_above_55pct", "faster_than_control"):
        assert arms["extended"][metric] is False
        assert arms["fixed"][metric] is True
    assert arms["fixed"]["labels_per_second_minus_control"] == 0.5


def test_zero_denominators_and_unfinished_evaluation_are_not_success(tmp_path, capsys):
    _clone(tmp_path / "fixed", [(1000, 0, None)])
    (tmp_path / "fixed" / "train.log").write_text(_log(1000, 0, 0, 0))
    (tmp_path / "paired.json").write_text('{"results":[')
    main([str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    trial = report["arms"]["fixed"]
    assert trial["truncation_rate"] is trial["label_coverage"] is trial["labels_per_second"] is None
    assert trial["tournament"]["games_per_minute"] is trial["tournament"]["expiry_rate"] is None
    assert report["paired"]["status"] == "partial"


@pytest.mark.parametrize("fixed_scale", [False, True])
def test_paired_report_compares_common_caps_and_counts_only_live_repetitions(tmp_path, capsys, fixed_scale):
    results = []
    baseline = {}
    for arm in ("control", "extended", "fixed"):
        result = {}
        for key in (("short", "long", "long_fixed") if fixed_scale else ("short", "long")):
            win = (arm, key) in (("extended", "long"), ("fixed", "long_fixed"))
            rows: list[tuple[int, str, int | None, int]] = [
                (512, "draw", None, 2), (500, "loss", None, 1), (512, "truncation", None, 5), (512, "truncation", None, 5),
            ]
            if key != "short":
                draw_reason = 2 if key == "long" else 4
                rows[1:] = [(704, "win" if win else "loss", 2, 1), (705, "draw", 1, draw_reason), (768, "truncation", 5, 5)]
            games = [_Game(i // 2, 0, ("black", "white")[i % 2], ply, outcome, balance, termination_reason=reason)
                     for i, (ply, outcome, balance, reason) in enumerate(rows)]
            scores = _scores(games, 2)
            batch = {**_counts(games), "records": [vars(g) for g in games], "score": _estimate(scores)}
            if arm == "control":
                baseline[key] = scores
            else:
                batch["score_minus_first"] = _estimate(scores - baseline[key], delta=True)
            if key != "short":
                batch["live_at_short"] = _conversion(games)
            result[key] = batch
        results.append(result)
    (tmp_path / "paired.json").write_text(json.dumps({
        "short_ply": 512, "long_ply": 768, "results": results, "openings": 2, "references": ["reference.pt"],
        "seed": 4, "statistics": "Opening-block intervals",
    }))
    main([str(tmp_path)])
    paired = json.loads(capsys.readouterr().out)["paired"]
    short, long = paired["by_cap"]["512"], paired["by_cap"]["768"]
    assert short["extended"]["score_minus_control"]["ci95"] is None
    delta = long["extended"]["score_minus_control"]
    assert delta["mean"] == delta["se"] == 0.25 and delta["ci95"] == pytest.approx([-0.24, 0.74])
    assert long["fixed"]["score_minus_control"]["mean"] == 0
    late = long["extended"]["live_after_512"]
    assert long["extended"]["repetitions"] == 2 and late["repetitions"] == late["candidate_ahead"]["repetitions"] == 1
    assert late["candidate_ahead"]["conversion_rate"] == late["repetition_rate"] == pytest.approx(1 / 3)
    assert late["reference_ahead"]["conversion_rate"] is None
    assert late["live_after_704"] == {"games": 2, "resolved": 1, "repetitions": 1}
    assert late["score_gain_vs_censoring_at_512"] == 0.125
    if fixed_scale:
        scaled = paired["by_cap"]["768_scale_512"]
        assert scaled["fixed"]["score_minus_control"]["mean"] == 0.25
        assert scaled["extended"]["score_minus_control"]["mean"] == 0
        assert scaled["fixed"]["live_after_512"]["repetitions"] == 0
        assert scaled["fixed"]["live_after_512"]["candidate_ahead"]["conversion_rate"] == pytest.approx(1 / 3)
    else:
        assert "768_scale_512" not in paired["by_cap"]


def test_opponent_report_distinguishes_control_and_initial_with_shared_filenames(tmp_path, capsys):
    plan = _evaluation(tmp_path, True)
    plan["openings"] = 2
    (tmp_path / "trial.json").write_text(json.dumps({"opponent_policies": OPPONENT_POLICIES, "evaluation": plan}))
    paired = {
        "short_ply": 512, "long_ply": None, "references": plan["reference_paths"], "seed": plan["seed"],
        "opening_plies": plan["opening_plies"], "openings": 2, "statistics": "Opening-block intervals", "results": [],
    }
    outcomes = {
        "initial": ("loss", "draw"), "control": ("draw", "draw"), "hybrid": ("win", "win"),
        "self_play": ("loss", "loss"), "stable": ("win", "truncation"),
    }
    # Intentionally put stable last; positional mapping would swap it with hybrid.
    for name, values in outcomes.items():
        games = [_Game(i, ref, color, 512, outcome, None, 5 if outcome == "truncation" else 1)
                 for i, outcome in enumerate(values) for ref in range(3) for color in ("black", "white")]
        scores = _scores(games, 2)
        batch = {**_counts(games), "records": [vars(g) for g in games], "score": _estimate(scores), "max_ply": 512, "move_count_scale": 512}
        if name == "initial":
            initial = scores
            paired["initial"] = {"candidate": plan["initial"], "short": batch}
            continue
        if name == "control":
            control = scores
        else:
            batch["score_minus_first"] = _estimate(scores - control, delta=True)
        batch["score_minus_initial"] = _estimate(scores - initial, delta=True)
        paired["results"].append({"candidate": plan["candidates"][name], "short": batch})
        path = tmp_path / name
        epochs = range(1000, 1099 if name == "self_play" else 1100)
        _clone(path, [(e, 10, 0.4) for e in epochs])
        (path / "train.log").write_text("".join(_log(e, 11, 9, 72) for e in epochs))

    def report():
        (tmp_path / "paired.json").write_text(json.dumps(paired))
        main([str(tmp_path)])
        return json.loads(capsys.readouterr().out)

    data = report()
    stable = data["arms"]["stable"]
    assert stable["recorded_gpu_training_hours"] == 2 and stable["labels_per_second"] == pytest.approx(11 / 72)
    assert stable["label_coverage"] == 0.55 and stable["truncation_rate"] == 0.4
    scores = data["paired"]["by_cap"]["512"]
    assert scores["initial"]["score"]["mean"] == 0.25
    assert scores["control"]["score_minus_initial"]["mean"] == 0.25
    assert scores["stable"]["score_minus_initial"]["mean"] == 0.5
    assert scores["stable"]["score_minus_control"]["ci95"] == pytest.approx([-0.24, 0.74])
    assert scores["stable"]["truncation_rate"] == 0.5
    rate = scores["stable"]["score_minus_initial_per_gpu_hour"]
    assert rate["mean"] == rate["se"] == 0.25 and rate["ci95"] == pytest.approx([-0.24, 0.5])
    assert scores["self_play"]["score_minus_initial_per_gpu_hour"] is None  # Incomplete resource history.
    assert scores["hybrid"]["score_minus_control"]["mean"] == 0.5

    # Keeping the game count but losing a colour must not pass completeness checks.
    records = paired["results"][1]["short"]["records"]
    records[0]["candidate_color"] = "white"
    assert report()["paired"]["status"] == "partial"
    records[0]["candidate_color"] = "black"
    paired["results"][1]["candidate"] = paired["results"][2]["candidate"]
    assert report()["paired"]["status"] == "partial"
