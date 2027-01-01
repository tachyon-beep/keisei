"""Report the Musashi ply-limit or opponent-policy pilot without updating leagues or selecting a winner."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

_ARMS = ("control", "extended", "fixed")
_EPOCHS = range(1000, 1100)
_BOUNDS = (_EPOCHS[0], _EPOCHS[-1])
_LABELS = re.compile(r"Epoch (\d+) \| step \d+ \| .*labels=(\d+) discarded=(\d+)")
_RESOURCES = re.compile(
    r"Epoch (\d+) resources \| elapsed=(\d+\.\d+)s peak_allocated_mib=(\d+\.\d+) peak_reserved_mib=(\d+\.\d+)"
)
_SATURATED = re.compile(r"Tournament queue saturated .*skipping dispatch for epoch (\d+)")


def _ratio(n: int, d: float) -> float | None:
    return n / d if d > 0 else None


def _tournament(db: sqlite3.Connection) -> dict[str, Any]:
    # Ordinary pairings and their accepted results both use the dispatch epoch.
    # Cumulative totals and the last worker batch include unrelated work.
    games, last = db.execute(
        "SELECT COALESCE(SUM(num_games), 0), MAX(unixepoch(recorded_at)) FROM league_results WHERE epoch BETWEEN ? AND ?",
        _BOUNDS,
    ).fetchone()
    queued, target, pending, playing, done, expired, failed, first = db.execute(
        """SELECT COUNT(*), COALESCE(SUM(games_target), 0),
                  COUNT(*) FILTER (WHERE status='pending'), COUNT(*) FILTER (WHERE status='playing'),
                  COUNT(*) FILTER (WHERE status='done'), COUNT(*) FILTER (WHERE status='expired'),
                  COUNT(*) FILTER (WHERE status='failed'), MIN(unixepoch(claimed_at))
           FROM tournament_pairing_queue WHERE enqueued_epoch BETWEEN ? AND ?""", _BOUNDS,
    ).fetchone()
    span = last - first if first is not None and last is not None else None
    return {
        "games": games, "target_games": target, "seconds_first_claim_to_last_result": span,
        "games_per_minute": _ratio(60 * games, span) if span else None,
        "pairings": queued, "done": done, "pending": pending, "playing": playing, "backlog": pending + playing,
        "expired": expired, "expiry_rate": _ratio(expired, queued), "failed": failed,
    }


def _arm(path: Path) -> dict[str, Any]:
    labels: dict[int, tuple[int, int]] = {}
    resources: dict[int, tuple[float, float, float]] = {}
    saturated: set[int] = set()
    log = path / "train.log"
    if log.is_file():
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                if match := _LABELS.search(line):
                    epoch = int(match[1])
                    if epoch in _EPOCHS:
                        labels[epoch] = int(match[2]), int(match[3])
                        resources.pop(epoch, None)  # Don't pair a restart with a previous attempt's time.
                elif match := _RESOURCES.search(line):
                    epoch = int(match[1])
                    if epoch in _EPOCHS:
                        resources[epoch] = float(match[2]), float(match[3]), float(match[4])
                elif (match := _SATURATED.search(line)) and int(match[1]) in _EPOCHS:
                    saturated.add(int(match[1]))

    metrics: dict[int, tuple[int, float | None]] = {}
    tournament = None
    league = path / "data" / "keisei-league.db"
    if league.is_file():
        # The trainer can still be writing to WAL; take one live read snapshot.
        with closing(sqlite3.connect(league.absolute().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            for epoch, games, rate in db.execute(
                "SELECT epoch, episodes_completed, truncation_rate FROM metrics WHERE epoch BETWEEN ? AND ? ORDER BY id", _BOUNDS,
            ):
                if games == 0 or (games is not None and rate is not None):
                    metrics[epoch] = games, rate
            tournament = _tournament(db)
            tournament["saturated_epochs"] = len(saturated) if log.is_file() else None

    if not (labels or resources or metrics):
        return {"status": "pending"}
    # Games and eligible positions vary by epoch. Pool counts, not per-epoch rates.
    episodes = sum(n for n, _ in metrics.values())
    truncated = sum(round(n * rate) for n, rate in metrics.values() if rate is not None)
    labelled = sum(n for n, _ in labels.values())
    discarded = sum(n for _, n in labels.values())
    timed = labels.keys() & resources.keys()
    elapsed = math.fsum(resources[e][0] for e in timed)
    return {
        "status": "complete" if len(metrics) == len(timed) == len(_EPOCHS) else "partial",
        "epochs": {"metrics": len(metrics), "labels": len(labels), "timed": len(timed)},
        "episodes": episodes, "truncations": truncated, "truncation_rate": _ratio(truncated, episodes),
        "labels": labelled, "discarded": discarded, "label_coverage": _ratio(labelled, labelled + discarded),
        "elapsed_s": elapsed, "labels_per_second": _ratio(sum(labels[e][0] for e in timed), elapsed),
        "peak_allocated_mib": max((v[1] for v in resources.values()), default=None),
        "peak_reserved_mib": max((v[2] for v in resources.values()), default=None),
        "tournament": tournament,
    }


def _late(long: dict[str, Any]) -> dict[str, Any]:
    # These are censored views of the 768-ply trajectories, not continuations of the 512-ply benchmark.
    live = long["live_at_short"]
    repetitions: Counter[str] = Counter()
    tail = {"games": 0, "resolved": 0, "repetitions": 0}
    for game in long["records"]:
        balance = game["material_at_short"]
        if balance is None:
            continue
        repeated = game["termination_reason"] == 2
        if repeated:
            repetitions["candidate_ahead" if balance > 0 else "reference_ahead" if balance < 0 else "equal_material"] += 1
        if game["plies"] > 704:
            tail["games"] += 1
            tail["resolved"] += game["outcome"] != "truncation"
            tail["repetitions"] += repeated
    for group in ("candidate_ahead", "reference_ahead", "equal_material"):
        live[group]["repetitions"] = repetitions[group]
    return {
        **live, "repetitions": repetitions.total(), "repetition_rate": _ratio(repetitions.total(), live["games"]),
        "score_gain_vs_censoring_at_512": _ratio(live["wins"] - live["losses"], 2 * long["games"]),
        "live_after_704": tail,
    }


def _per_hour(delta: dict[str, Any], hours: float | None) -> dict[str, Any] | None:
    if not hours:
        return None
    return {
        "openings": delta["openings"], "mean": delta["mean"] / hours,
        "se": delta["se"] / hours if delta["se"] is not None else None,
        "ci95": [bound / hours for bound in delta["ci95"]] if delta["ci95"] is not None else None,
    }


def _opponent_paired(data: dict[str, Any], plan: dict[str, Any], arms: dict[str, Any]) -> dict[str, Any]:
    # All four end checkpoints have the same filename. Match their full
    # prepared paths, and require the first contrast to use the league control.
    candidates = plan["candidates"]
    results = data.get("results", [])
    initial = data.get("initial", {})
    names = {path: name for name, path in candidates.items()}
    if (set(candidates) != set(arms) or len(results) != len(arms) or not results
            or results[0].get("candidate") != candidates["control"]
            or {result.get("candidate") for result in results} != set(names)
            or initial.get("candidate") != plan["initial"]
            or data.get("references") != plan["reference_paths"] or data.get("long_ply") is not None
            or data.get("short_ply") != 512 or any(data.get(k) != plan[k] for k in ("openings", "opening_plies", "seed"))):
        return {"status": "partial", "reason": "Mismatched opponent-policy checkpoints or evaluation design"}
    expected = {(i, j, color) for i in range(data["openings"]) for j in range(len(data["references"])) for color in ("black", "white")}
    names[plan["initial"]] = "initial"
    scores = {}
    for result in [initial, *results]:
        name = names[result["candidate"]]
        batch = result.get("short", {})
        games = batch.get("records", ())
        if ((batch.get("max_ply"), batch.get("move_count_scale")) != (512, 512)
                or len(games) != len(expected) or any(g.get("termination_reason") is None for g in games)
                or {(g.get("opening"), g.get("reference"), g.get("candidate_color")) for g in games} != expected):
            return {"status": "partial", "reason": f"Incomplete 512/512 game records for {name}"}
        scores[name] = {
            "score": batch["score"], "games": batch["games"], "truncations": batch["truncations"],
            "truncation_rate": _ratio(batch["truncations"], batch["games"]),
            "repetitions": sum(g["termination_reason"] == 2 for g in games),
        }
        if name != "initial":
            delta = batch["score_minus_initial"]
            scores[name].update(
                score_minus_control=batch["score_minus_first"] if name != "control" else None,
                score_minus_initial=delta,
                score_minus_initial_per_gpu_hour=_per_hour(delta, arms[name]["recorded_gpu_training_hours"]),
            )
    return {
        "status": "complete", "seed": data["seed"], "openings": data["openings"], "references": data["references"],
        "statistics": data["statistics"], "by_cap": {"512": scores},
    }


def _paired(path: Path, arms: dict[str, Any], plan: dict[str, Any] | None) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "pending"}
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError:
        return {"status": "partial", "reason": "Incomplete or invalid paired.json"}
    if plan is not None:
        return _opponent_paired(data, plan, arms)
    if len(data.get("results", ())) != len(_ARMS) or (data.get("short_ply"), data.get("long_ply")) != (512, 768):
        return {"status": "partial", "reason": "Expected three candidates at 512 and 768 plies"}
    expected = 2 * data["openings"] * len(data["references"])
    conditions = [("short", "512"), ("long", "768")]
    if any("long_fixed" in result for result in data["results"]):
        conditions.append(("long_fixed", "768_scale_512"))
    scores: dict[str, dict[str, Any]] = {cap: {} for _, cap in conditions}
    for name, result in zip(_ARMS, data["results"], strict=True):
        for key, cap in conditions:
            batch = result.get(key, {})
            games = batch.get("records", ())
            if len(games) != expected or any(g.get("termination_reason") is None for g in games):
                return {"status": "partial", "reason": f"Incomplete game records for {name} at {cap}"}
            # Reuse the evaluator's opening-block differences and intervals, not independent game errors.
            scores[cap][name] = {
                "score": batch["score"], "score_minus_control": batch["score_minus_first"] if name != "control" else None,
                "games": batch["games"], "truncations": batch["truncations"],
                "repetitions": sum(g["termination_reason"] == 2 for g in games),
            }
            if key != "short":
                scores[cap][name]["live_after_512"] = _late(batch)
    return {
        "status": "complete", "seed": data["seed"], "openings": data["openings"], "references": data["references"],
        "statistics": data["statistics"], "by_cap": scores,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, metavar="ROOT")
    root = parser.parse_args(argv).root
    manifest = root / "trial.json"
    trial = json.loads(manifest.read_text()) if manifest.is_file() else {}
    policies = trial.get("opponent_policies")
    arms = {name: _arm(root / name) for name in (policies or _ARMS)}
    report: dict[str, Any] = {"epochs_inclusive": _BOUNDS, "arms": arms}
    if policies:
        report["gpu_hour_definition"] = (
            "One GPU times the sum of the 100 logged trainer epoch wall times, including in-epoch dispatch and checkpoints, "
            "divided by 3600. Excludes startup, post-training tournament drain and evaluation. Rate intervals condition on "
            "recorded time; exploratory across openings, not independent training runs."
        )
    baseline = arms["control"]
    for name, arm in arms.items():
        if policies:
            arm["opponent_policy"] = policies[name]
            arm["recorded_gpu_training_hours"] = arm["elapsed_s"] / 3600 if arm["status"] == "complete" else None
        if arm["status"] != "complete":
            continue  # Rates are provisional until the full training budget has been measured.
        truncation, coverage = arm["truncation_rate"], arm["label_coverage"]
        arm["truncation_below_30pct"] = truncation < 0.30 if truncation is not None else None
        arm["coverage_above_55pct"] = coverage > 0.55 if coverage is not None else None
        if name != "control":
            speed, control = arm["labels_per_second"], baseline.get("labels_per_second")
            comparable = baseline["status"] == "complete" and speed is not None and control is not None
            arm["labels_per_second_minus_control"] = speed - control if comparable else None
            arm["faster_than_control"] = speed > control if comparable else None
    report["paired"] = _paired(root / "paired.json", arms, trial["evaluation"] if policies else None)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
