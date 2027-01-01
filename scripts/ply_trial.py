"""Musashi horizon pilot. Prepare a fresh ROOT with --prepare-from SOURCE.toml; run with ROOT alone."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from keisei.config import load_config

ARMS = {"control": (512, 512), "extended": (768, 768), "fixed": (768, 512)}
START, END = 1000, 1100
STEPS, SEED = 512, 42
OPENINGS, EVAL_SEED = 100, 314159
REFERENCES = (400, 800, 1000)
DB = Path("data/keisei-league.db")
CHECKPOINTS = Path("checkpoints/league")


def _checkpoint(completed: int) -> str:
    return f"epoch_{completed - 1:05d}.pt"


def _read_db(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def _pending(db: sqlite3.Connection) -> int:
    return sum(db.execute(f"SELECT count(*) FROM {table} WHERE status IN ('pending','playing')").fetchone()[0]
               for table in ("tournament_pairing_queue", "tournament_gauntlet_queue"))


def _fork(snapshot: Path, original: Path, arm: Path) -> None:
    """Relocate every weight path, including retired historical opponents, before a writer can join."""
    previous = original / CHECKPOINTS
    target = arm / CHECKPOINTS
    (arm / DB).parent.mkdir(parents=True)
    with closing(_read_db(snapshot)) as source, closing(sqlite3.connect(arm / DB)) as dest, dest:
        source.backup(dest)
        epoch, cp = dest.execute("SELECT current_epoch,checkpoint_path FROM training_state WHERE id=1").fetchone()
        if epoch != START or Path(cp) != previous / _checkpoint(START) or _pending(dest):
            raise ValueError("Source must be the completed epoch-1000 league with both queues drained")
        shutil.copytree(previous / "league", target / "league")
        local_cp = shutil.copy2(cp, target)

        def relocate(path: str | None) -> str | None:
            if path is None:
                return None
            local = target / "league" / Path(path).relative_to(previous / "league")
            if not local.is_file():
                raise FileNotFoundError(local)
            return str(local)

        entries = dest.execute("SELECT id,checkpoint_path,optimizer_path FROM league_entries").fetchall()
        dest.executemany("UPDATE league_entries SET checkpoint_path=?, optimizer_path=? WHERE id=?",
                         ((relocate(weights), relocate(opt), i) for i, weights, opt in entries))
        dest.execute("UPDATE training_state SET checkpoint_path=?,total_epochs=?,phase='init' WHERE id=1", (str(local_cp), END))
        dest.execute("DELETE FROM tournament_worker_heartbeat")
        dest.execute("UPDATE league_writer_receipt SET league_id=?, request_id=NULL, reply=NULL", (uuid4().hex,))


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(source: Path, root: Path) -> None:
    import numpy
    import torch
    from shogi_gym import _native

    original = source.parent
    cfg = load_config(source)
    if (Path(cfg.display.db_path) != original / DB or Path(cfg.training.checkpoint_dir) != original / CHECKPOINTS
            or cfg.training.num_games != 64 or cfg.training.max_ply != 512 or cfg.training.algorithm_params["batch_size"] != 1024
            or not cfg.league or not cfg.league.tournament_enabled or cfg.league.tournament_mode != "sidecar"
            or cfg.league.tournament_device != "cpu" or cfg.league.dynamic.training_enabled):
        raise ValueError("Expected the Musashi 64-game, 512-ply CPU-sidecar configuration")
    if root.is_relative_to(original):
        raise ValueError("Trial must not be inside the original run")
    root.mkdir(parents=True)
    snapshot = root / "source.db"
    with closing(_read_db(original / DB)) as db, closing(sqlite3.connect(snapshot)) as copy:
        db.backup(copy)
    refs = root / "references"
    refs.mkdir()
    for epoch in REFERENCES:
        shutil.copy2(original / CHECKPOINTS / _checkpoint(epoch), refs)
    seed = torch.load(refs / _checkpoint(START), map_location="cpu", weights_only=True)
    if seed["epoch"] != START or not seed["optimizer_state_dict"]["state"] or not seed["rng_states"]:
        raise ValueError("Expected a full epoch-1000 RL checkpoint including optimizer and RNG state")
    template = source.read_text()
    for name, (cap, scale) in ARMS.items():
        arm = root / name
        arm.mkdir()
        config = arm / "train.toml"
        text = re.sub(r"(?m)^max_ply\s*=.*$", f"max_ply = {cap}\nmove_count_scale = {scale}\nsteps_per_epoch = {STEPS}", template)
        config.write_text(re.sub(r"(?m)^default_epochs\s*=.*$", f"default_epochs = {END - START}", text))
        _settings(arm)
        _fork(snapshot, original, arm)
        print(f"Prepared {arm}: {cap} plies, scale {scale}", flush=True)
    manifest = {
        "source": str(source), "source_sha256": _digest(source), "snapshot_sha256": _digest(snapshot),
        "reference_sha256": {file.name: _digest(file) for file in refs.glob("*.pt")},
        "arms": ARMS, "epochs": [START, END], "steps_per_epoch": STEPS, "games": 64, "batch_size": 1024,
        "trainer_seed": SEED, "initial_step": seed["step"], "workers": cfg.league.tournament_workers,
        "rng": "Restore checkpoint RNG; seed worker i with 43+i. Asynchronous ratings can diverge.",
        "evaluation": {"references": REFERENCES, "openings": OPENINGS, "opening_plies": 8, "seed": EVAL_SEED,
                       "conditions": ARMS, "unit": "opening averaged over both colours and all references",
                       "endpoint": "paired score vs control at epoch 1100; draws and truncations score 0.5",
                       "criteria": "<30% capped, >55% labelled, more labels/s, stronger at 768 without 512 regression; "
                                   "review VRAM and backlog",
                       "scope": "Exploratory single training seed; no automatic promotion"},
        "python": sys.version, "torch": torch.__version__, "numpy": numpy.__version__, "cuda": torch.version.cuda,
        "engine_sha256": _digest(Path(_native.__file__)),
    }
    (root / "trial.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _settings(arm: Path) -> int:
    cfg = load_config(arm / "train.toml")
    t = cfg.training
    if (Path(cfg.display.db_path) != arm / DB or Path(t.checkpoint_dir) != arm / CHECKPOINTS
            or (t.max_ply, t.move_count_scale) != ARMS[arm.name] or t.steps_per_epoch != STEPS or not cfg.league):
        raise ValueError(f"Incorrect trial settings or non-isolated paths in {arm}")
    return cfg.league.tournament_workers


def _start(module: str, args: list[str], log: Path, *, cpu: bool) -> subprocess.Popen[bytes]:
    env = {**os.environ, "PYTHONHASHSEED": str(SEED)}
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    with log.open("ab") as output:
        proc = subprocess.Popen([sys.executable, "-u", "-m", module, *args], stdout=output, stderr=subprocess.STDOUT, env=env)
    print(f"{log.parent.name}: {module} pid={proc.pid} log={log}", flush=True)
    return proc


def _train(arm: Path) -> None:
    workers = _settings(arm)
    db = arm / DB
    with closing(_read_db(db)) as conn:
        epoch, cp = conn.execute("SELECT current_epoch,checkpoint_path FROM training_state WHERE id=1").fetchone()
    if not START <= epoch <= END or Path(cp) != arm / CHECKPOINTS / _checkpoint(epoch) or not Path(cp).is_file():
        raise RuntimeError(f"{arm}: no matching durable checkpoint at epoch {epoch}; do not replay over newer league results")
    if (arm / "complete").exists() and epoch == END:
        return
    config = str(arm / "train.toml")
    processes: list[subprocess.Popen[bytes]] = []
    try:
        for index in range(workers):
            worker = _start("keisei.training.tournament_runner", [
                "--config", config, "--db-path", str(db), "--league-dir", str(arm / CHECKPOINTS / "league"),
                "--worker-id", f"worker-{index}", "--seed", str(SEED + 1 + index),
            ], arm / f"worker-{index}.log", cpu=True)
            processes.append(worker)
        if epoch < END:
            trainer = _start("keisei.training.katago_loop", [config, "--epochs", str(END - epoch), "--seed", str(SEED)],
                             arm / "train.log", cpu=False)
            processes.append(trainer)
            if trainer.wait() != 0:
                raise RuntimeError(f"Training failed: see {arm / 'train.log'}")
        with closing(_read_db(db)) as conn:
            final = arm / CHECKPOINTS / _checkpoint(END)
            cursor = conn.execute("SELECT current_epoch, checkpoint_path FROM training_state").fetchone()
            if not final.is_file() or cursor != (END, str(final)):
                raise RuntimeError(f"Missing or unpublished final checkpoint for {arm}")
            print(f"{arm.name}: training complete; draining tournaments", flush=True)
            deadline = time.monotonic() + 3600
            while _pending(conn):
                if time.monotonic() >= deadline or not any(p.poll() is None for p in processes[:workers]):
                    raise RuntimeError(f"{arm}: tournament drain stalled")
                time.sleep(5)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()
    (arm / "complete").touch()


def run(root: Path) -> None:
    import torch
    from shogi_gym import _native

    manifest = json.loads((root / "trial.json").read_text())
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device for the trial")
    if _digest(Path(_native.__file__)) != manifest["engine_sha256"]:
        raise RuntimeError("Engine changed since trial preparation")
    for file, digest in manifest["reference_sha256"].items():
        if _digest(root / "references" / file) != digest:
            raise RuntimeError(f"Frozen reference changed: {file}")
    for arm in ARMS:
        if _digest(root / arm / CHECKPOINTS / _checkpoint(START)) != manifest["reference_sha256"][_checkpoint(START)]:
            raise RuntimeError(f"Mismatched starting weights for {arm}")
    for arm in ARMS:
        _train(root / arm)
    args = ["--config", str(root / "control/train.toml"), "--seed", str(EVAL_SEED), "--openings", str(OPENINGS),
            "--threads", "4", "--include-fixed-scale"]
    for arm in ARMS:
        args.extend(["--candidate", str(root / arm / CHECKPOINTS / _checkpoint(END))])
    for epoch in REFERENCES:
        args.extend(["--reference", str(root / "references" / _checkpoint(epoch))])
    print("Playing paired evaluation", flush=True)
    tmp = root / "paired.json.tmp"
    with tmp.open("wb") as output:
        subprocess.run([sys.executable, "-m", "keisei.training.paired_evaluation", *args], stdout=output,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True)
    tmp.replace(root / "paired.json")
    with (root / "report.json").open("wb") as output:
        subprocess.run([sys.executable, "-m", "scripts.ply_report", str(root)], stdout=output, check=True)
    print(f"Trial complete: {root / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare-from", type=Path, help="Only prepare the three independent branches from this run TOML")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare_from:
        prepare(args.prepare_from.resolve(), root)
        return

    def stop(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with (root / "trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)


if __name__ == "__main__":
    main()
